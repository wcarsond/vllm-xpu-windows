"""Single-sequence cross-layer compressed KV and index selection."""

import torch

from deepseek_gguf_attention import AttentionLayout
from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_attention import CompressedKV, select_compressed
from deepseek_xpu_block_cache import BlockCompressedCache


class SharedCompressed:
    def __init__(
        self,
        pager: BoundedGGUFReader,
        device: torch.device | str,
        *,
        max_positions: int,
        min_device_free_bytes: int = 512 * 1024**2,
        block_caches: dict[int, BlockCompressedCache] | None = None,
    ) -> None:
        device = torch.device(device)
        if (
            device.type != "xpu"
            or device.index is None
            or isinstance(max_positions, bool)
            or not isinstance(max_positions, int)
            or max_positions <= 0
            or min_device_free_bytes < 0
        ):
            raise ValueError("Invalid compressed cache configuration")
        self.pager = pager
        self.device = device
        self.layout = AttentionLayout.from_reader(pager.reader)
        self.max_positions = max_positions
        self.min_device_free_bytes = min_device_free_bytes
        self.sources = {
            layer: CompressedKV(
                pager, layer, min_device_free_bytes=min_device_free_bytes
            )
            for layer in set(self.layout.kv_sources)
            if layer >= 0
        }
        if block_caches is not None and (
            set(block_caches) != set(self.sources)
            or any(
                cache.window_cache.blocks.device != device
                or cache.ratio != self.layout.ratios[layer]
                for layer, cache in block_caches.items()
            )
        ):
            raise ValueError("Compressed block caches do not match source layers")
        self.block_caches = block_caches
        self.rows: dict[int, list[torch.Tensor]] = {layer: [] for layer in self.sources}
        self.keys: dict[int, list[torch.Tensor]] = {layer: [] for layer in self.sources}
        self.next_position = 0
        self.active = False

    def rewind(self, new_position: int) -> None:
        if self.active or new_position < 0 or new_position > self.next_position:
            raise ValueError("Invalid shared-compressed rewind position")
        for layer, src in self.sources.items():
            src.rewind(new_position)
            vis = new_position // self.layout.ratios[layer]
            if self.block_caches is None:
                self.rows[layer] = self.rows[layer][:vis]
                self.keys[layer] = self.keys[layer][:vis]
            else:
                self.block_caches[layer].count = vis
        self.next_position = new_position

    def begin(self, position: int) -> None:
        if self.active or position != self.next_position or position >= self.max_positions:
            raise ValueError("Invalid compressed cache position")
        self.active = True
        self.last_layer = -1
        self.current_rows: dict[int, torch.Tensor] = {}
        self.current_keys: dict[int, torch.Tensor] = {}
        self.selections: dict[int, torch.Tensor] = {}
        self.candidates: torch.Tensor | None = None

    def resolve(
        self, layer: int, inputs: torch.Tensor, query_latent: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        layout = self.layout
        if (
            not self.active
            or layer <= self.last_layer
            or layer < 0
            or layer >= len(layout.ratios)
            or not layout.ratios[layer]
            or inputs.device != self.device
            or query_latent.device != self.device
        ):
            raise ValueError("Invalid compressed attention layer state")
        expected = next(
            (i for i in range(self.last_layer + 1, len(layout.ratios)) if layout.ratios[i]),
            None,
        )
        if layer != expected:
            raise ValueError("Compressed layers must be resolved in order")
        self.last_layer = layer
        position = self.next_position
        source = layout.kv_sources[layer]
        if source == layer:
            result = self.sources[source].append(position, inputs)
            if result is not None:
                _, row, key = result
                if self.block_caches is None:
                    self.rows[source].append(row)
                    self.keys[source].append(key)
                else:
                    self.block_caches[source].append(position, row, key)
            visible = (position + 1) // layout.ratios[layer]
            count = (
                len(self.rows[source])
                if self.block_caches is None else self.block_caches[source].count
            )
            if count != visible or (
                self.block_caches is None and len(self.keys[source]) != visible
            ):
                raise RuntimeError("Compressed cache source is out of sync")
            if visible:
                if self.block_caches is None:
                    size = sum(t.numel() * t.element_size() for t in self.rows[source])
                    size += sum(t.numel() * t.element_size() for t in self.keys[source])
                else:
                    cache = self.block_caches[source]
                    size = (
                        0
                        if cache.is_zero_copy
                        else visible * (512 + cache.keys.shape[-1]) * inputs.element_size()
                    )
                with torch.xpu.device(self.device.index):
                    ensure_free = getattr(self.pager, "ensure_device_free", None)
                    if ensure_free is not None:
                        ensure_free(self.device.index, self.min_device_free_bytes + size)
                    else:
                        free, _ = torch.xpu.mem_get_info(self.device.index)
                        if free < self.min_device_free_bytes + size:
                            raise MemoryError("Insufficient XPU memory for compressed cache")
                    if self.block_caches is None:
                        self.current_rows[source] = torch.cat(self.rows[source], dim=0)
                        self.current_keys[source] = torch.cat(self.keys[source], dim=0)
                    else:
                        self.current_rows[source], self.current_keys[source] = cache.read()
        visible = (position + 1) // layout.ratios[layer]
        if not visible:
            return None, None
        if source not in self.current_rows:
            raise RuntimeError("Compressed KV source was not resolved for this token")
        index_source = layout.index_sources[layer]
        if index_source == layer:
            candidate_blocks = None
            if layout.candidate_source is not None and layer > layout.candidate_source:
                if self.candidates is None:
                    raise RuntimeError("Candidate source was not resolved for this token")
                candidate_blocks = self.candidates
            selected, blocks = select_compressed(
                self.pager, layer, position, inputs, query_latent,
                self.current_keys[source], candidate_blocks=candidate_blocks,
                min_device_free_bytes=self.min_device_free_bytes,
                trusted_candidates=True,
            )
            self.selections[layer] = selected
            if layer == layout.candidate_source:
                self.candidates = blocks
        if index_source not in self.selections:
            raise RuntimeError("Compressed index source was not resolved for this token")
        return self.current_rows[source], self.selections[index_source]

    def finish(self) -> None:
        if not self.active or any(self.layout.ratios[self.last_layer + 1 :]):
            raise ValueError("Not all compressed layers were resolved")
        self.active = False
        self.next_position += 1

    def begin_multi(self, start_pos: int, m_rows: int) -> None:
        if self.active or start_pos != self.next_position or start_pos + m_rows > self.max_positions:
            raise ValueError("Invalid multi-token compressed cache position")
        self.active = True
        self._m_count = m_rows
        self._m_rows_st: list[dict[int, torch.Tensor]] = [{} for _ in range(m_rows)]
        self._m_keys_st: list[dict[int, torch.Tensor]] = [{} for _ in range(m_rows)]
        self._m_sel_st: list[dict[int, torch.Tensor]] = [{} for _ in range(m_rows)]
        self._m_cand_st: list[torch.Tensor | None] = [None] * m_rows

    def resolve_multi(
        self, layer: int, inputs_m: torch.Tensor, qlat_m: torch.Tensor
    ) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
        layout = self.layout
        m_rows = self._m_count
        start_pos = self.next_position
        ratio = layout.ratios[layer]
        source = layout.kv_sources[layer]
        if source == layer:
            # Release any earlier source's cached views so memory stays O(1 source)
            for m_i in range(m_rows):
                self._m_rows_st[m_i].clear()
                self._m_keys_st[m_i].clear()
            src_obj = self.sources[source]
            if hasattr(src_obj, "append_multi_tensors"):
                emit_pos, l_rot_all, k_rot_all = src_obj.append_multi_tensors(start_pos, inputs_m)
                if emit_pos and l_rot_all is not None and k_rot_all is not None:
                    if self.block_caches is None:
                        for i in range(len(emit_pos)):
                            self.rows[source].append(l_rot_all[i : i + 1])
                            self.keys[source].append(k_rot_all[i : i + 1])
                    else:
                        self.block_caches[source].append_batch(emit_pos, l_rot_all, k_rot_all)
            elif hasattr(src_obj, "append_multi"):
                emitted = src_obj.append_multi(start_pos, inputs_m)
                for pos, row, key in emitted:
                    if self.block_caches is None:
                        self.rows[source].append(row)
                        self.keys[source].append(key)
                    else:
                        self.block_caches[source].append(pos, row, key)
            else:
                for m_i in range(m_rows):
                    pos = start_pos + m_i
                    res = src_obj.append(pos, inputs_m[m_i : m_i + 1])
                    if res is not None:
                        _, row, key = res
                        if self.block_caches is None:
                            self.rows[source].append(row)
                            self.keys[source].append(key)
                        else:
                            self.block_caches[source].append(pos, row, key)
            max_vis = (start_pos + m_rows) // ratio
            if max_vis > 0:
                if self.block_caches is None:
                    r_all = torch.cat(self.rows[source], dim=0)
                    k_all = torch.cat(self.keys[source], dim=0)
                else:
                    r_all, k_all = self.block_caches[source].read()
                for m_i in range(m_rows):
                    vis = (start_pos + m_i + 1) // ratio
                    if vis > 0:
                        self._m_rows_st[m_i][source] = r_all[:vis]
                        self._m_keys_st[m_i][source] = k_all[:vis]

        index_source = layout.index_sources[layer]
        if index_source == layer:
            from deepseek_xpu_attention import _dense_proj_multi, apply_rotary_multi

            first_valid = next(
                (i for i in range(m_rows) if (start_pos + i + 1) // ratio > 0), None
            )
            if first_valid is not None:
                prefix = f"blk.{layer}."
                with torch.xpu.device(self.device.index):
                    q_all = _dense_proj_multi(
                        self.pager, prefix + "indexer.attn_q_b.weight",
                        qlat_m[first_valid:], self.min_device_free_bytes,
                    )
                    w_all = _dense_proj_multi(
                        self.pager, prefix + "indexer.proj.weight",
                        inputs_m[first_valid:], self.min_device_free_bytes,
                    )
                    m_val = m_rows - first_valid
                    if m_val > 8:
                        fields = self.pager.reader.fields
                        heads = int(fields["deepseek41.attention.indexer.head_count"].contents())
                        width = int(fields["deepseek41.attention.indexer.key_length"].contents())
                        top_k = int(fields["deepseek41.attention.indexer.top_k"].contents())
                        inv_scale = (heads * width) ** -0.5
                        cand_src = layout.candidate_source
                        block_size = layout.candidate_block_size or 1
                        cand_top_k = layout.candidate_top_k_blocks or 1
                        pos_v = torch.arange(
                            start_pos + first_valid, start_pos + m_rows,
                            dtype=torch.int64, device=self.device,
                        )
                        q_rot_v, _ = apply_rotary_multi(
                            self.pager, layer, pos_v, q_all.view(m_val, heads, width), None
                        )
                        k_full = self._m_keys_st[m_rows - 1][source]
                        for b_s in range(0, m_val, 64):
                            b_e = min(m_val, b_s + 64)
                            bsz = b_e - b_s
                            vis_list = [
                                (start_pos + first_valid + b_s + i + 1) // ratio
                                for i in range(bsz)
                            ]
                            v_max = vis_list[-1]
                            v_min = vis_list[0]
                            k_sub = k_full[:v_max, 0].float()
                            q_b = q_rot_v[b_s:b_e].float()
                            w_b = (w_all[b_s:b_e].float() * inv_scale).unsqueeze(-1)
                            logits_b = torch.relu(
                                (q_b.reshape(bsz * heads, width) @ k_sub.T).view(bsz, heads, v_max)
                            )
                            scores_b = (logits_b * w_b).sum(dim=1)
                            if v_min < v_max:
                                vis_t = torch.tensor(vis_list, dtype=torch.int64, device=self.device)[:, None]
                                v_cols = torch.arange(v_max, dtype=torch.int64, device=self.device)[None, :]
                                scores_b.masked_fill_(v_cols >= vis_t, -torch.inf)
                            if cand_src == layer:
                                blk_max = (v_max + block_size - 1) // block_size
                                pad_b = torch.full(
                                    (bsz, blk_max * block_size), -torch.inf,
                                    dtype=torch.float32, device=self.device,
                                )
                                pad_b[:, :v_max] = scores_b
                                blk_sc = pad_b.view(bsz, blk_max, block_size).max(dim=2).values
                                last_blks = torch.tensor(
                                    [(v - 1) // block_size for v in vis_list],
                                    dtype=torch.int64, device=self.device,
                                )
                                blk_sc.scatter_add_(
                                    1, last_blks[:, None],
                                    torch.full((bsz, 1), 1e30, dtype=torch.float32, device=self.device),
                                )
                                if (v_min + block_size - 1) // block_size >= cand_top_k:
                                    b_top = torch.topk(blk_sc, cand_top_k, dim=1).indices
                                    for i in range(bsz):
                                        self._m_cand_st[first_valid + b_s + i] = b_top[i]
                                else:
                                    for i, v in enumerate(vis_list):
                                        bc = (v + block_size - 1) // block_size
                                        self._m_cand_st[first_valid + b_s + i] = torch.topk(
                                            blk_sc[i, :bc], min(cand_top_k, bc)
                                        ).indices
                            elif cand_src is not None and layer > cand_src:
                                blk_max = (v_max + block_size - 1) // block_size
                                perm_b = torch.zeros((bsz, blk_max), dtype=torch.bool, device=self.device)
                                c_sub = [self._m_cand_st[first_valid + b_s + i] for i in range(bsz)]
                                if all(c is not None and c.numel() == c_sub[0].numel() for c in c_sub):  # type: ignore[union-attr]
                                    perm_b.scatter_(1, torch.stack(c_sub, dim=0), True)  # type: ignore[arg-type]
                                else:
                                    for i, c in enumerate(c_sub):
                                        if c is not None:
                                            perm_b[i, c] = True
                                mask_b = perm_b.repeat_interleave(block_size, dim=1)[:, :v_max]
                                scores_b.masked_fill_(~mask_b, -torch.inf)

                            if v_min >= top_k:
                                s_top = torch.topk(scores_b, top_k, dim=1).indices
                                for i in range(bsz):
                                    self._m_sel_st[first_valid + b_s + i][layer] = s_top[i]
                            else:
                                for i, v in enumerate(vis_list):
                                    self._m_sel_st[first_valid + b_s + i][layer] = torch.topk(
                                        scores_b[i, :v], min(top_k, v)
                                    ).indices
                    else:
                        for off_i, m_i in enumerate(range(first_valid, m_rows)):
                            pos = start_pos + m_i
                            cands = None
                            if layout.candidate_source is not None and layer > layout.candidate_source:
                                cands = self._m_cand_st[m_i]
                            sel, blks = select_compressed(
                                self.pager, layer, pos,
                                inputs_m[m_i : m_i + 1], qlat_m[m_i : m_i + 1],
                                self._m_keys_st[m_i][source],
                                candidate_blocks=cands,
                                min_device_free_bytes=self.min_device_free_bytes,
                                trusted_candidates=True,
                                preprojected=(q_all[off_i : off_i + 1], w_all[off_i : off_i + 1]),
                            )
                            self._m_sel_st[m_i][layer] = sel
                            if layer == layout.candidate_source:
                                self._m_cand_st[m_i] = blks

        out: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
        for m_i in range(m_rows):
            vis = (start_pos + m_i + 1) // ratio
            if vis <= 0:
                out.append((None, None))
            else:
                out.append((self._m_rows_st[m_i][source], self._m_sel_st[m_i][index_source]))
        return out

    def finish_multi(self, m_rows: int) -> None:
        self.active = False
        self.next_position += m_rows
