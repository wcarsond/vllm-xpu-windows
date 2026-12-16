"""Experimental, eager single-sequence DeepSeek V4.1 model."""

from functools import partial
from operator import index

import torch

from deepseek_gguf_hash import EngramHash
from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_gguf_validate import validate_checkpoint
from deepseek_xpu_attention import PagedAttention
from deepseek_xpu_block_cache import RequestBlockCaches
from deepseek_xpu_decoder import decoder_layer
from deepseek_xpu_model_io import embed_token, output_hidden, output_logits
from deepseek_xpu_sources import SharedCompressed


class PagedModel:
    """One sequence only; discard the instance after any forward failure."""

    def __init__(
        self,
        pager: BoundedGGUFReader,
        device: torch.device | str = "xpu:0",
        *,
        max_positions: int,
        dtype: torch.dtype = torch.bfloat16,
        min_device_free_bytes: int = 512 * 1024**2,
        block_caches: RequestBlockCaches | None = None,
    ) -> None:
        device = torch.device(device)
        context = int(pager.reader.fields["deepseek41.context_length"].contents())
        if (
            device.type != "xpu"
            or device.index is None
            or dtype not in (torch.bfloat16, torch.float32)
            or isinstance(max_positions, bool)
            or not isinstance(max_positions, int)
            or not 0 < max_positions <= context
            or min_device_free_bytes < 0
        ):
            raise ValueError("Invalid paged model configuration")
        validate_checkpoint(pager)
        self.pager = pager
        self.device = device
        self.max_positions = max_positions
        self.dtype = dtype
        self.min_device_free_bytes = min_device_free_bytes
        self.hash = EngramHash(pager.reader)
        self.sources = SharedCompressed(
            pager, device, max_positions=max_positions,
            min_device_free_bytes=min_device_free_bytes,
            block_caches=None if block_caches is None else block_caches.compressed,
        )
        if block_caches is not None and len(block_caches.windows) != len(self.sources.layout.ratios):
            raise ValueError("Block cache does not cover every attention layer")
        self.attention = [
            PagedAttention(
                pager, layer, device, dtype=dtype,
                min_device_free_bytes=min_device_free_bytes,
                block_cache=None if block_caches is None else block_caches.windows[layer],
            )
            for layer in range(len(self.sources.layout.ratios))
        ]
        self.history: list[int] = []
        self.all_tokens: list[int] = []
        self.last_aux_hidden: tuple[int, torch.Tensor] | None = None
        self.position = 0
        self.valid = True

    def rewind(self, new_position: int) -> None:
        if not self.valid:
            raise RuntimeError("The sequence failed and must be discarded")
        if new_position < 0 or new_position > self.position:
            raise ValueError("Invalid model rewind position")
        if new_position == self.position:
            return
        for attn in self.attention:
            attn.rewind(new_position)
        self.sources.rewind(new_position)
        all_toks = list(getattr(self, "all_tokens", ()))[:new_position]
        self.all_tokens = all_toks
        n_hist = self.hash.ngram_size - 1
        self.history = all_toks[-n_hist:] if n_hist > 0 else []
        self.position = new_position

    def restore_position(self, new_position: int, tokens_prefix: list[int] | tuple[int, ...]) -> None:
        if not self.valid:
            raise RuntimeError("The sequence failed and must be discarded")
        if (
            new_position < 0
            or new_position > self.max_positions
            or new_position % 2 != 0
            or len(tokens_prefix) != new_position
        ):
            raise ValueError("Invalid restored even prefix position")
        tok_list = [index(t) for t in tokens_prefix]
        for attn in self.attention:
            attn.next_position = new_position
        self.sources.next_position = new_position
        for src in self.sources.sources.values():
            src._even_pending.clear()
            src.pending = None
            src.pending_dtype = None
            src.next_position = new_position
        self.all_tokens = tok_list
        n_hist = self.hash.ngram_size - 1
        self.history = tok_list[-n_hist:] if n_hist > 0 else []
        self.position = new_position

    @torch.inference_mode()
    def forward(self, token: int, *, project_logits: bool = True) -> torch.Tensor:
        if isinstance(token, bool):
            raise TypeError("Token ID must be an integer")
        token = index(token)
        if not self.valid:
            raise RuntimeError("The sequence failed and must be discarded")
        if self.position >= self.max_positions:
            raise ValueError("Sequence exceeds its configured position limit")
        vocab = self.pager.tensors["token_embd.weight"].data.shape[0]
        if token < 0 or token >= vocab:
            raise ValueError("Token ID is outside the vocabulary")
        try:
            engram_by_layer = {
                layer_id: self.hash.hash_token(token, self.history, layer_id)
                for layer_id in self.hash.layer_ids
            }
            prefetch_engram = getattr(self.pager, "prefetch_engram_rows", None)
            if prefetch_engram is not None and engram_by_layer:
                prefetch_engram([r for rows in engram_by_layer.values() for r in rows])
            with torch.xpu.device(self.device.index):
                want_aux = bool(getattr(self.pager, "capture_dspark_aux", False))
                aux_parts: list[torch.Tensor] = []
                residual = embed_token(self.pager, token, self.device, dtype=self.dtype)
                previous = None
                self.sources.begin(self.position)
                for layer, attention in enumerate(self.attention):
                    if want_aux and layer in (37, 38, 39):
                        aux_parts.append(residual.float().mean(dim=1).to(torch.bfloat16))
                    engram_rows = engram_by_layer.get(layer)
                    resolve = (
                        partial(self.sources.resolve, layer)
                        if self.sources.layout.ratios[layer] else None
                    )
                    residual, previous = decoder_layer(
                        self.pager, layer, self.position, residual, previous, attention,
                        engram_rows=engram_rows, resolve_compressed=resolve,
                    )
                self.sources.finish()
                if want_aux and len(aux_parts) == 3:
                    self.last_aux_hidden = (self.position, torch.cat(aux_parts, dim=-1))
                if previous is None:
                    raise RuntimeError("No decoder layers produced a final mix")
                if project_logits:
                    output = output_logits(
                        self.pager, residual, previous,
                        min_device_free_bytes=self.min_device_free_bytes,
                    )
                else:
                    output = output_hidden(self.pager, residual, previous)
                all_toks = getattr(self, "all_tokens", None)
                if all_toks is None:
                    all_toks = []
                    self.all_tokens = all_toks
                all_toks.append(token)
                self.history.append(token)
                self.history = self.history[-(self.hash.ngram_size - 1) :]
                self.position += 1
                return output
        except BaseException:
            self.valid = False
            raise

    @torch.inference_mode()
    def forward_multi(self, tokens: list[int], *, project_logits: bool = False) -> torch.Tensor:
        """Batched forward for 2 <= M <= 4 consecutive tokens on Xe2 BM=4 tiles + 3-card MoE."""
        from deepseek_xpu_decoder import decoder_layer_multi

        m_rows = len(tokens)
        if m_rows == 1:
            return self.forward(tokens[0], project_logits=project_logits)
        if not self.valid:
            raise RuntimeError("The sequence failed and must be discarded")
        if self.position + m_rows > self.max_positions:
            raise ValueError("Sequence exceeds its configured position limit")
        vocab = self.pager.tensors["token_embd.weight"].data.shape[0]
        tok_ints = [index(t) for t in tokens]
        if any(t < 0 or t >= vocab for t in tok_ints):
            raise ValueError("Token ID is outside the vocabulary")
        try:
            n_hist = self.hash.ngram_size - 1
            sim_hist = list(self.history)
            engram_by_layer_m: dict[int, list[list[int]]] = {lid: [] for lid in self.hash.layer_ids}
            all_engram_rows: list[int] = []
            for t in tok_ints:
                for lid in self.hash.layer_ids:
                    r_ids = self.hash.hash_token(t, sim_hist, lid)
                    engram_by_layer_m[lid].append(r_ids)
                    all_engram_rows.extend(r_ids)
                sim_hist.append(t)
                if n_hist > 0:
                    sim_hist = sim_hist[-n_hist:]
                else:
                    sim_hist = []
            prefetch_engram = getattr(self.pager, "prefetch_engram_rows", None)
            if prefetch_engram is not None and all_engram_rows:
                prefetch_engram(all_engram_rows)

            start_pos = self.position
            want_aux = bool(getattr(self.pager, "capture_dspark_aux", False))
            aux_parts_m: list[torch.Tensor] = []
            aux_tail = min(m_rows, 128)
            with torch.xpu.device(self.device.index):
                if m_rows > 8:
                    from deepseek_xpu_decoder import decoder_layer_multi_batched
                    from deepseek_xpu_model_io import embed_tokens_multi, output_hidden_multi

                    residuals_m = embed_tokens_multi(
                        self.pager, tok_ints, self.device, dtype=self.dtype
                    )
                    prev_mix_m: torch.Tensor | None = None
                    self.sources.begin_multi(start_pos, m_rows)
                    for layer, attention in enumerate(self.attention):
                        if want_aux and layer in (37, 38, 39):
                            aux_parts_m.append(
                                residuals_m[m_rows - aux_tail :].float().mean(dim=1).to(torch.bfloat16)
                            )
                        eng_m = engram_by_layer_m.get(layer)
                        resolve_m = (
                            partial(self.sources.resolve_multi, layer)
                            if self.sources.layout.ratios[layer] else None
                        )
                        residuals_m, prev_mix_m = decoder_layer_multi_batched(
                            self.pager, layer, start_pos, residuals_m, prev_mix_m, attention,
                            engram_rows_per_tok=eng_m, resolve_compressed_multi=resolve_m,
                        )
                        if m_rows >= 512 and (layer == 0 or layer == 39):
                            torch.xpu.empty_cache()
                    self.sources.finish_multi(m_rows)
                    if want_aux and len(aux_parts_m) == 3:
                        self.last_aux_hidden = (
                            start_pos + m_rows - aux_tail,
                            torch.cat(aux_parts_m, dim=-1),
                        )
                    assert prev_mix_m is not None
                    hidden_m = output_hidden_multi(self.pager, residuals_m, prev_mix_m)
                    del residuals_m
                    if project_logits:
                        from deepseek_xpu_attention import _dense_proj_multi

                        out_cat = _dense_proj_multi(
                            self.pager, "output.weight", hidden_m, self.min_device_free_bytes
                        )
                    else:
                        out_cat = hidden_m
                    if m_rows >= 128:
                        torch.xpu.empty_cache()
                else:
                    residuals = [embed_token(self.pager, t, self.device, dtype=self.dtype) for t in tok_ints]
                    prev_mixes: list[torch.Tensor | None] = [None] * m_rows
                    self.sources.begin_multi(start_pos, m_rows)
                    for layer, attention in enumerate(self.attention):
                        if want_aux and layer in (37, 38, 39):
                            aux_parts_m.append(
                                torch.cat([r.float().mean(dim=1).to(torch.bfloat16) for r in residuals], dim=0)
                            )
                        eng_m = engram_by_layer_m.get(layer)
                        resolve_m = (
                            partial(self.sources.resolve_multi, layer)
                            if self.sources.layout.ratios[layer] else None
                        )
                        residuals, prev_mixes = decoder_layer_multi(
                            self.pager, layer, start_pos, residuals, prev_mixes, attention,
                            engram_rows_per_tok=eng_m, resolve_compressed_multi=resolve_m,
                        )
                    self.sources.finish_multi(m_rows)
                    if want_aux and len(aux_parts_m) == 3:
                        self.last_aux_hidden = (start_pos, torch.cat(aux_parts_m, dim=-1))
                    outs = []
                    for i in range(m_rows):
                        pm = prev_mixes[i]
                        assert pm is not None
                        if project_logits:
                            outs.append(output_logits(self.pager, residuals[i], pm, min_device_free_bytes=self.min_device_free_bytes))
                        else:
                            outs.append(output_hidden(self.pager, residuals[i], pm))
                    out_cat = torch.cat(outs, dim=0)

                all_toks = getattr(self, "all_tokens", None)
                if all_toks is None:
                    all_toks = []
                    self.all_tokens = all_toks
                all_toks.extend(tok_ints)
                self.history = sim_hist
                self.position += m_rows
                return out_cat
        except BaseException:
            self.valid = False
            raise
