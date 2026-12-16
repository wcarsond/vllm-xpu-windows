"""Experimental request-isolated batching for the eager paged prototype."""

from operator import index
import os
from pathlib import Path
from typing import Sequence

import torch

from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_xpu_block_cache import PagedBlockPool, RequestBlockCaches, RingWindowCache
from deepseek_xpu_model import PagedModel

DEEPSEEK_USER_TOKEN_ID = 128803
MAX_PINNED_SNAPSHOTS = 4


class PagedBatch:
    """Keep independent in-order caches; this is not a vLLM KV-cache backend."""

    def __init__(
        self,
        pager: BoundedGGUFReader,
        *,
        max_positions: int,
        max_requests: int,
        device: torch.device | str = "xpu:0",
        dtype: torch.dtype = torch.bfloat16,
        min_device_free_bytes: int = 512 * 1024**2,
        block_pool: PagedBlockPool | None = None,
        allow_rewind: bool = False,
        allow_prefix_reuse: bool = False,
        snapshot_path: str | os.PathLike[str] | None = None,
        snapshot_min_tokens: int = 256,
        user_turn_token_id: int = DEEPSEEK_USER_TOKEN_ID,
    ) -> None:
        if (
            isinstance(max_positions, bool)
            or not isinstance(max_positions, int)
            or max_positions <= 0
            or isinstance(max_requests, bool)
            or not isinstance(max_requests, int)
            or max_requests <= 0
        ):
            raise ValueError("Invalid request or position limit")
        self.pager = pager
        self.max_positions = max_positions
        self.max_requests = max_requests
        self.device = torch.device(device)
        self.dtype = dtype
        self.min_device_free_bytes = min_device_free_bytes
        self.requests: dict[str, PagedModel] = {}
        self.block_pool = block_pool
        self.block_caches: dict[str, RequestBlockCaches] = {}
        self.allow_rewind = allow_rewind
        self.allow_prefix_reuse = allow_prefix_reuse
        self.snapshot_min_tokens = max(4, int(snapshot_min_tokens))
        self.user_turn_token_id = int(user_turn_token_id)
        env_snap = os.environ.get("DEEPSEEK_KV_SNAPSHOT") or None
        raw_snap = snapshot_path if snapshot_path is not None else (env_snap if allow_prefix_reuse else None)
        self.snapshot_path: Path | None = Path(raw_snap) if raw_snap else None
        self._pinned_snapshots: list[
            tuple[
                tuple[int, ...],
                list[torch.Tensor],
                dict[int, tuple[torch.Tensor, torch.Tensor]],
            ]
        ] = []
        self._pending_snap_pos: dict[str, int] = {}
        self._parked: tuple[
            PagedModel,
            RequestBlockCaches,
            tuple[int, ...],
            dict[int, tuple[torch.Tensor, torch.Tensor]],
        ] | None = None
        self._prefix_skip: dict[str, list] = {}
        self.last_aux_by_req: dict[str, tuple[int, int, torch.Tensor]] = {}
        if self.allow_prefix_reuse and self.snapshot_path is not None and self.snapshot_path.is_file():
            self._load_snapshots_from_disk()

    def _load_snapshots_from_disk(self) -> None:
        assert self.snapshot_path is not None
        try:
            payload = torch.load(self.snapshot_path, map_location="cpu", weights_only=True)
            entries = payload.get("entries", []) if isinstance(payload, dict) else []
            loaded = 0
            for ent in entries[-MAX_PINNED_SNAPSHOTS:]:
                tok_t = ent.get("tokens")
                wins = ent.get("windows")
                comp_raw = ent.get("compressed")
                if not isinstance(tok_t, torch.Tensor) or not isinstance(wins, list) or not isinstance(comp_raw, dict):
                    continue
                toks = tuple(int(x) for x in tok_t.tolist())
                if len(toks) < 4 or len(toks) % 2 != 0:
                    continue
                comp: dict[int, tuple[torch.Tensor, torch.Tensor]] = {
                    int(k): (v[0].contiguous(), v[1].contiguous())
                    for k, v in comp_raw.items()
                    if isinstance(v, (tuple, list)) and len(v) == 2
                }
                self._pinned_snapshots.append((toks, [w.contiguous() for w in wins], comp))
                loaded += 1
            if loaded:
                lens = [len(s[0]) for s in self._pinned_snapshots]
                print(
                    f"Loaded {loaded} pinned KV prefix snapshot(s) {lens} from {self.snapshot_path}",
                    flush=True,
                )
        except Exception as exc:
            print(f"WARNING: Failed to load KV snapshot {self.snapshot_path}: {exc}", flush=True)

    def _save_snapshots_to_disk(self) -> None:
        if self.snapshot_path is None:
            return
        try:
            self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.snapshot_path.with_suffix(self.snapshot_path.suffix + ".tmp")
            serial = {
                "version": 1,
                "entries": [
                    {
                        "tokens": torch.tensor(toks, dtype=torch.int32),
                        "windows": wins,
                        "compressed": comp,
                    }
                    for toks, wins, comp in self._pinned_snapshots[-MAX_PINNED_SNAPSHOTS:]
                ],
            }
            torch.save(serial, tmp_path)
            os.replace(tmp_path, self.snapshot_path)
            sz_mb = self.snapshot_path.stat().st_size / (1024**2)
            print(
                f"Saved pinned KV prefix snapshot ({len(self._pinned_snapshots[-1][0])} tokens, "
                f"{sz_mb:.1f} MiB) -> {self.snapshot_path}",
                flush=True,
            )
        except Exception as exc:
            print(f"WARNING: Failed to save KV snapshot {self.snapshot_path}: {exc}", flush=True)

    def _plan_snapshot_target(self, request_id: str, prompt_token_ids: Sequence[int] | None) -> None:
        if not self.allow_prefix_reuse or prompt_token_ids is None or len(prompt_token_ids) < self.snapshot_min_tokens + 1:
            return
        caches = self.block_caches.get(request_id)
        if caches is None or not caches.windows or not isinstance(caches.windows[0], RingWindowCache):
            return
        u_idx = -1
        for i, raw_t in enumerate(prompt_token_ids):
            if not isinstance(raw_t, bool) and index(raw_t) == self.user_turn_token_id:
                u_idx = i
                break
        if u_idx < 0:
            return
        snap_pos = (u_idx + 1) & ~1
        if snap_pos < self.snapshot_min_tokens or snap_pos >= len(prompt_token_ids):
            return
        cand_toks = tuple(index(t) for t in prompt_token_ids[:snap_pos])
        if any(existing_toks == cand_toks for existing_toks, _, _ in self._pinned_snapshots):
            return
        self._pending_snap_pos[request_id] = snap_pos

    def _capture_pinned_snapshot(self, request_id: str) -> None:
        target = self._pending_snap_pos.pop(request_id, None)
        model = self.requests.get(request_id)
        caches = self.block_caches.get(request_id)
        if target is None or model is None or caches is None or not model.valid or model.position != target:
            return
        all_toks = tuple(getattr(model, "all_tokens", ()))
        if len(all_toks) != target or target % 2 != 0:
            return
        if any(existing_toks == all_toks for existing_toks, _, _ in self._pinned_snapshots):
            return
        wins_cpu = [w.blocks.detach().cpu().clone() for w in caches.windows]
        comp_cpu = {
            src: tuple(t.detach().cpu().clone() for t in c_cache.read())
            for src, c_cache in caches.compressed.items()
            if c_cache.count > 0
        }
        self._pinned_snapshots.append((all_toks, wins_cpu, comp_cpu))
        if len(self._pinned_snapshots) > MAX_PINNED_SNAPSHOTS:
            self._pinned_snapshots = self._pinned_snapshots[-MAX_PINNED_SNAPSHOTS:]
        self._save_snapshots_to_disk()

    def add_request(
        self,
        request_id: str,
        *,
        computed_tokens: int = 0,
        prompt_token_ids: Sequence[int] | None = None,
    ) -> None:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("Request ID must be a nonempty string")
        if isinstance(computed_tokens, bool):
            raise TypeError("Computed token count must be an integer")
        if index(computed_tokens) != 0:
            raise ValueError("Cached prefixes require replay from position zero")
        if request_id in self.requests:
            raise ValueError("Request already exists")
        if len(self.requests) >= self.max_requests:
            raise ValueError("Request limit exceeded")

        if (
            self.allow_prefix_reuse
            and self._parked is not None
            and prompt_token_ids is not None
            and len(prompt_token_ids) >= 4
            and not self.requests
        ):
            p_model, p_caches, p_toks, p_comp = self._parked
            self._parked = None
            max_match = min(len(prompt_token_ids) - 1, len(p_toks))
            lcp = 0
            while lcp < max_match and index(prompt_token_ids[lcp]) == p_toks[lcp]:
                lcp += 1
            lcp &= ~1  # even boundary keeps ratio=2 CompressedKV pending=None
            win0 = p_caches.windows[0] if p_caches.windows else None
            margin = (win0.ring_cap - win0.window) if isinstance(win0, RingWindowCache) else -1
            if p_model.valid and lcp >= 4 and (p_model.position - lcp) <= margin:
                p_model.rewind(lcp)
                p_caches.reset_tables()
                self.requests[request_id] = p_model
                self.block_caches[request_id] = p_caches
                self._prefix_skip[request_id] = [0, lcp, p_comp]
                self._plan_snapshot_target(request_id, prompt_token_ids)
                return

        if (
            self.allow_prefix_reuse
            and self._pinned_snapshots
            and self.block_pool is not None
            and prompt_token_ids is not None
            and len(prompt_token_ids) >= 4
            and not self.requests
        ):
            caches = self.block_pool.new_request()
            win0 = caches.windows[0] if caches.windows else None
            margin = (win0.ring_cap - win0.window) if isinstance(win0, RingWindowCache) else -1
            best_lcp = -1
            best_snap: tuple[
                tuple[int, ...],
                list[torch.Tensor],
                dict[int, tuple[torch.Tensor, torch.Tensor]],
            ] | None = None
            for snap_toks, snap_wins, snap_comp in self._pinned_snapshots:
                if len(snap_wins) != len(caches.windows):
                    continue
                max_match = min(len(prompt_token_ids) - 1, len(snap_toks))
                lcp = 0
                while lcp < max_match and index(prompt_token_ids[lcp]) == snap_toks[lcp]:
                    lcp += 1
                lcp &= ~1
                if lcp >= 4 and (len(snap_toks) - lcp) <= margin and lcp > best_lcp:
                    best_lcp = lcp
                    best_snap = (snap_toks, snap_wins, snap_comp)
            if best_snap is not None:
                snap_toks, snap_wins, snap_comp = best_snap
                ctx = (
                    torch.xpu.device(self.device.index)
                    if self.device.type == "xpu"
                    else torch.device("cpu")
                )
                with ctx:
                    for win, saved_w in zip(caches.windows, snap_wins):
                        win.blocks.copy_(saved_w.to(device=win.blocks.device, dtype=win.blocks.dtype))
                model = PagedModel(
                    self.pager, self.device, max_positions=self.max_positions, dtype=self.dtype,
                    min_device_free_bytes=self.min_device_free_bytes,
                    block_caches=caches,
                )
                model.restore_position(best_lcp, snap_toks[:best_lcp])
                self.requests[request_id] = model
                self.block_caches[request_id] = caches
                self._prefix_skip[request_id] = [0, best_lcp, snap_comp]
                self._plan_snapshot_target(request_id, prompt_token_ids)
                return

        caches = None if self.block_pool is None else self.block_pool.new_request()
        model = PagedModel(
            self.pager, self.device, max_positions=self.max_positions, dtype=self.dtype,
            min_device_free_bytes=self.min_device_free_bytes,
            block_caches=caches,
        )
        self.requests[request_id] = model
        if caches is not None:
            self.block_caches[request_id] = caches
            self._plan_snapshot_target(request_id, prompt_token_ids)

    def set_block_table(self, request_id: str, block_ids: Sequence[int]) -> None:
        if request_id not in self.block_caches:
            raise ValueError("Request does not have externally allocated blocks")
        proposed = set(block_ids)
        if any(
            proposed.intersection(cache.table)
            for other_id, cache in self.block_caches.items()
            if other_id != request_id
        ):
            raise ValueError("Block table overlaps another active request")
        self.block_caches[request_id].set_block_table(block_ids)

    def remove_request(self, request_id: str) -> None:
        self._pending_snap_pos.pop(request_id, None)
        self._prefix_skip.pop(request_id, None)
        self.last_aux_by_req.pop(request_id, None)
        model = self.requests.pop(request_id, None)
        caches = self.block_caches.pop(request_id, None)
        if (
            self.allow_prefix_reuse
            and not self.requests
            and model is not None
            and caches is not None
            and model.valid
            and model.position >= 4
            and caches.windows
            and isinstance(caches.windows[0], RingWindowCache)
        ):
            all_toks = tuple(getattr(model, "all_tokens", ()))
            if len(all_toks) == model.position:
                saved_comp = {
                    src: tuple(t.detach().cpu() for t in c_cache.read())
                    for src, c_cache in caches.compressed.items()
                    if c_cache.count > 0
                }
                self._parked = (model, caches, all_toks, saved_comp)

    @torch.inference_mode()
    def forward(
        self,
        request_ids: Sequence[str],
        token_counts: Sequence[int],
        token_ids: Sequence[int],
        positions: Sequence[int],
    ) -> torch.Tensor:
        if (
            not request_ids
            or len(request_ids) != len(token_counts)
            or len(set(request_ids)) != len(request_ids)
            or len(token_ids) != len(positions)
        ):
            raise ValueError("Invalid batch layout")
        counts = []
        total = 0
        for request_id, raw_count in zip(request_ids, token_counts):
            if request_id not in self.requests:
                raise ValueError(f"Unknown request: {request_id}")
            if isinstance(raw_count, bool):
                raise TypeError("Token counts must be integers")
            count = index(raw_count)
            if count <= 0:
                raise ValueError("Each scheduled request must contain tokens")
            counts.append(count)
            total += count
        if total != len(token_ids):
            raise ValueError("Token counts do not match the batch length")
        vocab = self.pager.tensors["token_embd.weight"].data.shape[0]
        offset = 0
        valid_counts: list[int] = []
        sched_starts: list[int] = []
        for request_id, count in zip(request_ids, counts):
            model = self.requests[request_id]
            if not model.valid:
                raise RuntimeError(f"Request {request_id} must be replayed")
            skip_state = self._prefix_skip.get(request_id)
            first_pos = positions[offset]
            if (
                skip_state is None
                and self.allow_rewind
                and not isinstance(first_pos, bool)
                and 0 <= index(first_pos) < model.position
            ):
                model.rewind(index(first_pos))
            base_pos = skip_state[0] if skip_state is not None else model.position
            sched_starts.append(base_pos)
            if base_pos + count > model.max_positions:
                raise ValueError("Sequence exceeds its configured position limit")
            if request_id in self.block_caches:
                self.block_caches[request_id].windows[0]._slot(base_pos + count - 1)
            valid_n = count
            if self.allow_rewind and skip_state is None and count > 1:
                while (
                    valid_n > 1
                    and not isinstance(token_ids[offset + valid_n - 1], bool)
                    and index(token_ids[offset + valid_n - 1]) == -1
                ):
                    valid_n -= 1
            valid_counts.append(valid_n)
            for i in range(count):
                token, position = token_ids[offset + i], positions[offset + i]
                if isinstance(token, bool) or isinstance(position, bool):
                    raise TypeError("Token IDs and positions must be integers")
                if index(position) != base_pos + i:
                    raise ValueError(
                        f"Requests must advance in order: {request_id} expected "
                        f"position {base_pos + i}, "
                        f"received {index(position)}"
                    )
                if i < valid_n and not 0 <= index(token) < vocab:
                    raise ValueError("Token ID is outside the vocabulary")
            offset += count
        results = []
        offset = 0
        try:
            use_multi = (
                self.dtype == torch.bfloat16
                and getattr(self.pager, "expert_backend", "auto") == "triton"
                and getattr(self.pager, "shard_tier", None) is not None
            )
            def _h_dim() -> int:
                if results:
                    return int(results[-1].shape[-1])
                if "output_norm.weight" in self.pager.tensors:
                    return int(self.pager.tensors["output_norm.weight"].data.shape[0])
                sh = self.pager.tensors["token_embd.weight"].data.shape
                return int(sh[1] if len(sh) > 1 else sh[0])

            for request_id, count, valid_n, sched_start in zip(
                request_ids, counts, valid_counts, sched_starts
            ):
                model = self.requests[request_id]
                req_toks = [index(t) for t in token_ids[offset : offset + valid_n]]
                pad_tail = count - valid_n
                offset += count
                skip_state = self._prefix_skip.get(request_id)
                if skip_state is not None:
                    cur_pos, target_lcp, saved_comp = skip_state
                    skip_n = min(len(req_toks), target_lcp - cur_pos)
                    cur_pos += skip_n
                    skip_state[0] = cur_pos
                    if cur_pos == target_lcp:
                        del self._prefix_skip[request_id]
                        caches = self.block_caches[request_id]
                        ctx = (
                            torch.xpu.device(self.device.index)
                            if self.device.type == "xpu"
                            else torch.device("cpu")
                        )
                        with ctx:
                            for src, c_cache in caches.compressed.items():
                                vis = target_lcp // c_cache.ratio
                                if vis > 0 and src in saved_comp:
                                    r_cpu, k_cpu = saved_comp[src]
                                    c_cache.restore_prefix(r_cpu[:vis], k_cpu[:vis])
                    ctx = (
                        torch.xpu.device(self.device.index)
                        if self.device.type == "xpu"
                        else torch.device("cpu")
                    )
                    hd = _h_dim()
                    with ctx:
                        results.append(torch.zeros((skip_n, hd), dtype=self.dtype, device=self.device))
                    if skip_n == len(req_toks):
                        if pad_tail > 0:
                            with ctx:
                                results.append(
                                    torch.zeros((pad_tail, hd), dtype=self.dtype, device=self.device)
                                )
                        continue
                    req_toks = req_toks[skip_n:]
                exec_n = len(req_toks)
                setattr(model, "last_aux_hidden", None)

                def _run_segment(seg_toks: list[int]) -> list[torch.Tensor]:
                    seg_out: list[torch.Tensor] = []
                    if use_multi and len(seg_toks) >= 2 and hasattr(model, "forward_multi"):
                        for c_start in range(0, len(seg_toks), 8192):
                            chunk = seg_toks[c_start : c_start + 8192]
                            if len(chunk) >= 2:
                                seg_out.append(model.forward_multi(chunk, project_logits=False))
                            else:
                                seg_out.append(model.forward(chunk[0], project_logits=False))
                    else:
                        aux_single: list[torch.Tensor] = []
                        first_aux_p: int | None = None
                        for tok in seg_toks:
                            seg_out.append(model.forward(tok, project_logits=False))
                            lah = getattr(model, "last_aux_hidden", None)
                            if lah is not None:
                                if first_aux_p is None:
                                    first_aux_p = lah[0]
                                aux_single.append(lah[1])
                        if first_aux_p is not None and aux_single:
                            setattr(
                                model,
                                "last_aux_hidden",
                                (first_aux_p, torch.cat(aux_single, dim=0)[-128:]),
                            )
                    return seg_out

                snap_target = self._pending_snap_pos.get(request_id)
                pos_before = model.position
                if snap_target is not None and pos_before < snap_target <= pos_before + exec_n:
                    split_k = snap_target - pos_before
                    results.extend(_run_segment(req_toks[:split_k]))
                    lah_part1 = getattr(model, "last_aux_hidden", None)
                    self._capture_pinned_snapshot(request_id)
                    if split_k < exec_n:
                        setattr(model, "last_aux_hidden", None)
                        results.extend(_run_segment(req_toks[split_k:]))
                        lah_part2 = getattr(model, "last_aux_hidden", None)
                        if lah_part1 is not None and lah_part2 is not None:
                            merged = torch.cat((lah_part1[1], lah_part2[1]), dim=0)[-128:]
                            end_pos = model.position
                            setattr(model, "last_aux_hidden", (end_pos - merged.shape[0], merged))
                else:
                    results.extend(_run_segment(req_toks))
                lah_final = getattr(model, "last_aux_hidden", None)
                if lah_final is not None:
                    self.last_aux_by_req[request_id] = (
                        sched_start,
                        lah_final[0],
                        lah_final[1],
                    )
                if pad_tail > 0:
                    ctx = (
                        torch.xpu.device(self.device.index)
                        if self.device.type == "xpu"
                        else torch.device("cpu")
                    )
                    with ctx:
                        results.append(torch.zeros((pad_tail, _h_dim()), dtype=self.dtype, device=self.device))
            if len(results) == 1:
                return results[0]
            return torch.cat(results, dim=0)
        except BaseException:
            # A failed batch may have advanced earlier requests without producing output.
            self._parked = None
            for request_id in request_ids:
                self._pending_snap_pos.pop(request_id, None)
            for request_id in request_ids:
                self._prefix_skip.pop(request_id, None)
                self.last_aux_by_req.pop(request_id, None)
                self.requests.pop(request_id, None)
                self.block_caches.pop(request_id, None)
            raise
