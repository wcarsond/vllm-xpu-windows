"""Opt-in eager vLLM adapter for the experimental paged DeepSeek prototype."""

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from deepseek_cursor_pool import AsyncExpertDispatcher
from deepseek_gguf_attention import AttentionLayout
from deepseek_gguf_paging import BoundedGGUFReader
from deepseek_gguf_validate import validate_checkpoint
from deepseek_expert_pool import ExpertPool
from deepseek_vram_cache import DEFAULT_MIN_VRAM_FREE_BYTES, VRAMWeightCache
from deepseek_xpu_batch import PagedBatch
from deepseek_xpu_block_cache import PagedBlockPool
from deepseek_xpu_linear import paged_matvec
from server.qwen4_int8_guard import LOADING_COMMIT_FLOOR, PHYSICAL_FLOOR, memory
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.v1.attention.backend import AttentionBackend, AttentionMetadataBuilder
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu.model_states.interface import ModelState


def validate_model_config(model_config, pager):
    fields = pager.reader.fields
    text = model_config.hf_text_config
    expected = {
        "vocab_size": int(pager.tensors["token_embd.weight"].shape[1]),
        "hidden_size": int(fields["deepseek41.embedding_length"].contents()),
        "num_hidden_layers": int(fields["deepseek41.block_count"].contents()),
        "num_attention_heads": int(fields["deepseek41.attention.head_count"].contents()),
        "num_key_value_heads": int(fields["deepseek41.attention.head_count_kv"].contents()),
        "head_dim": int(fields["deepseek41.attention.key_length"].contents()),
        "index_head_dim": int(fields["deepseek41.attention.indexer.key_length"].contents()),
        "sliding_window": int(fields["deepseek41.attention.sliding_window"].contents()),
        "n_routed_experts": int(fields["deepseek41.expert_count"].contents()),
        "num_experts_per_tok": int(fields["deepseek41.expert_used_count"].contents()),
        "n_shared_experts": int(fields["deepseek41.expert_shared_count"].contents()),
    }
    if expected["head_dim"] != 512 or expected["index_head_dim"] != 128:
        raise ValueError("GGUF attention dimensions do not fit the paged cache layout")
    for name, value in expected.items():
        if getattr(text, name, None) != value:
            raise ValueError(f"HF config {name} does not match the GGUF checkpoint")
    if model_config.max_model_len > int(fields["deepseek41.context_length"].contents()):
        raise ValueError("Configured sequence length exceeds the GGUF context length")


class PagedMetadataBuilder(AttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        return common_attn_metadata


class PagedAttentionBackend(AttentionBackend):
    supported_dtypes = [torch.bfloat16, torch.float32]

    @staticmethod
    def get_name():
        return "DEEPSEEK_V41_PAGED_XPU"

    @staticmethod
    def get_builder_cls():
        return PagedMetadataBuilder

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError("Attention executes through the paged model")


class PagedCacheLayer(nn.Module, AttentionLayerBase):
    def __init__(self, config: VllmConfig, name: str):
        super().__init__()
        self.dtype = config.model_config.dtype
        self.kv_cache = torch.tensor([])
        context = config.compilation_config.static_forward_context
        if name in context:
            raise ValueError(f"Duplicate cache layer: {name}")
        context[name] = self

    def get_attn_backend(self):
        return PagedAttentionBackend

    def get_kv_cache_config(self, vllm_config):
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=640,
            head_size_v=0,
            dtype=self.dtype,
            dcp_sharded=False,
        )
        return FullAttentionManager.layer_config(spec)


class PagedModelState(ModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        if encoder_cache is not None:
            raise ValueError("This experimental path supports text only")
        self.block_tables = None
        self.saw_request = False

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        if len(kv_cache_config.kv_cache_groups) != 1:
            raise ValueError("Paged DeepSeek requires one shared KV-cache group")
        self.model.initialize_paged_batch()

    def add_request(self, req_index, new_req_data):
        if new_req_data.mm_features or new_req_data.prompt_embeds is not None:
            raise ValueError("Multimodal and prompt embeddings are not supported")
        if new_req_data.lora_request is not None or new_req_data.replay_start:
            raise ValueError("LoRA and partial replay are not supported")
        if self.model.batch is None:
            raise RuntimeError("The paged KV cache is not initialized")
        self.saw_request = True
        p_toks = getattr(new_req_data, "prompt_token_ids", None)
        if p_toks is not None:
            self.model.batch.add_request(
                new_req_data.req_id,
                computed_tokens=new_req_data.num_computed_tokens,
                prompt_token_ids=p_toks,
            )
        else:
            self.model.batch.add_request(
                new_req_data.req_id, computed_tokens=new_req_data.num_computed_tokens
            )

    def remove_request(self, req_id):
        if self.model.batch is not None:
            self.model.batch.remove_request(req_id)

    def prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states):
        return None

    def prepare_dummy_inputs(self, num_reqs, num_tokens):
        raise RuntimeError("Graph capture is not supported by paged DeepSeek")

    def prepare_attn(
        self, input_batch, cudagraph_mode, block_tables, slot_mappings,
        attn_groups, kv_cache_config, for_capture=False, ubatch_idx=0,
    ):
        if for_capture or len(block_tables) != 1:
            raise ValueError("Expected eager execution and one block table")
        self.block_tables = block_tables[0][: input_batch.num_reqs].cpu().tolist()
        return {}

    def prepare_inputs(self, input_batch, req_states):
        ids = input_batch.req_ids
        counts = [int(value) for value in input_batch.num_scheduled_tokens]
        known = [req_id in req_states.req_id_to_index for req_id in ids]
        if all(known):
            if self.model.batch is None or self.block_tables is None:
                raise RuntimeError("Missing real request cache state")
            tables = []
            block_size = self.model.block_size
            for i, count in enumerate(counts):
                last = int(input_batch.num_computed_tokens_np[i]) + count
                needed = (last + block_size - 1) // block_size
                tables.append(self.block_tables[i][:needed])
            return {"request_ids": ids, "token_counts": counts, "block_tables": tables}
        if any(known) or self.saw_request:
            raise RuntimeError("Unknown request in scheduled batch")
        return {"request_ids": ids, "token_counts": counts, "profile_dummy": True}


LAST_LOADED_MODEL: Any = None


class PagedDeepseekV41ForCausalLM(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        model_config = vllm_config.model_config
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        bad_spec = spec is not None and getattr(spec, "method", None) not in (
            "suffix", "ngram", "ngram_gpu", "deepseek_v41_dspark"
        )
        if (
            not model_config.enforce_eager
            or model_config.dtype not in (torch.bfloat16, torch.float32)
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.use_ubatching
            or vllm_config.cache_config.enable_prefix_caching
            or bad_spec
            or vllm_config.lora_config is not None
        ):
            raise ValueError(
                "Paged DeepSeek requires eager mode, TP/PP/DP/PCP/DCP=1, "
                "and no microbatching, prefix cache, speculation or LoRA"
            )
        path = os.environ.get("DEEPSEEK_PAGED_GGUF")
        if not path or not Path(path).is_file():
            raise ValueError("DEEPSEEK_PAGED_GGUF must name an existing GGUF file")
        backend = os.environ.get("DEEPSEEK_EXPERT_BACKEND", "auto")
        if backend not in ("auto", "triton"):
            raise ValueError("DEEPSEEK_EXPERT_BACKEND must be auto or triton")
        if backend == "triton":
            extensions = os.environ.get("TRITON_INTEL_DEVICE_EXTENSIONS", "").split()
            if "cl_intel_subgroup_matrix_multiply_accumulate" not in extensions:
                raise ValueError("Triton expert backend requires the Intel matrix extension")
        min_commit = int(
            os.environ.get("DEEPSEEK_MIN_COMMIT_BYTES", str(LOADING_COMMIT_FLOOR))
        )
        min_physical = int(
            os.environ.get("DEEPSEEK_MIN_PHYSICAL_BYTES", str(PHYSICAL_FLOOR))
        )
        max_read_bytes = int(
            os.environ.get("DEEPSEEK_MAX_READ_BYTES", str(256 * 1024**2))
        )
        self.pager = BoundedGGUFReader(
            path,
            max_read_bytes=max_read_bytes,
            min_commit_bytes=min_commit,
            min_physical_bytes=min_physical,
        )
        validate_checkpoint(self.pager)
        validate_model_config(model_config, self.pager)
        self.pager.expert_backend = backend
        pool_bytes = int(os.environ.get("DEEPSEEK_EXPERT_POOL_BYTES", "0"))
        if pool_bytes < 0:
            raise ValueError("DEEPSEEK_EXPERT_POOL_BYTES cannot be negative")
        vram_raw = os.environ.get("DEEPSEEK_VRAM_CACHE_BYTES", "0").strip().lower()
        min_vram_free = int(
            os.environ.get("DEEPSEEK_MIN_VRAM_FREE_BYTES", str(DEFAULT_MIN_VRAM_FREE_BYTES))
        )
        if vram_raw == "auto":
            avail_commit, _ = memory()
            # Reserve 6 GiB extra commit headroom for first-forward XPU kernel loads
            commit_room = max(0, avail_commit - min_commit - 6 * 1024**3)
            vram_room = sum(
                max(0, torch.xpu.mem_get_info(idx)[0] - min_vram_free)
                for idx in range(min(2, torch.xpu.device_count()))
            )
            vram_bytes = min(commit_room, vram_room)
        else:
            vram_bytes = int(vram_raw)
        if vram_bytes < 0:
            raise ValueError("DEEPSEEK_VRAM_CACHE_BYTES cannot be negative")
        three_way_manifest = os.environ.get("DEEPSEEK_3WAY_MANIFEST") or None
        if vram_bytes > 0:
            self.pager.vram_cache = VRAMWeightCache(
                self.pager,
                budget_bytes=vram_bytes,
                primary_device=torch.xpu.current_device(),
                min_vram_free_bytes=min_vram_free,
                min_commit_bytes=min_commit,
                min_physical_bytes=min_physical,
                skip_tier1=(three_way_manifest is not None),
            )

        self.dspark_engine: Any = None
        dspark_used_bytes = 0
        if spec is not None and getattr(spec, "method", None) == "deepseek_v41_dspark":
            from deepseek_xpu_dspark import DSparkDraftEngine

            self.pager.capture_dspark_aux = True
            dspark_dir = os.environ.get("DEEPSEEK_DSPARK_DIR", r"D:\models\DeepSeek-V4.1-Flash-1214-MTP")
            free_before = sum(torch.xpu.mem_get_info(i)[0] for i in range(min(2, torch.xpu.device_count())))
            self.dspark_engine = DSparkDraftEngine(
                self.pager, dspark_dir, primary_device=torch.xpu.current_device()
            )
            free_after = sum(torch.xpu.mem_get_info(i)[0] for i in range(min(2, torch.xpu.device_count())))
            dspark_used_bytes = max(0, free_before - free_after)

        expert_cursors = int(os.environ.get("DEEPSEEK_EXPERT_CURSORS", "0"))
        if expert_cursors < 0:
            raise ValueError("DEEPSEEK_EXPERT_CURSORS cannot be negative")
        if pool_bytes and expert_cursors:
            raise ValueError("DEEPSEEK_EXPERT_POOL_BYTES and DEEPSEEK_EXPERT_CURSORS are mutually exclusive")
        if three_way_manifest is not None:
            from deepseek_rog_client import RogMoEClient
            from deepseek_shard_lru import ShardExpertTier

            dense_used = 0 if self.pager.vram_cache is None else self.pager.vram_cache.used_bytes
            rem_vram = max(0, vram_bytes - dense_used - dspark_used_bytes)
            ram_lru_bytes = int(os.environ.get("DEEPSEEK_RAM_LRU_BYTES", "0"))
            cursors_per_shard = max(1, expert_cursors or 2)
            self.pager.shard_tier = ShardExpertTier(
                self.pager,
                three_way_manifest,
                vram_cache=self.pager.vram_cache,
                vram_budget_bytes=rem_vram,
                ram_lru_bytes=ram_lru_bytes,
                min_vram_free_bytes=min_vram_free,
                min_commit_bytes=min_commit,
                min_physical_bytes=min_physical,
                cursors_per_shard=cursors_per_shard,
            )
            rog_endpoint = os.environ.get("DEEPSEEK_ROG_ENDPOINT") or None
            if rog_endpoint:
                rog_key = os.environ.get("DEEPSEEK_ROG_KEY_FILE") or None
                hidden_sz = int(self.pager.reader.fields["deepseek41.embedding_length"].contents())
                self.pager.rog_client = RogMoEClient(
                    rog_endpoint, hidden_size=hidden_sz, key_path=rog_key
                )
        elif pool_bytes:
            layers = int(self.pager.reader.fields["deepseek41.block_count"].contents())
            self.pager.expert_pool = ExpertPool(self.pager, pool_bytes, layers)
        elif expert_cursors:
            stripe_manifest = os.environ.get("DEEPSEEK_STRIPE_MANIFEST") or None
            unbuffered = os.environ.get("DEEPSEEK_EXPERT_UNBUFFERED", "0") == "1"
            self.pager.expert_pool = AsyncExpertDispatcher(
                self.pager,
                path,
                cursors=expert_cursors,
                unbuffered=unbuffered,
                stripe_manifest=stripe_manifest,
                vram_cache=self.pager.vram_cache,
            )
        self.layout = AttentionLayout.from_reader(self.pager.reader)
        self.device = torch.device("xpu", torch.xpu.current_device())
        self.dtype = model_config.dtype
        self.max_positions = model_config.max_model_len
        self.max_requests = vllm_config.scheduler_config.max_num_seqs
        self.window = int(self.pager.reader.fields["deepseek41.attention.sliding_window"].contents())
        self.block_size = vllm_config.cache_config.block_size
        self.allow_rewind = vllm_config.speculative_config is not None
        self.sources = sorted(set(self.layout.kv_sources) - {-1})
        self.source_layers = nn.ModuleDict({
            str(i): PagedCacheLayer(vllm_config, f"{prefix}.paged_compressed.{i}")
            for i in self.sources
        })
        self.batch: PagedBatch | None = None

    @classmethod
    def get_model_state_cls(cls):
        return PagedModelState

    def initialize_paged_batch(self):
        def view(layer):
            cache = layer.kv_cache
            if cache.ndim != 4 or cache.shape[1] != 1 or cache.shape[-1] != 640:
                raise ValueError(f"Unexpected vLLM cache layout: {tuple(cache.shape)}")
            return cache.squeeze(1).unsqueeze(2)

        compressed = {
            source: (view(self.source_layers[str(source)])[..., :512],
                     view(self.source_layers[str(source)])[..., 512:])
            for source in self.sources
        }
        pool = PagedBlockPool(None, compressed, self.layout.ratios, self.window)
        self.batch = PagedBatch(
            self.pager, max_positions=self.max_positions, max_requests=self.max_requests,
            device=self.device, dtype=self.dtype, block_pool=pool,
            allow_rewind=self.allow_rewind,
            allow_prefix_reuse=(self.max_requests == 1 and not self.allow_rewind),
        )
        global LAST_LOADED_MODEL
        LAST_LOADED_MODEL = self

    def embed_input_ids(self, input_ids):
        raise RuntimeError("Paged DeepSeek expects token IDs, not prompt embeddings")

    def forward(
        self, input_ids, positions, inputs_embeds=None, intermediate_tensors=None,
        *, request_ids, token_counts, block_tables=None, profile_dummy=False,
    ):
        if inputs_embeds is not None or intermediate_tensors is not None or input_ids is None:
            raise ValueError("Paged DeepSeek supports token IDs on a single pipeline stage")
        if profile_dummy:
            tokens = input_ids.cpu().tolist()
            temporary = PagedBatch(
                self.pager, max_positions=self.max_positions, max_requests=self.max_requests,
                device=self.device, dtype=self.dtype,
            )
            for req_id in request_ids:
                temporary.add_request(req_id)
            dummy_positions = [position for count in token_counts for position in range(count)]
            return temporary.forward(request_ids, token_counts, tokens, dummy_positions)
        if self.batch is None or block_tables is None or len(block_tables) != len(request_ids):
            raise RuntimeError("Missing paged DeepSeek request block tables")
        for req_id, table in zip(request_ids, block_tables):
            self.batch.set_block_table(req_id, table)
        if input_ids.device.type == "xpu":
            torch.xpu.current_stream(input_ids.device).synchronize()
        if input_ids.shape == positions.shape and input_ids.device == positions.device:
            tp = torch.stack((input_ids, positions)).cpu().tolist()
            tokens, pos_list = tp[0], tp[1]
        else:
            tokens = input_ids.cpu().tolist()
            pos_list = positions.cpu().tolist()
        return self.batch.forward(request_ids, token_counts, tokens, pos_list)

    def compute_logits(self, hidden_states):
        if hidden_states.ndim == 2 and hidden_states.shape[0] == 1:
            return paged_matvec(self.pager, "output.weight", hidden_states, 512 * 1024**2)
        if hidden_states.ndim == 2 and 1 < hidden_states.shape[0] <= 8192 and hidden_states.device.type == "xpu":
            vram_cache = getattr(self.pager, "vram_cache", None)
            resident = (
                vram_cache.get_dense_matrix("output.weight")
                if vram_cache is not None and hidden_states.device.index == vram_cache.primary_device
                else None
            )
            if resident is not None:
                from deepseek_triton_moe_fast import fast_ggml_mul_mat_vec_a8

                out_t = self.pager.tensors["output.weight"]
                return fast_ggml_mul_mat_vec_a8(
                    resident, hidden_states.contiguous(), out_t.tensor_type, out_t.data.shape[0]
                )
        return torch.cat([
            paged_matvec(self.pager, "output.weight", row.unsqueeze(0), 512 * 1024**2)
            for row in hidden_states
        ], dim=0)


@register_model_loader("deepseek_v41_paged")
class PagedGGUFLoader(BaseModelLoader):
    def download_model(self, model_config):
        path = os.environ.get("DEEPSEEK_PAGED_GGUF")
        if not path or not Path(path).is_file():
            raise ValueError("DEEPSEEK_PAGED_GGUF must name an existing GGUF file")

    def load_weights(self, model, model_config):
        if not isinstance(model, PagedDeepseekV41ForCausalLM):
            raise TypeError("Paged GGUF loader requires the paged DeepSeek model")
        validate_checkpoint(model.pager)


def register():
    from vllm import ModelRegistry
    from vllm.tokenizers.deepseek_v41_encoding import REASONING_EFFORT_MAPPINGS
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
        registered_speculative_methods,
    )

    REASONING_EFFORT_MAPPINGS.setdefault("minimal", 50)
    REASONING_EFFORT_MAPPINGS.setdefault("medium", 75)
    ModelRegistry.register_model(
        "DeepseekV41ForCausalLM", "deepseek_vllm_xpu:PagedDeepseekV41ForCausalLM"
    )
    if "deepseek_v41_dspark" not in registered_speculative_methods():
        register_speculative_method(
            "deepseek_v41_dspark", "deepseek_xpu_dspark.PagedDSparkSpeculatorConfig"
        )
