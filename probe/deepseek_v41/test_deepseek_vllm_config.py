import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch

from deepseek_vllm_xpu import (
    PagedDeepseekV41ForCausalLM,
    PagedModelState,
    validate_model_config,
)


class Field:
    def __init__(self, value):
        self.value = value

    def contents(self):
        return self.value


class VllmConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            max_model_len=64,
            hf_text_config=SimpleNamespace(
                vocab_size=10, hidden_size=8, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=1,
                head_dim=512, index_head_dim=128, sliding_window=128,
                n_routed_experts=8, num_experts_per_tok=6, n_shared_experts=1,
            ),
        )
        self.pager = SimpleNamespace(
            reader=SimpleNamespace(fields={
                "deepseek41.embedding_length": Field(8),
                "deepseek41.block_count": Field(2),
                "deepseek41.attention.head_count": Field(4),
                "deepseek41.attention.head_count_kv": Field(1),
                "deepseek41.attention.key_length": Field(512),
                "deepseek41.attention.indexer.key_length": Field(128),
                "deepseek41.attention.sliding_window": Field(128),
                "deepseek41.expert_count": Field(8),
                "deepseek41.expert_used_count": Field(6),
                "deepseek41.expert_shared_count": Field(1),
                "deepseek41.context_length": Field(128),
            }),
            tensors={"token_embd.weight": SimpleNamespace(shape=(8, 10))},
        )

    def test_matching_dimensions_and_context_are_accepted(self):
        validate_model_config(self.config, self.pager)

    def test_mismatched_and_missing_dimensions_are_rejected(self):
        for name in ("vocab_size", "hidden_size", "num_hidden_layers",
                     "num_attention_heads", "num_key_value_heads", "head_dim",
                     "index_head_dim", "sliding_window", "n_routed_experts",
                     "num_experts_per_tok", "n_shared_experts"):
            with self.subTest(name=name):
                original = getattr(self.config.hf_text_config, name)
                setattr(self.config.hf_text_config, name, original + 1)
                with self.assertRaisesRegex(ValueError, name):
                    validate_model_config(self.config, self.pager)
                delattr(self.config.hf_text_config, name)
                with self.assertRaisesRegex(ValueError, name):
                    validate_model_config(self.config, self.pager)
                setattr(self.config.hf_text_config, name, original)

    def test_context_limit_is_enforced(self):
        self.config.max_model_len = 129
        with self.assertRaisesRegex(ValueError, "context length"):
            validate_model_config(self.config, self.pager)

    def test_cache_dimension_mismatch_is_rejected(self):
        self.pager.reader.fields["deepseek41.attention.indexer.key_length"] = Field(64)
        self.config.hf_text_config.index_head_dim = 64
        with self.assertRaisesRegex(ValueError, "paged cache layout"):
            validate_model_config(self.config, self.pager)

    def test_unsupported_parallel_execution_is_rejected_before_loading(self):
        parallel = SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            use_ubatching=False,
        )
        config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True, dtype=torch.float32),
            parallel_config=parallel, cache_config=SimpleNamespace(enable_prefix_caching=False),
            speculative_config=None, lora_config=None,
        )
        for name, value in (
            ("tensor_parallel_size", 2), ("pipeline_parallel_size", 2),
            ("data_parallel_size", 2), ("prefill_context_parallel_size", 2),
            ("decode_context_parallel_size", 2), ("use_ubatching", True),
        ):
            with self.subTest(name=name):
                original = getattr(parallel, name)
                setattr(parallel, name, value)
                with patch("deepseek_vllm_xpu.BoundedGGUFReader") as reader:
                    with self.assertRaisesRegex(ValueError, "microbatching"):
                        PagedDeepseekV41ForCausalLM(config)
                    reader.assert_not_called()
                setattr(parallel, name, original)

    def test_invalid_expert_backend_fails_before_opening_checkpoint(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True, dtype=torch.float32),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
                prefill_context_parallel_size=1, decode_context_parallel_size=1,
                use_ubatching=False,
            ),
            cache_config=SimpleNamespace(enable_prefix_caching=False),
            speculative_config=None, lora_config=None,
        )
        for backend, message in (("bad", "must be auto or triton"),
                                 ("triton", "requires the Intel matrix extension")):
            with self.subTest(backend=backend), patch.dict(
                "os.environ",
                {"DEEPSEEK_PAGED_GGUF": "checkpoint.gguf",
                 "DEEPSEEK_EXPERT_BACKEND": backend,
                 "TRITON_INTEL_DEVICE_EXTENSIONS": ""},
            ), patch("deepseek_vllm_xpu.Path.is_file", return_value=True), patch(
                "deepseek_vllm_xpu.BoundedGGUFReader"
            ) as reader:
                with self.assertRaisesRegex(ValueError, message):
                    PagedDeepseekV41ForCausalLM(config)
                reader.assert_not_called()


class VllmRequestTests(unittest.TestCase):
    def setUp(self):
        self.state = object.__new__(PagedModelState)
        self.state.model = SimpleNamespace(batch=Mock(), block_size=4)
        self.state.block_tables = None
        self.state.saw_request = False
        self.input_batch = SimpleNamespace(
            req_ids=["a", "b"], num_reqs=2, num_scheduled_tokens=[2, 1],
            num_computed_tokens_np=[3, 0],
        )
        self.req_states = SimpleNamespace(req_id_to_index={"a": 0, "b": 1})

    def test_scheduled_inputs_trim_tables_per_request(self):
        self.state.prepare_attn(
            self.input_batch, None, (torch.tensor([[2, 3, 0], [4, 0, 0]]),),
            None, None, None,
        )
        self.assertEqual(self.state.prepare_inputs(self.input_batch, self.req_states), {
            "request_ids": ["a", "b"], "token_counts": [2, 1],
            "block_tables": [[2, 3], [4]],
        })

    def test_profile_dummy_and_unknown_request_are_distinct(self):
        unknown = SimpleNamespace(req_id_to_index={})
        self.assertTrue(self.state.prepare_inputs(self.input_batch, unknown)["profile_dummy"])
        self.state.saw_request = True
        with self.assertRaisesRegex(RuntimeError, "Unknown request"):
            self.state.prepare_inputs(self.input_batch, unknown)

    def test_request_lifecycle_and_unsupported_replay(self):
        request = SimpleNamespace(
            req_id="a", mm_features=[], prompt_embeds=None, lora_request=None,
            replay_start=0, num_computed_tokens=0,
        )
        self.state.add_request(0, request)
        self.state.model.batch.add_request.assert_called_once_with("a", computed_tokens=0)
        self.state.remove_request("a")
        self.state.model.batch.remove_request.assert_called_once_with("a")
        request.replay_start = 1
        with self.assertRaisesRegex(ValueError, "partial replay"):
            self.state.add_request(0, request)

    def test_wrong_cache_group_count_and_graph_capture_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "one shared"):
            self.state.initialize_kv_cache(SimpleNamespace(kv_cache_groups=[1, 2]), None)
        with self.assertRaisesRegex(ValueError, "eager execution"):
            self.state.prepare_attn(self.input_batch, None, (torch.tensor([[1], [2]]),),
                                    None, None, None, for_capture=True)


class VllmForwardTests(unittest.TestCase):
    def setUp(self):
        self.model = object.__new__(PagedDeepseekV41ForCausalLM)
        torch.nn.Module.__init__(self.model)
        self.model.pager = object()
        self.model.max_positions = 8
        self.model.max_requests = 2
        self.model.device = torch.device("cpu")
        self.model.dtype = torch.float32
        self.model.batch = Mock()

    def test_real_forward_attaches_each_table_and_preserves_input_order(self):
        expected = torch.tensor([[1.0], [2.0], [3.0]])
        self.model.batch.forward.return_value = expected
        result = self.model.forward(
            torch.tensor([1, 2, 3]), torch.tensor([0, 1, 0]),
            request_ids=["a", "b"], token_counts=[2, 1], block_tables=[[2], [3]],
        )
        self.assertIs(result, expected)
        self.model.batch.set_block_table.assert_has_calls([call("a", [2]), call("b", [3])])
        self.model.batch.forward.assert_called_once_with(
            ["a", "b"], [2, 1], [1, 2, 3], [0, 1, 0]
        )

    def test_profile_forward_uses_fresh_request_states(self):
        temporary = Mock()
        temporary.forward.return_value = torch.ones(3, 1)
        with patch("deepseek_vllm_xpu.PagedBatch", return_value=temporary):
            self.model.forward(
                torch.tensor([1, 2, 3]), torch.tensor([0, 0, 0]),
                request_ids=["a", "b"], token_counts=[2, 1], profile_dummy=True,
            )
        temporary.add_request.assert_has_calls([call("a"), call("b")])
        temporary.forward.assert_called_once_with(
            ["a", "b"], [2, 1], [1, 2, 3], [0, 1, 0]
        )
        self.model.batch.forward.assert_not_called()

    def test_missing_tables_fail_without_advancing_requests(self):
        with self.assertRaisesRegex(RuntimeError, "block tables"):
            self.model.forward(
                torch.tensor([1]), torch.tensor([0]),
                request_ids=["a"], token_counts=[1], block_tables=[],
            )
        self.model.batch.forward.assert_not_called()

    def test_output_projection_preserves_scheduled_order(self):
        with patch("deepseek_vllm_xpu.paged_matvec", side_effect=lambda _p, _n, row, _s: row * 2):
            result = self.model.compute_logits(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        torch.testing.assert_close(result, torch.tensor([[2.0, 4.0], [6.0, 8.0]]))


if __name__ == "__main__":
    unittest.main()
