import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from deepseek_xpu_model import PagedModel
from deepseek_xpu_experts import _expert_matmul


class ExpertBackendTests(unittest.TestCase):
    def test_explicit_triton_never_uses_automatic_backend(self):
        x, weights, ids = object(), object(), object()
        aligned = (object(), object(), object())
        with (
            patch("vllm.model_executor.layers.fused_moe.fused_moe.moe_align_block_size",
                  return_value=aligned) as align,
            patch("deepseek_xpu_experts.get_triton_moe_block_m", return_value=4),
            patch("deepseek_xpu_experts.ggml_moe_a8_triton") as triton,
            patch("deepseek_xpu_experts.ggml_moe_a8_vec") as automatic,
        ):
            result = _expert_matmul("triton", x, weights, ids, 12, 100)
            align.assert_called_once_with(ids, 4, 1)
            triton.assert_called_once_with(x, weights, *aligned, 12, 100, 1, 1)
            automatic.assert_not_called()
            self.assertIs(result, triton.return_value)
            triton.side_effect = RuntimeError("Triton failure")
            with self.assertRaisesRegex(RuntimeError, "Triton failure"):
                _expert_matmul("triton", x, weights, ids, 12, 100)
            automatic.assert_not_called()

    def test_automatic_and_invalid_backend(self):
        with patch("deepseek_xpu_experts.ggml_moe_a8_vec") as automatic:
            result = _expert_matmul("auto", "x", "w", "ids", 12, 100)
            automatic.assert_called_once_with("x", "w", "ids", 1, 12, 100, 1)
            self.assertIs(result, automatic.return_value)
            with self.assertRaisesRegex(ValueError, "Unsupported expert backend"):
                _expert_matmul("invalid", "x", "w", "ids", 12, 100)


class SequenceLifecycleTests(unittest.TestCase):
    def make_model(self):
        model = PagedModel.__new__(PagedModel)
        model.pager = SimpleNamespace(
            tensors={"token_embd.weight": SimpleNamespace(data=SimpleNamespace(shape=(10,)))}
        )
        model.device = torch.device("xpu:0")
        model.dtype = torch.bfloat16
        model.max_positions = 2
        model.min_device_free_bytes = 0
        model.hash = SimpleNamespace(layer_ids=(), ngram_size=3)
        model.sources = Mock()
        model.sources.layout.ratios = (0,)
        model.attention = [object()]
        model.history = []
        model.position = 0
        model.valid = True
        return model

    def test_validation_does_not_invalidate_sequence(self):
        model = self.make_model()
        with self.assertRaises(ValueError):
            model.forward(10)
        self.assertTrue(model.valid)
        self.assertEqual(model.position, 0)
        model.sources.begin.assert_not_called()

    @patch("deepseek_xpu_model.torch.xpu.device")
    @patch("deepseek_xpu_model.embed_token")
    @patch("deepseek_xpu_model.decoder_layer")
    def test_mid_forward_failure_invalidates_sequence(self, layer, embed, _device):
        model = self.make_model()
        layer.side_effect = RuntimeError("decoder failed")
        with self.assertRaisesRegex(RuntimeError, "decoder failed"):
            model.forward(1)
        self.assertFalse(model.valid)
        self.assertEqual(model.position, 0)
        model.sources.finish.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "must be discarded"):
            model.forward(1)

    @patch("deepseek_xpu_model.torch.xpu.device")
    @patch("deepseek_xpu_model.embed_token")
    @patch("deepseek_xpu_model.decoder_layer")
    @patch("deepseek_xpu_model.output_logits")
    def test_success_commits_position_and_history(self, logits, layer, embed, _device):
        model = self.make_model()
        layer.return_value = (object(), torch.ones(1, 4))
        model.forward(1)
        model.forward(2)
        self.assertEqual(model.position, 2)
        self.assertEqual(model.history, [1, 2])
        self.assertEqual(model.sources.finish.call_count, 2)
        with self.assertRaisesRegex(ValueError, "position limit"):
            model.forward(3)
        self.assertTrue(model.valid)

    @patch("deepseek_xpu_model.torch.xpu.device")
    @patch("deepseek_xpu_model.embed_token")
    @patch("deepseek_xpu_model.decoder_layer")
    @patch("deepseek_xpu_model.output_logits")
    @patch("deepseek_xpu_model.output_hidden")
    def test_prefill_can_return_hidden_without_projecting_vocabulary(
        self, hidden, logits, layer, embed, _device
    ):
        model = self.make_model()
        layer.return_value = (object(), torch.ones(1, 4))
        self.assertIs(model.forward(1, project_logits=False), hidden.return_value)
        logits.assert_not_called()
        self.assertEqual(model.position, 1)


if __name__ == "__main__":
    unittest.main()
