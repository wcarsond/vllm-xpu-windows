import unittest

from deepseek_gguf_routes import TensorRoute, build_routes


class TensorRouteTests(unittest.TestCase):
    def test_routes_direct_and_transformed_weights(self):
        names = [
            "token_embd.weight",
            "blk.2.attn_compressor_gate.weight",
            "blk.0.hc_attn_fn.weight",
            "blk.1.engram_gate.weight",
            "per_layer_token_embd.weight",
            "blk.39.ffn_down_exps.weight",
        ]
        routes = build_routes(names, 40)
        self.assertEqual(routes[names[0]], TensorRoute("embed.weight"))
        self.assertEqual(
            routes[names[1]], TensorRoute("layers.2.attn.compressor.wgate.weight")
        )
        self.assertEqual(routes[names[2]], TensorRoute("layers.0.hc_attn_fn"))
        self.assertEqual(
            routes[names[3]], TensorRoute("layers.1.engram.combined_gate", "engram_gate")
        )
        self.assertEqual(routes[names[4]].kind, "engram_table")
        self.assertEqual(
            routes[names[5]],
            TensorRoute("layers.39.ffn.experts.*.w2.weight", "expert_stack"),
        )

    def test_rejects_unknown_out_of_range_and_duplicate_names(self):
        for names in (
            ["blk.40.attn_norm.weight"],
            ["blk.0.not_real.weight"],
            ["token_embd.weight", "token_embd.weight"],
        ):
            with self.subTest(names=names):
                with self.assertRaises(ValueError):
                    build_routes(names, 40)


if __name__ == "__main__":
    unittest.main()
