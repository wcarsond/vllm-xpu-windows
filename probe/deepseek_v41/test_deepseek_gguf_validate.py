import unittest
from types import SimpleNamespace

import numpy as np

from deepseek_gguf_validate import F32, Q4, Q6, validate_tensor


class TensorValidationTests(unittest.TestCase):
    def test_valid_packed_and_float_storage(self):
        tensors = {
            "packed": SimpleNamespace(
                tensor_type=Q4, shape=(256, 3), data=np.zeros((3, 144), dtype=np.uint8)
            ),
            "float": SimpleNamespace(
                tensor_type=F32, shape=(256, 3), data=np.zeros((3, 256), dtype=np.float32)
            ),
        }
        validate_tensor(tensors, "packed", (256, 3), (Q4, Q6))
        validate_tensor(tensors, "float", (256, 3), (F32,))

    def test_rejects_missing_wrong_type_shape_and_packed_layout(self):
        tensor = SimpleNamespace(
            tensor_type=Q4, shape=(256, 3), data=np.zeros((3, 144), dtype=np.uint8)
        )
        tensors = {"weight": tensor}
        with self.assertRaisesRegex(ValueError, "Missing"):
            validate_tensor(tensors, "missing", (256, 3), (Q4,))
        with self.assertRaisesRegex(ValueError, "dimensions or type"):
            validate_tensor(tensors, "weight", (256, 3), (Q6,))
        with self.assertRaisesRegex(ValueError, "dimensions or type"):
            validate_tensor(tensors, "weight", (256, 4), (Q4,))
        tensor.data = np.zeros((3, 143), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "storage layout"):
            validate_tensor(tensors, "weight", (256, 3), (Q4,))


if __name__ == "__main__":
    unittest.main()
