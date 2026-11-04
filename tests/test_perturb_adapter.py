"""CPU checks for the official loader's camera layout."""

from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

from sampling.perturb_adapter import perturb_image_frames
from sampling.sample import parser, validate_args


class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array)
        self.dtype = self.array.dtype
        self.device = SimpleNamespace(type="cpu")
        self.shape = self.array.shape
        self.ndim = self.array.ndim

    def __getitem__(self, key):
        return FakeTensor(self.array[key])

    def permute(self, *dims):
        return FakeTensor(self.array.transpose(dims))

    def contiguous(self):
        return FakeTensor(np.ascontiguousarray(self.array))

    def numpy(self):
        return self.array


class PerturbAdapterTests(unittest.TestCase):
    def test_multicamera_layout_order_and_no_mutation(self):
        images = np.full((2, 4, 3, 5, 6), 100, dtype=np.uint8)
        images[1] = 200
        original = images.copy()
        fake_torch = SimpleNamespace(Tensor=FakeTensor, uint8=np.dtype("uint8"),
                                      from_numpy=FakeTensor)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            result = perturb_image_frames(FakeTensor(images), [0, 6], "darkening", 2, 7)
        self.assertEqual(result.shape, images.shape)
        self.assertTrue(result.array.flags.c_contiguous)
        np.testing.assert_array_equal(result.array[0], 35)
        np.testing.assert_array_equal(result.array[1], 70)
        np.testing.assert_array_equal(images, original)

    def test_reject_duplicate_cameras(self):
        images = FakeTensor(np.zeros((2, 4, 3, 5, 6), dtype=np.uint8))
        fake_torch = SimpleNamespace(Tensor=FakeTensor, uint8=np.dtype("uint8"),
                                      from_numpy=FakeTensor)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaisesRegex(ValueError, "unique"):
                perturb_image_frames(images, [0, 0], "fog", 2, 7)

    def test_cli_requires_complete_condition(self):
        for args in (["--perturbation", "fog"], ["--severity", "2"]):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "together"):
                validate_args(parser().parse_args(["--output", "run.jsonl", *args]))


if __name__ == "__main__":
    unittest.main()
