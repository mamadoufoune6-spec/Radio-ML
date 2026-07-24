import unittest

import torch

from src.mae_core import masked_mse_loss, patchify_3d, unpatchify_3d
from src.metric import MetricAccumulator
from src.positional_embedding import _split_3d_pos_dims, build_3d_sincos_pos_embed
from src.tokeniser import PatchShuffle


class PatchConversionTests(unittest.TestCase):
    def test_patchify_round_trip(self):
        cube = torch.arange(2 * 1 * 8 * 12 * 12, dtype=torch.float32).reshape(
            2, 1, 8, 12, 12
        )
        patches = patchify_3d(cube, patch_size=(2, 3, 3))
        restored = unpatchify_3d(
            patches,
            cube_size=(8, 12, 12),
            patch_size=(2, 3, 3),
        )

        self.assertEqual(patches.shape, (2, 64, 18))
        self.assertTrue(torch.equal(restored, cube))

    def test_invalid_cube_size_is_rejected(self):
        with self.assertRaises(ValueError):
            patchify_3d(torch.zeros(1, 1, 7, 8, 8), patch_size=(2, 2, 2))


class LossTests(unittest.TestCase):
    def test_loss_uses_only_masked_valid_voxels(self):
        pred = torch.tensor([[[3.0, 9.0], [7.0, 8.0]]])
        target = torch.tensor([[[1.0, 1.0], [2.0, 2.0]]])
        mask = torch.tensor([[1.0, 0.0]])
        valid = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]])

        self.assertEqual(masked_mse_loss(pred, target, mask, valid).item(), 4.0)

    def test_metric_summary_includes_sample_standard_deviation(self):
        accumulator = MetricAccumulator()
        accumulator.samples = 2
        accumulator.signal_samples = 2
        accumulator.spectral_correlation_samples = 2
        accumulator.spectral_correlation_sum = 0.6
        accumulator.sums.update(
            {
                "mse": 6.0,
                "mae": 4.0,
                "signal_region_mse": 10.0,
                "signal_region_mae": 6.0,
                "psnr": 50.0,
                "ssim": 1.5,
            }
        )
        accumulator.per_sample = [
            {
                "mse": 1.0,
                "mae": 1.0,
                "signal_region_mse": 3.0,
                "signal_region_mae": 2.0,
                "psnr": 20.0,
                "ssim": 0.5,
                "spectral_correlation_mae": 0.2,
            },
            {
                "mse": 5.0,
                "mae": 3.0,
                "signal_region_mse": 7.0,
                "signal_region_mae": 4.0,
                "psnr": 30.0,
                "ssim": 1.0,
                "spectral_correlation_mae": 0.4,
            },
        ]

        metrics = accumulator.compute()

        self.assertEqual(metrics["mae"], 2.0)
        self.assertAlmostEqual(
            metrics["sample_standard_deviation"]["mse"],
            2.8284271247461903,
        )


class PositionAndMaskTests(unittest.TestCase):
    def test_square_spatial_axes_receive_equal_capacity(self):
        dim_f, dim_h, dim_w = _split_3d_pos_dims(86)
        self.assertEqual(dim_h, dim_w)
        self.assertEqual(dim_f + dim_h + dim_w, 86)

        embedding = build_3d_sincos_pos_embed((2, 3, 3), 86)
        self.assertEqual(embedding.shape, (1, 18, 86))

    def test_seeded_patch_shuffle_is_repeatable(self):
        patches = torch.arange(24, dtype=torch.float32).reshape(1, 8, 3)
        shuffle = PatchShuffle(0.5)

        torch.manual_seed(123)
        first = shuffle(patches)
        torch.manual_seed(123)
        second = shuffle(patches)

        for left, right in zip(first, second):
            self.assertTrue(torch.equal(left, right))


if __name__ == "__main__":
    unittest.main()
