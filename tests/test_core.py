import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.mae_core import masked_mse_loss, patchify_3d, unpatchify_3d
from src.positional_embedding import _split_3d_pos_dims, build_3d_sincos_pos_embed
from src.tokeniser import PatchShuffle
from train_mae import parse_args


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


class ConfigurationTests(unittest.TestCase):
    def test_json_config_loads_and_cli_overrides_it(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            config_path.write_text(
                json.dumps({"model_architecture": "nca", "epochs": 40, "batch_size": 4}),
                encoding="utf-8",
            )

            args = parse_args(
                ["--config", str(config_path), "--epochs", "3"]
            )

        self.assertEqual(args.model_architecture, "nca")
        self.assertEqual(args.batch_size, 4)
        self.assertEqual(args.epochs, 3)


if __name__ == "__main__":
    unittest.main()
