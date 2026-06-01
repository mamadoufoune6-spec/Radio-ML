import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.fits_dataset
import src.mae_model
from eval_mae import compare_padded_and_valid_metrics, evaluate


def load_model(path: str, device: torch.device) -> torch.nn.Module:
    model = src.mae_model.build_model(device)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    return model


def reset_eval_seed(seed: int, device: torch.device):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", default="checkpoints/mae_best_before_pos_embed.pt")
    parser.add_argument("--new", default="checkpoints/mae_best.pt")
    parser.add_argument("--val-root", default="Data/processed_val")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = src.fits_dataset.FITSCubeDataset(root=args.val_root, out_f=64, out_h=128, out_w=128)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    print("val files:", len(val_ds))
    print("val batches:", len(val_dl))

    for label, path in [("old", args.old), ("new", args.new)]:
        model = load_model(path, device)
        reset_eval_seed(args.seed, device)
        val_loss = evaluate(model, val_dl, device)
        reset_eval_seed(args.seed + 1, device)
        metrics = compare_padded_and_valid_metrics(model, val_dl, device)
        print(f"{label} checkpoint: {path}")
        print(f"{label} val_loss: {val_loss:.8f}")
        print(f"{label} padded model: {metrics['model_padded']:.8f} zero: {metrics['zero_padded']:.8f}")
        print(f"{label} valid model: {metrics['model_valid']:.8f} zero: {metrics['zero_valid']:.8f}")
        print(f"{label} masked patches: {metrics['masked_patches']} valid masked voxels: {metrics['valid_masked_voxels']}")


if __name__ == "__main__":
    main()
