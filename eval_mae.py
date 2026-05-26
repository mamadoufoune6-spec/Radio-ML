import os
import time
import torch
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from timm.models.vision_transformer import Block

import src.fits_dataset 
from src.tokeniser import Tokeniser, patchShuffle
from src.mae_model import MAE_BlockA, patchify_3d, mae_loss
print("Testing MAE evaluation loop with random data...")

model = src.mae_model.build_model(torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def save_ckpt(path, model, optim, step, epoch):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optim": optim.state_dict(),
            "step": step,
            "epoch": epoch,
        },
        path,
    )


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    losses = []

    for x, valid, _ in dl:
        x = x.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        with autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred, mask, _ = model(x)
            target = patchify_3d(x, patch_size=(4, 8, 8))
            valid_target = patchify_3d(valid, patch_size=(4, 8, 8))
            loss = mae_loss(pred, target, mask, valid_target)

        losses.append(float(loss.item()))

    model.train()
    return sum(losses) / max(len(losses), 1)


@torch.no_grad()
def compare_padded_and_valid_metrics(model, dl, device):
    model.eval()
    sums = {
        "model_padded": 0.0,
        "zero_padded": 0.0,
        "model_valid": 0.0,
        "zero_valid": 0.0,
        "padded_count": 0.0,
        "valid_count": 0.0,
    }

    for x, valid, _ in dl:
        x = x.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        pred, mask, _ = model(x)
        target = patchify_3d(x, patch_size=(4, 8, 8))
        valid_target = patchify_3d(valid, patch_size=(4, 8, 8))
        zero = torch.zeros_like(target)

        model_voxels = (pred - target) ** 2
        zero_voxels = (zero - target) ** 2
        model_patch = model_voxels.mean(dim=-1)
        zero_patch = zero_voxels.mean(dim=-1)
        mask_patch = mask.float()
        mask_voxels = mask_patch.unsqueeze(-1) * valid_target.float()

        sums["model_padded"] += (model_patch * mask_patch).sum().item()
        sums["zero_padded"] += (zero_patch * mask_patch).sum().item()
        sums["padded_count"] += mask_patch.sum().item()

        sums["model_valid"] += (model_voxels * mask_voxels).sum().item()
        sums["zero_valid"] += (zero_voxels * mask_voxels).sum().item()
        sums["valid_count"] += mask_voxels.sum().item()

    model.train()
    return {
        "model_padded": sums["model_padded"] / max(sums["padded_count"], 1.0),
        "zero_padded": sums["zero_padded"] / max(sums["padded_count"], 1.0),
        "model_valid": sums["model_valid"] / max(sums["valid_count"], 1.0),
        "zero_valid": sums["zero_valid"] / max(sums["valid_count"], 1.0),
        "masked_patches": sums["padded_count"],
        "valid_masked_voxels": sums["valid_count"],
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_ds = src.fits_dataset.FITSCubeDataset(root="Data/processed_val", out_f=64, out_h=128, out_w=128)
    val_dl = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0, pin_memory=True)

    print("val files:", len(val_ds))
    print("val batches:", len(val_dl))

    model = src.mae_model.build_model(device)

    ckpt = torch.load("checkpoints/mae_best.pt", map_location=device)
    state = ckpt["model"]
    model.enc_pos = torch.nn.Parameter(torch.zeros_like(state["enc_pos"], device=device))
    model.dec_pos = torch.nn.Parameter(torch.zeros_like(state["dec_pos"], device=device))

    missing, unexpected = model.load_state_dict(ckpt["model"], strict=True)
    print("loaded checkpoint:", "checkpoints/mae_best.pt")
    print("missing keys:", missing)
    print("unexpected keys:", unexpected)

    val_loss = evaluate(model, val_dl, device)
    print("VAL loss:", val_loss)
    

    with torch.no_grad():
        x, valid, _ = next(iter(val_dl))
        x = x.to(device)
        valid = valid.to(device)

        pred, mask, _ = model(x)
        target = src.mae_model.patchify_3d(x, (4,8,8))
        valid_target = src.mae_model.patchify_3d(valid, (4,8,8))

        mse_model = ((pred-target)**2).mean(dim=-1)
        zero = torch.zeros_like(target)
        mse_zero = ((zero-target)**2).mean(dim=-1)

        mse_model = (mse_model*mask).sum()/mask.sum()
        mse_zero = (mse_zero*mask).sum()/mask.sum()

        mask_voxels = mask.unsqueeze(-1) * valid_target
        mse_model_valid = (((pred-target)**2)*mask_voxels).sum()/mask_voxels.sum().clamp(min=1)
        mse_zero_valid = (((zero-target)**2)*mask_voxels).sum()/mask_voxels.sum().clamp(min=1)

        print("BATCH padded model:", mse_model.item(), "zero:", mse_zero.item())
        print("BATCH valid model:", mse_model_valid.item(), "zero:", mse_zero_valid.item())

    metrics = compare_padded_and_valid_metrics(model, val_dl, device)
    print("VAL padded model:", metrics["model_padded"], "zero:", metrics["zero_padded"])
    print("VAL valid model:", metrics["model_valid"], "zero:", metrics["zero_valid"])
    print("masked patches:", metrics["masked_patches"], "valid masked voxels:", metrics["valid_masked_voxels"])



if __name__ == "__main__":
    main()
