import os
import time
from xml.parsers.expat import model
from sympy import evaluate
import torch
from torch.utils.data import DataLoader
from astropy.io import fits
import numpy as np
from torch.utils.data import Dataset
from eval_mae import evaluate
import src.fits_io
import src.mae_model
import src.tokeniser
import src.fits_dataset




import src.mae_model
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


def train():
     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
     torch.backends.cuda.matmul.allow_tf32 = True # faster on RTX cards
     torch.backends.cudnn.benchmark = True

    # ---- data ----
     ds = src.fits_dataset.FITSCubeDataset(root="Data/processed_train", out_f=64, out_h=128, out_w=128, rotation_ablation=True)
     dl = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0, pin_memory=True)
     val_ds = src.fits_dataset.FITSCubeDataset(root="Data/processed_val", out_f=64, out_h=128, out_w=128) 
     val_dl = DataLoader(val_ds, batch_size=4, shuffle=False)
     print("dataset loaded, num cubes:", len(ds))
     print("num patches per epoch:", len(dl))
     # ---- model ----
     model = src.mae_model.build_model(device)
     model.train()

     # ---- optim ----
     optim = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)

     # ---- AMP (mixed precision) ----
     scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # ---- loop ----
     step = 0
     log_every = 10
     save_every = 200
    
     best_val = float("inf")

    # ---- loop ----
     t0 = time.time()
     for epoch in range(50):
         for x, valid, _ in dl:
        # x from dataset is (B,1,F,H,W) already because DataLoader stacks
            x = x.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                pred, mask, back_idx = model(x) # pred: (B,N,patch_dim)
                
                target = src.mae_model.patchify_3d(x, patch_size=(4, 8, 8))# target: (B,N,patch_dim)
                valid_target = src.mae_model.patchify_3d(valid, patch_size=(4, 8, 8))
                loss = src.mae_model.mae_loss(pred, target, mask, valid_target)


            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            #p = next(model.parameters())
            #print("grad mean abs:", p.grad.abs().mean().item())
            scaler.step(optim)
            scaler.update()

            if log_every > 0 :
                 dt = time.time() - t0
                 print(f"[epoch {epoch} step {step}] loss={loss.item():.6f}  time={dt:.1f}s")
                 t0 = time.time()
        
            if step % save_every == 0 and step > 0:
                save_ckpt("checkpoints/mae_step{step}.pt", model, optim, step, epoch)
                print(f"saved checkpoint at step {step}")
         
            step += 1
            val_loss = evaluate(model, val_dl, device)
          #made to save the best model at the end of training, but can be used to save intermediate checkpoints as well by changing the filename and uncommenting the if statement below
         if val_loss < best_val:
            best_val = val_loss
            save_ckpt(f"checkpoints/mae_best.pt", model, optim, step, epoch)
            print(f"saved new best checkpoint at step {step} with val loss {val_loss:.6f}")
     save_ckpt("checkpoints/mae_final.pt", model, optim, step, epoch)
     print("training done.")
     model.eval()
     with torch.no_grad():
         x, valid, _ = next(iter(dl))
         x = x.to(device)
         valid = valid.to(device)
         pred, mask, back_idx = model(x)
         target = src.mae_model.patchify_3d(x, patch_size=(4, 8, 8))
         valid_target = src.mae_model.patchify_3d(valid, patch_size=(4, 8, 8))
         mse_model = ((pred - target)**2).mean(dim=-1)
         zero_pred= torch.zeros_like(target)
         mse_zero = ((zero_pred - target)**2).mean(dim=-1)
         mse_zero = (mse_zero * mask).sum() / (mask.sum() + 1e-6)
         mse_model = (mse_model * mask).sum() / (mask.sum() + 1e-6)
         mask_voxels = mask.unsqueeze(-1) * valid_target
         mse_model_valid = (((pred - target)**2) * mask_voxels).sum() / mask_voxels.sum().clamp(min=1)
         mse_zero_valid = (((zero_pred - target)**2) * mask_voxels).sum() / mask_voxels.sum().clamp(min=1)
         print(f"Final MSE on masked patches - model: {mse_model.item():.6f}, zero baseline: {mse_zero.item():.6f}")
         print(f"Final valid-voxel MSE on masked patches - model: {mse_model_valid.item():.6f}, zero baseline: {mse_zero_valid.item():.6f}")
         print("mse_model shape:", mse_model.shape)
         print("pred shape:", pred.shape)
         print("mask shape:", mask.shape)
         print("back_idx shape:", back_idx.shape)


if __name__ == "__main__":
     train()
  
