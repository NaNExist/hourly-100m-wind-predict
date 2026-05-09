
"""
Training entry point for WindTransformer on hourly ERA5 data.
"""

import os
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_timeseries_transformer import WindTransformer
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")
from _Config_ import Config
import numpy as np

from Era5HourDataLoader import get_dataloader
import csv
from torch.optim.lr_scheduler import LambdaLR

import random
def set_seed(seed=0):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def lr_lambda(epoch):
    warmup_epochs = max(1, int(0.05 * cfg.epochs))
    if epoch < warmup_epochs:
        return epoch / warmup_epochs
    return 0.5 * (1 + math.cos(math.pi * (epoch - warmup_epochs) / (cfg.epochs - warmup_epochs)))

def train(cfg: Config):
    os.makedirs("save", exist_ok=True)
    
    model = WindTransformer(
        in_chans=cfg.C, out_chans=2,
        encoder_dims=cfg.encoder_dims,
        window_sizes=cfg.window_sizes,
        blocks_per_stage=cfg.blocks_per_stage,
        d_model=cfg.d_model, nhead=cfg.nhead,
        enc_layers=cfg.enc_layers, enc_ff=cfg.enc_ff,
        dec_layers=cfg.dec_layers, dec_ff=cfg.dec_ff,
        dropout=cfg.dropout, horizon=cfg.H_out,img_size=(cfg.H,cfg.W),
        device=cfg.device
    ).to(cfg.device)

    try:
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
        torch.set_float32_matmul_precision('high')
    except Exception:
        pass

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    scheduler = LambdaLR(opt, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

    start_epoch = 0
    ckpt_path = "save/last.ckpt"

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=cfg.device,weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        scaler.load_state_dict(ckpt["scaler"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from {ckpt_path}, epoch {start_epoch}")

    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Model and optimizer initialized.")

    train_loader, valid_loader , _ = get_dataloader(cfg)
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Dataloaders constructed.")
    loss_fn = nn.MSELoss()
    speed_loss_w = getattr(cfg, 'speed_loss_w', 0.2)

    def speed_mag(t: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        u = t[..., 0]
        v = t[..., 1]
        return torch.hypot(u, v) + eps

    csv_file = "save/train_log.csv"
    csv_exists = os.path.exists(csv_file)

    best_val = float("inf")
    patience, patience_counter = cfg.patience, 0

    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting training...")
    with open(csv_file, "a", newline="") as f_csv:
        writer = csv.writer(f_csv)
        if not csv_exists:
            writer.writerow(["epoch", "train_loss", "val_loss"])

        pbar = tqdm(range(start_epoch, cfg.epochs), desc="Training Epochs", unit="epoch")
        for epoch in pbar:
            model.train()
            total = 0.0
            seen = 0
            for x, y in train_loader:
                x = x.to(cfg.device, non_blocking=True)
                y = y.to(cfg.device, non_blocking=True)
                
                assert torch.isfinite(x).all(), "Non-finite values (NaN/Inf) detected in input x"
                assert torch.isfinite(y).all(), "Non-finite values (NaN/Inf) detected in target y"

                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=cfg.amp):
                    pred = model(x)
                    assert torch.isfinite(pred).all(), "Non-finite values (NaN/Inf) detected in model predictions"
                    base_loss = loss_fn(pred, y)
                    sp_loss = F.mse_loss(speed_mag(pred), speed_mag(y))
                    loss = base_loss + speed_loss_w * sp_loss

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                

                total += loss.item() * x.size(0)
                if total == float('inf') or math.isnan(total):
                    print(f"{x.min()} {x.max()} {y.min()} {y.max()} {pred.min()} {pred.max()}")
                    print(f"base_loss: {base_loss.item()}, sp_loss: {sp_loss.item()}")
                    raise ValueError("Loss is NaN or Inf. Training stopped.")
                seen += x.size(0)

            avg_loss = total / max(1, seen)
            
            model.eval()
            val_total = 0.0
            val_seen = 0
            with torch.no_grad():
                for x, y in valid_loader:
                    x = x.to(cfg.device, non_blocking=True)
                    y = y.to(cfg.device, non_blocking=True)
                    assert torch.isfinite(x).all(), "Non-finite values (NaN/Inf) detected in validation input x"
                    assert torch.isfinite(y).all(), "Non-finite values (NaN/Inf) detected in validation target y"
                    with torch.cuda.amp.autocast(enabled=cfg.amp):
                        pred = model(x)
                        base_loss = loss_fn(pred, y)
                        sp_loss = F.mse_loss(speed_mag(pred), speed_mag(y))
                        loss = base_loss + speed_loss_w * sp_loss
                    val_total += loss.item() * x.size(0)
                    if val_total == float('inf') or math.isnan(val_total):
                        print(f"{x.min()} {x.max()} {y.min()} {y.max()} {pred.min()} {pred.max()}")
                        print(f"base_loss: {base_loss.item()}, sp_loss: {sp_loss.item()}")
                        raise ValueError("Loss is NaN or Inf. Training stopped.")
                    val_seen += x.size(0)
            val_loss = val_total / max(1, val_seen)

            scheduler.step()
            pbar.set_postfix({"train MSE": f"{avg_loss:.6f}", "val MSE": f"{val_loss:.6f}"})
            writer.writerow([epoch+1, avg_loss, val_loss])
            f_csv.flush()
            if val_loss < best_val:
                best_val = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), "save/best_model.pt")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    torch.save({
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(),
                        "cfg": cfg.__dict__,
                    }, "save/last.ckpt")
                    torch.save(model.state_dict(), f"save/wind_transformer_epoch{epoch+1}.pt")
                    break
                        
            if epoch % 3 == 0 or epoch == cfg.epochs - 1:
                tqdm.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Epoch {epoch+1}/{cfg.epochs} - train MSE: {avg_loss:.6f}, val MSE: {val_loss:.6f}")
            
            if epoch % 3 == 0 or epoch == cfg.epochs - 1:
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "cfg": cfg.__dict__,
                }, "save/last.ckpt")


if __name__ == "__main__":
    cfg = Config()
    train(cfg)
