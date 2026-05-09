import torch
import numpy as np
import os
from tqdm import tqdm
import csv
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
import json
import argparse
from datetime import datetime
import math
from contextlib import nullcontext
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from train_skeleton import (
    Config, get_dataloader
)
from model_timeseries_transformer import WindTransformer
import optuna

PARAM_PREFIX = ""

def _lr_lambda_factory(cfg: Config):
    """Create a per-epoch lambda schedule with warmup + cosine.

    Warmup: 5% of epochs (at least 1), then cosine decay to 0.
    """
    warmup_epochs = max(1, int(0.05 * cfg.epochs))
    def _fn(epoch: int):
        if epoch < warmup_epochs:
            return epoch / warmup_epochs if warmup_epochs > 0 else 1.0
        remain = max(cfg.epochs - warmup_epochs, 1)
        return 0.5 * (1 + math.cos(math.pi * (epoch - warmup_epochs) / remain))
    return _fn


def _select_device(cfg: Config) -> tuple[str, int | None]:
    """Select and set the CUDA device based on cfg.device.

    Returns (device_type, device_index). If CPU, returns ("cpu", None).
    Examples:
      - cfg.device = "cuda"     -> use cuda:0 (if available)
      - cfg.device = "cpu"      -> CPU
    """
    try:
        dev = torch.device(str(cfg.device))
    except Exception:
        return "cpu", None

    if dev.type == "cuda" and torch.cuda.is_available():
        idx = 0 if dev.index is None else int(dev.index)
        count = torch.cuda.device_count()
        if idx < 0 or idx >= count:
            raise RuntimeError(f"Requested CUDA device index {idx} is out of range (available: 0..{count-1})")
        torch.cuda.set_device(idx)
        return "cuda", idx
    return "cpu", None


def train(cfg: Config, *, resume: bool = True, trial: optuna.trial.Trial | None = None) -> float:
    os.makedirs("save", exist_ok=True)
    
    device_type, device_index = _select_device(cfg)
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

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = LambdaLR(opt, _lr_lambda_factory(cfg))
    _torch_amp = getattr(torch, "amp", None)
    _GradScaler = getattr(_torch_amp, "GradScaler", None)
    if _GradScaler is not None:
        scaler = _GradScaler(device_type, enabled=bool(cfg.amp and device_type == "cuda"))
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg.amp and device_type == "cuda"))

    start_epoch = 0
    ckpt_path = "save/last.ckpt"

    if resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=cfg.device,weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        scaler.load_state_dict(ckpt["scaler"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from {ckpt_path}, epoch {start_epoch}")

    train_loader, valid_loader, _ = get_dataloader(cfg)
    print(f"Mean: {cfg.train_mean}, Std: {cfg.train_std}")
    np.save("save/mean_std.npy", np.array([cfg.train_mean, cfg.train_std]))
    loss_fn = nn.MSELoss()

    csv_file = "save/train_log.csv"
    csv_exists = os.path.exists(csv_file)

    best_val = float("inf")
    patience, patience_counter = 5, 0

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

                opt.zero_grad(set_to_none=True)
                ac = torch.autocast(device_type=device_type, dtype=torch.float16) if (cfg.amp and device_type == "cuda") else nullcontext()
                with ac:
                    pred = model(x)
                    loss = loss_fn(pred, y)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                

                total += loss.item() * x.size(0)
                seen += x.size(0)

            avg_loss = total / max(1, seen)
            
            model.eval()
            val_total = 0.0
            val_seen = 0
            with torch.no_grad():
                for x, y in valid_loader:
                    x = x.to(cfg.device, non_blocking=True)
                    y = y.to(cfg.device, non_blocking=True)
                    ac = torch.autocast(device_type=device_type, dtype=torch.float16) if (cfg.amp and device_type == "cuda") else nullcontext()
                    with ac:
                        pred = model(x)
                        loss = loss_fn(pred, y)
                    val_total += loss.item() * x.size(0)
                    val_seen += x.size(0)
            val_loss = val_total / max(1, val_seen)

            scheduler.step()
            pbar.set_postfix({"train MSE": f"{avg_loss:.6f}", "val MSE": f"{val_loss:.6f}"})
            writer.writerow([epoch+1, avg_loss, val_loss])
            f_csv.flush()

            if trial is not None:
                trial.report(val_loss, step=epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned(f"Pruned at epoch {epoch+1}")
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
                    break
                        
            if epoch % 5 == 0 or epoch == cfg.epochs - 1:
                tqdm.write(f"Epoch {epoch+1}/{cfg.epochs} - train MSE: {avg_loss:.6f}, val MSE: {val_loss:.6f}")
            
            if epoch % 3 == 0 or epoch == cfg.epochs - 1:
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "cfg": cfg.__dict__,
                }, "save/last.ckpt")

    return float(best_val)


def _suggest_valid_transformer_dims(trial: optuna.trial.Trial) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int, int]:
    """Suggest model dimensions that satisfy transformer and position-encoding constraints."""
    p = PARAM_PREFIX
    num_stages = trial.suggest_int(f"{p}num_stages", 2, 4)

    D_MODEL_CHOICES = [128, 192, 256, 320, 384, 448, 512]
    DIM_CHOICES = [64, 96, 128, 160, 192, 224, 256, 320, 384, 448]

    nhead = trial.suggest_categorical(f"{p}nhead", [4, 8, 16])
    d_model = trial.suggest_categorical(f"{p}d_model", D_MODEL_CHOICES)
    if (d_model % (2 * nhead) != 0) or (d_model % 4 != 0):
        raise optuna.TrialPruned("d_model incompatible with nhead (must be divisible by 2*nhead and 4)")

    encoder_dims: list[int] = []
    for i in range(num_stages - 1):
        val = int(trial.suggest_categorical(f"{p}encoder_dim_{i}", DIM_CHOICES))
        if val > d_model:
            raise optuna.TrialPruned("encoder_dim exceeds d_model")
        encoder_dims.append(val)
        if i > 0 and encoder_dims[i] < encoder_dims[i - 1]:
            raise optuna.TrialPruned("encoder_dims must be non-decreasing")
    encoder_dims.append(int(d_model))

    window_sizes = []
    blocks_per_stage = []
    for i in range(num_stages):
        ws = trial.suggest_categorical(f"{p}window_size_{i}", [3, 5, 7, 9])
        nb = trial.suggest_int(f"{p}blocks_{i}", 1, 3)
        window_sizes.append(int(ws))
        blocks_per_stage.append(int(nb))

    return tuple(encoder_dims), tuple(window_sizes), tuple(blocks_per_stage), int(d_model), int(nhead)


def _build_cfg_from_trial(trial: optuna.trial.Trial) -> Config:
    encoder_dims, window_sizes, blocks_per_stage, d_model, nhead = _suggest_valid_transformer_dims(trial)

    cfg = Config()
    p = PARAM_PREFIX
    cfg.T_in = trial.suggest_int(f"{p}T_in", 7, 28)
    cfg.batch_size = trial.suggest_categorical(f"{p}batch_size", [8, 16, 32])
    cfg.lr = trial.suggest_float(f"{p}lr", 1e-4, 5e-3, log=True)
    cfg.weight_decay = trial.suggest_float(f"{p}weight_decay", 1e-4, 1e-2, log=True)
    cfg.epochs = 10

    cfg.encoder_dims = encoder_dims
    cfg.window_sizes = window_sizes
    cfg.blocks_per_stage = blocks_per_stage
    cfg.d_model = d_model
    cfg.nhead = nhead
    cfg.enc_layers = trial.suggest_int(f"{p}enc_layers", 2, 8)
    cfg.enc_ff = trial.suggest_categorical(f"{p}enc_ff", [512, 768, 1024, 1536, 2048, 3072, 4096])
    cfg.dec_layers = trial.suggest_int(f"{p}dec_layers", 1, 4)
    cfg.dec_ff = trial.suggest_categorical(f"{p}dec_ff", [512, 768, 1024, 1536, 2048, 3072, 4096])
    cfg.dropout = trial.suggest_float(f"{p}dropout", 0.0, 0.2)

    cfg.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if cfg.encoder_dims[-1] != cfg.d_model:
        raise optuna.TrialPruned("encoder_dims[-1] must equal d_model")
    if not (len(cfg.encoder_dims) == len(cfg.window_sizes) == len(cfg.blocks_per_stage)):
        raise optuna.TrialPruned("lengths of encoder_dims/window_sizes/blocks_per_stage must match")
    if (cfg.d_model % (2 * cfg.nhead) != 0) or (cfg.d_model % 4 != 0):
        raise optuna.TrialPruned("d_model must be divisible by 2*nhead and 4")

    return cfg


def objective(trial: optuna.trial.Trial) -> float:
    """Return validation MSE for Optuna minimization."""
    try:
        cfg = _build_cfg_from_trial(trial)
        val = train(cfg, resume=False, trial=trial)
        return float(val)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise optuna.TrialPruned("CUDA OOM")
    except optuna.TrialPruned:
        raise
    except Exception as e:
        raise optuna.TrialPruned(f"Failed with error: {e}")


def run_optuna(n_trials: int = 20, study_name: str = "wind_transformer_search", storage: str | None = "sqlite:///optuna.db"):
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    study = optuna.create_study(direction="minimize", pruner=pruner, study_name=study_name, storage=storage, load_if_exists=True if storage is not None else False)
    study.optimize(objective, n_trials=n_trials, gc_after_trial=True)

    print("Best trial:")
    print(f"  value: {study.best_trial.value}")
    print("  params:")
    for k, v in study.best_trial.params.items():
        print(f"    {k}: {v}")

    os.makedirs("save", exist_ok=True)
    with open("save/best_trial.json", "w", encoding="utf-8") as f:
        json.dump({
            "value": study.best_trial.value,
            "params": study.best_trial.params,
        }, f, ensure_ascii=False, indent=2)


def _detect_prefix(params: dict) -> str:
    probe_keys = ["num_stages", "nhead", "d_model", "batch_size", "epochs_per_trial"]
    for k in params.keys():
        for probe in probe_keys:
            if k.endswith(probe):
                return k[: -len(probe)]
    return ""


def _cfg_from_best_params(params: dict) -> Config:
    cfg = Config()
    p = _detect_prefix(params)

    num_stages = int(params.get(f"{p}num_stages", len(cfg.encoder_dims)))
    cfg.nhead = int(params.get(f"{p}nhead", cfg.nhead))
    cfg.d_model = int(params.get(f"{p}d_model", cfg.d_model))

    edims: list[int] = []
    for i in range(max(0, num_stages - 1)):
        edims.append(int(params.get(f"{p}encoder_dim_{i}", cfg.encoder_dims[min(i, len(cfg.encoder_dims)-1)])))
    edims.append(cfg.d_model)
    cfg.encoder_dims = tuple(edims)

    ws_list: list[int] = []
    bs_list: list[int] = []
    for i in range(num_stages):
        ws_list.append(int(params.get(f"{p}window_size_{i}", cfg.window_sizes[min(i, len(cfg.window_sizes)-1)])))
        bs_list.append(int(params.get(f"{p}blocks_{i}", cfg.blocks_per_stage[min(i, len(cfg.blocks_per_stage)-1)])))
    cfg.window_sizes = tuple(ws_list)
    cfg.blocks_per_stage = tuple(bs_list)

    cfg.enc_layers = int(params.get(f"{p}enc_layers", cfg.enc_layers))
    cfg.enc_ff = int(params.get(f"{p}enc_ff", cfg.enc_ff))
    cfg.dec_layers = int(params.get(f"{p}dec_layers", cfg.dec_layers))
    cfg.dec_ff = int(params.get(f"{p}dec_ff", cfg.dec_ff))
    cfg.dropout = float(params.get(f"{p}dropout", cfg.dropout))

    cfg.T_in = int(params.get(f"{p}T_in", cfg.T_in))
    cfg.batch_size = int(params.get(f"{p}batch_size", cfg.batch_size))
    cfg.lr = float(params.get(f"{p}lr", cfg.lr))
    cfg.weight_decay = float(params.get(f"{p}weight_decay", cfg.weight_decay))
    cfg.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return cfg


def retrain_from_best(best_json_path: str, *, epochs: int | None = None, resume: bool = False) -> float:
    if not os.path.exists(best_json_path):
        raise FileNotFoundError(best_json_path)
    with open(best_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    params = data.get("params", {})
    cfg = _cfg_from_best_params(params)
    if epochs is not None:
        cfg.epochs = int(epochs)
    print("[Retrain] Using params from:", best_json_path)
    print("[Retrain] Encoder dims:", cfg.encoder_dims)
    print("[Retrain] Window sizes:", cfg.window_sizes)
    print("[Retrain] Blocks per stage:", cfg.blocks_per_stage)
    print("[Retrain] d_model/nhead:", cfg.d_model, cfg.nhead)
    print("[Retrain] T_in/batch_size/lr:", cfg.T_in, cfg.batch_size, cfg.lr)
    return train(cfg, resume=resume, trial=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=20, help="Number of trials to run")
    parser.add_argument("--storage", type=str, default="sqlite:///optuna.db", help="Optuna storage URL (e.g., sqlite:///optuna.db)")
    parser.add_argument("--study-name", type=str, default=None, help="Optuna study name; default uses current timestamp")
    parser.add_argument("--param-prefix", type=str, default="", help="Prefix for parameter names to isolate search space versions")
    parser.add_argument("--retrain-from-best", type=str, default="", help="Path to best_trial.json to retrain with best params")
    parser.add_argument("--retrain-epochs", type=int, default=100, help="Epochs for retraining from best params")
    args = parser.parse_args()
    study_name = args.study_name or f"wind_transformer_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print(f"[Optuna] study_name: {study_name}")
    print(f"[Optuna] storage   : {args.storage}")
    print(f"[Optuna] param_prefix: '{args.param_prefix}' (empty means no prefix)")

    globals()["PARAM_PREFIX"] = args.param_prefix

    if args.retrain_from_best:
        final_val = retrain_from_best(args.retrain_from_best, epochs=args.retrain_epochs, resume=False)
        print(f"[Retrain] Final best val MSE: {final_val:.6f}")
    else:
        run_optuna(n_trials=args.n_trials, study_name=study_name, storage=args.storage)
