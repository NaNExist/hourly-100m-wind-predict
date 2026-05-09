import torch
import numpy as np
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from _Config_ import Config
from Era5HourDataLoader import get_dataloader
from model_timeseries_transformer import WindTransformer
import time

def evaluate(cfg, model_path):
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

    model.load_state_dict(torch.load(model_path, map_location=cfg.device,weights_only=False)["model"])
    model.eval()
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Model Initialized")
    _, _, test_loader = get_dataloader(cfg,enable_test=True)

    all_preds, all_targets = [], []

    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting inference on test set...")
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(cfg.device, non_blocking=True)
            y = y.to(cfg.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                pred = model(x)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Concatenating predictions and targets...")
    all_preds = np.concatenate(all_preds, axis=0)    # [N, H_out, Hp, Wp, 2]
    all_targets = np.concatenate(all_targets, axis=0)
    mean_d , std_d = np.load("cache_data/mean_std.npy")
    all_preds = all_preds * std_d[:1] + mean_d[:1]
    all_targets = all_targets * std_d[:1] + mean_d[:1]
    mse = np.mean((all_preds - all_targets) ** 2)
    mae = np.mean(np.abs(all_preds - all_targets))
    medianae = np.median(np.abs(all_preds - all_targets))
    mape = np.mean(np.abs((all_preds - all_targets) / (all_targets + 1e-8))) * 100
    medianape = np.median(np.abs((all_preds - all_targets) / (all_targets + 1e-8))) * 100
    rmse = np.sqrt(mse)
    corr = np.corrcoef(all_preds.flatten(), all_targets.flatten())[0, 1]
    def calculate_ssim(img1, img2, data_range=1.0, k1=0.01, k2=0.03, win_size=11):
        """Compute SSIM without requiring scikit-image."""
        img1 = img1.astype(np.float64)
        img2 = img2.astype(np.float64)
        
        c1 = (k1 * data_range) ** 2
        c2 = (k2 * data_range) ** 2
        
        mu1 = np.mean(img1)
        mu2 = np.mean(img2)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = np.mean(img1 ** 2) - mu1_sq
        sigma2_sq = np.mean(img2 ** 2) - mu2_sq
        sigma12 = np.mean(img1 * img2) - mu1_mu2
        
        numerator = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
        denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        
        return numerator / denominator

    ssim_scores = []
    for i in range(all_preds.shape[0]):
        for t in range(all_preds.shape[1]):
            for c in range(all_preds.shape[4]):
                pred_img = all_preds[i, t, :, :, c]
                target_img = all_targets[i, t, :, :, c]
                pred_norm = (pred_img - pred_img.min()) / (pred_img.max() - pred_img.min() + 1e-8)
                target_norm = (target_img - target_img.min()) / (target_img.max() - target_img.min() + 1e-8)
                ssim_val = calculate_ssim(target_norm, pred_norm, data_range=1.0)
                ssim_scores.append(ssim_val)

    avg_ssim = np.mean(ssim_scores)

    print(f"Validation MSE: {mse:.4f}, MAE: {mae:.4f}, MedAE: {medianae:.4f}, MAPE: {mape:.4f}, MedianAPE: {medianape:.4f}, RMSE: {rmse:.4f}, Corr: {corr:.4f}, SSIM: {avg_ssim:.4f}")
    print(f"Validation MSE: {mse:.4f}, MAE: {mae:.4f}, MedAE: {medianae:.4f}, MAPE: {mape:.4f}, MedianAPE: {medianape:.4f}, RMSE: {rmse:.4f}, Corr: {corr:.4f}, SSIM: {avg_ssim:.4f}", file=open("save/result.txt","w"))
    np.save("save/mse_per_grid.npy", (all_preds - all_targets) ** 2)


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

import argparse
import json
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-from-best", type=str, default="", help="Path to best_trial.json to retrain with best params")
    args = parser.parse_args()
    if args.val_from_best:
        best_json_path = args.val_from_best
        if not os.path.exists(best_json_path):
            raise FileNotFoundError(best_json_path)
        with open(best_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        params = data.get("params", {})
        cfg = _cfg_from_best_params(params)
    else:
        cfg = Config()
    evaluate(
        cfg,
        model_path="save/last.ckpt",
    )
