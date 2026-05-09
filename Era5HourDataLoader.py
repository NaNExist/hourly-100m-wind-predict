import xarray as xr
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
import json
from _Config_ import Config, DatasetConfig
import time

cfg = Config()
dataset_cfg = DatasetConfig()
variables = {
    "u100": "100m_u_component_of_wind.nc",
    "v100": "100m_v_component_of_wind.nc",
    "u10": "10m_u_component_of_wind.nc",
    "v10": "10m_v_component_of_wind.nc",
    "d2m": "2m_dewpoint_temperature.nc",
    "t2m": "2m_temperature.nc",
    "msl": "mean_sea_level_pressure.nc",
    "tp": "total_precipitation.nc",
    "blh" : "boundary_layer_height.nc"
}
_cache_dir = "cache_data"


def _compute_mean_std_gpu(data: np.ndarray, device: str, chunk_size: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute global mean/std in GPU chunks to limit peak memory."""
    T, H, W, C = data.shape
    mean = torch.zeros(C, dtype=torch.float64, device=device)
    m2 = torch.zeros(C, dtype=torch.float64, device=device)
    count = torch.zeros(1, dtype=torch.float64, device=device)

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        chunk = torch.from_numpy(data[start:end]).to(device=device, dtype=torch.float64, non_blocking=True)
        x = chunk.view(-1, C)
        n = x.shape[0]
        if n == 0:
            continue
        batch_mean = x.mean(dim=0)
        if count.item() == 0:
            mean = batch_mean
            m2 = ((x - batch_mean) ** 2).sum(dim=0)
            count += n
        else:
            delta = batch_mean - mean
            total_count = count + n
            mean = mean + delta * (n / total_count)
            m2 = m2 + ((x - batch_mean) ** 2).sum(dim=0) + (delta ** 2) * (count * n / total_count)
            count = total_count

    var = m2 / max(count.item(), 1.0)
    std = torch.sqrt(var.clamp_min(1e-12))
    return mean, std


def _compute_tp_log_stats_gpu(data: np.ndarray, device: str, chunk_size: int = 2048) -> tuple[float, float] | tuple[None, None]:
    """Compute log1p precipitation stats for positive values in GPU chunks."""
    T, H, W, C = data.shape
    c_tp = 4
    count = 0
    mean = 0.0
    m2 = 0.0
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        tp_chunk = torch.from_numpy(data[start:end, :, :, c_tp]).to(device=device, dtype=torch.float64, non_blocking=True)
        mask = tp_chunk > 0.0
        if not mask.any():
            continue
        vals = torch.log1p(tp_chunk[mask])
        n = vals.numel()
        batch_mean = vals.mean().item()
        batch_var = vals.var(unbiased=False).item()
        if count == 0:
            mean = batch_mean
            m2 = batch_var * n
            count = n
        else:
            delta = batch_mean - mean
            total = count + n
            mean = mean + delta * (n / total)
            m2 = m2 + batch_var * n + delta * delta * (count * n / total)
            count = total

    if count == 0:
        return None, None
    var = m2 / max(count, 1)
    std = float(np.sqrt(max(var, 1e-12)))
    return float(mean), std


def _normalize_inplace_gpu(data: np.ndarray, mean: np.ndarray, std: np.ndarray, device: str, chunk_size: int = 2048) -> None:
    """Normalize data in GPU chunks and write back to the numpy array."""
    T, H, W, C = data.shape
    mean_t = torch.from_numpy(mean).to(device=device, dtype=torch.float64, non_blocking=True)
    std_t = torch.from_numpy(std).to(device=device, dtype=torch.float64, non_blocking=True)
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        chunk = torch.from_numpy(data[start:end]).to(device=device, dtype=torch.float64, non_blocking=True)
        chunk = chunk.sub_(mean_t).div_(std_t)
        data[start:end] = chunk.cpu().numpy().astype(np.float32)


def _compute_mean_std_cpu(data: np.ndarray, chunk_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Compute global mean/std in CPU chunks."""
    T, H, W, C = data.shape
    mean = np.zeros(C, dtype=np.float64)
    m2 = np.zeros(C, dtype=np.float64)
    count = 0
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        x = data[start:end].reshape(-1, C)
        n = x.shape[0]
        if n == 0:
            continue
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        if count == 0:
            mean = batch_mean
            m2 = batch_var * n
            count = n
        else:
            delta = batch_mean - mean
            total = count + n
            mean = mean + delta * (n / total)
            m2 = m2 + batch_var * n + (delta ** 2) * (count * n / total)
            count = total
    var = m2 / max(count, 1)
    std = np.sqrt(np.maximum(var, 1e-12))
    return mean, std


def _compute_tp_log_stats_cpu(data: np.ndarray, chunk_size: int = 128) -> tuple[float, float] | tuple[None, None]:
    """Compute log1p precipitation stats for positive values in CPU chunks."""
    T, H, W, C = data.shape
    c_tp = 4
    count = 0
    mean = 0.0
    m2 = 0.0
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        tp_chunk = data[start:end, :, :, c_tp]
        mask = tp_chunk > 0.0
        if not np.any(mask):
            continue
        vals = np.log1p(tp_chunk[mask]).astype(np.float64)
        n = vals.size
        batch_mean = vals.mean()
        batch_var = vals.var()
        if count == 0:
            mean = float(batch_mean)
            m2 = float(batch_var * n)
            count = n
        else:
            delta = float(batch_mean - mean)
            total = count + n
            mean = mean + delta * (n / total)
            m2 = m2 + float(batch_var * n) + delta * delta * (count * n / total)
            count = total
    if count == 0:
        return None, None
    var = m2 / max(count, 1)
    std = float(np.sqrt(max(var, 1e-12)))
    return float(mean), std


def _normalize_inplace_cpu(data: np.ndarray, mean: np.ndarray, std: np.ndarray, chunk_size: int = 128) -> None:
    """Normalize data in CPU chunks."""
    T, H, W, C = data.shape
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        data[start:end] = (data[start:end] - mean) / std


def load_era5_hour_years(year_list: list[int], mean=None, std=None, root_dir="dataset_hourly"):
    tmp_file = None
    meta_years = []
    year_nt = []
    year_times = []
    for year in year_list:
        base_dir = os.path.join(root_dir, str(year))
        if not os.path.exists(base_dir):
            continue
        try:
            ds_u100 = xr.open_dataset(os.path.join(base_dir, variables["u100"]))
        except FileNotFoundError:
            continue
        try:
            n_time = ds_u100["u100"].shape[0]
        except Exception:
            n_time = ds_u100["u100"].shape[0]
        times_arr = ds_u100["valid_time"].values
        meta_years.append(year)
        year_nt.append(int(n_time))
        year_times.append(times_arr)
        try:
            ds_u100.close()
        except Exception:
            pass

    if len(meta_years) == 0:
        raise FileNotFoundError(f"No available ERA5 hourly data found under {root_dir} for years: {year_list}")
    else:
        T_total = sum(year_nt)
        first_dir = os.path.join(root_dir, str(meta_years[0]))
        ds0 = xr.open_dataset(os.path.join(first_dir, variables["u100"]))
        u100_sample = ds0["u100"]
        H = u100_sample.shape[1]
        W = u100_sample.shape[2]
        try:
            ds0.close()
        except Exception:
            pass
        C_dyn = len([k for k in variables.keys()])
        anor = xr.open_dataset("dataset/static/angle_of_sub_gridscale_orography_stream-oper_daily-mean.nc")["anor"].values
        isor = xr.open_dataset("dataset/static/anisotropy_of_sub_gridscale_orography_0_daily-mean.nc")["isor"].values
        z = xr.open_dataset("dataset/static/geopotential_0_daily-mean.nc")["z"].values
        slor = xr.open_dataset("dataset/static/slope_of_sub_gridscale_orography_0_daily-mean.nc")["slor"].values
        sdfor = xr.open_dataset("dataset/static/standard_deviation_of_filtered_subgrid_orography_0_daily-mean.nc")["sdfor"].values
        sdor = xr.open_dataset("dataset/static/standard_deviation_of_orography_0_daily-mean.nc")["sdor"].values
        orography = np.stack([anor, isor, z, slor, sdfor, sdor], axis=-1).astype(np.float64)
        C_static = orography.shape[-1]

        os.makedirs(_cache_dir, exist_ok=True)
        tmp_file = os.path.join(_cache_dir, f"tmp_data_{meta_years[0]}_{meta_years[-1]}.dat")
        data_mm = np.memmap(tmp_file, dtype=np.float64, mode='w+', shape=(T_total, H, W, C_dyn + C_static))
        times = np.empty(T_total, dtype=year_times[0].dtype)

        t0 = 0
        oro_hw = orography[0]
        for yr, nt, t_arr in zip(meta_years, year_nt, year_times):
            base_dir = os.path.join(root_dir, str(yr))
            try:
                ds_u100 = xr.open_dataset(os.path.join(base_dir, variables["u100"]))
                ds_v100 = xr.open_dataset(os.path.join(base_dir, variables["v100"]))
                ds_msl = xr.open_dataset(os.path.join(base_dir, variables["msl"]))
                ds_blh = xr.open_dataset(os.path.join(base_dir, variables["blh"]))
                ds_tp = xr.open_dataset(os.path.join(base_dir, variables["tp"]))
                ds_t2m = xr.open_dataset(os.path.join(base_dir, variables["t2m"]))
                ds_d2m = xr.open_dataset(os.path.join(base_dir, variables["d2m"]))
                ds_u10 = xr.open_dataset(os.path.join(base_dir, variables["u10"]))
                ds_v10 = xr.open_dataset(os.path.join(base_dir, variables["v10"]))
            except FileNotFoundError:
                t0 += nt
                continue

            u100 = ds_u100["u100"].values
            v100 = ds_v100["v100"].values
            msl = ds_msl["msl"].values
            blh = ds_blh["blh"].values
            tp = ds_tp["tp"].values
            t2m = ds_t2m["t2m"].values
            d2m = ds_d2m["d2m"].values
            u10 = ds_u10["u10"].values
            v10 = ds_v10["v10"].values

            arr = np.stack([u100, v100, msl, blh, tp, t2m, d2m, u10, v10], axis=-1).astype(np.float64)
            t1 = t0 + arr.shape[0]
            data_mm[t0:t1, :, :, :C_dyn] = arr
            data_mm[t0:t1, :, :, C_dyn:] = oro_hw
            times[t0:t1] = t_arr
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {yr} data written to memmap, shape: {arr.shape}")
            del arr
            del u100, v100, msl, blh, tp, t2m, d2m, u10, v10
            try:
                ds_u100.close(); ds_v100.close(); ds_msl.close(); ds_blh.close(); ds_tp.close(); ds_t2m.close(); ds_d2m.close(); ds_u10.close(); ds_v10.close()
            except Exception:
                pass
            import gc
            gc.collect()
            t0 = t1

        data = data_mm

    tp_log_mean = None
    tp_log_std = None
    flag_mean = mean is None
    flag_std = std is None

    try:
        if flag_mean or flag_std:
            mean_t, std_t = _compute_mean_std_gpu(data, cfg.device)
            if flag_mean:
                mean = mean_t.cpu().numpy()
            if flag_std:
                std = std_t.cpu().numpy()

        if flag_mean and flag_std:
            tp_log_mean, tp_log_std = _compute_tp_log_stats_gpu(data, cfg.device)
            if tp_log_mean is not None and tp_log_std is not None:
                assert mean is not None and std is not None
                mean = mean.copy()
                std = std.copy()
                mean[4] = tp_log_mean
                std[4] = tp_log_std

        assert mean is not None and std is not None
        _normalize_inplace_gpu(data, mean, std, cfg.device)
        data = data.astype(np.float32)
    except Exception as e:
        print(f"CUDA not available or failed, using numpy for normalization. Error: \n{e}")

        if flag_mean or flag_std:
            mean_cpu, std_cpu = _compute_mean_std_cpu(data)
            if flag_mean:
                mean = mean_cpu
            if flag_std:
                std = std_cpu

        if flag_mean and flag_std:
            tp_log_mean, tp_log_std = _compute_tp_log_stats_cpu(data)
            if tp_log_mean is not None and tp_log_std is not None:
                assert mean is not None and std is not None
                mean = mean.copy()
                std = std.copy()
                mean[4] = tp_log_mean
                std[4] = tp_log_std

        assert mean is not None and std is not None
        _normalize_inplace_cpu(data, mean, std)
        data = data.astype(np.float32)

    if tmp_file is not None:
        try:
            if isinstance(locals().get('data_mm', None), np.memmap):
                locals()['data_mm'].flush()
        except Exception:
            pass
        try:
            os.remove(tmp_file)
        except Exception:
            pass

    return data, times, mean, std

class ERA5HourDataset(Dataset):
    """ERA5 hourly dataset with cache support."""

    def __init__(self, year_list, mean=None, std=None, cfg: Config | None = None, split=None):
        self.cfg = cfg
        if self.cfg is None:
            raise ValueError("cfg must not be None for ERA5HourDataset; provide Config instance.")
        if split is None:
            self.split = 'train' if (mean is None and std is None) else 'val'
        else:
            self.split = split

        self._cache_dir = 'cache_data'
        start_year = year_list[0]
        end_year = year_list[-1]
        self._cache_base = f"{self.split}_{start_year}_{end_year}"
        self._cache_npz = os.path.join(self._cache_dir, self._cache_base + '.npz')
        self._cache_meta = os.path.join(self._cache_dir, self._cache_base + '.meta.json')

        loaded_from_cache = False
        if os.path.exists(self._cache_npz) and os.path.exists(self._cache_meta):
            try:
                with open(self._cache_meta, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                base_valid = meta.get('year_list') == year_list and meta.get('channels') is not None
                if base_valid:
                    npz = np.load(self._cache_npz)
                    self.data = npz['data']
                    self.times = npz['times']
                    self.mean = npz['mean']
                    self.std = npz['std']
                    loaded_from_cache = True
                    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Loaded cache from {self._cache_base}.")
            except Exception as e:
                print(f"[CACHE] Failed to load cache {self._cache_base}: {e}. Rebuilding...")

        if not loaded_from_cache:
            self.data, self.times, self.mean, self.std = load_era5_hour_years(year_list, mean, std)
            try:
                os.makedirs(self._cache_dir, exist_ok=True)
                np.savez(self._cache_npz, data=self.data, times=self.times, mean=self.mean, std=self.std)
                meta = {
                    'split': self.split,
                    'year_list': year_list,
                    'channels': int(self.data.shape[-1]),
                    'T_in': getattr(self.cfg, 'T_in', None),
                    'H_out': getattr(self.cfg, 'H_out', None),
                }
                with open(self._cache_meta, 'w', encoding='utf-8') as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[CACHE] Failed to save cache {self._cache_base}: {e}")

        self.T = self.data.shape[0]
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ERA5HourDataset ({self.split}): Loaded {self.T} time steps from years {year_list[0]}-{year_list[-1]}.")
        import gc
        gc.collect()

    def __len__(self):
        return self.T - self.cfg.T_in - self.cfg.H_out + 1  # type: ignore[attr-defined]

    def __getitem__(self, idx: int):
        x = self.data[idx: idx + self.cfg.T_in]  # type: ignore[attr-defined]
        y_full = self.data[idx + self.cfg.T_in: idx + self.cfg.T_in + self.cfg.H_out]  # type: ignore[attr-defined]
        y = y_full[..., :2]
        x = torch.from_numpy(x).float()
        y = torch.from_numpy(y).float()
        return x, y

    def set_train(self):
        self.cfg.train_mean = self.mean  # type: ignore[attr-defined]
        self.cfg.train_std = self.std    # type: ignore[attr-defined]
        if not os.path.exists("cache_data/mean_std.npy"):
            if not os.path.exists("cache_data"):
                os.makedirs("cache_data")
            np.save("cache_data/mean_std.npy", np.array([self.mean, self.std]))

def make_train_dataloader(cfg, year_list):
    ds = ERA5HourDataset(year_list, cfg=cfg, split='train')
    ds.set_train()
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0, pin_memory=True)

def make_val_dataloader(cfg, year_list):
    ds = ERA5HourDataset(year_list, cfg.train_mean, cfg.train_std, cfg, split='val')
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0, pin_memory=True)

def make_test_dataloader(cfg, year_list):
    ds = ERA5HourDataset(year_list, cfg.train_mean, cfg.train_std, cfg, split='test')
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0, pin_memory=True)

def get_dataloader(cfg, enable_test=False):
    train_years = list(range(dataset_cfg.train_start_year, dataset_cfg.train_end_year + 1))
    val_years = list(range(dataset_cfg.val_start_year, dataset_cfg.val_end_year + 1))
    test_years = list(range(dataset_cfg.test_start_year, dataset_cfg.test_end_year + 1))
    return make_train_dataloader(cfg, train_years), make_val_dataloader(cfg, val_years), make_test_dataloader(cfg, test_years) if enable_test else None

if __name__ == "__main__":
    load_era5_hour_years([2000])
