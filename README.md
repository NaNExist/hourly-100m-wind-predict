# Hourly 100m Wind Prediction

[中文文档](README_ZH.md)

## Description

This repository contains PyTorch code for hourly 100-meter wind component forecasting with ERA5 reanalysis data. The main model, `WindTransformer`, combines a hierarchical spatial encoder, local window attention, rotary temporal attention, a learned-query decoder, and a convolutional upsampling head.

The default task uses 24 hours of meteorological fields to predict the next hour of `u100` and `v100` on an 81 x 161 grid.

## Key Features

- **Hybrid architecture**: Combines a hierarchical vision-style encoder with temporal transformer modules.
- **Multi-variable input**: Uses 15 ERA5 variables, including wind components, near-surface meteorology, precipitation, boundary-layer height, and terrain features.
- **Hourly forecasting**: Uses a configurable input window, with the default set to 24 hours for one-hour-ahead prediction.
- **GPU-oriented training**: Supports mixed precision training, checkpointing, gradient clipping, and cached preprocessing.
- **Hyperparameter search**: Includes Optuna-based search and retraining from the best trial.

## Model Architecture

### WindTransformer Components

1. **Hierarchical spatial encoder**
   - CNN downsampling stages with local self-attention blocks.
   - Window-based attention for spatial pattern extraction.
   - Configurable encoder dimensions, window sizes, and block counts.

2. **Spatial-temporal fusion**
   - Adds 2D sinusoidal spatial position embeddings with learnable bias.
   - Applies local spatial attention before temporal encoding.

3. **Temporal transformer**
   - Rotary-position self-attention over the time axis.
   - Processes each spatial token's time series independently.

4. **Learned-query decoder and upsampling head**
   - Uses learned horizon queries for forecasting.
   - Restores full spatial resolution with convolutional upsampling and skip connections.

5. **Training loss**
   - MSE loss for `u100` and `v100`.
   - Optional wind-speed magnitude loss controlled by `speed_loss_w`.
   - Gradient clipping for training stability.

## Installation

Use Python 3.10 or newer. A CUDA-enabled PyTorch build is recommended for training.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If your CUDA version requires a specific PyTorch wheel, install PyTorch from the official selector first, then install the remaining requirements.

## Dataset

### ERA5 Data Variables

The active hourly pipeline uses the following 15 variables from ERA5 hourly reanalysis:

**Wind components:**

- `u100`: 100m u-component of wind
- `v100`: 100m v-component of wind
- `u10`: 10m u-component of wind
- `v10`: 10m v-component of wind

**Atmospheric variables:**

- `msl`: Mean sea level pressure
- `t2m`: 2m temperature
- `d2m`: 2m dewpoint temperature
- `tp`: Total precipitation
- `blh`: Boundary layer height

**Terrain features:**

- `anor`: Angle of sub-gridscale orography
- `isor`: Anisotropy of sub-gridscale orography
- `z`: Geopotential
- `slor`: Slope of sub-gridscale orography
- `sdfor`: Standard deviation of filtered orography
- `sdor`: Standard deviation of orography

### Data Configuration

Default year split in `_Config_.py`:

- Train: 2000-2020
- Validation: 2021-2023
- Test: 2024

### Data Layout

Place hourly ERA5 files under `dataset_hourly/`:

```
dataset_hourly/
└── 2000/
    ├── 100m_u_component_of_wind.nc
    ├── 100m_v_component_of_wind.nc
    ├── 10m_u_component_of_wind.nc
    ├── 10m_v_component_of_wind.nc
    ├── 2m_temperature.nc
    ├── 2m_dewpoint_temperature.nc
    ├── mean_sea_level_pressure.nc
    ├── total_precipitation.nc
    └── boundary_layer_height.nc
```

Static terrain files are loaded from `dataset/static/`:

```
dataset/static/
├── angle_of_sub_gridscale_orography_stream-oper_daily-mean.nc
├── anisotropy_of_sub_gridscale_orography_0_daily-mean.nc
├── geopotential_0_daily-mean.nc
├── slope_of_sub_gridscale_orography_0_daily-mean.nc
├── standard_deviation_of_filtered_subgrid_orography_0_daily-mean.nc
└── standard_deviation_of_orography_0_daily-mean.nc
```

## Usage

Train with the default configuration:

```bash
python train_skeleton.py
```

The training script writes checkpoints and logs to `save/`.

Validate a checkpoint:

```bash
python validate.py
```

Run Optuna hyperparameter search:

```bash
python search_param.py --n-trials 20
```

Retrain from the best Optuna trial:

```bash
python search_param.py --retrain-from-best save/best_trial.json --retrain-epochs 100
```

## Configuration

Main training and dataset settings are in `_Config_.py`:

```python
@dataclass
class Config:
    H: int = 81        # latitude grid size
    W: int = 161       # longitude grid size
    C: int = 15        # input channels
    T_in: int = 24     # input time steps in hours
    H_out: int = 1     # forecast horizon in hours
    encoder_dims: tuple[int, ...] = (64, 256, 512)  # channels for each spatial encoder stage
    window_sizes: tuple[int, ...] = (7, 7, 7)       # local attention window size for each stage
    blocks_per_stage: tuple[int, ...] = (3, 3, 2)   # number of spatial attention blocks per stage
    d_model: int = 512       # transformer hidden size
    nhead: int = 8           # number of attention heads
    enc_layers: int = 6      # temporal encoder layers
    enc_ff: int = 2048       # temporal encoder feed-forward size
    dec_layers: int = 2      # decoder layers
    dec_ff: int = 2048       # decoder feed-forward size
    dropout: float = 0.1     # dropout rate
    batch_size: int = 16     # training batch size
    epochs: int = 10         # maximum training epochs
    lr: float = 2e-4         # learning rate
    speed_loss_w: float = 0.1  # weight for wind-speed magnitude loss
    weight_decay: float = 6e-3 # AdamW weight decay
    grad_clip: float = 1.0     # gradient clipping norm
    patience: int = 3          # early stopping patience
    amp: bool = True           # automatic mixed precision
    device: str = "cuda:0"     # torch device, e.g. "cuda:0" or "cpu"
    train_mean = None          # training-set normalization mean, set by dataloader
    train_std = None           # training-set normalization std, set by dataloader

@dataclass
class DatasetConfig:
    root_dir: str = "dataset_hourly"  # hourly ERA5 data directory
    train_start_year: int = 2000      # first training year
    train_end_year: int = 2020        # last training year
    val_start_year: int = 2021        # first validation year
    val_end_year: int = 2023          # last validation year
    test_start_year: int = 2024       # first test year
    test_end_year: int = 2024         # last test year
```

Set it to `"cpu"` only for debugging or small shape checks; full training is designed for GPU use.

## Model Performance

The validation script reports:

- **Mean Squared Error (MSE)** for wind components
- **Root Mean Square Error (RMSE)** for wind components
- **Mean Absolute Error (MAE)** and median absolute error
- **Percentage error metrics**: MAPE and median APE
- **Correlation** between predictions and targets
- **SSIM** for spatial-field similarity

## Project Structure

```
.
├── _Config_.py                     # training, model, and dataset configuration
├── Era5HourDataLoader.py           # hourly ERA5 data loading, normalization, and cache pipeline
├── model_timeseries_transformer.py  # WindTransformer model architecture
├── train_skeleton.py               # training entry point with AMP, checkpointing, and early stopping
├── validate.py                     # test-set evaluation script and metric reporting
├── search_param.py                 # Optuna hyperparameter search and retraining helper
├── requirements.txt                # Python dependencies
├── Makefile                        # convenience commands
└── LICENSE                         # GPL-3.0 license text
```

`Era5HourDataLoader.py` is the active hourly ERA5 data pipeline.

## Outputs

Training creates:

- `save/last.ckpt`
- `save/best_model.pt`
- `save/train_log.csv`

Validation creates:

- `save/result.txt`
- `save/mse_per_grid.npy`

Dataset preprocessing creates cache files under `cache_data/`.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{hourly_100m_wind_predict,
  title={Hourly 100m Wind Prediction with Transformers},
  author={NaNExist},
  year={2025},
  url={https://github.com/NaNExist/hourly-100m-wind-predict}
}
```

## License

This project is available for academic and research purposes. See `LICENSE` for the full GPL-3.0 license text.

## Acknowledgments

- ERA5 reanalysis data provided by ECMWF
- PyTorch framework for deep learning implementation
- Optuna for hyperparameter optimization
