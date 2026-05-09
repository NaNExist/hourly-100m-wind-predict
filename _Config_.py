from dataclasses import dataclass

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
