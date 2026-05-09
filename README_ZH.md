# 逐小时 100m 风场预测

[English Documentation](README.md)

## 项目描述

本仓库包含基于 PyTorch 的 ERA5 逐小时 100 米风分量预测代码。核心模型 `WindTransformer` 结合了分层空间编码器、局部窗口注意力、旋转位置时间注意力、可学习查询解码器和卷积上采样输出头。

默认任务使用过去 24 小时的气象场，预测下一小时 81 x 161 网格上的 `u100` 和 `v100`。

## 主要特点

- **混合架构**：结合分层视觉风格编码器和时间 Transformer 模块。
- **多变量输入**：使用 15 个 ERA5 变量，包括风分量、近地面气象变量、降水、边界层高度和地形特征。
- **逐小时预测**：输入窗口可配置，默认使用过去 24 小时预测未来 1 小时。
- **面向 GPU 的训练流程**：支持混合精度训练、检查点、梯度裁剪和缓存预处理。
- **超参数搜索**：包含基于 Optuna 的搜索，以及从最佳 trial 重新训练的入口。

## 模型架构

### WindTransformer 组件

1. **分层空间编码器**
   - 使用 CNN 下采样阶段和局部自注意力块。
   - 使用窗口注意力提取空间模式。
   - 支持配置编码器维度、窗口大小和各阶段 block 数。

2. **空间-时间融合**
   - 加入二维正弦余弦空间位置编码和可学习偏置。
   - 在时间编码前执行局部空间注意力。

3. **时间 Transformer**
   - 沿时间轴使用旋转位置自注意力。
   - 对每个空间 token 的时间序列独立建模。

4. **可学习查询解码器和上采样头**
   - 使用可学习的预测时长 query 进行预测。
   - 使用卷积上采样和 skip connection 恢复到原始空间分辨率。

5. **训练损失**
   - 对 `u100` 和 `v100` 使用 MSE 损失。
   - 可通过 `speed_loss_w` 控制风速模长损失。
   - 使用梯度裁剪提升训练稳定性。

## 安装

建议使用 Python 3.10 或更新版本。训练建议使用支持 CUDA 的 PyTorch。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果 CUDA 环境需要特定 PyTorch 版本，请先按 PyTorch 官方安装方式安装对应 wheel，再安装其余依赖。

## 数据集

### ERA5 数据变量

模型使用来自 ERA5 逐小时再分析的以下 15 个变量：

**风分量：**

- `u100`：100 米 u 风分量
- `v100`：100 米 v 风分量
- `u10`：10 米 u 风分量
- `v10`：10 米 v 风分量

**大气变量：**

- `msl`：平均海平面气压
- `t2m`：2 米温度
- `d2m`：2 米露点温度
- `tp`：总降水量
- `blh`：边界层高度

**地形特征：**

- `anor`：次网格尺度地形角度
- `isor`：次网格尺度地形各向异性
- `z`：位势
- `slor`：次网格尺度地形坡度
- `sdfor`：过滤地形的标准偏差
- `sdor`：地形标准偏差

### 数据配置

`_Config_.py` 中的默认年份划分：

- 训练集：2000-2020
- 验证集：2021-2023
- 测试集：2024

### 数据目录

将逐小时 ERA5 文件放在 `dataset_hourly/`：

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

静态地形文件从 `dataset/static/` 读取：

```
dataset/static/
├── angle_of_sub_gridscale_orography_stream-oper_daily-mean.nc
├── anisotropy_of_sub_gridscale_orography_0_daily-mean.nc
├── geopotential_0_daily-mean.nc
├── slope_of_sub_gridscale_orography_0_daily-mean.nc
├── standard_deviation_of_filtered_subgrid_orography_0_daily-mean.nc
└── standard_deviation_of_orography_0_daily-mean.nc
```

## 使用

使用默认配置训练：

```bash
python train_skeleton.py
```

训练脚本会把检查点和日志写入 `save/`。

验证检查点：

```bash
python validate.py
```

运行 Optuna 超参数搜索：

```bash
python search_param.py --n-trials 20
```

使用最佳 Optuna trial 重新训练：

```bash
python search_param.py --retrain-from-best save/best_trial.json --retrain-epochs 100
```

## 配置

主要训练和数据集配置在 `_Config_.py`：

```python
@dataclass
class Config:
    H: int = 81        # 纬度网格大小
    W: int = 161       # 经度网格大小
    C: int = 15        # 输入通道数
    T_in: int = 24     # 输入时间步数，单位为小时
    H_out: int = 1     # 预测时长，单位为小时
    encoder_dims: tuple[int, ...] = (64, 256, 512)  # 空间编码器各阶段通道数
    window_sizes: tuple[int, ...] = (7, 7, 7)       # 各阶段局部注意力窗口大小
    blocks_per_stage: tuple[int, ...] = (3, 3, 2)   # 各阶段空间注意力块数量
    d_model: int = 512       # Transformer 隐藏层维度
    nhead: int = 8           # 注意力头数
    enc_layers: int = 6      # 时间编码器层数
    enc_ff: int = 2048       # 时间编码器前馈层维度
    dec_layers: int = 2      # 解码器层数
    dec_ff: int = 2048       # 解码器前馈层维度
    dropout: float = 0.1     # dropout 比例
    batch_size: int = 16     # 训练 batch size
    epochs: int = 10         # 最大训练轮数
    lr: float = 2e-4         # 学习率
    speed_loss_w: float = 0.1  # 风速模长损失权重
    weight_decay: float = 6e-3 # AdamW 权重衰减
    grad_clip: float = 1.0     # 梯度裁剪范数
    patience: int = 3          # 早停 patience
    amp: bool = True           # 自动混合精度
    device: str = "cuda:0"     # 运行设备，例如 "cuda:0" 或 "cpu"
    train_mean = None          # 训练集归一化均值，由 dataloader 写入
    train_std = None           # 训练集归一化标准差，由 dataloader 写入

@dataclass
class DatasetConfig:
    root_dir: str = "dataset_hourly"  # 逐小时 ERA5 数据目录
    train_start_year: int = 2000      # 训练集起始年份
    train_end_year: int = 2020        # 训练集结束年份
    val_start_year: int = 2021        # 验证集起始年份
    val_end_year: int = 2023          # 验证集结束年份
    test_start_year: int = 2024       # 测试集起始年份
    test_end_year: int = 2024         # 测试集结束年份
```

`"cpu"` 适合调试或小规模形状检查；完整训练建议使用 GPU。

## 模型性能

验证脚本会输出：

- **均方误差（MSE）**：用于风分量
- **均方根误差（RMSE）**：用于风分量
- **平均绝对误差（MAE）** 和中位绝对误差
- **百分比误差指标**：MAPE 和 Median APE
- **相关系数**：衡量预测值与真实值相关性
- **SSIM**：衡量空间场相似性

## 项目结构

```
.
├── _Config_.py                     # 训练、模型和数据集配置
├── Era5HourDataLoader.py           # 逐小时 ERA5 数据加载、归一化和缓存流程
├── model_timeseries_transformer.py  # WindTransformer 模型架构
├── train_skeleton.py               # 训练入口，支持 AMP、检查点和早停
├── validate.py                     # 测试集评估脚本和指标输出
├── search_param.py                 # Optuna 超参数搜索和复训练入口
├── requirements.txt                # Python 依赖
├── Makefile                        # 常用命令
└── LICENSE                         # GPL-3.0 许可证文本
```

`Era5HourDataLoader.py` 是当前使用的逐小时 ERA5 数据管线。

## 输出

训练会生成：

- `save/last.ckpt`
- `save/best_model.pt`
- `save/train_log.csv`

验证会生成：

- `save/result.txt`
- `save/mse_per_grid.npy`

数据预处理缓存会写入 `cache_data/`。

## 引用

如果您在研究中使用此代码，请引用：

```bibtex
@software{hourly_100m_wind_predict,
  title={Hourly 100m Wind Prediction with Transformers},
  author={NaNExist},
  year={2025},
  url={https://github.com/NaNExist/hourly-100m-wind-predict}
}
```

## 许可证

本项目可用于学术和研究用途。完整 GPL-3.0 许可证文本见 `LICENSE`。

## 致谢

- ECMWF 提供的 ERA5 再分析数据
- PyTorch 深度学习框架
- Optuna 超参数优化工具
