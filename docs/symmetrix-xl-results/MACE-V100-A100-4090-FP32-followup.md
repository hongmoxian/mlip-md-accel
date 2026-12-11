# MACE 两体系跨 GPU 补测

<!-- archived-fp32-snapshot -->
本页保存首轮 FP32 补测时的记录。后续 JET 修复实测、两张 4090 的显存与同卡倍率均已纳入[最新跨平台总表](BENCHMARK_MEMO.md)。

新增并通过校验的 FP32 运动 NVE 配置为 4/8。水为 H₂O 5,184 原子，钛酸锶为 SrTiO₃ 5,000 原子。完整步耗时单位 ms/步。

| GPU | 卡数 | 体系 | 模型 | 精度 | 普通 MACE | JET | 标准 XL | XL + mlip-md-accel | 本地 edgewarp8 | XL / 组合 |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| V100-SXM2 | 4 | H₂O | OFF23 medium | FP32 | 182.93 | 84.20 | 15.07 | 12.86 | — | 1.17× |
| V100-SXM2 | 4 | H₂O | OFF23 medium | FP64 | 336.13 | — | 28.79 | 18.70 | 17.77 | 1.54× |
| V100-SXM2 | 4 | H₂O | MP-0 small | FP64 | 167.27 | — | 32.33 | 17.87 | — | 1.81× |
| V100-SXM2 | 4 | SrTiO₃ | OMAT-0 medium | FP32 | 226.90 | 91.22 | 18.02 | 16.07 | — | 1.12× |
| V100-SXM2 | 4 | SrTiO₃ | OMAT-0 medium | FP64 | 417.88 | — | 34.28 | 25.13 | 23.67 | 1.36× |
| V100-SXM2 | 4 | SrTiO₃ | MP-0 small | FP64 | 142.75 | — | 25.53 | 14.04 | — | 1.82× |
| V100-SXM2 | 8 | H₂O | OFF23 medium | FP32 | 97.25 | 45.93 | 11.82 | 13.27 | — | 0.89× |
| V100-SXM2 | 8 | H₂O | OFF23 medium | FP64 | 173.29 | — | 18.22 | 14.80 | 14.03 | 1.23× |
| V100-SXM2 | 8 | H₂O | MP-0 small | FP64 | 89.03 | — | 20.32 | 14.61 | — | 1.39× |
| V100-SXM2 | 8 | SrTiO₃ | OMAT-0 medium | FP32 | 120.52 | 49.13 | 12.97 | 15.65 | — | 0.83× |
| V100-SXM2 | 8 | SrTiO₃ | OMAT-0 medium | FP64 | 211.55 | — | 20.35 | 18.94 | 18.07 | 1.07× |
| V100-SXM2 | 8 | SrTiO₃ | MP-0 small | FP64 | 76.93 | — | 16.19 | 12.97 | — | 1.25× |
| A100 | 1 | H₂O | OFF23 medium | FP32 | 72.40 | — | 16.37 | 15.31 | — | 1.07× |
| A100 | 1 | H₂O | OFF23 medium | FP64 | 120.06 | — | 52.92 | 40.54 | — | 1.31× |
| A100 | 1 | H₂O | MP-0 small | FP64 | 117.45 | — | 50.37 | 31.84 | — | 1.58× |
| A100 | 1 | SrTiO₃ | OMAT-0 medium | FP32 | 101.42 | — | 19.18 | 17.59 | — | 1.09× |
| A100 | 1 | SrTiO₃ | OMAT-0 medium | FP64 | 224.84 | — | 64.11 | 50.30 | — | 1.27× |
| A100 | 1 | SrTiO₃ | MP-0 small | FP64 | 106.87 | — | 40.09 | 22.86 | — | 1.75× |
| RTX 4090 | 1 | H₂O | OFF23 medium | FP32 | 78.30 | — | 12.15 | 14.52 | — | 0.84× |
| RTX 4090 | 1 | H₂O | OFF23 medium | FP64 | 367.43 | — | 99.96 | 87.24 | — | 1.15× |
| RTX 4090 | 1 | H₂O | MP-0 small | FP64 | 351.86 | — | 84.71 | 55.32 | — | 1.53× |
| RTX 4090 | 1 | SrTiO₃ | OMAT-0 medium | FP32 | 110.59 | — | 14.03 | 17.47 | — | 0.80× |
| RTX 4090 | 1 | SrTiO₃ | OMAT-0 medium | FP64 | OOM · 24 GB | — | 117.53 | 110.71 | — | 1.06× |
| RTX 4090 | 1 | SrTiO₃ | MP-0 small | FP64 | 329.13 | — | 68.45 | 45.05 | — | 1.52× |

V100 上普通 MACE 使用 e3nn，A100、4090 单卡使用 cuEquivariance。普通 MACE 4090 的 OMAT-0 FP64 在 24 GB 上首步显存不足。V100 FP64 medium 组合采用公开默认 R1，单卡 FP32 组合为先前的 capacity 移植。

## 新增数据及原始日志

- A100 ×1，JET 作业 744172，等待有效计时。
- RTX 4090 ×1，JET 作业 744203，等待有效计时。
- V100-SXM2 ×4，water-medium，e3nn。各独立启动中位数 182.919 / 182.948 ms/步，汇总 182.934 ms/步。作业 165881，首份计时日志 `/home/liujc/liujc/symmetrix-xl/results/fp32-fill/165881/water-medium/gpu4/trial1/lammps.out`。
- V100-SXM2 ×8，water-medium，e3nn。各独立启动中位数 97.091 / 97.415 ms/步，汇总 97.253 ms/步。作业 165881，首份计时日志 `/home/liujc/liujc/symmetrix-xl/results/fp32-fill/165881/water-medium/gpu8/trial1/lammps.out`。
- V100-SXM2 ×4，sto，e3nn。各独立启动中位数 226.898 / 226.895 ms/步，汇总 226.897 ms/步。作业 165881，首份计时日志 `/home/liujc/liujc/symmetrix-xl/results/fp32-fill/165881/sto/gpu4/trial1/lammps.out`。
- V100-SXM2 ×8，sto，e3nn。各独立启动中位数 120.297 / 120.751 ms/步，汇总 120.524 ms/步。作业 165881，首份计时日志 `/home/liujc/liujc/symmetrix-xl/results/fp32-fill/165881/sto/gpu8/trial1/lammps.out`。

V100 每轮预热 16 步后测 3×64 步，重复两轮，皮层 1.0 Å。A100、4090 使用 100 步预热加 300 步计时，三轮独立启动，皮层 0.5 Å。各自复用该平台历史坐标、权重、0.5 fs 步长和逐步能量、力、压力采样。跨 GPU 的卡数、普通 MACE 后端及皮层存在差异。

[跨平台完整工作簿](MACE-V100-A100-4090-FP32-followup.xlsx)
