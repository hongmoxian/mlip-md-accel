# V100、RTX 4090 与 A100 的 LAMMPS 完整步耗时

## 2026-12-09 V100 同节点复测：OMAT-0 medium FP32 的 R0 与 R1 叠加优化

体系为 5,000 原子 SrTiO₃，使用 MACE-OMAT-0 medium、FP32 和 Symmetrix-XL v0.2.0。表内是完整 LAMMPS NVE 步耗时，单位为 ms/步。倍率为参考耗时除以新组合耗时。

| GPU | 标准 XL | 原组合 + edgewarp8 | 新组合 | 标准 XL / 新组合 | 原组合 / 新组合 | 新组合快于原组合 |
|---|---:|---:|---:|---:|---:|---:|
| V100-SXM2 ×4 | 18.009 | 16.168 | 15.537 | 1.159× | 1.041× | 6/6 轮 |
| V100-SXM2 ×8 | 12.999 | 15.717 | 15.294 | 0.850× | 1.028× | 6/6 轮 |

新组合在原 XL + mlip-md-accel + edgewarp8 上加入 R0 多阶单遍、R1 接收端梯度 L2 读取与源端梯度寄存器累加。作业 166216 在同一节点 vn12 完成，每种卡数六轮配对，皮层 1.0 Å。相对原组合，新组合在 4 卡和 8 卡的步耗时分别缩短 3.91% 和 2.69%。8 卡标准 XL 在六轮中均最快。 [测试备忘与分项计时](../work/runs/v100-omat-reg-l2/RESULTS.md) · [逐轮配对](../work/runs/v100-omat-reg-l2/job-166216/paired.csv)

## 2026-12-09 远端作业核对与跨平台总表

[Excel 总表、配对数据与逐窗记录](MACE-V100-A100-4090-edgewarp8.xlsx) · [单卡 edgewarp8 实测](edgewarp-single/RESULTS.md) · [A100 JET 首轮预检日志](fp32-fill/sm80-744172/omat0-sto-static-0/stdout.txt) · [4090 JET 首轮预检日志](fp32-fill/sm89-744203/omat0-sto-static-0/stdout.txt)

表内为运动 NVE 的完整 LAMMPS 步耗时（ms/步），越小越快。H₂O 为 5,184 原子，SrTiO₃ 为 5,000 原子。V100 的普通 MACE 使用 e3nn，JET 关闭 cuEq。A100 和 RTX 4090 的普通 MACE 使用 cuEquivariance（cuEq），修复后的单卡 JET 启用 cuEq 和 CUDA Graph。XL 为 Symmetrix-XL v0.2.0。倍率由同一行未舍入的步耗时计算。

| GPU | 体系 | MACE 模型 | 精度 | 普通 MACE | JET | 普通 / JET | 标准 XL | XL + mlip-md-accel | 组合 + 本地 edgewarp8 | XL / 组合 | XL / 本地 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V100-SXM2 16 GB ×4 | H₂O | OFF23 medium | FP32 | 182.93 | 84.20 | 2.17× | 15.07 | 12.86 | 12.78 | 1.17× | 1.18× |
| V100-SXM2 16 GB ×4 | H₂O | OFF23 medium | FP64 | 336.13 | — | — | 28.79 | 18.70 | 17.77 | 1.54× | 1.62× |
| V100-SXM2 16 GB ×4 | H₂O | MP-0 small | FP64 | 167.27 | — | — | 32.33 | 17.87 | — | 1.81× | — |
| V100-SXM2 16 GB ×4 | SrTiO₃ | OMAT-0 medium | FP32 | 226.90 | 91.22 | 2.49× | 18.02 | 16.07 | 16.12 | 1.12× | 1.12× |
| V100-SXM2 16 GB ×4 | SrTiO₃ | OMAT-0 medium | FP64 | 417.88 | — | — | 34.28 | 25.13 | 23.67 | 1.36× | 1.45× |
| V100-SXM2 16 GB ×4 | SrTiO₃ | MP-0 small | FP64 | 142.75 | — | — | 25.53 | 14.04 | — | 1.82× | — |
| V100-SXM2 16 GB ×8 | H₂O | OFF23 medium | FP32 | 97.25 | 45.93 | 2.12× | 11.82 | 13.27 | 13.36 | 0.89× | 0.88× |
| V100-SXM2 16 GB ×8 | H₂O | OFF23 medium | FP64 | 173.29 | — | — | 18.22 | 14.80 | 14.03 | 1.23× | 1.30× |
| V100-SXM2 16 GB ×8 | H₂O | MP-0 small | FP64 | 89.03 | — | — | 20.32 | 14.61 | — | 1.39× | — |
| V100-SXM2 16 GB ×8 | SrTiO₃ | OMAT-0 medium | FP32 | 120.52 | 49.13 | 2.45× | 12.97 | 15.65 | 15.62 | 0.83× | 0.83× |
| V100-SXM2 16 GB ×8 | SrTiO₃ | OMAT-0 medium | FP64 | 211.55 | — | — | 20.35 | 18.94 | 18.07 | 1.07× | 1.13× |
| V100-SXM2 16 GB ×8 | SrTiO₃ | MP-0 small | FP64 | 76.93 | — | — | 16.19 | 12.97 | — | 1.25× | — |
| A100 64 GB ×1 | H₂O | OFF23 medium | FP32 | 72.40 | 10.71 | 6.76× | 16.37 | 15.31 | 15.26 | 1.07× | 1.07× |
| A100 64 GB ×1 | H₂O | OFF23 medium | FP64 | 120.06 | — | — | 52.92 | 40.54 | 37.04 | 1.31× | 1.43× |
| A100 64 GB ×1 | H₂O | MP-0 small | FP64 | 117.45 | — | — | 50.37 | 31.84 | — | 1.58× | — |
| A100 64 GB ×1 | SrTiO₃ | OMAT-0 medium | FP32 | 101.42 | 15.27 | 6.64× | 19.18 | 17.59 | 17.05 | 1.09× | 1.12× |
| A100 64 GB ×1 | SrTiO₃ | OMAT-0 medium | FP64 | 224.84 | — | — | 64.11 | 50.30 | 44.22 | 1.27× | 1.45× |
| A100 64 GB ×1 | SrTiO₃ | MP-0 small | FP64 | 106.87 | — | — | 40.09 | 22.86 | — | 1.75× | — |
| RTX 4090 24 GB ×1 | H₂O | OFF23 medium | FP32 | 78.30 | 首轮预检失败 | — | 12.15 | 14.52 | 14.22 | 0.84× | 0.85× |
| RTX 4090 24 GB ×1 | H₂O | OFF23 medium | FP64 | 367.43 | — | — | 99.96 | 87.24 | 78.77 | 1.15× | 1.27× |
| RTX 4090 24 GB ×1 | H₂O | MP-0 small | FP64 | 351.86 | — | — | 84.71 | 55.32 | — | 1.53× | — |
| RTX 4090 24 GB ×1 | SrTiO₃ | OMAT-0 medium | FP32 | 110.59 | 首轮预检失败 | — | 14.03 | 17.47 | 17.15 | 0.80× | 0.82× |
| RTX 4090 24 GB ×1 | SrTiO₃ | OMAT-0 medium | FP64 | OOM | — | — | 117.53 | 110.71 | 99.33 | 1.06× | 1.18× |
| RTX 4090 24 GB ×1 | SrTiO₃ | MP-0 small | FP64 | 329.13 | — | — | 68.45 | 45.05 | — | 1.52× | — |
| RTX 4090 48 GB ×1 | H₂O | OFF23 medium | FP32 | 75.00 | 7.67 | 9.78× | — | — | — | — | — |
| RTX 4090 48 GB ×1 | SrTiO₃ | OMAT-0 medium | FP32 | 105.10 | 11.46 | 9.17× | — | — | — | — | — |

“—”表示该配置缺少正式计时。24 GB 4090 的 JET 首轮预检失败，修复版在 48 GB 4090 上完成计时。OOM 表示该配置显存不足。两个体系的 MP-0 small FP32 均无正式计时。JET 的 MACE 路径只记录 FP32。

V100 的邻居皮层为 1.0 Å，远端单卡为 0.5 Å，步长均为 0.5 fs。V100 4 卡、8 卡均在单个节点上推进一条轨迹。表中各行沿用各自历史设置，旧的固定坐标计时可在工作簿的历史页查阅。

单卡配对测试中，只替换 R1 后，按旧实现耗时 / 本地实现耗时计算，FP64 的水、钛酸锶在 A100 上分别为 1.089×、1.096×，在 4090 上分别为 1.106×、1.114×。单卡 FP32 四组为 0.999–1.017×，V100 FP32 四组为 1.013–1.030×。主表“XL + mlip-md-accel”沿用此前组合批次，衡量 R1 单项改动请使用同批次配对数据。[单卡配对](edgewarp-single/RESULTS.md) · [V100 FP32 配对](v100-r1-fp32/MEMO.md)

首轮记录（12 月 9 日 10:30，北京时间）。A100（744257）和 RTX 4090（744259）的本地 edgewarp8 全部 8 组通过校验，共核对 48 段运动 NVE 正式计时。JET 的 A100（744172）和 RTX 4090（744203）作业均在两个模型的静态预检中出现 cuEq 调用 segmented_polynomial 时的 CUDA Graph 捕获错误，四组均无正式计时。

<!-- jet-recovery:begin -->
### JET 单卡修复复测

两张卡上的两个 FP32 模型共 4/4 组通过复测。单卡 JET 和普通 MACE/cuEq 各独立启动三次，每次预热 100 步、计时 300 步，表中取完整步耗时的中位数。A100 的 cuEq 对照来自同一张 64 GB 卡的历史作业，4090 的 cuEq 与 JET 来自同一张 48 GB 卡的作业。两条路径采用相同的模型、初始条件、0.5 Å 邻居皮层和 0.5 fs 步长。JET 使用带官方补丁的 LAMMPS 22 Jul 2025 update 6，普通 cuEq 使用 LAMMPS 30 Sep 2026。起始构型和第 400 步构型的同坐标力、能量、构型压力均通过检查。[CUDA 错误、修复与关图对照](fp32-fill/JET_CAPTURE.md)。

| GPU | 模型 | JET 路径 | 同卡 cuEq ms/步 | JET ms/步 | 普通 cuEq / JET | 验证 |
|---|---|---|---:|---:|---:|---|
| A100 | OFF23 medium | cuEq + CUDA Graph（修复后） | 72.40 | 10.71 | 6.76× | [744413](fp32-fill/sm80-744413/verified.json) |
| A100 | OMAT-0 medium | cuEq + CUDA Graph（修复后） | 101.42 | 15.27 | 6.64× | [744413](fp32-fill/sm80-744413/verified.json) |
| RTX 4090 | OFF23 medium | cuEq + CUDA Graph（修复后） | 75.00 | 7.67 | 9.78× | [744409](fp32-fill/sm89-744409/verified.json) |
| RTX 4090 | OMAT-0 medium | cuEq + CUDA Graph（修复后） | 105.10 | 11.46 | 9.17× | [744409](fp32-fill/sm89-744409/verified.json) |

<!-- jet-recovery:end -->

## 历史批次备忘

V100-SXM2 4/8 卡新增两个 medium 模型的 FP32 R1 配对实测，工作簿中的“V100 FP32 R1 配对”页列出只更换 R1 对完整步耗时的影响。[实测与校验](v100-r1-fp32/MEMO.md) · [跨平台工作簿](MACE-V100-A100-4090-edgewarp8.xlsx)

12 月 8 日又提交了 A100 和 RTX 4090 单卡的本地 vector edgewarp8 配对补测，涵盖两个 medium 模型的 FP32、FP64。[配对测试与校验](edgewarp-single/MEMO.md) · [含配对结果的总表](MACE-V100-A100-4090-edgewarp8.xlsx)

FP32 运动 NVE 补测覆盖两个 medium 模型。V100-SXM2 的 4 卡和 8 卡均已补入普通 MACE/e3nn，单卡 JET 的校验状态见同一总表。[当前总表](MACE-V100-A100-4090-FP32-followup.md) · [Excel 与逐窗口日志索引](MACE-V100-A100-4090-FP32-followup.xlsx) · [补测备忘](fp32-fill/MEMO.md)

12 月 8 日的总表加入 JET-MLIPs、公开默认 R1 和本地 edgewarp8，涵盖 V100-SXM2 4/8 卡、A100 与 RTX 4090 单卡。下文保留 12 月 7 日的记录。[12 月 8 日历史汇总](MACE-V100-A100-4090-20261208.md) · [Excel 与逐窗口日志索引](MACE-V100-A100-4090-20261208.xlsx)

2026-12-07。

**单位为 ms/步，越小越快。** 最后一列用同一行未经舍入的标准 XL 步耗时除以组合版步耗时，超过 1× 表示组合版更快。基线均为 Symmetrix-XL v0.2.0。组合版采用原定的 mlip-md-accel 配置，皮层扫描和后续 R0/R1 消融实验另行归档。

普通 MACE 一栏按实际计算后端标注。V100 使用 ML-IAP/e3nn，单卡 RTX 4090 和 A100 使用官方 MACE 0.3.16 的 ML-IAP/cuEquivariance（cuEq）。远端 11 个有效值均为三次独立启动的完整 LAMMPS 步耗时中位数，另有一项在 24 GB 卡上首步显存不足。横线表示没有对应计时。

### 跨平台总表

| 体系 | MACE 模型 | 精度 | 普通 MACE（e3nn / cuEq） | 标准 XL | 匹配对照 | XL + mlip-md-accel | 标准 XL / 组合版 |
|---|---|---|---:|---:|---:|---:|---:|
| **V100-SXM2 × 4** | | | | | | | |
| H₂O 5,184 | OFF23 medium | FP32 | 181.47 · e3nn | 13.85 | 12.75 | 11.94 | 1.16× |
| H₂O 5,184 | OFF23 medium | FP64 | 336.23 · e3nn | 30.05 | 21.11 | 19.16 | 1.57× |
| H₂O 5,184 | MP-0 small | FP64 | 167.27 · e3nn | 32.33 | 21.49 | 17.87 | 1.81× |
| SrTiO₃ 5,000 | OMAT-0 medium | FP32 | 224.40 · e3nn | 12.18 | 12.02 | 10.73 | 1.13× |
| SrTiO₃ 5,000 | OMAT-0 medium | FP64 | 417.24 · e3nn | 35.68 | 27.71 | 24.94 | 1.43× |
| SrTiO₃ 5,000 | MP-0 small | FP64 | 142.75 · e3nn | 25.53 | 16.25 | 14.04 | 1.82× |
| **V100-SXM2 × 8** | | | | | | | |
| H₂O 5,184 | OFF23 medium | FP32 | 95.59 · e3nn | 10.99 | 12.96 | 12.75 | 0.86× |
| H₂O 5,184 | OFF23 medium | FP64 | 173.20 · e3nn | 19.52 | 16.73 | 15.38 | 1.27× |
| H₂O 5,184 | MP-0 small | FP64 | 89.03 · e3nn | 20.32 | 16.45 | 14.61 | 1.39× |
| SrTiO₃ 5,000 | OMAT-0 medium | FP32 | 118.27 · e3nn | 10.04 | 13.97 | 12.78 | 0.79× |
| SrTiO₃ 5,000 | OMAT-0 medium | FP64 | 211.52 · e3nn | 21.75 | 21.26 | 19.19 | 1.13× |
| SrTiO₃ 5,000 | MP-0 small | FP64 | 76.93 · e3nn | 16.19 | 14.67 | 12.97 | 1.25× |
| **RTX 4090 × 1** | | | | | | | |
| H₂O 5,184 | OFF23 medium | FP32 | 78.30 · cuEq | 12.15 | — | 14.52† | 0.84×† |
| H₂O 5,184 | OFF23 medium | FP64 | 367.43 · cuEq | 99.96 | 95.33 | 87.24 | 1.15× |
| H₂O 5,184 | MP-0 small | FP64 | 351.86 · cuEq | 84.71 | 80.77 | 55.32 | 1.53× |
| SrTiO₃ 5,000 | OMAT-0 medium | FP32 | 110.59 · cuEq | 14.03 | — | 17.47† | 0.80×† |
| SrTiO₃ 5,000 | OMAT-0 medium | FP64 | OOM（24 GB） · cuEq | 117.53 | 112.83 | 110.71 | 1.06× |
| SrTiO₃ 5,000 | MP-0 small | FP64 | 329.13 · cuEq | 68.45 | 63.81 | 45.05 | 1.52× |
| **A100 64 GB × 1** | | | | | | | |
| H₂O 5,184 | OFF23 medium | FP32 | 72.40 · cuEq | 16.37 | — | 15.31† | 1.07×† |
| H₂O 5,184 | OFF23 medium | FP64 | 120.06 · cuEq | 52.92 | 41.27 | 40.54 | 1.31× |
| H₂O 5,184 | MP-0 small | FP64 | 117.45 · cuEq | 50.37 | 37.73 | 31.84 | 1.58× |
| SrTiO₃ 5,000 | OMAT-0 medium | FP32 | 101.42 · cuEq | 19.18 | — | 17.59† | 1.09×† |
| SrTiO₃ 5,000 | OMAT-0 medium | FP64 | 224.84 · cuEq | 64.11 | 52.29 | 50.30 | 1.27× |
| SrTiO₃ 5,000 | MP-0 small | FP64 | 106.87 · cuEq | 40.09 | 29.31 | 22.86 | 1.75× |

### 测试条件与结果解读

- **固定每组 LAMMPS 参数。** V100 的 FP64 数据来自运动 NVE，时间步 0.5 fs，邻居皮层 1.0 Å，预热 16 步后取三个 64 步窗口的中位数。V100 的 FP32 medium 使用固定坐标和 0.5 Å 皮层，三个独立进程组各预热 5 步、计时 20 步。V100 medium 用 vn12 的 16 GB SXM2，MP-0 small 用 vn19 的 32 GB SXM2。
- **远端单卡协议。** 4090 和 A100 均用运动 NVE、0.5 fs、0.5 Å 皮层，取三个独立进程的中位数。FP64 用 8,192 个样条结点，100 步预热 + 100 步计时。FP32 用 256 个结点，100 步预热 + 300 步计时。比较硬件或精度时需同时考虑这些差异。
- **标准 XL 和匹配对照。** V100 的标准 XL 使用原版 speed 路径，远端标准 XL 使用原版 capacity/direct。匹配对照显式加载上游 R0、R1、M1，用于衡量相同调度下替换模块与几何缓存的增量。最后一列衡量相对标准 XL 的整套收益。例如 A100 单卡的 OFF23 medium FP64，标准 XL / 组合版是 1.31×，匹配对照 / 组合版是 1.02×。
- **† 远端 FP32 的组合版**是历史移植，使用 capacity 和自动 M1。同一行的比值对应这版实现。远端 FP32 的匹配对照、两地 MP-0 small 的 FP32、以及 RTX 5090 均缺少本表口径的计时。
- **FP64 的适用范围。** 四种硬件/卡数组合中，MP-0 small 的标准 XL / 组合版为 1.25–1.82×。两个 medium 模型为 1.06–1.57×。FP32 medium 在 8 卡 V100 和单卡 4090 上均由标准 XL 更快。

### 数据来源

- V100 FP32 e3nn 取作业 164142，三种 XL 路线取同一 vn12 上的作业 164206。[e3nn 计时](fig2b-sxm2/timings.csv) · [三种 XL 路线](fig2b-combo/164206/timings.csv)
- V100 FP64 medium 用作业 164291 的主表，small 用 vn19 经验证的同卡数路线。[medium 原始窗口](fp64-medium/164291/timings.csv) · [MP-0 small 强扩展](scaling/strong-scaling.csv)
- 远端项目为 `gengzi@10.134.0.2:/home/gengzi/symmetrix-xl`。源表 `runs/fp64_models_20261206/results/precision-comparison.csv` 已交叉核对该目录的 `all-routes.csv`、`runs/accel_xl020_20261206/results/steady-summary.csv` 和 `runs/mace_fp32_nve_20261206/results/speeds.csv`。
