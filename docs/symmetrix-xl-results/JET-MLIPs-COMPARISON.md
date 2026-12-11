# JET-MLIPs 与 Symmetrix-XL + mlip-md-accel 的 LAMMPS 速度对照

## 2026-12-09 单卡 FP32 的加速来源与 XL 接入位置

RTX 4090 48 GB 的同卡三轮运动 NVE 给出了两个可区分的执行阶段。下表为各配置三轮 300 步窗口的中位数，单位 ms/步。三条路径在 H₂O 各窗口均重建邻居表 52 次，在 SrTiO₃ 均为 8 次。[普通 MACE/cuEq](fp32-fill/sm89-744409/same-card-cueq.json) · [JET eager](fp32-fill/sm89-744400/summary.json) · [JET 图路径](fp32-fill/sm89-744409/summary.json)

| 配置 | 5,184 原子 H₂O · OFF23 medium | 5,000 原子 SrTiO₃ · OMAT-0 medium |
|---|---:|---:|
| 普通 MACE/cuEq | 75.00 | 105.10 |
| JET 融合卷积、径向表、cuEq，使用 eager 接口 | 25.28 | 29.81 |
| 同一融合模型，使用修复后的图接口 | 7.67 | 11.46 |
| 普通 / eager | 2.97× | 3.53× |
| eager / 图接口 | 3.29× | 2.60× |

第一段包含卷积实现、径向表和 LAMMPS 构建等差异。第二段启用了 CUDA Graph 和 JET 自己的 ML-IAP 数据通路。它复用接收原子的邻居索引、处理单卡周期镜像并更新当步边向量。禁用图会切回上游 eager 接口。要单测 replay，需要在同一套图接口、缓冲区和邻居更新判定下分别直接执行与重放同一个求力阶段。[JET 的 MACE 入口](https://github.com/yanselmo-jk/jet-mlips/blob/3abfa5a75a24e6c8617113e1e6592b5a7a5f8be0/jet_mace/mliap.py#L90-L106) · [公共图执行器](https://github.com/yanselmo-jk/jet-mlips/blob/3abfa5a75a24e6c8617113e1e6592b5a7a5f8be0/jet_mlip/mliap.py#L292-L347)

JET 把径向网络预制为三次 Hermite 表，在一次卷积内完成查表、球谐、张量积和邻居归约，反向用同一插值求导。XL 同样已有径向样条和流式收缩。远端单卡 XL 两份 compact JSON 中的 `compact_radial.num_spline_points` 均为 256，JET 部署参数为 4096。OFF23 用纯距离径向函数。OMAT-0 的导出还含 Agnesi 元素对变换、密度归一化及 ZBL 排斥。这些差异需随权重保留。远端模型目录为 `/home/gengzi/symmetrix-xl/runs/accel_xl020_20261206/models`。[JET 论文 §2.2–2.3](https://arxiv.org/pdf/2611.31865) · [部署命令](../work/runs/fp32-fill/remote/run.py#L78) · [mlip-md-accel 的模型支持](https://github.com/hongmoxian/mlip-md-accel/tree/e5e2b9c67403a1976d7d5bab804d378ce11e1e85)

**融合优先级（待实测）**

1. 按 GPU 选择 R0。单卡历史作业 741682、741683 的 `full` 和 `selective` 沿用同一 R1 和几何刷新，仅替换 R0 模块。4090 24 GB 从自定义 R0 切回 XL R0，水从 14.52 降至 12.13 ms/步，SrTiO₃ 从 17.47 降至 13.89 ms/步。A100 的自定义 R0 更快，分别为 15.31 对 16.83、17.59 对 19.68 ms/步。48 GB 4090 的 XL 路径仍待同卡计时。[工作簿“分批实测”](MACE-V100-A100-4090-edgewarp8.xlsx)
2. 先剖析 A100 单卡 XL 求力。若 GPU 时间线出现明显的内核提交间隙，在同一个 Kokkos/CUDA 执行流上预热并重放稳定的求力子段。固定容量的设备缓冲区承载每一步的新几何。邻居重建时更新索引，指针、容量、布局或输出要求改变时更新或重新捕获。能量和六个构型压力分量仍按原输入每步输出。仓库的 `ase54` 已演示图重放，XL 可在 `compute_node_energies_forces` 内圈定设备计算段，把随后的主机能量归约留在图外。[XL 的单卡求力调用](../native/xl-v0.2.0/pair_symmetrix/pair_symmetrix_mace_kokkos.cpp#L1436) · [ase54 的图重放](../work/medium-edgewarp8-pr/lammps/native_mace_gpu/ase54/pair_ase54.cpp#L185)
3. 若主要耗时落在边内核且显存读写占主导，在占时最高的一层 A/B 测试由当前边向量在内核内计算球谐、消费样条值与导数，只写节点累加值和所需边力。现有 edgewarp8 的反向入口仍接收球谐数组，并已支持部分梯度现场计算。先独立验证一层，再扩展前向、反向和构型压力。使用同卡 FP32、相同外层皮层、步长、初态、采样、输出频率和三轮完整 NVE，同坐标逐分量核对能量、力与应力，覆盖邻居重建前后。[单卡 edgewarp8 实现](../work/runs/edgewarp-single/scripts/edgewarp8-medium.cu.in#L13) · [已有 R0/R1 缓存实验](edge-reuse/MEMO.md)

## 2026-12-08 论文与 V100 测试记录

2026-12-08。两种目标体系来自 Symmetrix-XL 图 2b 的本地扩展。水使用已记录的 OFF23 medium 权重，原图仅标明 OFF23 和 5.0 Å 截断。JET-MLIPs 论文的 OMAT-0 medium 主计时使用另一种材料。下列数字来自论文和已有运行记录。[图 2b 的本地输入和权重](../benchmark/fig2b/README.md) · [JET 论文](https://arxiv.org/pdf/2611.31865)

## JET 论文的 OMAT-0 medium

表 2 的 5,632 原子体系由 64 个 LiPF₆、128 个碳酸乙烯酯（EC）和 256 个碳酸甲乙酯（EMC）组成。下列三行使用一张 H200 NVL、FP32、0.5 fs 的 NVE、无额外 D3。峰值显存指 PyTorch 在整次 LAMMPS 运行中活跃分配的峰值。[表 2，第 23 页](https://arxiv.org/pdf/2611.31865#page=23) · [补充材料 S1.1–S1.3](https://arxiv.org/pdf/2611.31865#page=49)

| OMAT-0 medium 后端 | ms/步 | 峰值显存（GiB） |
|---|---:|---:|
| 上游未加速模型 | 325.1 | 34.5 |
| ML-IAP + cuEquivariance | 64.9 | 19.5 |
| JET 融合内核 + 径向表 | 12.9 | 3.07 |

JET 相对 cuEquivariance 的整条路径加速 **5.0×**，双方改用相同的 JET CUDA Graph / ML-IAP 封装后为 **3.5×**。论文每 10 步输出热力学量，在第 50–500 步的 45 个十步区间取中位数，降低邻居表重建对该指标的影响；cuEq 和 JET 两列各取五次独立运行的中位数。表 2 缺少 OFF23，补充材料 S6 也明确说明论文未测多 GPU。[表 2](https://arxiv.org/pdf/2611.31865#page=23) · [补充材料 S6](https://arxiv.org/pdf/2611.31865#page=68)

## 目标体系的本地 V100-SXM2 实测

耗时单位均为 ms/步。末列为同体系、同精度、同卡数下的标准 XL 耗时除以组合版耗时。FP32 为既有组合配置，FP64 为 12 月 8 日的向量 edgewarp8 组合。JET 在下表八个条件上均缺少同条件计时。[FP32 组合原始数据](fig2b-combo/164206/timings.csv) · [FP32 e3nn 原始数据](fig2b-sxm2/timings.csv) · [FP64 结果及验证](medium-dec8/MEMO.md)

| 体系 | MACE 模型 | 精度 | 卡数 | 普通 MACE（e3nn） | 标准 XL | 匹配对照 | XL + mlip-md-accel | 标准 XL / 组合版 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| H₂O 5,184 | OFF23 medium | FP32 | 4 | 181.47 | 13.85 | 12.75 | 11.94 | 1.16× |
| H₂O 5,184 | OFF23 medium | FP32 | 8 | 95.59 | 10.99 | 12.96 | 12.75 | 0.86× |
| H₂O 5,184 | OFF23 medium | FP64 | 4 | 336.13 | 28.79 | 19.70 | 17.77 | 1.62× |
| H₂O 5,184 | OFF23 medium | FP64 | 8 | 173.29 | 18.22 | 15.65 | 14.03 | 1.30× |
| SrTiO₃ 5,000 | OMAT-0 medium | FP32 | 4 | 224.40 | 12.18 | 12.02 | 10.73 | 1.13× |
| SrTiO₃ 5,000 | OMAT-0 medium | FP32 | 8 | 118.27 | 10.04 | 13.97 | 12.78 | 0.79× |
| SrTiO₃ 5,000 | OMAT-0 medium | FP64 | 4 | 417.88 | 34.28 | 26.50 | 23.67 | 1.45× |
| SrTiO₃ 5,000 | OMAT-0 medium | FP64 | 8 | 211.55 | 20.35 | 19.78 | 18.07 | 1.13× |

FP32 使用固定坐标、0.5 Å 皮层和 20 步计时窗口。FP64 使用运动 NVE、0.5 fs、1.0 Å 皮层，每步采集势能、力和六个构型压力分量，计时包含窗口内的邻居表重建。FP32 行适合评价固定帧同卡数差异，FP64 行适合评价这里的完整运动 MD 性能。直接将其中一行除以 JET 的 12.9 ms/步会混入体系、GPU、输出频率和计时窗口差异。[FP32 协议](../benchmark/fig2b/README.md) · [FP64 匹配对照和复测](medium-dec8/MEMO.md)

## 已有单卡 FP32 运动 NVE 的 cuEquivariance 对照

远端单卡记录与 JET 论文都有 FP32、运动 NVE、单卡和 cuEquivariance 对照。下表沿用历史 FP32 组合移植（capacity、自动 M1），水和钛酸锶均使用 0.5 Å 皮层。各行只在本行内计算加速比。不同 GPU、材料及计时窗口仍限制它们与 JET 的比较。[跨平台测试条件及远端数据来源](BENCHMARK_MEMO.md)

| GPU | 体系与模型 | cuEq（ms/步） | 标准 XL（ms/步） | 组合版（ms/步） | cuEq / 组合版 |
|---|---|---:|---:|---:|---:|
| RTX 4090 × 1 | H₂O 5,184 · OFF23 medium | 78.30 | 12.15 | 14.52 | 5.39× |
| RTX 4090 × 1 | SrTiO₃ 5,000 · OMAT-0 medium | 110.59 | 14.03 | 17.47 | 6.33× |
| A100 × 1 | H₂O 5,184 · OFF23 medium | 72.40 | 16.37 | 15.31 | 4.73× |
| A100 × 1 | SrTiO₃ 5,000 · OMAT-0 medium | 101.42 | 19.18 | 17.59 | 5.77× |

## 代码支持与同条件实测

JET 将径向权重预先制表，在 GPU 上融合查表、球谐、张量积和邻居聚合。当前发布版 v0.5.3 的 MACE 导出入口显式转为 FP32，支持 OFF23 medium 和 OMAT-0 medium；其单节点多 GPU ML-IAP 路径标为实验性。README 列出的已测架构为 sm_75、86、89、90，V100 的 sm_70 仍需验证。开发文档确有 OFF23 medium 的 H200 记录，但用的是 257,040 原子 EC/EMC，268 → 193 ms/步衡量 ML-IAP 数组预留容量的影响。[JET 固定版本说明](https://github.com/yanselmo-jk/jet-mlips/tree/3abfa5a75a24e6c8617113e1e6592b5a7a5f8be0) · [MACE 部署入口](https://github.com/yanselmo-jk/jet-mlips/blob/3abfa5a75a24e6c8617113e1e6592b5a7a5f8be0/jet_mace/deploy.py) · [实现及 OFF23 测量](https://github.com/yanselmo-jk/jet-mlips/blob/3abfa5a75a24e6c8617113e1e6592b5a7a5f8be0/docs/design.md)

若需给出 JET / 组合版的相对速度，使用同一组权重和初始坐标，在同节点同卡数下做 FP32 运动 NVE 的 JET、标准 XL、组合版配对计时。三路固定 0.5 fs、同一邻居皮层（沿用本地运动 MD 的 1.0 Å）、重建条件和逐步能量/力/压力输出，记录含重建的完整 LAMMPS Loop time，先校验初始几何的能量、逐原子力和构型应力。此项属于新测量。
