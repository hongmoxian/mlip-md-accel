# A100 SrTiO₃ CUDA Graph 实验快照

2026-12-10，Slurm 作业 `745642`，节点 `gn4`。本次初步测试得到完整 NVE 步时中位数 **11.804767 ms/步**，同批 JET 为 **14.289167 ms/步**，吞吐比为 **1.210457×**。结果覆盖一张物理 A100、一个体系和三轮交替测试，后续补测继续在实验分支 `codex/sto5000-cuda-graph-745642` 上积累。[原始结果](evidence/results.json)

## 来源与保存范围

执行基线来自本账号集群目录 `a100-jet-fp32-YLrXIT/sto5000-1p2-dec10` 的 `lmp-sample` 和 `v10rF-s320/input`，沿用既有 5+4、XL、显存优化及 R0/R1 优化路线，使用 320 点径向表、`order.cubin`、`r0recv.cube.cubin` 和 M0/M1 cubin。该执行源码树的 Git 提交来源、与历史作业 `744863` 的逐项对应关系仍待核实。模型、输入和实际执行二进制的 SHA-256 保存在结果 JSON 中。[执行产物哈希](evidence/results.json)

发布基点为仓库提交 `52d80a7d10fef8d834c143ada1a3657fd6118fa3`。本目录以实验快照保存运行时使用的覆盖源码、构建脚本、输入、完整屏幕日志、审计帧、参考力和四份 Nsight GPU 事件 SQLite 摘录。通用构建入口的集成工作仍待完成。[实验文件](evidence)

本地原始 ZIP 共 150 个文件，大小为 10,348,754 字节，SHA-256 为 `b2cde18314362ff6eb75ee089711c3e2f5fc4dee1bad35472c6802c98993312f`。本目录中的 `evidence` 保存 146 个文件的逐字节原始内容，并为四份 SQLite 提供 GPU 事件摘录。导入清单记录发布文件和原始 SQLite 的大小、SHA-256 及转换方式。[导入清单](import-manifest.json)

原始 Nsight 元数据含运行环境中的 API 凭据，首次推送被 GitHub 的凭据保护拦截。发布版 SQLite 由新数据库生成，收录 kernel、runtime、memcpy、memset、相关名称字符串及枚举表。四路剖析汇总已从发布版重新计算，数值与原始记录逐项一致。导出脚本可从本地原始记录重新生成这些摘录。[GPU 事件导出脚本](export-gpu-traces.py)

## 测试口径

- 单张 A100-SXM-64GB、单 MPI rank，物理 GPU UUID 为 `GPU-07c1309a-e739-4078-3c97-64e68faabc60`。
- 5,000 原子 SrTiO₃，MACE-OMAT-0 Medium，FP32，固定正交周期晶胞，LAMMPS NVE，步长 0.5 fs。
- LAMMPS 邻居皮层为 0.5 Å，`every 1 delay 0 check yes`。XL 内部拓扑缓冲为 0.15 Å。
- 每窗预热 100 步、计时 300 步。步时取 LAMMPS 300 步 `Loop time` 除以 300，吞吐测试关闭 profiler。
- 每一步采样势能及六个构型压力分量，压力来自 `compute pressure NULL pair`，顺序为 xx、yy、zz、xy、xz、yz。
- JET 请求 `torch.compile`。安装环境中的 torch 2.9.1+cu128 与 e3nn 组合触发了 JET 的 Dynamo 兼容回退，运行日志显示 `running uncompiled`。JET 的 CUDA Graph 捕获和回放已在日志及 profiler 中确认，吞吐结论对应此环境。[XL 输入](evidence/guard-graph-1/input) · [JET 输入](evidence/guard-jet-1/input) · [JET 运行日志](evidence/guard-jet-1/screen)

仓库现有 `paper/benchmarks/lammps/inputs/sto5000.data` 与本次执行输入的 SHA-256 一致，为 `4b0d68599ec632d66b6acb78a0f7dcc753958c2074088d2e0f9fdc821ef4deb1`。

## 完整步计时

首批使用原位移检查，三轮顺序依次为关 Graph→开 Graph→JET、JET→关 Graph→开 Graph、开 Graph→JET→关 Graph。

- 关 Graph 的三窗为 12.010833、12.049367、11.995867 ms/步，中位数 12.010833 ms/步。
- 开 Graph 的三窗为 11.937333、11.991067、12.013000 ms/步，中位数 11.991067 ms/步。
- JET 的三窗为 14.297433、14.301533、14.295400 ms/步，中位数 14.297433 ms/步。
- 该批中位数之比为 1.192340×。[首批原始数据](evidence/results.json) · [首批运行顺序](evidence/rounds.sh)

随后四路对照分别测原检查关 Graph、并行检查关 Graph、并行检查开 Graph 和 JET。三轮运行顺序记录在 `guard-rounds.sh`。

- 原检查关 Graph 的三窗为 12.001533、12.024933、12.025300 ms/步，中位数 12.024933 ms/步。
- 并行检查关 Graph 的三窗为 11.896333、11.879300、11.891200 ms/步，中位数 11.891200 ms/步。
- 并行检查开 Graph 的三窗为 11.802700、11.804767、11.829200 ms/步，中位数 11.804767 ms/步。
- JET 的三窗为 14.305500、14.289167、14.284267 ms/步，中位数 14.289167 ms/步。
- JET 相对最终组合的逐轮吞吐比为 1.212053×、1.210457×、1.207543×，中位数之比为 1.210457×。以该批 JET 为参照，1.2× 对应 11.907639 ms/步。[四路原始数据](evidence/results.json) · [四路运行顺序](evidence/guard-rounds.sh)

四路对照中，并行位移检查使关 Graph 的中位数减少 0.133733 ms/步。在并行检查基础上加入 Graph，再减少 0.086433 ms/步，吞吐增加约 0.73%。跨过 1.2× 的收益来自这两项改动共同作用。

## Graph 与并行检查实现

Graph 捕获延迟执行的力清零、边几何刷新、R0/R1 与 M0/M1 模型计算、力散射以及能量和六个 virial 分量的归约。积分顺序采用当前步的最后半步 kick，随后执行下一步的初始半步 kick 和 drift，把两次积分操作纳入同一捕获段。[求力覆盖源码](evidence/pair.cpp) · [积分覆盖源码](evidence/verlet.cpp) · [Graph 状态](evidence/step_graph.h)

LAMMPS 邻居判定和重建、内部拓扑有效性判定和重建、ghost 坐标前向更新、七个观测量的主机复制、输出及 run 边界由捕获段外的流程处理。拓扑代次、相关缓冲指针、步长或积分模式变化触发 Graph 失效和重捕获。该原型针对本次单 rank、固定正交周期晶胞、atomic NVE 和仅全局采样的输入开发。其他积分、采样、通信和晶胞模式仍需专项验证。

每个 100 步预热加 300 步计时的进程，连同设置阶段，记录 `captures=33 replays=333 topology_builds=33 integrated=366`。首次捕获中 M1 反向的同步清零失败，随后改用现有 execution-space stream 清零，并在捕获期间跳过模型结束 fence。[最终计数日志](evidence/guard-graph-1/screen) · [首次失败日志](evidence/graph-smoke/screen) · [M1 覆盖源码](evidence/m1.cpp) · [模型执行覆盖源码](evidence/evaluate.cpp)

并行位移检查沿用已有重建判据，将全部节点的比较分摊到 32 个 lane。两个检查版本的覆盖源码分别保存在 `pair.cpp` 和 `guard.cpp`。[并行检查覆盖源码](evidence/guard.cpp)

## 同坐标数值核验

独立审计运行保存实际 Graph replay 的第 2、31、106、217、359 步，对应拓扑代次 1、3、9、18、29。逐帧保存积分前坐标、力、能量和压力，以及积分前后速度与积分后坐标，再用原 320 点二进制在相同坐标上重新求值。审计运行单独进行。[审计脚本](evidence/validate.py) · [审计帧与参考结果](evidence/audit-guard)

最终 Graph 加并行检查相对原 320 点二进制的五帧最大差值如下。

- 势能为 6.5370463×10⁻⁹ eV/原子。
- 力分量为 3.1582786×10⁻⁶ eV/Å。
- 六个构型压力分量为 0.0020976461 bar。
- NVE 坐标公式误差为 3.5527137×10⁻¹⁵ Å，速度公式误差为 1.7763568×10⁻¹⁵ Å/ps。[逐帧核验结果](evidence/audit-guard/validation.json)

同一组帧与 JET 比较，最大势能差为 7.0736859×10⁻⁷ eV/原子，最大力分量差为 2.8879673×10⁻⁵ eV/Å，最大构型压力分量差为 0.8620428 bar。后续仍需明确数值容差，并补充更多帧和长轨迹检验。[JET 同坐标结果](evidence/jet-check-fixed/validation.json)

## 独立短剖析

Nsight Systems 在预热后单独采集 16 步。以下各行依次列出 R1 前向、R1 反向和 GPU 事件空档，单位为 ms/步。

- 原检查关 Graph 为 1.899575、3.548696、1.082760。
- 原检查开 Graph 为 1.903411、3.528579、1.086589。
- 并行检查开 Graph 为 1.898809、3.536339、1.118825。
- JET 为 2.615250、3.563136、1.591490。JET 反向包含第二层向量梯度 epilogue。[剖析汇总](evidence/profile-results.json) · [汇总脚本](evidence/summarize-profiles.py)

拓扑检查 kernel 从原检查 Graph 版本的 0.181194 ms/步降到并行检查 Graph 版本的 0.028095 ms/步。Graph 版本在 16 步中各记录 14 次 Graph launch，JET 为 32 次。这里的 GPU 空档统计为首个至末个 GPU 事件窗口内，kernel、memcpy 和 memset 区间并集之外的时间总和，再除以 16。该口径下 Graph 的空档数值接近，吞吐结论采用前述关闭 profiler 的完整步计时。[四份 GPU 事件 SQLite 与日志](evidence)

## 复现依赖与操作

集群原目录为 `/home/wuzhihong/a100-jet-fp32-YLrXIT/sto5000-1p2-dec10/graph-nve-iC8vxJ`。完整构建依赖该父项目中的导出权重、cubins、`env.sh`、Kokkos 与 LAMMPS/XL 源码和静态库，以及 `xl-build/32b6d4ece002f393` 的构建配置。构建脚本还引用 `v10sample-xl/compute_pressure.o`、`fix_ave_time.o` 和 `cache-props.o`。这些外部依赖目前由集群父项目提供，后续需补齐可移植构建所需材料及源码版本对应关系。[原始复现说明](evidence/REPRODUCE.txt) · [构建脚本](evidence/build-m1.py) · [并行检查链接脚本](evidence/build-guard.py)

在具备上述依赖的 `server-wu` 上，将 `evidence` 的全部内容复制到 `sto5000-1p2-dec10` 下一个新建子目录。在同一个 gn4 单卡 A100 分配中，从该子目录执行以下命令，每次使用新的输出目录名。

```bash
bash -l rebuild.sh
unset STO_GRAPH STO_GRAPH_AUDIT
bash -l test.sh off repeat-off
bash -l test.sh graph repeat-graph
STO_GRAPH=guard-only bash -l test-guard.sh off repeat-parallel-off
bash -l test-guard.sh graph repeat-parallel-graph
bash -l test.sh jet repeat-jet
```

多轮比较时交替执行顺序，并核对各输出目录的 GPU UUID、输入和日志。`guard-rounds.sh` 保存本次历史作业步骤和剖析输入路径，复跑时按新作业调整这些路径。独立审计可执行以下命令。

```bash
STO_GRAPH_AUDIT=1 bash -l test-guard.sh graph repeat-audit
python3 validate.py repeat-audit
```

已有记录可在 `evidence` 目录用 `python3 verify-cases.py` 检查计数与五帧汇总，用 `python3 summarize-profiles.py` 从四份 SQLite 重算剖析结果。后者会重写该目录的 `profile-results.json`。`bundle.py` 保存当次原目录的打包逻辑，重打包还依赖原运行目录中的 `base-first/gpu` 和哈希表所列的外部产物。

## 后续补测

后续在本实验分支补充独立 GPU 分配上的重复计时、更多采样帧及更长 NVE 轨迹、匹配 JET 编译环境的对照，并覆盖 run 边界、拓扑重建和 Graph 失效场景。其他体系、模型、晶胞和多 rank 模式的适用性仍待验证。

## 上游许可

`pair.cpp`、`guard.cpp`、`verlet.cpp` 保留 LAMMPS 版权头，随附运行时源码树的 GPL v2 许可文本。`evaluate.cpp` 和 `m1.cpp` 来自 XL/libsymmetrix，随附该源码树的 MIT 版权与许可文本。[LAMMPS 许可](licenses/lammps-GPL-2.0.txt) · [XL 许可](licenses/xl-MIT.txt)
