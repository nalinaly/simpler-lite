# simpler-lite

在 Ascend 950DT 上，把 DeepSeek-V4.1 Flash 第 2 层 C2A-full 的 **Percounter MPMD 设备调度器和 22 个业务 task** 链接成一个独立 Ascend C MIX kernel。从前一 MoE 后的 HC post 到下一 MoE 前的 mHC Sinkhorn，一次 forward 在调用方 stream 上调用一次 `rtKernelLaunchWithHandleV2`，`blockDim=32`，共 32 AIC、64 AIV。执行时由 CANN 加载这个 MIX。

首版规格为单卡 B16、Dspark=5、每请求 131072 个历史 token、96 行输入容量。它使用原 MPMD 的 `deepinfer_packed` WV/O 权重，以及相同的页表、四块可写缓存、Top512 和六个数值输出。[58 个张量的顺序、类型与布局](model/inputs.json)

## 在 A5 上独立构建和执行

使用 Linux aarch64、A5 驱动和 CANN Toolkit 9.3.0。构建入口是 Bash 脚本，调用 Toolkit 自带的 CCEC、Bisheng 和链接器，Host 端使用 Linux 标准 C/C++ 头文件、启动对象和运行库。本仓提供 22 个业务 task、设备调度循环、张量 ABI 和 B16/128K 的 PGO 日历。PTO Tile 和 MIX 元数据头文件由 CANN 提供。取到源码后可离线构建。

```bash
git clone --depth=1 https://github.com/nalinaly/simpler-lite.git
cd simpler-lite
source /usr/local/Ascend/cann/set_env.sh
bash build.sh
build/lite_run --example build/c2a_full.o "${TASK_DEVICE:-${DEVICE_ID:?请设置 DEVICE_ID}}"
```

将 `DEVICE_ID` 设为要运行的 A5 设备号。队列作业已设置单卡 `TASK_DEVICE` 时，可省略最后一个参数。示例在本地为 16 个请求构造 128K 历史的页表、58 个输入与输出缓冲，以及零权重，只发射一次 MIX。它检查全部 96 个核完成执行、六个数值输出和每行 512 个互异的合法物理索引。真实权重与 KV 由调用方通过同一 ABI 传入。[示例输入与校验](src/example.cpp)

构建产出 `build/c2a_full.o`、诊断版 `build/c2a_trace.o`和带有静态日历的 `build/lite_run`。可用 `JOBS=12 bash build.sh /path/to/output` 调整并发数和输出目录。

- 设备从 [MIX 入口](src/mix_entry.cpp) 进入仓内的 [Percounter 日历循环](src/scheduler/calendar_loop.h)，按各核的 PGO 排布执行任务。设备循环等待输入后按函数编号执行业务核。[CntNotify 与簇内同步](src/scheduler/calendar_wait.h)
- [业务函数表](src/kernels/sources.tsv) 列出编号、AIC/AIV 角色和实现文件。93 个向量函数以 LLVM IR（`.ll`）保存，构建时由 Bisheng 编译。业务 C++ 入口由 CCEC 编译。
- [调度与算子源码的来源和许可证](docs/source-origins.md) 记录本版使用的源码范围。[调度日历 C++](model/c2a_128k_plan.cpp) 包含 96 个核的成员顺序、等待槽和目标、MIX 会合、张量视图和地址引用，直接编进 Host 程序。

## 在 C++ 中调用

业务侧在已建立的 ACL device context 中创建一个 `lite::Program`，按 [Host 构建脚本](tools/build_launcher.sh) 链接 `program.cpp`、`model_archive.cpp`、日历 C++ 以及 `ascendcl`、`runtime`。调用示意如下，`buffers` 为上述 58 个张量的设备地址。

```cpp
lite::Program program("build/c2a_full.o");
program.prepare(buffers);
program.launch(stream);
```

`prepare` 绑定地址并上传日历。相同地址上的后续 decode 可直接调用 `launch`。实例持有独立的 9 个 CntNotify 和设备工作区，58 个外部张量由调用方管理，须在流执行完成前保持有效。并发的独立流使用独立实例。程序对象在其 ACL context 生存期内销毁。完整命令行示例包含设备初始化、缓冲分配、两步执行与校验。[C++ launcher](src/program.cpp) · [可运行的示例](src/main.cpp)

## 使用验证数据

`lite_run` 接受 MIX ELF、两步测试数据和结果目录。已有两步参考时，将下列四个子目录传给 `lite_run` 做完整回归。

| 子目录 | 内容 |
|---|---|
| `step1/` | 按 ABI 名称保存的全部 58 个张量，文件名为 `<name>.bin`，包含实际预打包权重 |
| `step2/` | 第二步的动态输入，延续第一步写回的缓存 |
| `expected1/`、`expected2/` | 原 MPMD 的六个数值输出、Top512 和四份完整缓存 |

已有这些数据且使用 `task-submit` 队列时，可按以下命令运行。

```bash
export LITE_OUT="$PWD/build"
export LITE_DATA=/absolute/path/to/prepared
export TASKQUEUE_DEVICE_CONF=/absolute/path/to/performance-task-submit.conf
task-submit --device auto --device-num 1 \
  --env TASKQUEUE_DEVICE_CONF --env LITE_OUT --env LITE_DATA \
  --run 'source /usr/local/Ascend/cann/set_env.sh && "$LITE_OUT/lite_run" "$LITE_OUT/c2a_full.o" "$LITE_DATA" "$LITE_OUT/run-$TASKQUEUE_TASK_ID"'
```

程序先记录实际 `TASK_DEVICE`，预热两轮、测量五轮，再执行第二步。每次计时前恢复第一步动态输入、输出和缓存。两步分别比较 96 行和 52 行有效输出；缓存比较整个分配范围。`timing.csv` 分别记录首个业务核开始至末个业务核返回、整个 MIX 的设备内首末时间和调用流 Event 耗时，单位均为 µs。

## 执行方式

- 训练和导出在同一原 MPMD Worker 中完成。`tools/export_plan.cpp` 在训练停止后读取该 callable 的热 `CalendarPlan`，用上游 `build_range_calendar(..., enable_peer_hints=false)` 构造日历。模型包中的函数、张量和通知地址均可重新绑定。
- 设备端使用固定版本 Simpler 的 `percounter_calendar_loop`。独立入口通过 `run_member` 调用链接进本镜像的业务函数。每个逻辑 block 的执行位置和顺序、输入等待、MIX 领队、SSBUF 放行和完成发布仍由上游日历解释器执行。核函数按各自 AIC/AIV 架构编译，VPTO 辅助函数一起链接。
- 调用入口由 96 核分摊清零本轮 CntNotify，每簇 V0 初始化 SSBUF，经过一次满核硬同步后进入日历。原 peer DMB 提醒替换为上游已有的 CntNotify 定期复查：这些等待行首次立即检查，未就绪再按 300 个 SYS_CNT tick 复查。对于 `sync_start` 的 FlashMLA、WV/O，继续按日历由簇领队观察依赖。每个核完成最后一行后直接返回。
- AIV 入口复用上游的 SIMD/SIMT 元数据生成方式，以支持压缩计划等业务函数里的 SIMT 指令。`c2a_trace.o` 是额外的诊断构建，它记录每个物理核实际执行的 task、逻辑 block 和时钟区间。正式性能使用 `c2a_full.o`。

从正在运行的算子开始移植，见[将 PyPTO3 算子迁移为只依赖 CANN 的独立程序](docs/pypto3-to-cann-standalone.md)。重新训练本例的排布，见[日历再生成步骤](docs/retrain.md)。

## A5 实测

2026-12-04，自动分配卡 4，B16、Dspark=5、每请求 128K。表中为首个业务成员开始到最后一个业务成员返回的设备时间，剔除预热。每段五次。

| A1 原 MPMD | B1 独立 MIX | B2 独立 MIX | A2 原 MPMD |
|---:|---:|---:|---:|
| 225.624 µs | 223.171 µs | 224.531 µs | 231.158 µs |

十次均值分别为 **228.391 µs** 和 **223.851 µs**。独立 MIX 从 kernel 进入到返回平均 **228.910 µs**，调用流 Event 平均 **250.698 µs**。两版计算边界相同，后两项只采集了独立 MIX。[20 次原始读数](results/b16-128k.json)

原生运行的两步输出、Top512 顺序、四块完整缓存均与原 MPMD 逐字节一致。独立诊断核对了 **775/775** 个成员的实际 worker、逻辑 block 和核内顺序。另一次 CANN msprof 采集记录 **8 次 forward、8 条 MIX_AIC、0 条 AICPU**，每条都是 `c2a_full_0`，Block Num 为 32、Mix Block Num 为 64。[CANN 算子记录](results/cann-operator-trace.csv)

## 许可证

本项目的根许可证为 **CANN Open Software License Agreement Version 2.0**，沿用 Simpler 的许可证。[根目录 LICENSE](LICENSE)

部分业务核使用了 DeepSeek 发布的 MIT 代码。FlashMLA 的稀疏注意力实现、基于 DeepGEMM-Ascend 的核内代码，以及索引选择中来自 DeepSelect 的片段，分别保留相应的上游版权声明。具体文件的许可标注见文件头。[FlashMLA 声明](src/kernels/flash_mla/LICENSE.FlashMLA) · [DeepGEMM-Ascend 声明](src/kernels/native/LICENSE.DeepGEMM) · [索引选择器中的声明](src/kernels/native/lightning_indexer.cpp)
