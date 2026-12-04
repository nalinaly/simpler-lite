# simpler-lite

在 Ascend 950DT 上，把 DeepSeek-V4.1 Flash 第 2 层 C2A-full 的 **Percounter MPMD 设备调度器和 22 个业务 task** 链接成一个独立 Ascend C MIX kernel。从前一 MoE 后的 HC post 到下一 MoE 前的 mHC Sinkhorn，一次 forward 在调用方 stream 上调用一次 `rtKernelLaunchWithHandleV2`，`blockDim=32`，共 32 AIC、64 AIV。部署端只使用 CANN 和 C++。

首版规格为单卡 B16、Dspark=5、每请求 131072 个历史 token、96 行输入容量。它使用原 MPMD 的 `deepinfer_packed` WV/O 权重，以及相同的页表、四块可写缓存、Top512 和六个数值输出。[58 个张量的顺序、类型与布局](model/inputs.json)

## 直接使用板测产物

`prebuilt/a5-cann9.3/` 包含去掉调试信息的 MIX ELF 和已训练好的可重定位模型包。包内是日历、参数描述符和地址重定位表。张量与权重由调用方提供。实测平台为 Linux aarch64、CANN 9.3.0、`Ascend950DT_9581`。

```bash
git clone --depth=1 https://github.com/nalinaly/simpler-lite.git
cd simpler-lite
source /usr/local/Ascend/cann/set_env.sh
export LITE_OUT="$PWD/build"
bash tools/build_launcher.sh "$LITE_OUT"
gzip -dc prebuilt/a5-cann9.3/c2a_full.o.gz > "$LITE_OUT/c2a_full.o"
gzip -dc prebuilt/a5-cann9.3/c2a_128k.bin.gz > "$LITE_OUT/model.bin"
```

业务侧在已建立的 ACL device context 中创建一个 `lite::Program`，把 `src/program.cpp` 编进调用方并链接 `ascendcl`、`runtime`。调用示意如下，`buffers` 为上述 58 个张量的设备地址。

```cpp
lite::Program program("build/model.bin", "build/c2a_full.o");
program.prepare(buffers);
program.launch(stream);
```

`prepare` 绑定地址并上传日历。相同地址上的后续 decode 可直接调用 `launch`。实例持有独立的 9 个 CntNotify 和设备工作区，58 个外部张量由调用方管理，须在流执行完成前保持有效。并发的独立流使用独立实例。程序对象在其 ACL context 生存期内销毁。完整命令行示例包含设备初始化、缓冲分配、两步执行与校验。[C++ launcher](src/program.cpp) · [可运行的示例](src/main.cpp)

## 使用验证数据

`lite_run` 接受模型包、ELF、两步测试数据和结果目录。测试数据由下方的 `tools/train.py` 生成，也可从构建机复制这四个子目录：

| 子目录 | 内容 |
|---|---|
| `step1/` | 按 ABI 名称保存的全部 58 个张量，文件名为 `<name>.bin`，包含实际预打包权重 |
| `step2/` | 第二步的动态输入，延续第一步写回的缓存 |
| `expected1/`、`expected2/` | 原 MPMD 的六个数值输出、Top512 和四份完整缓存 |

在分配单张 A5 的作业中运行。使用 `task-submit` 时配置目标工作区的 `performance-task-submit.conf`：

```bash
export LITE_DATA=/absolute/path/to/prepared
export TASKQUEUE_DEVICE_CONF=/absolute/path/to/performance-task-submit.conf
task-submit --device auto --device-num 1 \
  --env TASKQUEUE_DEVICE_CONF --env LITE_OUT --env LITE_DATA \
  --run 'source /usr/local/Ascend/cann/set_env.sh && "$LITE_OUT/lite_run" "$LITE_OUT/model.bin" "$LITE_OUT/c2a_full.o" "$LITE_DATA" "$LITE_OUT/run-$TASKQUEUE_TASK_ID"'
```

程序先记录实际 `TASK_DEVICE`，预热两轮、测量五轮，再执行第二步。每次计时前恢复第一步动态输入、输出和缓存。两步分别比较 96 行和 52 行有效输出；缓存比较整个分配范围。`timing.csv` 分别记录首个业务核开始至末个业务核返回、整个 MIX 的设备内首末时间和调用流 Event 耗时，单位均为 µs。

## 执行方式

- 训练和导出在同一原 MPMD Worker 中完成。`tools/export_plan.cpp` 在训练停止后读取该 callable 的热 `CalendarPlan`，用上游 `build_range_calendar(..., enable_peer_hints=false)` 构造日历。模型包中的函数、张量和通知地址均可重新绑定。
- 构建时使用固定版本 Simpler 的设备端 `percounter_calendar_loop`。将原来通过加载地址调用业务函数的一处替换成对本镜像内符号的分发；每个逻辑 block 的执行位置和顺序、输入等待、MIX 领队、SSBUF 放行和完成发布仍由上游日历解释器执行。核函数按各自 AIC/AIV 架构编译，VPTO 辅助函数一起链接。
- 调用入口由 96 核分摊清零本轮 CntNotify，每簇 V0 初始化 SSBUF，经过一次满核硬同步后进入日历。原 peer DMB 提醒替换为上游已有的 CntNotify 定期复查：这些等待行首次立即检查，未就绪再按 300 个 SYS_CNT tick 复查。对于 `sync_start` 的 FlashMLA、WV/O，继续按日历由簇领队观察依赖。每个核完成最后一行后直接返回。
- AIV 入口复用上游的 SIMD/SIMT 元数据生成方式，以支持压缩计划等业务函数里的 SIMT 指令。`c2a_trace.o` 是额外的诊断构建，它记录每个物理核实际执行的 task、逻辑 block 和时钟区间。正式性能使用 `c2a_full.o`。

## 从源码重新构建和训练

构建机需要固定版本的 [Simpler 5a03caab6](https://github.com/hw-native-sys/simpler/tree/5a03caab6873dbb70227fe10381d5c3e70bf0d7b)、它固定的 PTO ISA `01439aa71c`，以及能编译原 [C2A-full MPMD](https://github.com/nalinaly/pypto-lib/tree/0b7a477d256903fc2d4fecafce4ae5b84e6367f2/models/deepseek_v4_1_flash/c2a_full_attention) 的 PyPTO 环境。工程在构建目录适配上游设备调用点，Simpler checkout 保持只读。构建脚本使用该版本 A5 host_build_graph 的 CMake Makefile 编译配方。

1. 准备好原 MPMD 编译目录和 128K 的两步 fixture。原模型编译选项为 `--wv-o-layout deepinfer_packed`，编译过程需要 `DEEPGEMM_ASCEND_ROOT`。保留 `kernel_config.py`、`c2a_abi.json`、`c2a_callable.bin`、生成的业务源码/VPTO，以及配置中引用的外部原始源码。
2. 配置下列路径。编译业务核的 Python 环境与运行原 MPMD Worker 的 torch-npu 环境可以不同；`build_exporter.py` 使用训练 Python 的 ABI。该进程应加载同一个 Simpler checkout 的 Python binding 和 host 动态库。
3. 使用单卡作业训练并导出。训练第一步使用 96 行实际数据。导出后运行原 MPMD 两步，逐项核对 CPU golden，然后生成测试输入、设备输出参考及可移植模型包。

```bash
export SIMPLER_ROOT=/absolute/path/to/simpler
# 该目录下含 host/compile_commands.json 和 aicore/CMakeFiles/aicore_kernel.dir/build.make
export SIMPLER_CACHE=/absolute/path/to/cache/a5/onboard/host_build_graph
export NB_ROOT=/absolute/path/to/python/site-packages/nanobind
export MPMD=/absolute/path/to/original/mpmd/artifact
export FIXTURE=/absolute/path/to/original/128k/fixture
export LITE_OUT="$PWD/build"
export LITE_SRC="$PWD"
# PTO_PY 为原 PyPTO 编译环境解释器，TRAIN_PY 为原 MPMD 运行环境解释器
"$PTO_PY" tools/build_kernel.py "$MPMD" "$LITE_OUT" --jobs 6
"$TRAIN_PY" tools/build_exporter.py
bash tools/build_launcher.sh "$LITE_OUT"

# 下列命令在同一个已分配单卡的作业内执行。PYTHONPATH 同时需包含原 MPMD 模型和 Simpler 的模块。
export PYTHONPATH="$LITE_OUT:${PYTHONPATH:-}"
"$TRAIN_PY" "$LITE_SRC/tools/train.py" --mpmd "$MPMD" --fixture "$FIXTURE" --output "$LITE_OUT/prepared"
"$TRAIN_PY" "$LITE_SRC/tools/pack.py" "$LITE_OUT/prepared" "$LITE_OUT/model.bin"
"$LITE_OUT/lite_run" "$LITE_OUT/model.bin" "$LITE_OUT/c2a_full.o" "$LITE_OUT/prepared" "$LITE_OUT/native"
```

复测完整对照时，在同一个单卡作业里运行下列命令。`--output` 使用新的目录。`compare.py` 会完成独立训练和打包，A1、A2 全程保留同一个原 MPMD Worker。B1、B2 分别通过独立 C++ 进程执行，最后将额外诊断采集的 775 个实际物理核位置及核内顺序与同轮训练命中的 MPMD L2 逐项比较。

```bash
"$TRAIN_PY" "$LITE_SRC/tools/compare.py" --mpmd "$MPMD" --fixture "$FIXTURE" \
  --build "$LITE_OUT" --output "$LITE_OUT/comparison-$TASKQUEUE_TASK_ID"
```

## A5 实测

2026-12-04，自动分配卡 4，B16、Dspark=5、每请求 128K。表中为首个业务成员开始到最后一个业务成员返回的设备时间，剔除预热。每段五次。

| A1 原 MPMD | B1 独立 MIX | B2 独立 MIX | A2 原 MPMD |
|---:|---:|---:|---:|
| 225.624 µs | 223.171 µs | 224.531 µs | 231.158 µs |

十次均值分别为 **228.391 µs** 和 **223.851 µs**。独立 MIX 从 kernel 进入到返回平均 **228.910 µs**，调用流 Event 平均 **250.698 µs**。两版计算边界相同，后两项只采集了独立 MIX。[20 次原始读数](results/b16-128k.json)

原生运行的两步输出、Top512 顺序、四块完整缓存均与原 MPMD 逐字节一致。独立诊断核对了 **775/775** 个成员的实际 worker、逻辑 block 和核内顺序。另一次 CANN msprof 采集记录 **8 次 forward、8 条 MIX_AIC、0 条 AICPU**，每条都是 `c2a_full_0`，Block Num 为 32、Mix Block Num 为 64。预构建包也在只加载 CANN 的 C++ 进程中解压后单独复验通过。[CANN 算子记录](results/cann-operator-trace.csv)

源码与预构建内核使用 PyPTO、PTO ISA 和 Simpler 的 CANN Open Software License 2.0。内核也使用 DeepGEMM-Ascend 的设备头。[工程许可](LICENSE) · [DeepGEMM-Ascend 许可](licenses/DeepGEMM-Ascend.txt)
