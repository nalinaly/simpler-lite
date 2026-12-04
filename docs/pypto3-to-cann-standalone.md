# 从可运行的 PyPTO3 算子生成 CANN 独立程序

以 DeepSeek V4.1 第 2 层 C2A-full decode 为例。起点是已经在 A5 上跑通的 PyPTO3 MPMD 程序，终点是 Host 在调用方的 ACL stream 上发射一个 Ascend C MIX kernel。原来的 22 个 task 仍由设备端 Percounter 日历调度。已验证的配置为 B16、Dspark=5、每请求 131072 个历史 token、32 个 AIC 和 64 个 AIV。

**复现现成算子**只需执行第 5 节。**移植自己的算子**从第 1 节开始。前四节在维护机上取得原算子的实现、实参和排布；部署机从提交到仓库的文本源码构建。当前导出器覆盖本例的单阶段、单卡日历和张量 ABI。其他算子的适配位置见第 6 节。

## 1. 固定一次正确的原程序执行

记录原程序版本、CANN 与编译器版本、设备类型、shape、dtype、物理布局、调用入口和编译选项。保存全部外部输入、权重、调用前的状态、预期输出和原地更新的缓存。连续 decode 应让第二步使用第一步写回的状态。示例使用 `deepinfer_packed` 的 WV/O 权重布局，第一步有 96 行有效输入，第二步有 52 行。原模型与 fixture 的入口在同一个源码版本。[原 PyPTO-lib 算子及环境说明](https://github.com/nalinaly/pypto-lib/tree/0b7a477d256903fc2d4fecafce4ae5b84e6367f2/models/deepseek_v4_1_flash/c2a_full_attention)

下面的命令从 `simpler-lite` 仓库根目录执行。`MODEL_REPO` 指向上述 PyPTO-lib checkout，`PTO_PY` 是原编译环境的 Python，`TRAIN_PY` 是能运行该模型的 torch-npu Python。使用原项目已经验证过的 PyPTO/Simpler 模块路径和 `DEEPGEMM_ASCEND_ROOT`。已有同规格编译产物与 fixture 时可直接使用。

```bash
export LITE_SRC="$PWD"
export LITE_OUT="$PWD/build"
export MPMD="$LITE_OUT/import/artifact"
export FIXTURE="$LITE_OUT/import/fixture"
export PYTHONPATH="$MODEL_REPO/models/deepseek_v4_1_flash:$MODEL_REPO:${PYTHONPATH:-}"
mkdir -p "$LITE_OUT/import"
"$PTO_PY" -m c2a_full_attention.c2a_torch_program \
    --output-dir "$MPMD" --wv-o-layout deepinfer_packed
"$TRAIN_PY" -m c2a_full_attention.c2a_torch_fixture "$FIXTURE" --batch 16 --history 131072
```

在分配的一张 A5 上运行原入口，保存结果供后续比较。`TASK_DEVICE` 是分配到的逻辑设备号。

```bash
"$TRAIN_PY" -m c2a_full_attention.run_c2a_full_attention \
    --artifact "$MPMD" --fixture "$FIXTURE" --device "$TASK_DEVICE" \
    --validate-only --output "$LITE_OUT/import/original.json"
```

## 2. 提取计算实现与任务参数

从同一份构建产物收集下列信息。对新算子，先按原程序实际走过的分支列出 task，再关联函数；同一函数可能出现在多个 task 或角色里。

| 源端数据 | 怎样使用 | 本仓落点 |
|---|---|---|
| `kernel_config.py` 中的 `KERNELS` | 按 `func_id`、`name`、`core_type`、`source`、`vpto_sources` 匹配函数、C++ 文件和向量函数。MIX 逐角色匹配。 | [函数编号、实现别名及源码路径](../src/kernels/sources.tsv) |
| 编译生成的 `kernels/`、原模型注册到 `pl.jit.extern` 的 C++ 和头文件 | 保存实际编译的翻译单元。对 AIC、AIV 使用原编译参数加 `-MD -MF` 获取传递头文件，从目标 CANN 读取 PTO 头文件，将其余实际调用的实现按调度和算子分别收入源码，保留来源、署名和许可证。 | [业务代码](../src/kernels/) 和 [源码来源](source-origins.md) |
| 生成的 `orchestration/*.cpp`、原 Worker 建出的任务图 | 对照 `rt_submit_*`、`CoreTaskArgs`、张量视图、标量和真实任务依赖，登记 task ID、各角色函数、block 数、`sync_start` 与前驱。L2 可核对成员分配；分支取值、步长和实参要从实际编排和参数取得。 | [任务及每项参数的规格](../model/c2a_128k.json) |
| `compiled_meta.json`、算子输入 ABI、两步实际缓冲 | 固定参数顺序、外部与临时张量、字节数、dtype、shape、stride、元素起始位置和可写标志。本例有 58 个外部缓冲。权重预打包在 Host 准备阶段完成。 | [调用方 ABI](../model/inputs.json) |

原 MPMD 的 `c2a_callable.bin` 供训练 Worker 加载。新算子需要从自己的编排填写任务规格和函数清单；当前 `train.py` 读取这些规格。编排代码中可由 Host 内联完成的条目会使运行期 task 编号不连续。

以 `t32` 为例，任务规格的角色函数编号是 `[27, 28, 28]`，32 个逻辑 block 各执行一份 AIC 和两份 AIV 成员。函数清单中的两个实现都指向 `flash_mla/entry_wvo.cpp`，但编译目标分别是 Cube 和 Vector。只按源文件名去重会丢掉一个目标架构。

**批量导出向量函数。** 本例可用下面的脚本在原编译环境中按函数清单取得所有向量函数。已有同次构建的 LLVM IR 时可以直接复用。下面从源端的 `vpto_sources` 在维护机上生成 LLVM IR，输出目录保留目标仓的相对路径。

```bash
"$PTO_PY" - "$MPMD" "$LITE_SRC" "$LITE_OUT/import/device" <<'PYTHON'
from pathlib import Path
import runpy
import subprocess
import sys

artifact, repo, output = (Path(value).resolve() for value in sys.argv[1:])
kernels = {k["func_id"]: k for k in runpy.run_path(str(artifact / "kernel_config.py"))["KERNELS"]}
for row in (repo / "src/kernels/sources.tsv").read_text().splitlines():
    if not row or row.startswith("#"):
        continue
    fid, role, impl, name, cpp, vf_dir = row.split()
    entry = kernels[int(fid)]
    assert (entry["name"], entry["core_type"]) == (name, role)
    if fid != impl or vf_dir == "-":
        continue
    helpers = entry["vpto_sources"]
    assert helpers, name
    dest = output / vf_dir
    dest.mkdir(parents=True, exist_ok=True)
    for source in helpers:
        source = artifact / source
        subprocess.run(["ptoas", str(source), "--pto-arch=a5", "--pto-backend=vpto",
                        "--emit-vpto-llvm-ir", "--vmi-fastmath=false", "--enable-vecscope-mem-bar=true",
                        "-o", str(dest / (source.stem + ".ll"))], check=True)
PYTHON
```

把 `.ll` 放入对应角色的向量函数目录，保留原函数符号以及末尾的数字编号。C2A-full 随仓保存 93 份 `.ll`。独立构建直接由 Bisheng 编译它们。C++ 业务入口在构建时按实现编号重命名，避免多个 `kernel_entry` 冲突。AIC/AIV 分别编译和局部链接，最后合成同一个 MIX ELF。[具体编译和链接命令](../tools/build_kernel.sh)

## 3. 从运行中的 Worker 导出真实 PGO 日历

在原编译和运行环境兼容的维护机上设置 `SIMPLER_ROOT`、`SIMPLER_CACHE`、`NB_ROOT` 等变量，按[再训练说明](retrain.md)编译 Host 导出扩展。在一个 Worker 中只训练目标 callable 的目标规格。保留 Worker 到导出结束；新建 Worker 会得到另一个缓存。

```bash
"$TRAIN_PY" "$LITE_SRC/tools/build_exporter.py"
export PYTHONPATH="$LITE_OUT:${PYTHONPATH:-}"
# 下列训练在分配的单卡作业内执行。
"$TRAIN_PY" "$LITE_SRC/tools/train.py" \
    --mpmd "$MPMD" --fixture "$FIXTURE" --output "$LITE_OUT/prepared"
"$TRAIN_PY" "$LITE_SRC/tools/pack.py" "$LITE_OUT/prepared" "$LITE_OUT/import/trained.bin"
```

`train.py` 运行原算子、取得同一 Worker 中该 callable 的槽位，并将实际任务规格交给导出器。`export_plan.cpp` 取出热 `CalendarPlan`，生成含核内顺序、MIX 会合、等待和完成通知的 range calendar。函数和通知先以逻辑编号表示。`pack.py` 补齐张量描述符、标量、工作区和重定位。此时的 `trained.bin` 只用于维护机上的转换与核对。[训练入口](../tools/train.py) · [日历导出](../tools/export_plan.cpp) · [模型打包](../tools/pack.py)

## 4. 生成日历 C++ 并核对

```bash
source /usr/local/Ascend/cann/set_env.sh
bash "$LITE_SRC/tools/export_plan_cpp.sh" \
    "$LITE_OUT/import/trained.bin" "$LITE_OUT/import/c2a_128k_plan.cpp"
```

这个命令在 CPU 上解码训练模型，生成候选源码，编译并回读。它逐字段比较核内执行区间、等待目标、会合及完成记录、张量参数和所有地址绑定。比较会清除 ABI 对齐填充和超过张量实际秩的数组位置。校验通过后才写入指定的输出文件。可先打开 `kAic0Range0` 查看核 0 的执行次序，再按 task ID 查看它的输入等待和通知。

试验新排布时，可先使用候选源码构建 Host，沿用相同的业务 ELF；在同一模型 ABI 下，这一步只需重编 Host。

```bash
bash "$LITE_SRC/build.sh" "$LITE_OUT"
bash "$LITE_SRC/tools/build_launcher.sh" "$LITE_OUT/candidate" "$LITE_OUT/import/c2a_128k_plan.cpp"
# 下面两次执行需要已分配的 TASK_DEVICE。
"$LITE_OUT/candidate/lite_run" "$LITE_OUT/c2a_full.o" "$LITE_OUT/prepared" "$LITE_OUT/reference-check"
"$LITE_OUT/candidate/lite_run" "$LITE_OUT/c2a_trace.o" "$LITE_OUT/prepared" "$LITE_OUT/member-check"
"$TRAIN_PY" "$LITE_SRC/tools/check_members.py" \
    "$LITE_OUT/prepared/train-2/chip_swimlane_records.json" "$LITE_OUT/member-check/members.csv"
```

本例应通过两步输出、Top512、四份完整缓存的逐字节比较，以及 775 个成员的逐核位置、block 和核内顺序比较。通过后把候选源码更新到 [model/c2a_128k_plan.cpp](../model/c2a_128k_plan.cpp)。发布源码包括 C++、LLVM IR、任务规格和所需头文件。部署时的 CntNotify 地址、张量地址和工作区地址由 `Program::prepare()` 绑定。[Host 地址绑定](../src/program.cpp)

## 5. 只用 CANN 构建、执行和交付

在安装 A5 驱动的 Linux aarch64 上，准备 CANN Toolkit 9.3.0 和常规 Linux C/C++ 标准头文件、运行库及 Bash 工具。使用干净 checkout，在没有原 PyPTO3/Simpler 环境的 shell 中执行以下命令。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh
build/lite_run --example build/c2a_full.o "${TASK_DEVICE:-${DEVICE_ID:?请指定可用的逻辑设备号}}"
```

随仓示例在 Host 构造输入和页表，执行一次 MIX 并校验 96 核、六个数值输出以及 Top512。单独部署该示例只需 `lite_run` 和 `c2a_full.o`，需要逐成员计时时再携带 `c2a_trace.o`。日历已编入 Host。业务集成时，调用方提供权重和缓存地址，然后在自己的 ACL stream 上启动：

```cpp
lite::Program program("c2a_full.o");
program.prepare(device_buffers);
program.launch(stream);
```

CANN 通过 `rtKernelLaunchWithHandleV2` 发射一次满核 MIX。若要验证外部边界，用 CANN msprof 查看每次 forward 的 MIX 和 AICPU 记录；若要验证核内顺序，使用诊断镜像对照原 Worker 的成员记录。[MIX 入口](../src/mix_entry.cpp) · [设备调度循环](../src/scheduler/calendar_loop.h) · [可运行示例](../src/main.cpp)

## 6. 换成另一个 PyPTO3 算子

| 变化 | 需要适配和验证的部分 |
|---|---|
| 模型输入、dtype、布局或可写缓冲变化 | 更新调用方 ABI、任务参数和临时区。适配 `train.py` 的模型入口、输入上传、状态重置和参考校验，以及独立示例的输入构造。 |
| 函数、融合边界、block 数或依赖变化 | 更新 C++/LLVM IR 和 `sources.tsv`，重建任务规格，重跑 PGO 并导出新计划。同名函数的 ABI 和核心角色仍需对应。 |
| 规格、芯片拓扑、模型包格式变化 | 审核 `model_archive.cpp`、`export_plan_cpp.cpp` 中的 58 个输入、775 个成员和 96 核等本例约束，给新算子生成相应的计划工厂和 Host 构建入口。选择目标芯片对应的编译参数与设备头。 |
| 动态控制流、跨卡通信、多个设备阶段、异步完成 | 明确谁负责 Host 分支选择、远端通知、等待与生命周期。当前导出器针对单卡、单阶段、无 peer DMB 的 C2A-full。新增语义须在计划表示、设备执行及回读校验中一起实现。 |
| 原程序需要多个随输入变化的任务图 | 为支持的图和规格分别导出计划，由 Host 选择匹配版本。若必须在线生成图，需要另行实现该 Host 能力。 |

最终交付的验收条件是从干净源码用 CANN 离线构建，单独复制部署产物即可运行，并在原程序的真实输入上得到相同结果。随仓示例用于验证调用链，原模型参考数据用于验证数值与状态更新。
