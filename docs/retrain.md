# 在原 MPMD 工程中重新训练 PGO 并生成验证数据

这是维护模型数据时使用的原 MPMD 工作流。需要重新训练排布或生成两步参考时，在原 PyPTO、Simpler 和 torch-npu 环境采集一次热 PGO 的 L2 记录。生成本版日历使用 Simpler 主仓 `d23b51913` 的 Host 源码。常规独立构建和运行直接使用仓内的模型数据。[原版 C2A-full MPMD 和 fixture 构建说明](https://github.com/nalinaly/pypto-lib/tree/0b7a477d256903fc2d4fecafce4ae5b84e6367f2/models/deepseek_v4_1_flash/c2a_full_attention)

1. 准备原 MPMD 编译目录和 128K 的两步 fixture。原模型编译选项为 `--wv-o-layout deepinfer_packed`，编译过程需要 `DEEPGEMM_ASCEND_ROOT`。保留 `kernel_config.py`、`c2a_abi.json`、`c2a_callable.bin`、生成的业务源码/VPTO，以及配置中引用的外部原始源码。
2. 配置下列路径。编译业务核的 Python 环境与运行原 MPMD Worker 的 torch-npu 环境可以不同；`build_exporter.py` 使用训练 Python 的 ABI。日历生成器把该 checkout 的日历构造、屏障规划和绑定代码直接编入扩展。
3. 使用单卡作业训练并导出。训练第一步使用 96 行实际数据。导出后运行原 MPMD 两步，逐项核对 CPU golden，然后生成测试输入、设备输出参考及可移植模型包。

```bash
export SIMPLER_ROOT=/absolute/path/to/simpler
git -C "$SIMPLER_ROOT" rev-parse HEAD  # 本版使用 d23b519134cd8ca7999af0a08480d8795acb8570
export NB_ROOT=/absolute/path/to/python/site-packages/nanobind
export MPMD=/absolute/path/to/original/mpmd/artifact
export FIXTURE=/absolute/path/to/original/128k/fixture
export LITE_OUT="$PWD/build"
export LITE_SRC="$PWD"
# TRAIN_PY 为原 MPMD 运行环境的 Python 解释器
bash "$LITE_SRC/build.sh" "$LITE_OUT"
"$TRAIN_PY" tools/build_exporter.py

# 下列命令在同一个已分配单卡的作业内执行。PYTHONPATH 同时需包含原 MPMD 模型和 Simpler 的模块。
export PYTHONPATH="$LITE_OUT:${PYTHONPATH:-}"
"$TRAIN_PY" "$LITE_SRC/tools/train.py" --mpmd "$MPMD" --fixture "$FIXTURE" --output "$LITE_OUT/prepared"
"$TRAIN_PY" "$LITE_SRC/tools/pack.py" "$LITE_OUT/prepared" "$LITE_OUT/model.bin"
# CPU 上将训练中间包导出成 C++，回读比较通过后才替换目标文件。
bash "$LITE_SRC/tools/export_plan_cpp.sh" "$LITE_OUT/model.bin" "$LITE_OUT/c2a_128k_plan.cpp"
bash "$LITE_SRC/tools/build_launcher.sh" "$LITE_OUT" "$LITE_OUT/c2a_128k_plan.cpp"
"$LITE_OUT/lite_run" "$LITE_OUT/c2a_full.o" "$LITE_OUT/prepared" "$LITE_OUT/native"
```

已有同一算子的热 L2 和配套输入时，可以在 CPU 上重新生成日历。输入 `HOT_L2` 须覆盖同一次 B16/128K forward 的全部 775 个成员，`PREPARED` 指向包含该输入的 `tensors.json`、两步张量和参考输出的目录。每个 worker 内按开始时间恢复 task/block 顺序，物理放置和 MIX 同簇关系由维护工具校验。

```bash
mkdir -p "$LITE_OUT/regenerated"
cp "$PREPARED/tensors.json" "$LITE_OUT/regenerated/"
"$TRAIN_PY" tools/calendar_from_trace.py "$HOT_L2" "$LITE_OUT/regenerated"
"$TRAIN_PY" tools/pack.py "$LITE_OUT/regenerated" "$LITE_OUT/regenerated/model.bin"
bash tools/export_plan_cpp.sh "$LITE_OUT/regenerated/model.bin" "$LITE_OUT/regenerated/plan.cpp"
```

归档格式为 `SLITEC02`。上一版 `SLITEC01` 的分发项为 32 字节；请用对应的热记录重新生成 64 字节分发项的 C++ 日历。发布物中只保存可读 C++。

完成两步核对后，将生成的 `c2a_128k_plan.cpp` 更新到 `model/`。普通构建直接编译这份源码。

复测完整对照时，在同一个单卡作业里运行下列命令。`--output` 使用新的目录。`compare.py` 会完成独立训练和打包，A1、A2 全程保留同一个原 MPMD Worker。B1、B2 分别通过独立 C++ 进程执行，最后将额外诊断采集的 775 个实际物理核位置及核内顺序与同轮训练命中的 MPMD L2 逐项比较。

```bash
"$TRAIN_PY" "$LITE_SRC/tools/compare.py" --mpmd "$MPMD" --fixture "$FIXTURE" \
  --build "$LITE_OUT" --output "$LITE_OUT/comparison-$TASKQUEUE_TASK_ID"
```
