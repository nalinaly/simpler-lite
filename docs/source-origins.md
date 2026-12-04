# C2A-full 源码来源与署名

| 实现 | 在本仓的位置 | 来源与许可 |
|---|---|---|
| Percounter 逐核日历、MIX 会合、CntNotify、设备计时 | [日历执行](../src/scheduler/calendar_loop.h)、[依赖等待](../src/scheduler/calendar_wait.h)、[日历 ABI](../src/scheduler/calendar_abi.h) | PyPTO Contributors，源自 [Simpler 5a03caab6](https://github.com/hw-native-sys/simpler/tree/5a03caab6873dbb70227fe10381d5c3e70bf0d7b)，适用[仓库根许可证](../LICENSE)。 |
| 业务函数读取的张量描述符、逻辑 block 和 AIV 子核编号 | [张量 ABI](../src/abi/tensor.h)、[设备调用上下文](../src/abi/intrinsic.h) | 与上述 Simpler 版本交换数据所需的字段和对齐，沿用 PyPTO Contributors 署名。 |
| 分页索引打分与 WV/O 使用的设备类型、片上搬运、同步、分页遍历和向量归约 | [类型](../src/kernels/native/gemm_types.hpp)、[设备操作](../src/kernels/native/gemm_device.hpp)、[分页打分](../src/kernels/native/paged_score_helpers.hpp) | DeepSeek，源自 [DeepGEMM-Ascend fd5d22d85](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7)，适用 [MIT 许可证](../src/kernels/native/LICENSE.DeepGEMM)。 |
| 稀疏注意力及索引选择 | [FlashMLA](../src/kernels/flash_mla/kernel_body.h)、[索引选择器](../src/kernels/native/lightning_indexer.cpp) | FlashMLA 的声明见[随源码附带的许可证](../src/kernels/flash_mla/LICENSE.FlashMLA)。索引选择器文件头列出 DeepGEMM-Ascend 和 DeepSelect 的版本、作者和 MIT 全文。 |

A5 的 PTO Tile 操作和 MIX kernel 元数据来自构建机的 CANN Toolkit 9.3.0，设备编译直接读取 `$ASCEND_HOME_PATH/include/pto`。日历导出时使用的原 PyPTO3/Simpler 环境与部署机的构建入口分别见[移植指南](pypto3-to-cann-standalone.md)。
