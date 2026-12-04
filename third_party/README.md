# A5 设备头文件

独立构建直接编译仓内的源码。下表所列头文件来自 CANN 9.3 在 AIC、AIV 两种目标上实际读取的依赖。保留上游目录布局、文件内的版权声明和项目许可证。

| 来源 | 本仓用途 | 固定版本及许可证 |
|---|---|---|
| Simpler | 设备日历 ABI、通知、核间同步、张量与设备平台定义。设备执行主循环位于 [src/scheduler/calendar_loop.h](../src/scheduler/calendar_loop.h)。 | [5a03caab6](https://github.com/hw-native-sys/simpler/tree/5a03caab6873dbb70227fe10381d5c3e70bf0d7b) · [许可证](simpler/LICENSE) |
| PTO ISA | A5 Tile 操作和 MIX 入口元数据。 | [01439aa71](https://github.com/hw-native-sys/pto-isa/tree/01439aa71c1affc1751d60efa55324978bcfc533) · [许可证](pto-isa/LICENSE) · [上游声明](pto-isa/Third_Party_Open_Source_Software_Notice) |
| DeepGEMM-Ascend | 分页打分及 WV/O 使用的设备类型和操作。 | [fd5d22d85](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7) · [许可证](DeepGEMM-Ascend/LICENSE) |

CANN Toolkit 和 Linux 系统头文件由构建机提供。
