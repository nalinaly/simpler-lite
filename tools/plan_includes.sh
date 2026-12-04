# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
# 使用设备端同一套字段定义和对齐方式。
sim_src="$root/third_party/simpler/src"
plan_includes=("-I$root/src" "-I$sim_src/common" "-I$sim_src/common/task_interface"
    "-I$sim_src/a5/runtime/host_build_graph/runtime" "-I$sim_src/a5/runtime/host_build_graph/common"
    "-I$sim_src/a5/runtime" "-I$sim_src/common/platform/include" "-I$sim_src/a5/platform/include")
