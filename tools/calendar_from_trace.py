# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
"""从一次热 PGO 的 L2 记录提取逐核顺序，用维护端的 Simpler 生成日历。"""
import argparse
import json
from pathlib import Path

import _lite_export


def export(trace, output):
    model = json.loads((Path(__file__).resolve().parents[1] / "model/c2a_128k.json").read_text())
    records = json.loads(trace.read_text())["aicore_tasks"]
    workers = [[] for _ in range(96)]
    ends = [0] * len(workers)
    for row in sorted(records, key=lambda r: r[3]):
        worker, task, _, start, end = row[:5]
        if not 0 <= worker < len(workers) or start < ends[worker] or end <= start:
            raise ValueError("核内时间区间无效或有重叠")
        workers[worker].append((task, row[7]))
        ends[worker] = end
    tasks = [[t["id"], *t["kernels"], t["blocks"], int(t["sync_start"]),
              len(t["tensors"]), len(t["scalars"]), *t["predecessors"]] for t in model["tasks"]]
    plan = _lite_export.export_plan(workers, tasks)
    output.mkdir(parents=True, exist_ok=True)
    (output / "calendar.bin").write_bytes(plan.pop("state"))
    (output / "calendar.json").write_text(json.dumps(plan, indent=2) + "\n")
    print("已导出", plan, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.trace, args.output)
