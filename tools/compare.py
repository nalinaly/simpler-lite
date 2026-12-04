# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
"""在同一卡上验证 A×5、B×5、B×5、A×5 和 775 项逐核放置。"""

import csv
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import argparse

import torch
from c2a_full_attention import CACHES, OUTPUTS
from c2a_full_attention import c2a_torch_fixture as fx
from c2a_full_attention.run_c2a_full_attention import copy_values
from train import main as train
from pack import pack
from check_members import check


def compare(args, op, values, first):
    exp = args.output
    model = exp / "model.bin"
    pack(exp, model)
    tools = Path(__file__).resolve().parent
    plan_cpp = exp / "c2a_128k_plan.cpp"
    subprocess.run(["bash", tools / "export_plan_cpp.sh", model, plan_cpp], check=True)
    subprocess.run(["bash", tools / "build_launcher.sh", exp / "host", plan_cpp], check=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = {}

    def native(label, trace=False):
        dest = exp / label
        binary = args.build / ("c2a_trace.o" if trace else "c2a_full.o")
        subprocess.run([exp / "host/lite_run", binary, exp, dest], check=True, env=env)
        with (dest / "timing.csv").open() as f:
            return [{k: float(v) for k, v in r.items() if k != "run"} for r in csv.DictReader(f)]

    origin = json.loads((exp / "train-2/chip_swimlane_records.json").read_text())

    def owners(raw):
        return [(r[0], r[1], r[7]) for r in sorted(raw["aicore_tasks"], key=lambda x: (x[0], x[3]))]

    reference = owners(origin)
    for seg in ("A1", "B1", "B2", "A2"):
        if seg.startswith("B"):
            readings = native(seg)
        else:
            readings = []
            for i in range(5):
                copy_values(values, first, (*CACHES, *OUTPUTS, *fx.DYNAMIC_INPUTS))
                torch.npu.synchronize()
                dest = exp / seg / str(i + 1)
                dest.mkdir(parents=True)
                op._runtime.config.enable_chip_swimlane = 2
                op._runtime.config.output_prefix = str(dest.resolve())
                op(**values)
                torch.npu.synchronize()
                op.prepare_capture()
                raw = json.loads((dest / "chip_swimlane_records.json").read_text())
                if owners(raw) != reference:
                    raise ValueError("MPMD 正式测量的逐核排布发生变化")
                rows = raw["aicore_tasks"]
                wall = (
                    (max(r[4] for r in rows) - min(r[3] for r in rows))
                    * 1e6
                    / raw["metadata"]["clock_freq_hz"]
                )
                readings.append({"incore_us": wall})
        result[seg] = {"readings": readings, "mean_us": mean(r["incore_us"] for r in readings)}
        print(seg, result[seg]["mean_us"], flush=True)
    native("member-trace", True)
    matched = check(exp / "train-2/chip_swimlane_records.json", exp / "member-trace/members.csv")
    summary = {
        label: mean(r["incore_us"] for seg in (label + "1", label + "2") for r in result[seg]["readings"])
        for label in ("A", "B")
    }
    report = dict(
        device=int(os.environ["TASK_DEVICE"]),
        job=os.environ.get("TASKQUEUE_TASK_ID"),
        members=matched,
        batch=16,
        dspark=5,
        history=131072,
        segments=result,
        means_us=summary,
    )
    (exp / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "mpmd", "fixture", "build"):
        p.add_argument("--" + key, type=Path, required=True)
    train(p.parse_args(), compare)
