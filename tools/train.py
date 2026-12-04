# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
"""构建期在原 MPMD 命中 PGO 后导出日历、输入和两步板端参考。"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from c2a_full_attention import C2AFullAttention, ARGUMENTS, CACHES, OUTPUTS
from c2a_full_attention import c2a_torch_fixture as fx
from c2a_full_attention.run_c2a_full_attention import upload_inputs, copy_values


def save_tensor(path, tensor):
    tensor.contiguous().view(torch.uint8).cpu().numpy().tofile(path)


def main(args, after_training=None):
    import _lite_export

    assigned = os.environ["TASK_DEVICE"]
    if not assigned.isdecimal():
        raise ValueError("需要队列分配一张 A5")
    device = torch.device("npu", int(assigned))
    torch.npu.set_device(device)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "TASK_DEVICE").write_text(assigned + "\n")
    model = json.loads((Path(__file__).resolve().parents[1] / "model/c2a_128k.json").read_text())
    manifest = json.loads((args.fixture / "manifest.json").read_text())
    if (manifest["history"], manifest["batch"]) != (131072, 16):
        raise ValueError("需要第 2 层 B16、128K fixture")
    first, second = (fx.load_case(args.fixture, i) for i in (1, 2))
    with torch.inference_mode(), C2AFullAttention(args.mpmd, device) as op:
        values = upload_inputs(first, device, pack_wvo=True)
        cfg = op._runtime.config

        def reset():
            copy_values(values, first, (*CACHES, *OUTPUTS, *fx.DYNAMIC_INPUTS))

        for i in range(3):
            reset()
            dest = out / f"train-{i}"
            dest.mkdir(exist_ok=True)
            cfg.enable_chip_swimlane = 2
            cfg.output_prefix = str(dest.resolve())
            op(**values)
            torch.npu.synchronize()
            op.prepare_capture()
        rt = op._runtime
        slot = rt.worker._identity_registry[rt.handle.digest].slot_id
        rows = [
            [
                t["id"],
                *t["kernels"],
                t["blocks"],
                int(t["sync_start"]),
                len(t["tensors"]),
                len(t["scalars"]),
                *t["predecessors"],
            ]
            for t in model["tasks"]
        ]
        plan = _lite_export.export_plan(rt.worker._chip_worker, slot, rows)
        (out / "calendar.bin").write_bytes(plan.pop("state"))
        (out / "calendar.json").write_text(json.dumps(plan, indent=2) + "\n")
        print("已导出", plan, flush=True)
        cfg.enable_chip_swimlane = 0
        reset()
        previous = None
        for step in (1, 2):
            if step == 2:
                copy_values(values, second, fx.DYNAMIC_INPUTS)
            folder = out / f"step{step}"
            folder.mkdir(exist_ok=True)
            for name in ARGUMENTS if step == 1 else fx.DYNAMIC_INPUTS:
                save_tensor(folder / (name + ".bin"), values[name])
            op(**values)
            torch.npu.synchronize()
            op.prepare_capture()
            gold = out / f"expected{step}"
            gold.mkdir(exist_ok=True)
            actual = {
                k: values[k].view(torch.uint8).cpu().view(values[k].dtype) for k in (*CACHES, *OUTPUTS)
            }
            checked = fx.validate(args.fixture, step, actual, previous=previous)
            if not all(v["passed"] for v in checked.values()) or checked["topk_indices"][
                "exact_order_rows"
            ] != (96 if step == 1 else 52):
                raise ValueError(f"第 {step} 步 MPMD 与 fixture 数值不一致")
            if step == 1:
                previous = fx.cache_snapshot(args.fixture, step, actual)
            (gold / "validation.json").write_text(json.dumps(checked, indent=2) + "\n")
            for name, tensor in actual.items():
                save_tensor(gold / (name + ".bin"), tensor)
        meta = [
            dict(
                name=k,
                bytes=values[k].numel() * values[k].element_size(),
                writable=k in (*CACHES, *OUTPUTS),
                dynamic=k in fx.DYNAMIC_INPUTS,
            )
            for k in ARGUMENTS
        ]
        (out / "tensors.json").write_text(json.dumps(meta, indent=2) + "\n")

        if after_training is not None:
            after_training(args, op, values, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("mpmd", "fixture", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    main(p.parse_args())
