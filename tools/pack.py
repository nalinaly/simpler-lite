# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
"""生成无进程地址的模型包。所有指针只在 Host prepare 时绑定一次。"""

import argparse
import json
from pathlib import Path
import struct

import _lite_export
from simpler.task_interface import DataType

ROOT = Path(__file__).resolve().parents[1]
SIZES = {
    "UINT8": 1,
    "FP8E4M3FN": 1,
    "FP8E8M0": 1,
    "BFLOAT16": 2,
    "INT32": 4,
    "FLOAT32": 4,
    "INT64": 8,
    "INT16": 2,
}


def align(x, n):
    return (x + n - 1) // n * n


def pack(plan, output):
    spec = json.loads((ROOT / "model/c2a_128k.json").read_text())
    calendar = json.loads((plan / "calendar.json").read_text())
    tensors = json.loads((plan / "tensors.json").read_text())
    inputs = {t["name"]: i for i, t in enumerate(tensors)}
    blob = bytearray((plan / "calendar.bin").read_bytes())
    stats = align(len(blob), 128)
    blob.extend(bytes(stats + 96 * _lite_export.lane_result_size - len(blob)))

    def alloc(n, a):
        pos = align(len(blob), a)
        blob.extend(bytes(pos + n - len(blob)))
        return pos

    # 重定位条目记录目标字段、来源类型、来源下标和字节偏移。
    refs = []

    def ref(at, kind, index, off):
        struct.pack_into("<Q", blob, at, 0)
        refs.append((at, kind, index, off))

    task_patches = {}
    for i in range(0, stats, 8):
        v = struct.unpack_from("<Q", blob, i)[0]
        if 0x4000000000000000 <= v < 0x4000000000000000 + 32 * calendar["notify_count"]:
            index, alias = divmod(v - 0x4000000000000000, 32)
            ref(i, 2, index, alias)
        elif 0x5000000000000000 <= v <= 0x5000000000000000 + spec["tasks"][-1]["id"]:
            task_patches.setdefault(v - 0x5000000000000000, []).append(i)
    scratch = {}
    fixups = []
    for t in spec["tasks"]:
        desc = []
        for name, dtype, n, origin, shape, strides in t["tensors"]:
            size = n * SIZES[dtype]
            pos = alloc(128, 128)
            blob[pos : pos + 128] = _lite_export.tensor_descriptor(
                DataType[dtype].value, size, origin, shape, strides
            )
            desc.append(pos)
            if name in inputs:
                ix = inputs[name]
                if tensors[ix]["bytes"] < size:
                    raise ValueError(name)
                ref(pos, 1, ix, 0)
            else:
                if not name.startswith("temp"):
                    raise ValueError(name)
                if scratch.setdefault(name, size) != size:
                    raise ValueError(f"临时区容量冲突 {name}")
                fixups.append((pos, name))
        if len(desc) + len(t["scalars"]) > 48:
            raise ValueError("原核参数溢出")
        args = alloc(48 * 8, 64)
        for pos in task_patches.pop(t["id"]):
            ref(pos, 0, 0, args)
        for i, pos in enumerate(desc):
            ref(args + 8 * i, 0, 0, pos)
        for i, v in enumerate(t["scalars"], len(desc)):
            struct.pack_into("<Q", blob, args + 8 * i, v)
    if task_patches:
        raise ValueError("日历包含未知任务")
    total = len(blob)
    offsets = {}
    for name, size in scratch.items():
        total = align(total, 512)
        offsets[name] = total
        total += size
    for pos, name in fixups:
        ref(pos, 0, 0, offsets[name])
    header = struct.pack(
        "<8s6Q3I4x",
        b"SLITEC01",
        len(blob),
        total,
        stats,
        calendar["error_offset"],
        _lite_export.lane_result_size,
        calendar["members"],
        len(tensors),
        len(refs),
        calendar["notify_count"],
    )
    with output.open("wb") as f:
        f.write(header)
        for t in tensors:
            name = t["name"].encode()
            if len(name) >= 64:
                raise ValueError(t["name"])
            f.write(struct.pack("<64sQII", name, t["bytes"], t["writable"], t["dynamic"]))
        for row in refs:
            f.write(struct.pack("<4I", *row))
        f.write(blob)
    print(f"模型包 {len(blob)} 字节，工作区 {total} 字节，{calendar['notify_count']} 个通知")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    pack(a.plan, a.output)
