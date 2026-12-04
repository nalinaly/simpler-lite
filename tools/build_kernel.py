# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
"""由仓内 C++ 和 VPTO 源码构建 A5 C2A-full 的正式及诊断 MIX 镜像。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "src/kernels"


def command(args, log):
    with log.open("w") as f:
        result = subprocess.run(args, stdout=f, stderr=f)
    if result.returncode:
        lines = log.read_text(errors="replace").splitlines()
        errors = [line for line in lines if "error:" in line]
        raise RuntimeError(f"{log}\n" + "\n".join(errors[:8] or lines[-12:]))


def device_flags(role):
    arch = {"aic": "cube", "aiv": "vec"}[role]
    return [
        "-c", "-O3", "-g", "-x", "cce", "-Wall", "-std=c++17", "--cce-aicore-only",
        f"--cce-aicore-arch=dav-c310-{arch}", "-mllvm", "-cce-aicore-stack-size=0x8000",
        "-mllvm", "-cce-aicore-function-stack-size=0x8000", "-mllvm", "-cce-aicore-record-overflow=false",
        "-mllvm", "-cce-aicore-addr-transform", "-mllvm", "-cce-aicore-dcci-insert-for-scalar=false",
        "-fno-jump-tables", "-ffunction-sections", "-fdata-sections",
    ]


def compile_vpto(source, folder, cann_bin, ptoas):
    llvm = folder / (source.stem + ".ll")
    obj = llvm.with_suffix(".o")
    command([ptoas, source, "--pto-arch=a5", "--pto-backend=vpto", "--emit-vpto-llvm-ir",
             "--vmi-fastmath=false", "--enable-vecscope-mem-bar=true", "-o", llvm], llvm.with_suffix(".ptoas.log"))
    command([cann_bin / "bisheng", "--cce-aicore-arch=dav-c310-vec", "--cce-aicore-only", "-O2",
             "--cce-generic-addrspace=off", "-cce-bitcode-is-aicore", "-Wno-override-module", "-dc",
             "--cce-long-scbz=true", "-mllvm", "-cce-dyn-kernel-stack-size=true",
             "-c", "-x", "ir", llvm, "-o", obj], obj.with_suffix(".bisheng.log"))
    return obj


def build(out, jobs):
    cann = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    simpler = Path(os.environ["SIMPLER_ROOT"]).resolve()
    pto = Path(os.environ.get("PTO_ISA_ROOT", simpler / "build/pto-isa")).resolve() / "include"
    deepgemm = Path(os.environ["DEEPGEMM_ASCEND_ROOT"]).resolve() / "deep_gemm/include"
    ptoas = shutil.which("ptoas")
    if not ptoas:
        raise SystemExit("构建 VPTO 需要 PATH 中的 ptoas")
    hbg = simpler / "src/a5/runtime/host_build_graph"
    for header in (hbg / "aicore/calendar_loop.h", pto / "pto/common/kernel_meta.hpp",
                   deepgemm / "deep_gemm/mqa_logits.hpp"):
        if not header.is_file():
            raise SystemExit(f"找不到依赖头文件 {header}")
    includes = [
        hbg / "runtime", pto, pto / "pto", simpler / "simpler_setup/incore",
        simpler / "src/a5/platform/onboard/aicore", simpler / "src/a5/platform/include",
        simpler / "src/common/platform/include", simpler / "src/common/task_interface",
        simpler / "src/common/log/include", simpler / "src/common", hbg / "aicore", hbg / "common",
        hbg.parent, simpler / "src/common/host_build_graph", deepgemm, cann / "asc", cann / "asc/include",
        cann / "asc/include/basic_api", cann / "include",
    ]
    inc = [f"-I{p}" for p in includes]
    tools = cann / "bin"
    work = out / "objects"
    work.mkdir(parents=True, exist_ok=True)
    spec = json.loads((ROOT / "model/c2a_128k.json").read_text())
    sources = json.loads((KERNELS / "sources.json").read_text())
    functions = {int(k): name for k, name in spec["functions"].items()}
    if set(sources) != set(functions.values()):
        raise ValueError("设备源码清单与模型函数表不匹配")

    unique = {}
    aliases = {}
    for fid, name in functions.items():
        member = sources[name]
        key = (member["core"], member["source"], member.get("vpto"))
        aliases[fid] = unique.setdefault(key, fid)

    def compile_member(fid):
        member = sources[functions[fid]]
        folder = work / str(fid)
        folder.mkdir(exist_ok=True)
        obj = folder / "member.o"
        command([tools / "ccec", *device_flags(member["core"]), "-DMEMORY_BASE", "-mllvm",
                 "-cce-vf-aa-between-iters=true", "-fomit-frame-pointer", "-DASCENDC_DUMP=0",
                 f"-Dkernel_entry=c2a_member_{fid}", f"-Dg_tilingKey=c2a_key_{fid}", *inc,
                 KERNELS / member["source"], "-o", obj], folder / "compile.log")
        objects = [obj]
        if "vpto" in member:
            helpers = sorted((KERNELS / member["vpto"]).glob("*.pto"),
                             key=lambda p: int(p.stem.rsplit("_", 1)[1]))
            if not helpers:
                raise ValueError(f"{functions[fid]} 缺少 VPTO 源文件")
            objects.extend(compile_vpto(p, folder, tools, ptoas) for p in helpers)
        return fid, objects

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        objects = dict(pool.map(compile_member, unique.values()))

    for trace in (0, 1):
        roles = []
        for role in ("aic", "aiv"):
            folder = work / role
            folder.mkdir(exist_ok=True)
            selected = [fid for fid, name in functions.items() if sources[name]["core"] == role]
            ids = sorted({aliases[i] for i in selected})
            (folder / "members.h").write_text(
                '#include "cce_aicore_intrinsics.h"\n#include <stdint.h>\n'
                + "\n".join(f'extern "C" __aicore__ void c2a_member_{i}(__gm__ int64_t*);' for i in ids)
                + "\nstatic inline __aicore__ void run_member(unsigned id, __gm__ int64_t *args) {\n    switch (id) {\n"
                + "\n".join(f"    case {i}: c2a_member_{aliases[i]}(args); return;" for i in selected)
                + "\n    default: trap();\n    }\n}\n"
            )
            entry = folder / f"entry{trace}.o"
            command([tools / "ccec", *device_flags(role), f"-DLITE_TRACE={trace}", f"-I{folder}", *inc,
                     ROOT / "src/mix_entry.cpp", "-o", entry], folder / f"entry{trace}.log")
            symbols = subprocess.check_output(["nm", "-u", entry], text=True).split()
            for fid in ids:
                if f"c2a_member_{fid}" not in symbols:
                    raise ValueError(f"{entry} 缺少对业务入口 {fid} 的引用")
            # AIC 和 AIV 的设备指令集不同，各自完成局部链接后只导出对应的 MIX 入口。
            combined = folder / f"role{trace}.o"
            command([tools / "ld.lld", "-r", entry, *(p for i in ids for p in objects[i]), "-o", combined],
                    folder / f"link{trace}.log")
            local = folder / f"local{trace}.o"
            command([tools / "llvm-objcopy", "--keep-global-symbol", f"c2a_full_0_mix_{role}", combined, local],
                    folder / f"symbols{trace}.log")
            roles.append(local)
        target = out / ("c2a_trace.o" if trace else "c2a_full.o")
        command([tools / "ld.lld", "-m", "aicorelinux", "-Ttext=0", "-static", "-n", *roles, "-o", target],
                work / f"final{trace}.log")
        print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    build(args.output.resolve(), args.jobs)
