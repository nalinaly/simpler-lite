# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
"""构建原业务对象与 Percounter 执行器共用的 Ascend C MIX ELF。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess

from pypto.runtime import device_runner
from pypto.runtime.kernel_compiler import KernelCompiler

ROOT = Path(__file__).resolve().parents[1]


def command(args, log):
    with log.open("w") as f:
        p = subprocess.run(args, stdout=f, stderr=f)
    if p.returncode:
        errors = [s for s in log.read_text(errors="replace").splitlines() if "error:" in s]
        raise RuntimeError(f"{log}: " + ("\n".join(errors[:8]) or log.read_text()[-1600:]))


def build(base, out, jobs):
    simpler = Path(os.environ["SIMPLER_ROOT"]).resolve()
    hbg = simpler / "src/a5/runtime/host_build_graph"
    cache = Path(os.environ["SIMPLER_CACHE"])
    cfg = runpy.run_path(str(base / "kernel_config.py"))
    spec = json.loads((ROOT / "model/c2a_128k.json").read_text())
    abi = json.loads((base / "c2a_abi.json").read_text())
    if abi != json.loads((ROOT / "model/inputs.json").read_text()):
        raise ValueError("需要第 2 层 C2A-full 的 58 参数 deepinfer_packed ABI")
    kernels = [k for k in cfg["KERNELS"] if str(k["func_id"]) in spec["functions"]]
    if {str(k["func_id"]): k["name"] for k in kernels} != spec["functions"]:
        raise ValueError("编译产物的任务入口与 B16 128K 模型不匹配")
    cc = KernelCompiler(platform="a5")
    sdk = cc.sdk.ccec
    pto = Path(device_runner.ensure_pto_isa_root()) / "include"
    work = out / "objects"
    work.mkdir(parents=True, exist_ok=True)
    unique = {}
    alias = {}
    for k in kernels:
        key = (
            k["core_type"],
            k["source"],
            tuple(k.get("vpto_sources", ())),
            tuple(k.get("extra_include_dirs", ())),
        )
        alias[k["func_id"]] = unique.setdefault(key, k)["func_id"]

    def member(k):
        fid = k["func_id"]
        p = Path(k["source"])
        d = work / str(fid)
        d.mkdir(exist_ok=True)
        code = p.read_text()
        if p.name == "entry_wvo.cpp":
            code = code.replace('#include "entry.cpp"', p.with_name("entry.cpp").read_text())
        code, count = re.subn(r"\bkernel_entry\b", f"c2a_member_{fid}", code)
        if not count:
            raise ValueError(f"{p} 缺少核入口")
        src = d / "member.cpp"
        src.write_text(f"#define g_tilingKey c2a_key_{fid}\n" + code)
        obj = d / "member.o"
        inc = [
            hbg / "runtime",
            pto,
            pto / "pto",
            *cc.get_incore_include_dirs(),
            *cc.get_kernel_include_dirs("host_build_graph"),
            p.parent,
            *k.get("extra_include_dirs", ()),
        ]
        command(
            [
                sdk.cxx_path,
                *sdk.get_compile_flags(core_type=k["core_type"]),
                "-ffunction-sections",
                "-fdata-sections",
                "-fomit-frame-pointer",
                "-DASCENDC_DUMP=0",
                *(f"-I{x}" for x in inc),
                "-o",
                obj,
                src,
            ],
            d / "compile.log",
        )
        helpers = k.get("vpto_sources", ())
        return fid, [obj, *(cc._compile_vpto_helpers(helpers, d) if helpers else [])]

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        objects = dict(pool.map(member, unique.values()))

    # 上游仅在这个调用点以旧加载器给出的绝对地址调用；其余日历解释、等待、发布直接编译原代码。
    upstream = (hbg / "aicore/lane_loop.h").read_text()
    call = "    call.kernel(call.arguments);"
    if upstream.count(call) != 1:
        raise ValueError("当前 Simpler 的调用 ABI 与固定版本不同")
    upstream = upstream.replace(
        call,
        """    const auto lite_id = static_cast<unsigned>(reinterpret_cast<uint64_t>(call.kernel) - 1);
#if LITE_TRACE
    auto *records = reinterpret_cast<__gm__ lite::LaneResult *>(
        reinterpret_cast<__gm__ uint8_t *>(cfg.control) + ((cfg.control->image_bytes + 127) & ~uint64_t{127}));
    const unsigned owner = cfg.cluster_lane == 0 ? cfg.cluster_index : 32 + 2 * cfg.cluster_index + cfg.cluster_lane - 1;
    const uint32_t index = records[owner].count++;
    if (index >= lite::max_rows) { percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS); return false; }
    auto &member_record = records[owner].rows[index];
    member_record.task = extra->task_id;
    member_record.block = cfg.lane_context->local.block_idx;
    member_record.begin = get_sys_cnt();
#endif
    run_member(lite_id,call.arguments);
#if LITE_TRACE
    member_record.end = get_sys_cnt();
#endif""",
    )
    # 首末业务计时与 MPMD L2 同边界，末时间取业务函数返回时刻。
    upstream = upstream.replace(
        "timing_enabled || slot != nullptr ? get_sys_cnt_aicore() : 0;", "get_sys_cnt_aicore();"
    )
    upstream = upstream.replace(
        "cfg.work_window.end_cycle = end_time;", "cfg.work_window.end_cycle = kernel_end;"
    )
    (work / "lite_lane_loop.h").write_text('#include "records.h"\n' + upstream)
    recipe = (cache / "aicore/CMakeFiles/aicore_kernel.dir/build.make").read_text().splitlines()
    linker = Path(sdk.linker_path)
    for trace in (0, 1):
        roles = []
        for role in ("aic", "aiv"):
            folder = work / role
            folder.mkdir(exist_ok=True)
            selected = [k["func_id"] for k in kernels if k["core_type"] == role]
            ids = sorted({alias[i] for i in selected})
            (folder / "members.h").write_text(
                '#include "cce_aicore_intrinsics.h"\n#include <stdint.h>\n'
                + "\n".join(f'extern "C" __aicore__ void c2a_member_{i}(__gm__ int64_t*);' for i in ids)
                + "\nstatic inline __aicore__ void run_member(unsigned id, __gm__ int64_t *args) {switch(id){\n"
                + "\n".join(f"case {i}: c2a_member_{alias[i]}(args); return;" for i in selected)
                + "\ndefault: trap();}}\n"
            )
            arch = "cube" if role == "aic" else "vec"
            template = next(
                shlex.split(l)
                for l in recipe
                if "bin/ccec " in l and l.endswith("/unprofiled.cpp") and f"dav-c310-{arch}" in l
            )
            cmd = template[: template.index("-MD")]
            main = folder / f"entry{trace}.o"
            command(
                [
                    *cmd,
                    "-fno-jump-tables",
                    "-ffunction-sections",
                    "-fdata-sections",
                    f"-DLITE_TRACE={trace}",
                    f"-I{ROOT / 'src'}",
                    f"-I{work}",
                    f"-I{folder}",
                    f"-I{hbg / 'aicore'}",
                    f"-I{pto}",
                    ROOT / "src/mix_entry.cpp",
                    "-o",
                    main,
                ],
                folder / f"entry{trace}.log",
            )
            symbols = subprocess.check_output(["nm", "-u", main], text=True)
            for i in ids:
                if f"c2a_member_{i}" not in symbols.split():
                    raise ValueError(f"{main} 未引用业务核 {i}")
            # 分角色局部化，避免两条 ISA 上同名的弱内联函数在最终链接时合并。
            combined = folder / f"role{trace}.o"
            command(
                [linker, "-r", main, *(o for fid in ids for o in objects[fid]), "-o", combined],
                folder / f"link{trace}.log",
            )
            local = folder / f"local{trace}.o"
            command(
                [
                    Path(linker).with_name("llvm-objcopy"),
                    "--keep-global-symbol",
                    f"c2a_full_0_mix_{role}",
                    combined,
                    local,
                ],
                folder / f"symbols{trace}.log",
            )
            roles.append(local)
        target = out / ("c2a_trace.o" if trace else "c2a_full.o")
        command(
            [linker, "-m", "aicorelinux", "-Ttext=0", "-static", "-n", *roles, "-o", target],
            work / f"final{trace}.log",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mpmd", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    build(args.mpmd.resolve(), args.output.resolve(), args.jobs)
