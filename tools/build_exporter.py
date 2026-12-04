# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
"""使用与训练 Worker 相同的 Host 编译参数和 nanobind ABI 编译离线导出扩展。"""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sysconfig


def build():
    cache = Path(os.environ["SIMPLER_CACHE"])
    src = Path(os.environ["SIMPLER_ROOT"])
    out = Path(os.environ["LITE_OUT"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    jobs = json.loads((cache / "host/compile_commands.json").read_text())
    job = next(j for j in jobs if j["file"].endswith("/runtime_maker.cpp"))
    flags = [s for s in shlex.split(job["command"]) if s.startswith(("-I", "-D"))]
    nb = Path(os.environ["NB_ROOT"])
    includes = [sysconfig.get_paths()["include"], nb / "include", nb / "ext/robin_map/include"]
    lib = src / "build/lib/a5/onboard/host_build_graph"
    command = [
        os.environ.get("CXX", "g++"),
        "-shared",
        "-fPIC",
        "-std=c++17",
        "-O1",
        "-fvisibility=hidden",
        *flags,
        *(f"-I{x}" for x in includes),
        str(Path(__file__).with_name("export_plan.cpp")),
        str(nb / "src/nb_combined.cpp"),
        "-L" + str(lib),
        "-lhost_runtime",
        "-Wl,-rpath," + str(lib),
        "-o",
        str(out / ("_lite_export" + sysconfig.get_config_var("EXT_SUFFIX"))),
    ]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    build()
