# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
"""维护端从指定的 Simpler 源码构建日历生成器。部署构建只使用 build.sh。"""
import os
from pathlib import Path
import subprocess
import sysconfig


def build():
    src = Path(os.environ["SIMPLER_ROOT"]).resolve() / "src"
    host = src / "a5/runtime/host_build_graph/host"
    out = Path(os.environ["LITE_OUT"]).resolve()
    nb = Path(os.environ["NB_ROOT"])
    out.mkdir(parents=True, exist_ok=True)
    includes = [host, host / "image", host.parent / "runtime", host.parent / "common",
                src / "a5/runtime", src / "a5/platform/include", src / "common",
                src / "common/platform/include", src / "common/task_interface", src / "common/log/include",
                src / "common/host_build_graph", os.environ["ASCEND_HOME_PATH"] + "/include",
                sysconfig.get_paths()["include"], nb / "include", nb / "ext/robin_map/include"]
    sources = ["calendar_image.cpp", "calendar_template.cpp", "calendar_bind.cpp", "calendar_barriers.cpp"]
    subprocess.run([
        os.environ.get("CXX", "g++"), "-shared", "-fPIC", "-std=c++17", "-O1", "-fvisibility=hidden",
        *(f"-I{x}" for x in includes), str(Path(__file__).with_name("export_plan.cpp")),
        *(str(host / name) for name in sources), str(nb / "src/nb_combined.cpp"), str(src / "common/task_interface/assert_compat.cpp"),
        "-o", str(out / ("_lite_export" + sysconfig.get_config_var("EXT_SUFFIX")))
    ], check=True)


if __name__ == "__main__":
    build()
