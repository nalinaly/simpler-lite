# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
"""兼容旧的设备镜像构建命令。独立构建入口见仓库根目录 build.sh。"""

import argparse
import subprocess
from pathlib import Path


def build(out, jobs):
    subprocess.run(["bash", Path(__file__).with_suffix(".sh"), out, str(jobs)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    build(args.output, args.jobs)
