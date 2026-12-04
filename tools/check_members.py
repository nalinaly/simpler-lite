# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-2.0
"""对照热 MPMD 与独立 MIX 诊断镜像中每个物理核的业务成员和执行顺序。"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def check(trace, members):
    original = defaultdict(list)
    raw = json.loads(trace.read_text())
    for e in sorted(raw["aicore_tasks"], key=lambda e: e[3]):
        original[e[0]].append((e[1], e[7]))
    seen = defaultdict(list)
    last = {}
    with members.open() as f:
        for row in csv.DictReader(f):
            w, t, b, s, e = (int(row[k]) for k in ("worker", "task", "block", "start", "end"))
            if s < last.get(w, 0) or e < s:
                raise ValueError(f"核 {w} 的成员区间异常")
            seen[w].append((t, b))
            last[w] = e
    n = sum(map(len, seen.values()))
    if n != 775 or set(seen) != set(range(96)) or original != seen:
        raise ValueError(
            f"排布不一致，实际成员数 {n}，差异核数 {sum(original[w] != seen[w] for w in original)}"
        )
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mpmd", type=Path)
    p.add_argument("members", type=Path)
    args = p.parse_args()
    print("逐核成员顺序一致", check(args.mpmd, args.members))
