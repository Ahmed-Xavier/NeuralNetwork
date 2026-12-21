"""Find the newest evo run folder containing best_checkpoint.npz."""
from __future__ import annotations

import os
import sys


def find_latest_checkpoint(runs_dir: str = "evo/runs") -> str | None:
    if not os.path.isdir(runs_dir):
        return None
    candidates = []
    for entry in os.scandir(runs_dir):
        if not entry.is_dir():
            continue
        ckpt = os.path.join(entry.path, "best_checkpoint.npz")
        if os.path.isfile(ckpt):
            candidates.append((os.path.getmtime(ckpt), os.path.abspath(ckpt)))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def main() -> None:
    runs_dir = sys.argv[1] if len(sys.argv) > 1 else "evo/runs"
    ckpt = find_latest_checkpoint(runs_dir)
    if ckpt is None:
        sys.exit(1)
    print(ckpt)


if __name__ == "__main__":
    main()
