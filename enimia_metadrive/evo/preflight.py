"""Startup preflight check for launch.bat (no stack traces, no auto-installs)."""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys

REQUIRED_PACKAGES = [
    ("metadrive", "metadrive-simulator"),
    ("numpy", "numpy"),
    ("websockets", "websockets"),
    ("gymnasium", "gymnasium"),
    ("psutil", "psutil"),
    ("cv2", "opencv-python"),
]


def check_packages() -> bool:
    ok = True
    missing = []
    for mod, pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(pkg)
            ok = False
    if ok:
        print("[OK] Required Python packages found.")
    else:
        print(f"[ERROR] Missing required packages: {', '.join(missing)}")
        print("        Please install them manually (launch.bat does not install packages).")
    return ok


def check_gpu_memory(pop_size: int, mb_per_car: int = 500) -> None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        )
        line = out.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        name = parts[0]
        free_mb = float(parts[1])
        total_mb = float(parts[2])
        needed_mb = float(pop_size * mb_per_car)
        print(f"[OK] GPU: {name} ({free_mb:.0f} MB free / {total_mb:.0f} MB total).")
        if free_mb < needed_mb:
            print(
                f"[WARNING] Free GPU memory ({free_mb:.0f} MB) is below ~{needed_mb:.0f} MB "
                f"recommended for {pop_size} cars (~{mb_per_car} MB/car)."
            )
            print("          Consider lowering the population size if workers run out of memory.")
    except Exception:
        print("[INFO] Could not query GPU memory (nvidia-smi unavailable). Continuing anyway.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Preflight environment check for ENIMIA MetaDrive.")
    ap.add_argument("--pop-size", type=int, default=12, help="Population size for VRAM estimate")
    ap.add_argument("--gpu-only", action="store_true", help="Only run the GPU memory check")
    args = ap.parse_args()

    if args.gpu_only:
        check_gpu_memory(args.pop_size)
        return

    print(f"[OK] Python {sys.version.split()[0]} ({sys.executable})")
    if not check_packages():
        sys.exit(1)
    check_gpu_memory(args.pop_size)


if __name__ == "__main__":
    main()
