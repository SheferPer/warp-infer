"""Runs each step 3 kernel and compares its output to PyTorch on the same input.

Usage, on a machine with a GPU, nvcc and PyTorch >= 2.4:
    python tests/test_against_pytorch.py
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
ROWS, DIM = 33, 900
# Must match eps in rmsnorm.cu.
EPS = 1e-6
TOLERANCE = 1e-5


def run_kernel(source, args, dump_dir):
    binary = Path(dump_dir) / source
    subprocess.run(
        ["nvcc", "-O3", "-arch=sm_75", str(ROOT / "src" / "kernels" / f"{source}.cu"), "-o", str(binary)],
        check=True,
    )
    subprocess.run(
        [str(binary), *map(str, args)],
        check=True,
        stdout=subprocess.DEVNULL,
        env={**os.environ, "WARP_DUMP_DIR": str(dump_dir)},
    )


def load(dump_dir, name):
    # Double, so that the reference's own rounding error is negligible.
    return torch.from_numpy(np.fromfile(Path(dump_dir) / f"{name}.bin", dtype=np.float32)).double()


def compare(name, ours, reference):
    if ours.shape != reference.shape:
        print(f"{name}: FAILED, shape {tuple(ours.shape)} vs {tuple(reference.shape)}")
        return False
    error = (ours - reference).abs()
    # Relative, because an absolute tolerance would hide errors in tiny probabilities.
    ok = bool((error <= TOLERANCE * reference.abs()).all())
    nonzero = reference != 0
    worst = (error[nonzero] / reference[nonzero].abs()).max().item()
    print(f"{name}: {'match' if ok else 'FAILED'}, {ours.numel()} values, max relative error {worst:.2e}")
    return ok


def main():
    results = []
    with tempfile.TemporaryDirectory() as dump_dir:
        run_kernel("activations", [], dump_dir)
        results.append(compare("silu", load(dump_dir, "silu_y"), F.silu(load(dump_dir, "silu_x"))))

        run_kernel("rmsnorm", [ROWS, DIM], dump_dir)
        x = load(dump_dir, "rmsnorm_x").view(ROWS, DIM)
        weight = load(dump_dir, "rmsnorm_weight")
        reference = F.rms_norm(x, (DIM,), weight=weight, eps=EPS)
        for name in ("rmsnorm_atomic", "rmsnorm_slots"):
            y = load(dump_dir, f"{name}_y").view(ROWS, DIM)
            results.append(compare(name, y, reference))

        run_kernel("softmax", [ROWS, DIM], dump_dir)
        x = load(dump_dir, "softmax_x").view(ROWS, DIM)
        reference = torch.softmax(x, dim=-1)
        for name in ("softmax_atomic", "softmax_slots"):
            y = load(dump_dir, f"{name}_y").view(ROWS, DIM)
            results.append(compare(name, y, reference))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
