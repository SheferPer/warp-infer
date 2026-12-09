# warp-infer

LLM inference engine written from scratch in C++/CUDA, scaled across multiple GPUs.
No PyTorch and no cuBLAS in the engine: every kernel is hand-written, tested against a reference, and measured.

## Roadmap

| Step | Content | Status |
|---|---|---|
| 1 | Vector add, naive GEMM | Done: correct and measured on T4 |
| 2 | Tiled GEMM with shared memory | Done: correct and measured on T4 |
| 3 | Softmax, RMSNorm, activations | Next |
| 4 | Attention | |
| 5 | Full forward pass and token generation, matching PyTorch | |
| 6 | Optimizations: kernel fusion, KV-cache, FP16, simplified FlashAttention | |
| 7 | Multi-GPU: tensor parallelism, custom All-Reduce vs. NCCL | |

## Hardware

All results are on an NVIDIA Tesla T4 (Kaggle, one GPU of a T4 x2 machine).

| Spec | Value |
|---|---|
| Architecture | Turing, sm_75, 40 SMs |
| FP32 peak | ~8.1 TFLOP/s (2560 cores x 2 FLOP x 1.59 GHz boost) |
| Memory bandwidth peak | 320 GB/s (GDDR6) |
| L2 cache | 4 MB |
| Power cap | 70 W |
| Ridge point | 8100 / 320 ≈ 25 FLOP/byte |

A kernel with arithmetic intensity below ~25 FLOP/byte is memory-bound on this GPU; above it, compute-bound.

## How to run

```bash
nvcc -O3 -arch=sm_75 src/kernels/gemm_tiled.cu -o gemm_tiled
./gemm_tiled                  # odd default sizes: correctness check of the edge handling
./gemm_tiled 1024 1024 1024   # M K N: size used for timing
```

## Methodology

- **Correctness:** every GEMM result is compared element by element to a CPU reference (`src/gemm_reference.h`).
  Inputs are small integers, so every sum is exact in float and any mismatch is a real bug, not rounding.
- **Timing:** `cudaEvent` timestamps around many launches, after one warm-up launch, averaged (`src/gpu_timer.h`).
  Only the kernel is timed: no host-device copies, allocation or CPU reference.
- **Metrics:** GB/s for memory-bound kernels (bytes moved / time), GFLOP/s for GEMM (2·M·N·K / time).
- Raw output of every run is kept in `benchmarks/results/`.

## Results: steps 1-2

Raw output: [benchmarks/results/2026-12-07_t4_step1-2.txt](benchmarks/results/2026-12-07_t4_step1-2.txt)

### Vector add (memory-bound)

| n | Time | Bandwidth | % of 320 GB/s |
|---|---|---|---|
| 2^24 floats (201 MB moved) | 0.766 ms | 262.7 GB/s | 82% |

One add per 12 bytes moved (0.083 FLOP/byte), far below the ridge point, so bandwidth is the only meaningful metric.
82% of the theoretical peak is close to what a simple streaming kernel can reach in practice.

### GEMM, FP32

| Kernel | M=K=N | Time | GFLOP/s | % of 8.1 TFLOP/s |
|---|---|---|---|---|
| naive | 1024 | 6.45 ms | 333 | 4.1% |
| naive | 2048 | 42.78 ms | 402 | 5.0% |
| tiled (TILE=16) | 1024 | 3.27 ms | 656 | 8.1% |
| tiled (TILE=16) | 2048 | 29.54 ms | 582 | 7.2% |

Speedup of tiled over naive: **1.97x** at 1024, **1.45x** at 2048.

The 33x65x129 correctness runs (~8-10 µs) are dominated by launch overhead and are not used as performance numbers.

## Analysis

### Naive GEMM runs 4-5x above its DRAM roofline

Each FMA (2 FLOP) reads two floats (8 bytes) from global memory: 0.25 FLOP/byte.
If every read came from DRAM, the limit would be 0.25 x 320 GB/s = **80 GFLOP/s**. Measured: **333-402 GFLOP/s**.

**Why it beats the DRAM roofline.** The 80 GFLOP/s limit assumes every load comes from DRAM. In practice, many loads hit in L1 or L2.
Each element of A is read by all N threads in its row of C, and each element of B by all M threads in its column, so the same address is requested many times.
Threads that need the same data run close together in time (same block, or neighboring blocks scheduled together), so a repeated request often arrives while the data is still in the cache.
This reuse is not planned or guaranteed: it depends on the scheduling order and on matrix size versus cache size.

### Tiled GEMM is 2x faster, not 16x

Tiling raises the global-memory intensity by a factor of TILE: 16x fewer global loads in theory.
The real speedup is much smaller, for two reasons:

1. The naive kernel was already getting most of its data from the caches (see above), so the real baseline was much better than the 16x estimate assumes.
2. The inner loop of the tiled kernel still does 2 shared-memory loads per FMA.
   The bottleneck moved from DRAM to shared memory and instruction issue inside the SM.
   *Hypothesis, to confirm with Nsight Compute.*

**Why only ~8% of peak.** Tiling removes the DRAM bottleneck by reusing each loaded value 16 times, but the inner loop still reads 2 floats from shared memory per FMA.
Per SM and per clock, the 64 cores could do 64 FMAs, which need 128 floats, while shared memory delivers only 32 (one per bank). So the cores can work at most 25% of the time: a ceiling of ~2 TFLOP/s.
The measured 656 GFLOP/s is about a third of that ceiling. *Hypothesis, to confirm with Nsight Compute:* the rest is lost to loading the next tile from DRAM, waiting at `__syncthreads`, and non-FMA instructions (shared loads, address math, loop control).

### Open question: why is tiled slower at 2048 than at 1024?

Not resolved yet. Candidates:

- **Thermal / power throttling:** the T4 is capped at 70 W and lowers its clock under sustained load; the 2048 run is ~9x longer.
- **Measurement noise:** one run per size is not enough.

Next check: repeat each size several times while logging `nvidia-smi --query-gpu=clocks.sm --format=csv`.

## Lessons so far

- A paper estimate is only as good as its assumption about the bottleneck. I expected 16x from tiling and measured 2x, because both assumptions were wrong: the naive kernel was not reading everything from DRAM (the caches helped), and removing DRAM did not remove the memory limit.
- Removing one bottleneck exposes the next: after tiling, shared memory bandwidth became the limit (25% ceiling).
