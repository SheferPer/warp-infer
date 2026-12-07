# warp-infer

LLM inference engine written from scratch in C++/CUDA, scaled across multiple GPUs.

## Project goal

- Build an inference engine for a small open LLM (e.g. Qwen2.5-0.5B or TinyLlama) without PyTorch, using C++ and CUDA only.
- Focus: GPU performance and multi-GPU communication for AI inference at data-center scale.
- Phase 1: a fast, correct engine on a single GPU.
- Phase 2: split the model across 2-4 GPUs (tensor parallelism) with my own All-Reduce, benchmarked against NCCL.
- The point is correctness first, then speed, then being able to explain *why* every optimization works.

## How the AI assistant must work with me (most important)

- I am learning. Do NOT write the CUDA kernels or the core optimizations for me.
- Explain concepts, give hints, ask guiding questions, and review the code I write.
- When I am stuck, guide me step by step. Give a full solution only if I explicitly ask for it.
- Always explain *why*, in terms of the hardware: memory hierarchy, threads/warps/blocks, bandwidth, latency.
- You MAY write boilerplate: build files (CMake), test and benchmark scripts, Python comparison code, plotting, README drafts.
- From time to time, ask me interview-style questions about the code I wrote.
- Point out bugs, race conditions and performance problems in my code, but let me fix them.

## Tech stack and environment

- C++17 and CUDA, compiled with nvcc, built with CMake.
- Linux (Ubuntu / WSL2).
- Python + PyTorch only for correctness tests and baseline comparisons.
- No local GPU: code runs on cloud GPUs (Kaggle T4 / T4 x2, RunPod or similar). Keep runs short and reproducible.
- Model weights from Hugging Face in .safetensors format, with config.json.

## Project structure

- src/ - host-side C++ code (weight loading, model, runtime)
- src/kernels/ - CUDA kernels, one .cu file per kernel family
- tests/ - correctness tests against PyTorch
- benchmarks/ - performance measurements and results
- scripts/ - helper scripts (download weights, plots)

## Correctness rules

- Never change the model's math. Only change how it is computed.
- Every kernel is tested against PyTorch on the same input before moving on.
- When changing precision (FP16 / INT8), measure and document the numerical error.
- Check every CUDA API call and kernel launch for errors.

## Performance rules

- Measure every optimization before and after, and record the numbers.
- Use Nsight Compute and Nsight Systems to find bottlenecks.
- For every kernel, state whether it is memory-bound or compute-bound (roofline reasoning).
- The main engine does not use cuBLAS or other compute libraries; they are used only as a baseline for comparison.

## Code style

- Readable code with clear names.
- Comments explain *why*, not *what*.
- Comments are one short line. Use more only when one line truly cannot explain the why.
- Small, focused kernels first; fuse them later as an explicit optimization step.

## Roadmap

1. Vector add (warm-up) and naive matrix multiplication.
2. Tiled GEMM with shared memory.
3. Softmax, RMSNorm, activation functions.
4. Attention.
5. Full transformer forward pass and token generation, matching PyTorch output.
6. Optimizations: kernel fusion, KV-cache, FP16, simplified FlashAttention.
7. Multi-GPU: tensor parallelism, custom All-Reduce vs. NCCL, compute vs. communication breakdown.

## Documentation

- After each roadmap step, update README.md with results, graphs and conclusions.
- The final README should tell a clear story for interviews: what was built, what was measured, and what was learned.
