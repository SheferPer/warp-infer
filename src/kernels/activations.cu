#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../cuda_check.h"
#include "../dump.h"
#include "../gemm_reference.h"
#include "../gpu_timer.h"

__global__ void silu(const float* x, float* y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        y[i] = x[i] / (1.0f + expf(-x[i]));
    }
}

int main()
{
    // 2^24 floats per array: far above L2, so we measure DRAM.
    int n = 1 << 24;
    std::vector<float> h_x(n), h_y_gpu(n), h_y_cpu(n);

    // Evenly spaced inputs in [-10, 10) cover both the flat and the linear part.
    for(int i = 0; i < n; i++)
        h_x[i] = -10.0f + 20.0f * i / n;

    float *d_x, *d_y;
    CUDA_CHECK_ERROR(cudaMalloc(&d_x, n * sizeof(float)));
    CUDA_CHECK_ERROR(cudaMalloc(&d_y, n * sizeof(float)));
    CUDA_CHECK_ERROR(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    float ms = time_kernel_ms([&] { silu<<<blocks, threads>>>(d_x, d_y, n); }, 100);
    // One read and one write per element.
    double gb_per_s = 2.0 * n * sizeof(float) / ms * 1e-6;
    printf("silu: %f ms, %f GB/s\n", ms, gb_per_s);

    CUDA_CHECK_ERROR(cudaMemcpy(h_y_gpu.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));
    dump_floats("silu_x", h_x);
    dump_floats("silu_y", h_y_gpu);
    CUDA_CHECK_ERROR(cudaFree(d_x));
    CUDA_CHECK_ERROR(cudaFree(d_y));

    // An equivalent formula in double, so the check does not repeat the kernel's own expression.
    for(int i = 0; i < n; i++)
    {
        double x = h_x[i];
        h_y_cpu[i] = static_cast<float>(x * 0.5 * (1.0 + std::tanh(x / 2.0)));
    }
    return matches_cpu("silu", h_y_gpu, h_y_cpu, n) ? 0 : EXIT_FAILURE;
}
