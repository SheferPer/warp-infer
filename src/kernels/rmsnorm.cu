#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../cuda_check.h"
#include "../dump.h"
#include "../gemm_reference.h"
#include "../gpu_timer.h"

constexpr int THREADS = 128;

// One block per row (one token); must be launched with THREADS threads per block.
__global__ void rmsnorm(const float* x, const float* weight, float* y, int dim, float eps)
{
    const float* row_x = x + blockIdx.x * dim;
    float* row_y = y + blockIdx.x * dim;

    // Shared variables cannot be initialized where they are declared, so one thread zeroes it.
    __shared__ float total;
    if(threadIdx.x == 0)
        total = 0.0f;
    __syncthreads();

    // Striding by THREADS makes a warp read adjacent addresses, so its loads coalesce.
    float my_sum = 0.0f;
    for(int j = threadIdx.x; j < dim; j += THREADS)
        my_sum += row_x[j] * row_x[j];

    // Atomic, because a plain += from many threads would lose updates.
    atomicAdd(&total, my_sum);
    // Nobody may read total before every thread has added its part.
    __syncthreads();

    // eps prevents division by zero when the whole row is zeros.
    float rms = sqrtf(total / dim + eps);

    for(int j = threadIdx.x; j < dim; j += THREADS)
        row_y[j] = row_x[j] / rms * weight[j];
}

int main(int argc, char** argv)
{
    // Usage: rmsnorm [rows dim]; the default dim is not a multiple of THREADS, to exercise the edge.
    int rows = 33, dim = 900;
    if(argc == 3)
    {
        rows = std::atoi(argv[1]);
        dim = std::atoi(argv[2]);
    }
    const float eps = 1e-6f;
    int n = rows * dim;

    std::vector<float> h_x(n), h_weight(dim), h_y_gpu(n), h_y_cpu(n);

    // Each row gets a different scale, so using another row's sum would be caught.
    for(int r = 0; r < rows; r++)
        for(int j = 0; j < dim; j++)
            h_x[r * dim + j] = (r + 1) * ((j % 13) - 6) * 0.25f;
    for(int j = 0; j < dim; j++)
        h_weight[j] = 0.5f + (j % 4) * 0.25f;

    float *d_x, *d_weight, *d_y;
    CUDA_CHECK_ERROR(cudaMalloc(&d_x, n * sizeof(float)));
    CUDA_CHECK_ERROR(cudaMalloc(&d_weight, dim * sizeof(float)));
    CUDA_CHECK_ERROR(cudaMalloc(&d_y, n * sizeof(float)));
    CUDA_CHECK_ERROR(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK_ERROR(cudaMemcpy(d_weight, h_weight.data(), dim * sizeof(float), cudaMemcpyHostToDevice));

    float ms = time_kernel_ms([&] { rmsnorm<<<rows, THREADS>>>(d_x, d_weight, d_y, dim, eps); }, 100);
    // Counts x once and y once; the second read of x may come from cache.
    double gb_per_s = 2.0 * n * sizeof(float) / ms * 1e-6;
    printf("rmsnorm: %f ms, %f GB/s\n", ms, gb_per_s);

    CUDA_CHECK_ERROR(cudaMemcpy(h_y_gpu.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));
    dump_floats("rmsnorm_x", h_x);
    dump_floats("rmsnorm_weight", h_weight);
    dump_floats("rmsnorm_y", h_y_gpu);
    CUDA_CHECK_ERROR(cudaFree(d_x));
    CUDA_CHECK_ERROR(cudaFree(d_weight));
    CUDA_CHECK_ERROR(cudaFree(d_y));

    // The reference uses double, so its own rounding error is negligible.
    for(int r = 0; r < rows; r++)
    {
        double sum = 0.0;
        for(int j = 0; j < dim; j++)
            sum += static_cast<double>(h_x[r * dim + j]) * h_x[r * dim + j];
        double rms = std::sqrt(sum / dim + eps);
        for(int j = 0; j < dim; j++)
            h_y_cpu[r * dim + j] = static_cast<float>(h_x[r * dim + j] / rms * h_weight[j]);
    }
    printf("rows=%d, dim=%d\n", rows, dim);
    return matches_cpu("rmsnorm", h_y_gpu, h_y_cpu, dim) ? 0 : EXIT_FAILURE;
}
