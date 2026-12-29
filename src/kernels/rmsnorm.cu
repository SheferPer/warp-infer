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
__global__ void rmsnorm_atomic(const float* x, const float* weight, float* y, int dim, float eps)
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

// Same as rmsnorm_atomic, except for how the partial sums are combined.
__global__ void rmsnorm_slots(const float* x, const float* weight, float* y, int dim, float eps)
{
    const float* row_x = x + blockIdx.x * dim;
    float* row_y = y + blockIdx.x * dim;

    float my_sum = 0.0f;
    for(int j = threadIdx.x; j < dim; j += THREADS)
        my_sum += row_x[j] * row_x[j];

    // One slot per thread, so no two threads ever compete for the same address.
    __shared__ float slots[THREADS];
    __shared__ float total;
    slots[threadIdx.x] = my_sum;
    // Thread 0 may not read the slots before every thread has written its own.
    __syncthreads();
    if(threadIdx.x == 0)
    {
        // A register accumulator avoids a shared memory round trip on every addition.
        float sum = 0.0f;
        for(int t = 0; t < THREADS; t++)
            sum += slots[t];
        total = sum;
    }
    // Nobody may read total before thread 0 has written it.
    __syncthreads();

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

    std::vector<float> h_x(n), h_weight(dim), h_y_atomic(n), h_y_slots(n), h_y_cpu(n);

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

    auto measure = [&](const char* name, std::vector<float>& h_y, auto launch) {
        // All-ones bytes are NaN, so output left over from the other version cannot pass the check.
        CUDA_CHECK_ERROR(cudaMemset(d_y, 0xFF, n * sizeof(float)));
        float ms = time_kernel_ms(launch, 100);
        // Counts x once and y once; the second read of x may come from cache.
        double gb_per_s = 2.0 * n * sizeof(float) / ms * 1e-6;
        printf("%s: %f ms, %f GB/s\n", name, ms, gb_per_s);
        CUDA_CHECK_ERROR(cudaMemcpy(h_y.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));
    };
    printf("rows=%d, dim=%d\n", rows, dim);
    measure("rmsnorm_atomic", h_y_atomic, [&] { rmsnorm_atomic<<<rows, THREADS>>>(d_x, d_weight, d_y, dim, eps); });
    measure("rmsnorm_slots", h_y_slots, [&] { rmsnorm_slots<<<rows, THREADS>>>(d_x, d_weight, d_y, dim, eps); });

    dump_floats("rmsnorm_x", h_x);
    dump_floats("rmsnorm_weight", h_weight);
    dump_floats("rmsnorm_atomic_y", h_y_atomic);
    dump_floats("rmsnorm_slots_y", h_y_slots);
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
    bool atomic_ok = matches_cpu("rmsnorm_atomic", h_y_atomic, h_y_cpu, dim);
    bool slots_ok = matches_cpu("rmsnorm_slots", h_y_slots, h_y_cpu, dim);
    return atomic_ok && slots_ok ? 0 : EXIT_FAILURE;
}
