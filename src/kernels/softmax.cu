#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../cuda_check.h"
#include "../dump.h"
#include "../gpu_timer.h"

constexpr int THREADS = 128;

// One block per row; must be launched with THREADS threads per block.
__global__ void softmax_atomic(const float* x, float* y, int dim)
{
    const float* row_x = x + blockIdx.x * dim;
    float* row_y = y + blockIdx.x * dim;

    // One slot per thread, because CUDA has no atomicMax for float.
    __shared__ float slots[THREADS];
    __shared__ float row_max;
    __shared__ float total;
    if(threadIdx.x == 0)
        total = 0.0f;
    __syncthreads();

    // Starts at -infinity, not 0, because every score in the row may be negative.
    float my_max = -INFINITY;
    for(int j = threadIdx.x; j < dim; j += THREADS)
        my_max = fmaxf(my_max, row_x[j]);

    slots[threadIdx.x] = my_max;
    // Thread 0 may not read the slots before every thread has written its own.
    __syncthreads();
    if(threadIdx.x == 0)
    {
        row_max = slots[0];
        for(int t = 1; t < THREADS; t++)
            row_max = fmaxf(row_max, slots[t]);
    }
    // Nobody may read row_max before thread 0 has finished.
    __syncthreads();

    // Subtracting row_max keeps e^x in (0, 1] and does not change the result.
    float my_sum = 0.0f;
    for(int j = threadIdx.x; j < dim; j += THREADS)
        my_sum += expf(row_x[j] - row_max);

    // Atomic, because a plain += from many threads would lose updates.
    atomicAdd(&total, my_sum);
    // Nobody may read total before every thread has added its part.
    __syncthreads();

    for(int j = threadIdx.x; j < dim; j += THREADS)
        row_y[j] = expf(row_x[j] - row_max) / total;
}

// Same as softmax_atomic, except for how the partial sums are combined.
__global__ void softmax_slots(const float* x, float* y, int dim)
{
    const float* row_x = x + blockIdx.x * dim;
    float* row_y = y + blockIdx.x * dim;

    // One slot per thread, because CUDA has no atomicMax for float.
    __shared__ float slots[THREADS];
    __shared__ float row_max;
    __shared__ float total;

    // Starts at -infinity, not 0, because every score in the row may be negative.
    float my_max = -INFINITY;
    for(int j = threadIdx.x; j < dim; j += THREADS)
        my_max = fmaxf(my_max, row_x[j]);

    slots[threadIdx.x] = my_max;
    // Thread 0 may not read the slots before every thread has written its own.
    __syncthreads();
    if(threadIdx.x == 0)
    {
        row_max = slots[0];
        for(int t = 1; t < THREADS; t++)
            row_max = fmaxf(row_max, slots[t]);
    }
    // Nobody may read row_max before thread 0 has finished.
    __syncthreads();

    // Subtracting row_max keeps e^x in (0, 1] and does not change the result.
    float my_sum = 0.0f;
    for(int j = threadIdx.x; j < dim; j += THREADS)
        my_sum += expf(row_x[j] - row_max);

    // Safe to reuse: the barrier above guarantees thread 0 is done reading the maxima.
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

    for(int j = threadIdx.x; j < dim; j += THREADS)
        row_y[j] = expf(row_x[j] - row_max) / total;
}

// Purely relative, because probabilities are tiny and an absolute tolerance would hide errors.
bool matches_reference(const char* name, const std::vector<float>& gpu, const std::vector<double>& cpu, int dim)
{
    for(size_t i = 0; i < cpu.size(); i++)
    {
        // Written as !(<=) so that a NaN counts as a failure.
        if(!(std::fabs(gpu[i] - cpu[i]) <= 1e-5 * cpu[i]))
        {
            printf("%s: error at row %zu, col %zu: gpu %g, cpu %g\n", name, i / dim, i % dim, gpu[i], cpu[i]);
            return false;
        }
    }
    printf("%s: success\n", name);
    return true;
}

int main(int argc, char** argv)
{
    // Usage: softmax [rows dim]; the default dim is not a multiple of THREADS, to exercise the edge.
    int rows = 33, dim = 900;
    if(argc == 3)
    {
        rows = std::atoi(argv[1]);
        dim = std::atoi(argv[2]);
    }
    int n = rows * dim;

    std::vector<float> h_x(n), h_y_atomic(n), h_y_slots(n);
    std::vector<double> h_y_cpu(n);

    // Row offsets of -200..200 make e^x overflow or underflow unless the maximum is subtracted.
    for(int r = 0; r < rows; r++)
        for(int j = 0; j < dim; j++)
            h_x[r * dim + j] = (r % 5 - 2) * 100.0f + ((j * 7 + r) % 41 - 20) * 0.25f;

    float *d_x, *d_y;
    CUDA_CHECK_ERROR(cudaMalloc(&d_x, n * sizeof(float)));
    CUDA_CHECK_ERROR(cudaMalloc(&d_y, n * sizeof(float)));
    CUDA_CHECK_ERROR(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    auto measure = [&](const char* name, std::vector<float>& h_y, auto launch) {
        // All-ones bytes are NaN, so output left over from the other version cannot pass the check.
        CUDA_CHECK_ERROR(cudaMemset(d_y, 0xFF, n * sizeof(float)));
        float ms = time_kernel_ms(launch, 100);
        // Counts x once and y once; the repeated reads of x may come from cache.
        double gb_per_s = 2.0 * n * sizeof(float) / ms * 1e-6;
        printf("%s: %f ms, %f GB/s\n", name, ms, gb_per_s);
        CUDA_CHECK_ERROR(cudaMemcpy(h_y.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));
    };
    printf("rows=%d, dim=%d\n", rows, dim);
    measure("softmax_atomic", h_y_atomic, [&] { softmax_atomic<<<rows, THREADS>>>(d_x, d_y, dim); });
    measure("softmax_slots", h_y_slots, [&] { softmax_slots<<<rows, THREADS>>>(d_x, d_y, dim); });

    dump_floats("softmax_x", h_x);
    dump_floats("softmax_atomic_y", h_y_atomic);
    dump_floats("softmax_slots_y", h_y_slots);
    CUDA_CHECK_ERROR(cudaFree(d_x));
    CUDA_CHECK_ERROR(cudaFree(d_y));

    // The reference uses double, so its own rounding error is negligible.
    for(int r = 0; r < rows; r++)
    {
        const float* row = &h_x[r * dim];
        double row_max = *std::max_element(row, row + dim);
        double sum = 0.0;
        for(int j = 0; j < dim; j++)
            sum += std::exp(row[j] - row_max);
        for(int j = 0; j < dim; j++)
            h_y_cpu[r * dim + j] = std::exp(row[j] - row_max) / sum;
    }
    bool atomic_ok = matches_reference("softmax_atomic", h_y_atomic, h_y_cpu, dim);
    bool slots_ok = matches_reference("softmax_slots", h_y_slots, h_y_cpu, dim);
    return atomic_ok && slots_ok ? 0 : EXIT_FAILURE;
}
