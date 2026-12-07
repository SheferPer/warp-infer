
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include "../cuda_check.h"


__global__ void add_gpu(const float* a, const float* b, float* c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i<n)
        c[i] = a[i] + b[i];
}


int main()
{
    // 2^24 floats per array (~201MB total): far above L2, so we measure DRAM; also the largest n where float holds i exactly.
    int n = 1 << 24;
    const int iterations = 100;
    std::vector<float> h_a(n), h_b(n), h_c(n);

    for(int i = 0; i < n; i++)
    {
        h_a[i] = i;
        h_b[i] = 2*i;
    }
    float* d_a;
    CUDA_CHECK_ERROR(cudaMalloc(&d_a, n * sizeof(float)));
    float* d_b;
    CUDA_CHECK_ERROR(cudaMalloc(&d_b, n * sizeof(float)));
    float* d_c;
    CUDA_CHECK_ERROR(cudaMalloc(&d_c, n * sizeof(float)));

    CUDA_CHECK_ERROR(cudaMemcpy(d_a, h_a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK_ERROR(cudaMemcpy(d_b, h_b.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    
    cudaEvent_t start, stop;

    // Warm-up: first launch pays one-time init costs; keep them out of the timing.
    add_gpu<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK_ERROR(cudaGetLastError());
    CUDA_CHECK_ERROR(cudaDeviceSynchronize());

    CUDA_CHECK_ERROR(cudaEventCreate(&start));
    CUDA_CHECK_ERROR(cudaEventCreate(&stop));

    // Events are timestamps placed in the GPU's work queue, so they measure GPU time, not CPU launch time.
    CUDA_CHECK_ERROR(cudaEventRecord(start));
    for(int it = 0; it < iterations; it++)
        add_gpu<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK_ERROR(cudaEventRecord(stop));
    CUDA_CHECK_ERROR(cudaGetLastError());
    CUDA_CHECK_ERROR(cudaEventSynchronize(stop));

    float ms = 0;
    CUDA_CHECK_ERROR(cudaEventElapsedTime(&ms, start, stop));
    // Average over many launches to reduce timing noise.
    ms /= iterations;
    // 2 reads (a, b) + 1 write (c) per element; double avoids int overflow for large n.
    double bytes = 3.0 * n * sizeof(float);
    double gb_per_s = (bytes / ms) * 1e-6;

    CUDA_CHECK_ERROR(cudaEventDestroy(start));
    CUDA_CHECK_ERROR(cudaEventDestroy(stop));
    printf("Time: %f ms, Bandwidth: %f GB/s\n", ms, gb_per_s);

    CUDA_CHECK_ERROR(cudaMemcpy(h_c.data(), d_c, n * sizeof(float), cudaMemcpyDeviceToHost));

    for(int i = 0; i < n; i++)
    {
        if(h_c[i] != 3*i)
        {
            printf("Error at index %d: %f + %f != %f\n", i, h_a[i], h_b[i], h_c[i]);
            return -1;
        }
    }
    printf("Success\n");

    

    CUDA_CHECK_ERROR(cudaFree(d_a));
    CUDA_CHECK_ERROR(cudaFree(d_b));
    CUDA_CHECK_ERROR(cudaFree(d_c));

    

}