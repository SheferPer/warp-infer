#pragma once

#include "cuda_check.h"

// Returns the average GPU time of one launch, in milliseconds.
template <typename Launch>
float time_kernel_ms(Launch launch, int iterations)
{
    // Warm-up: the first launch pays one-time init costs.
    launch();
    CUDA_CHECK_ERROR(cudaGetLastError());
    CUDA_CHECK_ERROR(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK_ERROR(cudaEventCreate(&start));
    CUDA_CHECK_ERROR(cudaEventCreate(&stop));

    // Events are timestamps in the GPU's work queue, so they measure GPU time, not CPU launch time.
    CUDA_CHECK_ERROR(cudaEventRecord(start));
    for(int it = 0; it < iterations; it++)
        launch();
    CUDA_CHECK_ERROR(cudaEventRecord(stop));
    CUDA_CHECK_ERROR(cudaGetLastError());
    CUDA_CHECK_ERROR(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK_ERROR(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK_ERROR(cudaEventDestroy(start));
    CUDA_CHECK_ERROR(cudaEventDestroy(stop));
    return ms / iterations;
}
