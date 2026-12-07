#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../cuda_check.h"
#include "../gemm_reference.h"
#include "../gpu_timer.h"

__global__ void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K)
{
    // x is the fastest-varying thread index, so mapping it to columns makes a warp write adjacent addresses.
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    // The grid is rounded up to whole blocks, so edge threads can fall outside C.
    if(row >= M || col >= N)
        return;

    // A register accumulator avoids a DRAM round trip on every iteration.
    float sum = 0.0f;
    for(int k = 0; k < K; k++)
        sum += A[row * K + k] * B[k * N + col];
    C[row * N + col] = sum;
}

int main(int argc, char** argv)
{
    // Usage: gemm_naive [M K N]; the odd default sizes exercise the bounds check.
    int M = 33, K = 65, N = 129;
    if(argc == 4)
    {
        M = std::atoi(argv[1]);
        K = std::atoi(argv[2]);
        N = std::atoi(argv[3]);
    }

    std::vector<float> h_A(M * K), h_B(K * N), h_C_gpu(M * N), h_C_cpu(M * N);

    // Small integers keep every sum exact in float, so any mismatch is a real bug.
    for(int i = 0; i < M * K; i++)
        h_A[i] = i % 7;
    for(int i = 0; i < K * N; i++)
        h_B[i] = i % 5;

    float *d_A, *d_B, *d_C;
    CUDA_CHECK_ERROR(cudaMalloc(&d_A, h_A.size() * sizeof(float)));
    CUDA_CHECK_ERROR(cudaMalloc(&d_B, h_B.size() * sizeof(float)));
    CUDA_CHECK_ERROR(cudaMalloc(&d_C, h_C_gpu.size() * sizeof(float)));

    CUDA_CHECK_ERROR(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK_ERROR(cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    // x covers columns (N) and y covers rows (M), matching the kernel's mapping.
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    float ms = time_kernel_ms([&] { gemm_naive<<<grid, block>>>(d_A, d_B, d_C, M, N, K); }, 20);
    // One multiply and one add per (row, col, k); FLOP per ms times 1e-6 gives GFLOP/s.
    double gflops = 2.0 * M * N * K / ms * 1e-6;
    printf("gemm_naive: %f ms, %f GFLOP/s\n", ms, gflops);

    CUDA_CHECK_ERROR(cudaMemcpy(h_C_gpu.data(), d_C, h_C_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK_ERROR(cudaFree(d_A));
    CUDA_CHECK_ERROR(cudaFree(d_B));
    CUDA_CHECK_ERROR(cudaFree(d_C));

    gemm_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), M, N, K);
    printf("M=%d, K=%d, N=%d\n", M, K, N);
    return matches_cpu("gemm_naive", h_C_gpu, h_C_cpu, N) ? 0 : EXIT_FAILURE;
}
