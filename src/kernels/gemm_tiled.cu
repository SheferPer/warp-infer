#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../cuda_check.h"
#include "../gemm_reference.h"
#include "../gpu_timer.h"

constexpr int TILE = 16;

// Must be launched with TILE x TILE blocks.
__global__ void gemm_tiled(const float* A, const float* B, float* C, int M, int N, int K)
{
    __shared__ float tile_A[TILE][TILE];
    __shared__ float tile_B[TILE][TILE];

    int col = blockIdx.x * TILE + threadIdx.x;
    int row = blockIdx.y * TILE + threadIdx.y;
    float sum = 0.0f;

    // No early return: every thread must help load the tiles and reach each barrier.
    for(int k0 = 0; k0 < K; k0 += TILE)
    {
        // x walks the contiguous dimension of both matrices, so the loads coalesce; zeros pad the edges.
        int a_k = k0 + threadIdx.x;
        tile_A[threadIdx.y][threadIdx.x] = (row < M && a_k < K) ? A[row * K + a_k] : 0.0f;
        int b_k = k0 + threadIdx.y;
        tile_B[threadIdx.y][threadIdx.x] = (b_k < K && col < N) ? B[b_k * N + col] : 0.0f;
        __syncthreads();

        for(int k = 0; k < TILE; k++)
            sum += tile_A[threadIdx.y][k] * tile_B[k][threadIdx.x];
        // Nobody may overwrite the tiles while another thread is still reading them.
        __syncthreads();
    }

    if(row < M && col < N)
        C[row * N + col] = sum;
}

int main(int argc, char** argv)
{
    // Usage: gemm_tiled [M K N]; the odd default sizes exercise the edge padding.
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

    dim3 block(TILE, TILE);
    // x covers columns (N) and y covers rows (M), matching the kernel's mapping.
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    float ms = time_kernel_ms([&] { gemm_tiled<<<grid, block>>>(d_A, d_B, d_C, M, N, K); }, 20);
    // One multiply and one add per (row, col, k); FLOP per ms times 1e-6 gives GFLOP/s.
    double gflops = 2.0 * M * N * K / ms * 1e-6;
    printf("gemm_tiled: %f ms, %f GFLOP/s\n", ms, gflops);

    CUDA_CHECK_ERROR(cudaMemcpy(h_C_gpu.data(), d_C, h_C_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK_ERROR(cudaFree(d_A));
    CUDA_CHECK_ERROR(cudaFree(d_B));
    CUDA_CHECK_ERROR(cudaFree(d_C));

    gemm_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), M, N, K);
    printf("M=%d, K=%d, N=%d\n", M, K, N);
    return matches_cpu("gemm_tiled", h_C_gpu, h_C_cpu, N) ? 0 : EXIT_FAILURE;
}
