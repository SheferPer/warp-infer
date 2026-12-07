#pragma once

#include <cmath>
#include <cstdio>
#include <vector>

// Same parameter order as the kernels, so the calls cannot silently disagree.
inline void gemm_cpu(const float* A, const float* B, float* C, int M, int N, int K)
{
    for(int row = 0; row < M; row++)
    {
        for(int col = 0; col < N; col++)
        {
            float sum = 0.0f;
            for(int k = 0; k < K; k++)
                sum += A[row * K + k] * B[k * N + col];
            C[row * N + col] = sum;
        }
    }
}

inline bool matches_cpu(const char* name, const std::vector<float>& gpu, const std::vector<float>& cpu, int N)
{
    for(size_t i = 0; i < cpu.size(); i++)
    {
        // Relative tolerance, because float rounding error grows with the size of the value.
        float tolerance = 1e-5f * std::fabs(cpu[i]) + 1e-5f;
        // Written as !(<=) so that a NaN counts as a failure.
        if(!(std::fabs(gpu[i] - cpu[i]) <= tolerance))
        {
            printf("%s: error at row %zu, col %zu: gpu %f, cpu %f\n", name, i / N, i % N, gpu[i], cpu[i]);
            return false;
        }
    }
    printf("%s: success\n", name);
    return true;
}
