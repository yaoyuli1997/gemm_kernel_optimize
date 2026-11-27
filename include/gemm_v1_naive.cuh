#pragma once
#include "gemm_utils.cuh"

// V1: Naive GEMM — 每个线程算 C 的一个元素, 作为基线
// A/B fp16, 累加/输出 fp32 (全仓库统一)

#define V1_BLOCK_SIZE 16

__global__ void gemm_v1_naive(const __half* __restrict__ A,
                               const __half* __restrict__ B,
                               float* __restrict__ C,
                               int M, int N, int K)
{
    int row = blockIdx.y * V1_BLOCK_SIZE + threadIdx.y;  // 16x16 block 映射, 一线程一输出元素 ⭐
    int col = blockIdx.x * V1_BLOCK_SIZE + threadIdx.x;

    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        sum += __half2float(A[row * K + k]) * __half2float(B[k * N + col]);  // 2 次全局标量 load / 1 次 FMA, 零复用 ⭐
    }
    C[row * N + col] = sum;  // 标量写回, 无复用无向量化 ⭐
}

// Host wrapper
inline void launch_v1_naive(const __half* d_A, const __half* d_B, float* d_C,
                            int M, int N, int K)
{
    dim3 block(V1_BLOCK_SIZE, V1_BLOCK_SIZE);
    dim3 grid((N + V1_BLOCK_SIZE - 1) / V1_BLOCK_SIZE,
              (M + V1_BLOCK_SIZE - 1) / V1_BLOCK_SIZE);
    gemm_v1_naive<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}
