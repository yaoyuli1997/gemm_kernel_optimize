#pragma once
#include "gemm_utils.cuh"

// V2: Shared Memory Tiling — A/B 的 16x16 tile 协作加载到 smem, 减少全局访存

#define V2_TILE_SIZE 16

__global__ void gemm_v2_smem_tiling(const __half* __restrict__ A,
                                     const __half* __restrict__ B,
                                     float* __restrict__ C,
                                     int M, int N, int K)
{
    // tile 仍以 float 存放: 全局 load 是 half, 进 smem 前转成 float,
    // 之后的计算路径与 V1 完全一致 (ffma)。
    __shared__ float sA[V2_TILE_SIZE][V2_TILE_SIZE];
    __shared__ float sB[V2_TILE_SIZE][V2_TILE_SIZE];

    int row = blockIdx.y * V2_TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * V2_TILE_SIZE + threadIdx.x;
    float sum = 0.0f;

    // 沿 K 维度遍历, 每次处理一个 tile
    for (int bk = 0; bk < K; bk += V2_TILE_SIZE) {
        // 协作加载: 每个线程加载一个元素到共享内存
        // 边界处理: 越界位置写 0, 保证不发生越界读、也不污染合法输出的累加
        sA[threadIdx.y][threadIdx.x] =  // 全局 -> 共享: tile 内复用 ⭐
            (row < M && bk + threadIdx.x < K)
                ? __half2float(A[row * K + bk + threadIdx.x]) : 0.0f;
        sB[threadIdx.y][threadIdx.x] =
            (bk + threadIdx.y < K && col < N)
                ? __half2float(B[(bk + threadIdx.y) * N + col]) : 0.0f;
        __syncthreads();  // 等待所有线程完成加载, smem tile 就绪 ⭐

        // 在共享内存中做计算
        #pragma unroll
        for (int k = 0; k < V2_TILE_SIZE; k++) {
            sum += sA[threadIdx.y][k] * sB[k][threadIdx.x];  // 计算读 smem, 不再绕全局内存 ⭐
        }
        __syncthreads();  // 确保计算完成后再加载下一块
    }

    C[row * N + col] = sum;  // 标量写回累加结果 ⭐
}

inline void launch_v2_smem(const __half* d_A, const __half* d_B, float* d_C,
                           int M, int N, int K)
{
    dim3 block(V2_TILE_SIZE, V2_TILE_SIZE);
    dim3 grid((N + V2_TILE_SIZE - 1) / V2_TILE_SIZE,
              (M + V2_TILE_SIZE - 1) / V2_TILE_SIZE);
    gemm_v2_smem_tiling<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}
