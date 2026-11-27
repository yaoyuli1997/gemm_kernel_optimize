#pragma once
#include "gemm_utils.cuh"

// V3: 1D Thread Tiling — 每个线程算 TM=4 个连续列, A 行数据复用 TM 次

#define V3_BM 16        // block 处理的行数
#define V3_BN 64        // block 处理的列数
#define V3_TM 4         // 每个线程处理的列数
#define V3_TILE_K 16    // K 方向 tile 大小

__global__ void gemm_v3_1d_tiling(const __half* __restrict__ A,
                                   const __half* __restrict__ B,
                                   float* __restrict__ C,
                                   int M, int N, int K)
{
    // 共享内存: A 的 16x16 tile + B 的 16x64 tile (仍以 float 存放)
    __shared__ float sA[V3_BM][V3_TILE_K];        // 16x16
    __shared__ float sB[V3_TILE_K][V3_BN];         // 16x64

    int row = blockIdx.y * V3_BM + threadIdx.y;     // 0..M-1
    int col_start = blockIdx.x * V3_BN + threadIdx.x * V3_TM;  // 0..N-1, 1D tiling: 一线程 4 列 ⭐

    float sum[V3_TM];
    #pragma unroll
    for (int i = 0; i < V3_TM; i++) sum[i] = 0.0f;

    for (int bk = 0; bk < K; bk += V3_TILE_K) {
        // 协作加载 A tile: 16x16, 每个线程加载 1 个元素
        // 边界处理: 越界位置写 0
        sA[threadIdx.y][threadIdx.x] =
            (row < M && bk + threadIdx.x < K)
                ? __half2float(A[row * K + bk + threadIdx.x]) : 0.0f;

        // 协作加载 B tile: 16x64
        // 256 个线程加载 16*64=1024 个元素, 每个线程加载 4 个
        #pragma unroll
        for (int j = 0; j < V3_TM; j++) {
            int b_col = threadIdx.x * V3_TM + j;
            int b_row = threadIdx.y;  // 0..15
            int gk = bk + b_row;
            int gn = blockIdx.x * V3_BN + b_col;
            sB[b_row][b_col] = (gk < K && gn < N)  // 协作加载 B 块, 每线程 4 元素 ⭐
                ? __half2float(B[gk * N + gn]) : 0.0f;
        }
        __syncthreads();

        // 计算: 每个线程用 A 的 1 行, 乘 B 的 4 列
        #pragma unroll
        for (int k = 0; k < V3_TILE_K; k++) {
            float a_reg = sA[threadIdx.y][k];  // 只读一次, 复用 TM 次 ⭐
            #pragma unroll
            for (int j = 0; j < V3_TM; j++) {
                sum[j] += a_reg * sB[k][threadIdx.x * V3_TM + j];  // A 复用 4 次的核心 FMA ⭐
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < V3_TM; j++) {
        int col = col_start + j;
        C[row * N + col] = sum[j];
    }
}

inline void launch_v3_1d_tiling(const __half* d_A, const __half* d_B, float* d_C,
                                int M, int N, int K)
{
    dim3 block(V3_BN / V3_TM, V3_BM);  // (16, 16) = 256 threads
    dim3 grid((N + V3_BN - 1) / V3_BN,
              (M + V3_BM - 1) / V3_BM);
    gemm_v3_1d_tiling<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}
