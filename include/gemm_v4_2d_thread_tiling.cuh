#pragma once
#include "gemm_utils.cuh"

// V4: 2D Thread Tiling

#define V4_BM 64        // block 处理的行数
#define V4_BN 64        // block 处理的列数
#define V4_TM 4         // 每个线程处理的行数
#define V4_TN 4         // 每个线程处理的列数
#define V4_TILE_K 16    // K 方向 tile 大小

__global__ void gemm_v4_2d_tiling(const __half* __restrict__ A,
                                   const __half* __restrict__ B,
                                   float* __restrict__ C,
                                   int M, int N, int K)
{
    // 共享内存: A 的 64x16 tile + B 的 16x64 tile (仍以 float 存放)
    __shared__ float sA[V4_BM][V4_TILE_K];     // 64x16
    __shared__ float sB[V4_TILE_K][V4_BN];      // 16x64

    int row_start = blockIdx.y * V4_BM + threadIdx.y * V4_TM;  // 0..M-1, 2D tiling 每线程 TM×TN 块 ⭐
    int col_start = blockIdx.x * V4_BN + threadIdx.x * V4_TN;  // 0..N-1

    // 每个线程的寄存器累加器: TM x TN
    float sum[V4_TM][V4_TN];
    #pragma unroll
    for (int i = 0; i < V4_TM; i++)
        #pragma unroll
        for (int j = 0; j < V4_TN; j++)
            sum[i][j] = 0.0f;

    for (int bk = 0; bk < K; bk += V4_TILE_K) {
        // 协作加载 A tile: 64x16 = 1024 个元素, 256 个线程每个加载 4 个
        // 边界处理: 越界位置写 0, 保证任意 M/K 下不越界读、不污染累加
        #pragma unroll
        for (int i = 0; i < V4_TM; i++) {
            int a_row = threadIdx.y * V4_TM + i;
            int a_col = threadIdx.x;  // 0..15
            int ga_row = blockIdx.y * V4_BM + a_row;
            sA[a_row][a_col] = (ga_row < M && bk + a_col < K)
                                 ? __half2float(A[ga_row * K + bk + a_col]) : 0.0f;
        }

        // 协作加载 B tile: 16x64 = 1024 个元素, 256 个线程每个加载 4 个
        #pragma unroll
        for (int j = 0; j < V4_TN; j++) {
            int b_row = threadIdx.y;  // 0..15
            int b_col = threadIdx.x * V4_TN + j;
            int gk = bk + b_row;
            int gn = blockIdx.x * V4_BN + b_col;
            sB[b_row][b_col] = (gk < K && gn < N)
                ? __half2float(B[gk * N + gn]) : 0.0f;
        }
        __syncthreads();

        // 计算: 每个线程做 TM x TN 个输出, 每个需要 TILE_K 次 FMA
        #pragma unroll
        for (int k = 0; k < V4_TILE_K; k++) {
            // 加载 A 的 TM 行到寄存器
            float a_reg[V4_TM];
            #pragma unroll
            for (int i = 0; i < V4_TM; i++) {
                a_reg[i] = sA[threadIdx.y * V4_TM + i][k];  // A 驻留寄存器, 复用 TN 次 ⭐
            }
            // 加载 B 的 TN 列到寄存器
            float b_reg[V4_TN];
            #pragma unroll
            for (int j = 0; j < V4_TN; j++) {
                b_reg[j] = sB[k][threadIdx.x * V4_TN + j];  // B 驻留寄存器, 复用 TM 次 ⭐
            }
            // 做外积 (rank-1 update)
            #pragma unroll
            for (int i = 0; i < V4_TM; i++) {
                #pragma unroll
                for (int j = 0; j < V4_TN; j++) {
                    sum[i][j] += a_reg[i] * b_reg[j];  // rank-1 外积: 双向复用 ⭐
                }
            }
        }
        __syncthreads();
    }

    // 写回结果
    #pragma unroll
    for (int i = 0; i < V4_TM; i++) {
        #pragma unroll
        for (int j = 0; j < V4_TN; j++) {
            int row = row_start + i;
            int col = col_start + j;
            C[row * N + col] = sum[i][j];
        }
    }
}

inline void launch_v4_2d_tiling(const __half* d_A, const __half* d_B, float* d_C,
                                int M, int N, int K)
{
    dim3 block(V4_BN / V4_TN, V4_BM / V4_TM);  // (16, 16) = 256 threads
    dim3 grid((N + V4_BN - 1) / V4_BN,
              (M + V4_BM - 1) / V4_BM);
    gemm_v4_2d_tiling<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}

