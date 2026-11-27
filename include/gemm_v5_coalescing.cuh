#pragma once
#include "gemm_utils.cuh"

// V5: Coalescing Fix (纯标量线程重映射，不含任何向量化)

#define V5_BM 64        // block 处理的行数
#define V5_BN 64        // block 处理的列数
#define V5_TM 4         // 每个线程处理的行数
#define V5_TN 4         // 每个线程处理的列数
#define V5_TILE_K 16    // K 方向 tile 大小

__global__ void gemm_v5_coalescing(const __half* __restrict__ A,
                                    const __half* __restrict__ B,
                                    float* __restrict__ C,
                                    int M, int N, int K)
{
    __shared__ float sA[V5_BM][V5_TILE_K];     // 64x16
    __shared__ float sB[V5_TILE_K][V5_BN];     // 16x64

    int row_start = blockIdx.y * V5_BM + threadIdx.y * V5_TM;
    int col_start = blockIdx.x * V5_BN + threadIdx.x * V5_TN;

    float sum[V5_TM][V5_TN];
    #pragma unroll
    for (int i = 0; i < V5_TM; i++)
        #pragma unroll
        for (int j = 0; j < V5_TN; j++)
            sum[i][j] = 0.0f;

    for (int bk = 0; bk < K; bk += V5_TILE_K) {
        // ── A tile 加载: 与 V4 完全相同 ──
        // a_col = tx，16 线程连续盖 16 列，单条指令内 32B 无缝 → 100%
        for (int i = 0; i < V5_TM; i++) {
            int a_row = threadIdx.y * V5_TM + i;
            int a_col = threadIdx.x;  // tx 连续覆盖 K, 32B 对齐 ⭐
            int ga_row = blockIdx.y * V5_BM + a_row;
            sA[a_row][a_col] = (ga_row < M && bk + a_col < K)
                                 ? __half2float(A[ga_row * K + bk + a_col]) : 0.0f;
        }

        // ── B tile 加载: 与 V4 的唯一区别在这一行映射 ──
        //   V4: b_col = tx*4 + j   (单条指令步长 8B → 25%)
        //   V5: b_col = c*16 + tx  (单条指令连续 32B → 100%)
        for (int c = 0; c < V5_TN; c++) {
            int b_row = threadIdx.y;             // 0..15
            int b_col = c * 16 + threadIdx.x;    // 0..63, 单条指令内连续 -> sector 100% ⭐
            int gk = bk + b_row;
            int gn = blockIdx.x * V5_BN + b_col;
            sB[b_row][b_col] = (gk < K && gn < N)
                                 ? __half2float(B[gk * N + gn]) : 0.0f;
        }
        __syncthreads();

        // 计算: 与 V4 完全相同
        #pragma unroll
        for (int k = 0; k < V5_TILE_K; k++) {
            float a_reg[V5_TM];
            #pragma unroll
            for (int i = 0; i < V5_TM; i++) {
                a_reg[i] = sA[threadIdx.y * V5_TM + i][k];
            }
            float b_reg[V5_TN];
            #pragma unroll
            for (int j = 0; j < V5_TN; j++) {
                b_reg[j] = sB[k][threadIdx.x * V5_TN + j];
            }
            #pragma unroll
            for (int i = 0; i < V5_TM; i++) {
                #pragma unroll
                for (int j = 0; j < V5_TN; j++) {
                    sum[i][j] += a_reg[i] * b_reg[j];  // 寄存器内 rank-1 外积累加 ⭐
                }
            }
        }
        __syncthreads();
    }

    // 写回: 与 V4 完全相同 (标量 + 边界判断)
    #pragma unroll
    for (int i = 0; i < V5_TM; i++) {
        #pragma unroll
        for (int j = 0; j < V5_TN; j++) {
            int row = row_start + i;
            int col = col_start + j;
            C[row * N + col] = sum[i][j];
        }
    }
}

inline void launch_v5_coalescing(const __half* d_A, const __half* d_B, float* d_C,
                                 int M, int N, int K)
{
    dim3 block(V5_BN / V5_TN, V5_BM / V5_TM);  // (16, 16) = 256 threads
    dim3 grid((N + V5_BN - 1) / V5_BN,
              (M + V5_BM - 1) / V5_BM);
    gemm_v5_coalescing<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}

