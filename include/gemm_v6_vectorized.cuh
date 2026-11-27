#pragma once
#include "gemm_utils.cuh"

// V6: Vectorized Memory Access (向量化访存)

#define V6_BM 64
#define V6_BN 64
#define V6_TM 4
#define V6_TN 4
#define V6_TILE_K 16

__global__ void gemm_v6_vectorized(const __half* __restrict__ A,
                                    const __half* __restrict__ B,
                                    float* __restrict__ C,
                                    int M, int N, int K)
{
    // __align__(16): 让编译器能放心地把 4 个标量 store 合成 STS.128
    __shared__ __align__(16) float sA[V6_BM][V6_TILE_K];      // 64x16, 16B 对齐 → STS.128 ⭐
    __shared__ __align__(16) float sB[V6_TILE_K][V6_BN];      // 16x64

    int row_start = blockIdx.y * V6_BM + threadIdx.y * V6_TM;
    int col_start = blockIdx.x * V6_BN + threadIdx.x * V6_TN;
    int tid       = threadIdx.y * blockDim.x + threadIdx.x;   // 0..255
    int block_row = blockIdx.y * V6_BM;
    int block_col = blockIdx.x * V6_BN;

    float sum[V6_TM][V6_TN];
    #pragma unroll
    for (int i = 0; i < V6_TM; i++)
        #pragma unroll
        for (int j = 0; j < V6_TN; j++)
            sum[i][j] = 0.0f;

    for (int bk = 0; bk < K; bk += V6_TILE_K) {
        // ── A tile: 每线程 4 个 half = 一条 8 字节 load (tid/4 行, (tid%4)*4 列) ──
        // 快路径: warp 内每 4 线程覆盖一行连续 32 字节, sector 利用率 100%
        {
            int a_row  = tid / 4;
            int a_col  = (tid % 4) * 4;
            int ga_row = block_row + a_row;
            // K%4==0 保证 half 偏移是 4 的倍数 -> 字节地址 8 字节对齐 (LDG.64 前提)
            if (ga_row < M && bk + a_col + 3 < K && (K & 3) == 0) {
                float val[4];
                ldg_half4_to_float(&A[ga_row * K + bk + a_col], val);  // 1 条 LDG.64 取 4 个 half ⭐
                sA[a_row][a_col + 0] = val[0];
                sA[a_row][a_col + 1] = val[1];
                sA[a_row][a_col + 2] = val[2];
                sA[a_row][a_col + 3] = val[3];
            } else {
                // 标量回退: 只加载界内元素, 越界位置置零
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    int k = bk + a_col + e;
                    sA[a_row][a_col + e] =
                        (ga_row < M && k < K) ? __half2float(A[ga_row * K + k]) : 0.0f;
                }
            }
        }

        // ── B tile: 每线程 4 个 half = 一条 8 字节 load (tid/16 行, (tid%16)*4 列) ──
        // 这是 V4 -> V6 的主要带宽收益点: 标量版利用率仅 25%
        {
            int b_row  = tid / 16;
            int b_col  = (tid % 16) * 4;
            int gk     = bk + b_row;
            if (gk < K && block_col + b_col + 3 < N && (N & 3) == 0) {
                float val[4];
                ldg_half4_to_float(&B[gk * N + block_col + b_col], val);  // B 侧同样 4 half / load ⭐
                sB[b_row][b_col + 0] = val[0];
                sB[b_row][b_col + 1] = val[1];
                sB[b_row][b_col + 2] = val[2];
                sB[b_row][b_col + 3] = val[3];
            } else {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    int n = block_col + b_col + e;
                    sB[b_row][b_col + e] =
                        (gk < K && n < N) ? __half2float(B[gk * N + n]) : 0.0f;
                }
            }
        }

        __syncthreads();

        // 计算: B 侧 sB[k][tx*4+j] (j=0..3) 连续且 16 字节对齐,
        // 编译器会自动合成 LDS.128; A 侧 sA[row][k] 跨行 stride, 无法向量化
        #pragma unroll
        for (int k = 0; k < V6_TILE_K; k++) {
            float a_reg[V6_TM];
            #pragma unroll
            for (int i = 0; i < V6_TM; i++) {
                a_reg[i] = sA[threadIdx.y * V6_TM + i][k];
            }
            float b_reg[V6_TN];
            #pragma unroll
            for (int j = 0; j < V6_TN; j++) {
                b_reg[j] = sB[k][threadIdx.x * V6_TN + j];
            }
            #pragma unroll
            for (int i = 0; i < V6_TM; i++) {
                #pragma unroll
                for (int j = 0; j < V6_TN; j++) {
                    sum[i][j] += a_reg[i] * b_reg[j];
                }
            }
        }
        __syncthreads();
    }

    // 写回: 快慢双路径
    //   快: 整个 float4 在界内 -> 一条 STG.128 (out 从 sum 构造, 通常无需额外搬运)
    #pragma unroll
    for (int i = 0; i < V6_TM; i++) {
        int row = row_start + i;
        int col = col_start;
        float4 out;
        out.x = sum[i][0];
        out.y = sum[i][1];
        out.z = sum[i][2];
        out.w = sum[i][3];
        *reinterpret_cast<float4*>(&C[row * N + col]) = out;  // 1 条 STG.128 写回 ⭐
    }
}

inline void launch_v6_vectorized(const __half* d_A, const __half* d_B, float* d_C,
                                 int M, int N, int K)
{
    dim3 block(V6_BN / V6_TN, V6_BM / V6_TM);  // (16, 16) = 256 threads
    dim3 grid((N + V6_BN - 1) / V6_BN,
              (M + V6_BM - 1) / V6_BM);
    gemm_v6_vectorized<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}

