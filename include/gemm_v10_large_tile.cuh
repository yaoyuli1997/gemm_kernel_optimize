#pragma once

// V10: 大 tile (128x64) + warp 特化 —— 把"角色分工"和"tile 面积"两个杠杆叠加

#include "gemm_utils.cuh"

#include <cuda_pipeline.h>
#include <mma.h>
#include <cuda_fp16.h>

#define V10_WMMA_M 16
#define V10_WMMA_N 16
#define V10_WMMA_K 16
#define V10_WARPS_M 4
#define V10_WARPS_N 2
#define V10_FRAG_M 2   // 每 warp 在 M 方向做 2 个 WMMA ⭐
#define V10_FRAG_N 2   // 每 warp 在 N 方向做 2 个 WMMA
#define V10_BLOCK_M (V10_WARPS_M * V10_FRAG_M * V10_WMMA_M)  // 128
#define V10_BLOCK_N (V10_WARPS_N * V10_FRAG_N * V10_WMMA_N)  // 64
#define V10_TILE_K 16
#define V10_PAD 8
#define V10_LDA (V10_TILE_K + V10_PAD)   // sA 行步长 (half): 24 -> 48 字节
#define V10_LDB (V10_BLOCK_N + V10_PAD)  // sB 行步长 (half): 72 -> 144 字节

#define V10_NUM_PRODUCERS 2
#define V10_NUM_CONSUMERS (V10_WARPS_M * V10_WARPS_N)          // 8
#define V10_NUM_WARPS (V10_NUM_PRODUCERS + V10_NUM_CONSUMERS)  // 10
#define V10_BLOCK_THREADS (V10_NUM_WARPS * 32)                 // 320

// ────────────────────────────────────────────────────────────
// A tile 异步加载: 128x16 = 4096 B, 1 条生产者 warp (32 线程)
//   每线程 16 个 8 字节 cp.async, 步长 8 行
//   目的字节偏移 = row*48 + a_t_col*2, 48 = 3*16 -> 8 的倍数 ✓
//   要求 K % 4 == 0 才能用 fast path
// ────────────────────────────────────────────────────────────
__device__ __forceinline__ void v10_load_a(__half* sA_buf, const __half* __restrict__ A,
                                            int M, int K, int bk, int lane, int block_row)
{
    int a_t_col = (lane & 3) * 4;   // 0,4,8,12
    int a_t_row = lane >> 2;        // 0..7

    if (block_row + V10_BLOCK_M <= M && bk + V10_TILE_K <= K && (K & 3) == 0) {
        const __half* ga = A + (block_row + a_t_row) * K + bk + a_t_col;
        __half*       sa = sA_buf + a_t_row * V10_LDA + a_t_col;
        #pragma unroll
        for (int i = 0; i < 16; i++) {  // 每线程 16 个 8B chunk 覆盖 128 行 ⭐
            __pipeline_memcpy_async(sa, ga, 8);
            sa += 8 * V10_LDA;
            ga += 8 * K;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int row    = a_t_row + i * 8;
            int ga_row = block_row + row;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int k = bk + a_t_col + e;
                sA_buf[row * V10_LDA + a_t_col + e] =
                    (ga_row < M && k < K) ? A[ga_row * K + k] : __float2half(0.0f);
            }
        }
    }
}

// ────────────────────────────────────────────────────────────
// B tile 异步加载: 16x64 = 2048 B, 1 条生产者 warp (32 线程)
//   每线程 8 个 8 字节 cp.async, 步长 2 行
//   目的字节偏移 = b_row*144 + b_col*2, 144 = 9*16 -> 8 的倍数 ✓
//   要求 N % 4 == 0 才能用 fast path
// ────────────────────────────────────────────────────────────
__device__ __forceinline__ void v10_load_b(__half* sB_buf, const __half* __restrict__ B,
                                            int N, int K, int bk, int lane, int block_col)
{
    int b_row = lane >> 4;           // 0,1
    int b_col = (lane & 15) * 4;     // 0,4,...,60

    if (bk + V10_TILE_K <= K && block_col + V10_BLOCK_N <= N && (N & 3) == 0) {
        const __half* gb = B + bk * N + block_col + b_col;
        __half*       sb = sB_buf + b_row * V10_LDB + b_col;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            __pipeline_memcpy_async(sb, gb, 8);
            sb += 2 * V10_LDB;
            gb += 2 * N;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int b_row_i = b_row + i * 2;
            int k0      = bk + b_row_i;
            int n0      = block_col + b_col;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int n = n0 + e;
                sB_buf[b_row_i * V10_LDB + b_col + e] =
                    (k0 < K && n < N) ? B[k0 * N + n] : __float2half(0.0f);
            }
        }
    }
}

__global__ void __launch_bounds__(V10_BLOCK_THREADS, 3)
gemm_v10_large_tile(const __half* __restrict__ A,
                    const __half* __restrict__ B,
                    float* __restrict__ C,
                    int M, int N, int K)
{
    // __align__(16) 保证 cp.async 要求的对齐
    __shared__ __align__(16) __half sA[2][V10_BLOCK_M][V10_LDA];  // 2 x 6144 B
    __shared__ __align__(16) __half sB[2][V10_TILE_K][V10_LDB];   // 2 x 2304 B

    int warp_id  = threadIdx.x / 32;
    int lane     = threadIdx.x % 32;
    int is_prod  = (warp_id < V10_NUM_PRODUCERS);  // 2 搬运 + 8 计算 warp 分工 ⭐

    int block_row = blockIdx.y * V10_BLOCK_M;
    int block_col = blockIdx.x * V10_BLOCK_N;

    // 每 warp 4 个累加器片段 (2x2)
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, V10_WMMA_M, V10_WMMA_N, V10_WMMA_K, float> c_frag[V10_FRAG_M][V10_FRAG_N];

    // 消费者 warp 重新编号到 0..7, 再摊成 4x2
    int cw       = warp_id - V10_NUM_PRODUCERS;
    int warp_row = cw / V10_WARPS_N;   // 0..3
    int warp_col = cw % V10_WARPS_N;   // 0..1

    if (!is_prod) {
        #pragma unroll
        for (int i = 0; i < V10_FRAG_M; i++) {
            #pragma unroll
            for (int j = 0; j < V10_FRAG_N; j++) {
                nvcuda::wmma::fill_fragment(c_frag[i][j], 0.0f);
            }
        }
    }

    int num_tiles = (K + V10_TILE_K - 1) / V10_TILE_K;

    // ① 生产者预加载 tile 0 到 buffer 0, 消费者直接去 barrier 等
    if (is_prod) {
        if (warp_id == 0) {
            v10_load_a(&sA[0][0][0], A, M, K, 0, lane, block_row);
        } else {
            v10_load_b(&sB[0][0][0], B, N, K, 0, lane, block_col);
        }
        __pipeline_commit();
        __pipeline_wait_prior(0);
    }
    __syncthreads();

    for (int t = 0; t < num_tiles; t++) {
        int  buf_compute = t % 2;
        int  buf_load    = (t + 1) % 2;
        int  bk_next     = (t + 1) * V10_TILE_K;
        bool has_next    = (t + 1 < num_tiles);

        // ② 生产者发出 tile t+1 的异步拷贝, 然后在 wait_prior 上等自己的组落地
        //    (此期间消费者在算 tile t, 生产者的等待不占消费者的发射槽)
        if (is_prod && has_next) {
            if (warp_id == 0) {
                v10_load_a(&sA[buf_load][0][0], A, M, K, bk_next, lane, block_row);
            } else {
                v10_load_b(&sB[buf_load][0][0], B, N, K, bk_next, lane, block_col);
            }
            __pipeline_commit();
            __pipeline_wait_prior(0);
        }

        // ③ 消费者: 每 warp 4 个 A 片段 + 4 个 B 片段, 做 4 次 WMMA
        if (!is_prod) {
            #pragma unroll
            for (int i = 0; i < V10_FRAG_M; i++) {
                #pragma unroll
                for (int j = 0; j < V10_FRAG_N; j++) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, V10_WMMA_M, V10_WMMA_N, V10_WMMA_K, __half, nvcuda::wmma::row_major> a_frag;
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, V10_WMMA_M, V10_WMMA_N, V10_WMMA_K, __half, nvcuda::wmma::row_major> b_frag;

                    nvcuda::wmma::load_matrix_sync(a_frag,
                        &sA[buf_compute][warp_row * V10_FRAG_M * V10_WMMA_M + i * V10_WMMA_M][0],
                        V10_LDA);
                    nvcuda::wmma::load_matrix_sync(b_frag,
                        &sB[buf_compute][0][warp_col * V10_FRAG_N * V10_WMMA_N + j * V10_WMMA_N],
                        V10_LDB);

                    nvcuda::wmma::mma_sync(c_frag[i][j], a_frag, b_frag, c_frag[i][j]);  // 每 warp 4 次 MMA, 大 tile 提高计算密度 ⭐
                }
            }
        }

        // ④ 全 block 汇合: 生产者在这里等消费者用完 buf_compute
        __syncthreads();
    }

    // 存回结果 (只有消费者持有累加器)
    if (!is_prod) {
        #pragma unroll
        for (int i = 0; i < V10_FRAG_M; i++) {
            #pragma unroll
            for (int j = 0; j < V10_FRAG_N; j++) {
                int row = block_row + warp_row * V10_FRAG_M * V10_WMMA_M + i * V10_WMMA_M;
                int col = block_col + warp_col * V10_FRAG_N * V10_WMMA_N + j * V10_WMMA_N;
                nvcuda::wmma::store_matrix_sync(C + row * N + col, c_frag[i][j], N, nvcuda::wmma::mem_row_major);
            }
        }
    }
}

inline void launch_v10_large_tile(const __half* d_A, const __half* d_B, float* d_C,
                                    int M, int N, int K)
{
    dim3 block(V10_BLOCK_THREADS);   // 320 threads
    dim3 grid((N + V10_BLOCK_N - 1) / V10_BLOCK_N,
              (M + V10_BLOCK_M - 1) / V10_BLOCK_M);
    gemm_v10_large_tile<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}
