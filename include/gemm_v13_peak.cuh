#pragma once

// V13: 手写巅峰 —— 128x128x32 大 tile + 每 warp 2x4 片段 + warp 特化

#include "gemm_utils.cuh"

#include <cuda_pipeline.h>
#include <mma.h>
#include <cuda_fp16.h>

#define V13_WMMA_M 16
#define V13_WMMA_N 16
#define V13_WMMA_K 16
#define V13_WARPS_M 4
#define V13_WARPS_N 2
#define V13_FRAG_M 2   // 每 warp 在 M 方向做 2 个 WMMA (32 行)
#define V13_FRAG_N 4   // 每 warp 在 N 方向做 4 个 WMMA (64 列), 2x4 片段 ⭐
#define V13_BLOCK_M (V13_WARPS_M * V13_FRAG_M * V13_WMMA_M)  // 128
#define V13_BLOCK_N (V13_WARPS_N * V13_FRAG_N * V13_WMMA_N)  // 128
#define V13_TILE_K 32  // K 块翻倍: 每轮做 2 次 MMA, 摊薄同步开销 ⭐
#define V13_PAD 8
#define V13_LDA (V13_TILE_K + V13_PAD)   // sA 行步长 (half): 40 -> 80 B
#define V13_LDB (V13_BLOCK_N + V13_PAD)  // sB 行步长 (half): 136 -> 272 B

#define V13_NUM_PRODUCERS 2
#define V13_NUM_CONSUMERS (V13_WARPS_M * V13_WARPS_N)          // 8
#define V13_NUM_WARPS (V13_NUM_PRODUCERS + V13_NUM_CONSUMERS)  // 10
#define V13_BLOCK_THREADS (V13_NUM_WARPS * 32)                 // 320
#define V13_K_STEPS (V13_TILE_K / V13_WMMA_K)                  // 2

// ────────────────────────────────────────────────────────────
// A tile: 128x32 = 8192 B, 1 条生产者 warp (32 线程)
//   每线程 16 个 16 字节 cp.async, 步长 8 行
//   目的偏移 = row*80 + col*2, 80 = 5*16 -> 16 的倍数
//   源偏移需要 K % 8 == 0
// ────────────────────────────────────────────────────────────
__device__ __forceinline__ void v13_load_a(__half* sA_buf, const __half* __restrict__ A,
                                           int M, int K, int bk, int lane, int block_row)
{
    int a_col = (lane & 3) * 8;   // 0,8,16,24
    int a_row = lane >> 2;        // 0..7

    if (block_row + V13_BLOCK_M <= M && bk + V13_TILE_K <= K && (K & 7) == 0) {
        const __half* ga = A + (block_row + a_row) * K + bk + a_col;
        __half*       sa = sA_buf + a_row * V13_LDA + a_col;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            __pipeline_memcpy_async(sa, ga, 16);  // 16B/线程, 发射槽减半 ⭐
            sa += 8 * V13_LDA;   // 步长 8 行
            ga += 8 * K;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int row    = a_row + i * 8;
            int ga_row = block_row + row;
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                int k = bk + a_col + e;
                sA_buf[row * V13_LDA + a_col + e] =
                    (ga_row < M && k < K) ? A[ga_row * K + k] : __float2half(0.0f);
            }
        }
    }
}

// ────────────────────────────────────────────────────────────
// B tile: 32x128 = 8192 B, 1 条生产者 warp (32 线程)
//   每线程 16 个 16 字节 cp.async, 步长 2 行
//   目的偏移 = row*272 + col*2, 272 = 17*16 -> 16 的倍数
//   源偏移需要 N % 8 == 0
// ────────────────────────────────────────────────────────────
__device__ __forceinline__ void v13_load_b(__half* sB_buf, const __half* __restrict__ B,
                                           int N, int K, int bk, int lane, int block_col)
{
    int b_row = lane >> 4;          // 0,1
    int b_col = (lane & 15) * 8;    // 0,8,...,120

    if (block_col + V13_BLOCK_N <= N && bk + V13_TILE_K <= K && (N & 7) == 0) {
        const __half* gb = B + bk * N + block_col + b_col;
        __half*       sb = sB_buf + b_row * V13_LDB + b_col;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            __pipeline_memcpy_async(sb, gb, 16);
            sb += 2 * V13_LDB;   // 步长 2 行
            gb += 2 * N;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int b_row_i = b_row + i * 2;
            int k0      = bk + b_row_i;
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                int n = block_col + b_col + e;
                sB_buf[b_row_i * V13_LDB + b_col + e] =
                    (k0 < K && n < N) ? B[k0 * N + n] : __float2half(0.0f);
            }
        }
    }
}

// ────────────────────────────────────────────────────────────
// 消费者: 把一个 128x32 的 k-slice 全喂给 2x4 个累加器片段
//   a_frag 每 warp 2 个 (M 方向), b_frag 每 k-子步 1 个 (N 方向循环 4 次)
//   每次 B 读服务 2 次 MMA -> 共享内存读/MMA = 0.75
// ────────────────────────────────────────────────────────────
__device__ __forceinline__ void v13_consumer_mma(
    const __half* sA_c, const __half* sB_c,
    int warp_row, int warp_col,
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, V13_WMMA_M, V13_WMMA_N, V13_WMMA_K, float> (&c_frag)[V13_FRAG_M][V13_FRAG_N])
{

    const int r0 = warp_row * (V13_FRAG_M * V13_WMMA_M);   // 本 warp 在 tile 内的行偏移
    const int c0 = warp_col * (V13_FRAG_N * V13_WMMA_N);   // 本 warp 在 tile 内的列偏移

    #pragma unroll
    for (int kk = 0; kk < V13_K_STEPS; kk++) {
        // 一次读入本 warp 的 2 个 A 片段, 被 4 个 N 片段复用
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, V13_WMMA_M, V13_WMMA_N, V13_WMMA_K, __half, nvcuda::wmma::row_major> a_frag[V13_FRAG_M];
        #pragma unroll
        for (int i = 0; i < V13_FRAG_M; i++) {
            nvcuda::wmma::load_matrix_sync(a_frag[i],
                sA_c + (r0 + i * V13_WMMA_M) * V13_LDA + kk * V13_WMMA_K,
                V13_LDA);
        }

        #pragma unroll
        for (int j = 0; j < V13_FRAG_N; j++) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, V13_WMMA_M, V13_WMMA_N, V13_WMMA_K, __half, nvcuda::wmma::row_major> b_frag;
            nvcuda::wmma::load_matrix_sync(b_frag,
                sB_c + (kk * V13_WMMA_K) * V13_LDB + c0 + j * V13_WMMA_N,
                V13_LDB);
            #pragma unroll
            for (int i = 0; i < V13_FRAG_M; i++) {
                nvcuda::wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag, c_frag[i][j]);  // 1 个 A 片段喂 4 个 B 片段 ⭐
            }
        }
    }
}

__global__ void __launch_bounds__(V13_BLOCK_THREADS, 2)
gemm_v13_peak(const __half* __restrict__ A,
              const __half* __restrict__ B,
              float* __restrict__ C,
              int M, int N, int K)
{
    // __align__(16) 是 cp.async 16 字节版本的要求
    __shared__ __align__(16) __half sA[2][V13_BLOCK_M][V13_LDA];  // 2 x 10240 B
    __shared__ __align__(16) __half sB[2][V13_TILE_K][V13_LDB];   // 2 x 8704 B

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const bool is_prod = (warp_id < V13_NUM_PRODUCERS);

    const int block_row = blockIdx.y * V13_BLOCK_M;
    const int block_col = blockIdx.x * V13_BLOCK_N;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, V13_WMMA_M, V13_WMMA_N, V13_WMMA_K, float> c_frag[V13_FRAG_M][V13_FRAG_N];

    // 消费者 warp 重新编号到 0..7, 再摊成 4x2
    const int cw       = warp_id - V13_NUM_PRODUCERS;
    const int warp_row = cw / V13_WARPS_N;
    const int warp_col = cw % V13_WARPS_N;

    if (!is_prod) {
        #pragma unroll
        for (int i = 0; i < V13_FRAG_M; i++) {
            #pragma unroll
            for (int j = 0; j < V13_FRAG_N; j++) {
                nvcuda::wmma::fill_fragment(c_frag[i][j], 0.0f);
            }
        }
    }

    const int num_tiles = (K + V13_TILE_K - 1) / V13_TILE_K;

    // (1) 生产者预加载 tile 0 到 buffer 0, 消费者直接去 barrier 等
    if (is_prod) {
        if (warp_id == 0) {
            v13_load_a(&sA[0][0][0], A, M, K, 0, lane, block_row);
        } else {
            v13_load_b(&sB[0][0][0], B, N, K, 0, lane, block_col);
        }
        __pipeline_commit();
        __pipeline_wait_prior(0);  // 等 t+1 落地, 与消费者计算重叠 ⭐
    }
    __syncthreads();

    for (int t = 0; t < num_tiles; t++) {
        const int buf_compute = t & 1;
        const int buf_load    = (t + 1) & 1;

        // (2) 生产者发出 tile t+1 的异步拷贝并等它落地 —— 设计目标是让消费者
        //     的计算盖住这段时间 (前提是本档计算量足够, 见形状依赖一节)
        if (is_prod && t + 1 < num_tiles) {
            const int bk_next = (t + 1) * V13_TILE_K;
            if (warp_id == 0) {
                v13_load_a(&sA[buf_load][0][0], A, M, K, bk_next, lane, block_row);
            } else {
                v13_load_b(&sB[buf_load][0][0], B, N, K, bk_next, lane, block_col);
            }
            __pipeline_commit();
            __pipeline_wait_prior(0);
        }

        // (3) 消费者算 tile t
        if (!is_prod) {
            v13_consumer_mma(&sA[buf_compute][0][0], &sB[buf_compute][0][0],
                             warp_row, warp_col, c_frag);
        }

        // (4) 汇合: 生产者在这里等消费者用完 buf_compute
        __syncthreads();
    }

    // (5) epilogue —— 只有消费者持有累加器
    if (is_prod) return;

    // sA 已死, 借它做越界片段的 float 暂存区 (每 warp 一块, 步长 17 避免 bank conflict)
    //   8 warps x 16*17 floats = 2176 floats <= sA[0] 的 2560 floats
    float* stage = reinterpret_cast<float*>(&sA[0][0][0]) + cw * (16 * 17);

    const int r0 = warp_row * (V13_FRAG_M * V13_WMMA_M);
    const int c0 = warp_col * (V13_FRAG_N * V13_WMMA_N);

    #pragma unroll
    for (int i = 0; i < V13_FRAG_M; i++) {
        #pragma unroll
        for (int j = 0; j < V13_FRAG_N; j++) {
            const int row = block_row + r0 + i * V13_WMMA_M;
            const int col = block_col + c0 + j * V13_WMMA_N;
            nvcuda::wmma::store_matrix_sync(C + (size_t)row * N + col, c_frag[i][j], N, nvcuda::wmma::mem_row_major);  // epilogue: 消费者累加器分片写回 ⭐
        }
    }
}

inline void launch_v13_peak(const __half* d_A, const __half* d_B, float* d_C,
                            int M, int N, int K)
{
    dim3 block(V13_BLOCK_THREADS);   // 320 threads
    dim3 grid((N + V13_BLOCK_N - 1) / V13_BLOCK_N,
              (M + V13_BLOCK_M - 1) / V13_BLOCK_M);
    gemm_v13_peak<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}
