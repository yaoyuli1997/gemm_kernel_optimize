#pragma once
#include "gemm_utils.cuh"
#include <cuda_pipeline.h>
#include <mma.h>

// V8: WMMA Optimized (Shared Memory + Double Buffering)

#define V8_WMMA_M 16
#define V8_WMMA_N 16
#define V8_WMMA_K 16
#define V8_WARPS_M 4    // M 方向 4 个 warp
#define V8_WARPS_N 2    // N 方向 2 个 warp
#define V8_FRAG_M 1     // 每 warp 在 M 方向做 1 个 WMMA
#define V8_FRAG_N 2     // 每 warp 在 N 方向做 2 个 WMMA
#define V8_BLOCK_M (V8_WARPS_M * V8_FRAG_M * V8_WMMA_M)  // 64
#define V8_BLOCK_N (V8_WARPS_N * V8_FRAG_N * V8_WMMA_N)  // 64
#define V8_TILE_K 16
#define V8_PAD 8       // 共享内存 padding, 避免 bank conflict
#define V8_LDA (V8_TILE_K + V8_PAD)    // sA 行步长 (half): 24 -> 48 字节
#define V8_LDB (V8_BLOCK_N + V8_PAD)   // sB 行步长 (half): 72 -> 144 字节

// A tile 异步加载: 64x16, 256 线程, 每线程 4 half = 8B; cp.async 8 字节对齐, K%4==0
__device__ __forceinline__ void v8_load_a(__half* sA_buf, const __half* __restrict__ A,
                                           int M, int K, int bk, int tid, int block_row)
{
    int a_row  = tid / 4;            // 0..63
    int a_col  = (tid % 4) * 4;      // 0,4,8,12
    int ga_row = block_row + a_row;
    int k0     = bk + a_col;

    if (ga_row < M && k0 + 3 < K && (K & 3) == 0) {
        __pipeline_memcpy_async(sA_buf + a_row * V8_LDA + a_col,  // LDGSTS 直写 smem, 不绕寄存器 ⭐
                                A + ga_row * K + k0, 8);
    } else {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int k = k0 + e;
            sA_buf[a_row * V8_LDA + a_col + e] =
                (ga_row < M && k < K) ? A[ga_row * K + k] : __float2half(0.0f);
        }
    }
}

// ────────────────────────────────────────────────────────────
// B tile 异步加载: 16x64 = 2048 B, 256 线程, 每线程 4 个 __half = 8 字节
//   目的字节偏移 = b_row*144 + b_col*2: 144 = 9*16, b_col*2 ∈ {0,8,...,120}
//     -> 均为 8 的倍数 ✓
//   要求 N % 4 == 0 才能用 fast path
// ────────────────────────────────────────────────────────────
__device__ __forceinline__ void v8_load_b(__half* sB_buf, const __half* __restrict__ B,
                                           int N, int K, int bk, int tid, int block_col)
{
    int b_row = tid / 16;            // 0..15
    int b_col = (tid % 16) * 4;      // 0,4,...,60
    int k0    = bk + b_row;
    int n0    = block_col + b_col;

    if (k0 < K && n0 + 3 < N && (N & 3) == 0) {
        __pipeline_memcpy_async(sB_buf + b_row * V8_LDB + b_col,
                                B + k0 * N + n0, 8);
    } else {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int n = n0 + e;
            sB_buf[b_row * V8_LDB + b_col + e] =
                (k0 < K && n < N) ? B[k0 * N + n] : __float2half(0.0f);
        }
    }
}

__global__ void gemm_v8_wmma_opt(const __half* __restrict__ A,
                                  const __half* __restrict__ B,
                                  float* __restrict__ C,
                                  int M, int N, int K)
{
    // 双缓冲共享内存 (__align__(16) 保证 cp.async 要求的对齐)
    // sA[2][64][24]  -- 2 buffers, 64 rows, 16 cols + 8 padding
    // sB[2][16][72]  -- 2 buffers, 16 rows, 64 cols + 8 padding
    __shared__ __align__(16) __half sA[2][V8_BLOCK_M][V8_LDA];
    __shared__ __align__(16) __half sB[2][V8_TILE_K][V8_LDB];

    int warp_id  = threadIdx.x / 32;
    int warp_row = warp_id / V8_WARPS_N;   // 0..3
    int warp_col = warp_id % V8_WARPS_N;   // 0..1
    int tid      = threadIdx.x;

    int block_row = blockIdx.y * V8_BLOCK_M;
    int block_col = blockIdx.x * V8_BLOCK_N;

    // 每 warp 持有 V8_FRAG_M x V8_FRAG_N 个累加器片段
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, V8_WMMA_M, V8_WMMA_N, V8_WMMA_K, float> c_frag[V8_FRAG_M][V8_FRAG_N];
    #pragma unroll
    for (int i = 0; i < V8_FRAG_M; i++)
        #pragma unroll
        for (int j = 0; j < V8_FRAG_N; j++)
            nvcuda::wmma::fill_fragment(c_frag[i][j], 0.0f);

    int num_tiles = (K + V8_TILE_K - 1) / V8_TILE_K;

    // ① 预加载 tile 0 到 buffer 0 (流水线填充)
    v8_load_a(&sA[0][0][0], A, M, K, 0, tid, block_row);
    v8_load_b(&sB[0][0][0], B, N, K, 0, tid, block_col);
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();

    // 主循环: 计算 tile t, 同时后台搬 tile t+1
    for (int t = 0; t < num_tiles; t++) {
        int buf_compute = t % 2;
        int buf_load    = (t + 1) % 2;
        int bk_next     = (t + 1) * V8_TILE_K;
        bool has_next   = (t + 1 < num_tiles);

        // ② 发出 tile t+1 的异步拷贝 —— cp.async 不经寄存器堆, 发出即返回。
        //    写 buf_load, 与本轮计算的 buf_compute 物理隔离;
        //    buf_load 上一轮的计算已在上一轮 barrier 前完成, 无写读冲突。
        if (has_next) {
            v8_load_a(&sA[buf_load][0][0], A, M, K, bk_next, tid, block_row);  // 写另一级缓冲: 搬运/计算重叠 ⭐
            v8_load_b(&sB[buf_load][0][0], B, N, K, bk_next, tid, block_col);
            __pipeline_commit();
        }

        // ③ 计算 tile t —— 此期间 tile t+1 的拷贝正在后台进行。
        //    每 warp 做 2 个独立的 WMMA, 计算量足以盖住拷贝延迟
        #pragma unroll
        for (int i = 0; i < V8_FRAG_M; i++) {
            // A 片段只和 i 有关, 提到 j 循环外, 两个 j 共用
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, V8_WMMA_M, V8_WMMA_N, V8_WMMA_K, __half, nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::load_matrix_sync(a_frag,
                &sA[buf_compute][warp_row * V8_FRAG_M * V8_WMMA_M + i * V8_WMMA_M][0],
                V8_LDA);

            #pragma unroll
            for (int j = 0; j < V8_FRAG_N; j++) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, V8_WMMA_M, V8_WMMA_N, V8_WMMA_K, __half, nvcuda::wmma::row_major> b_frag;
                nvcuda::wmma::load_matrix_sync(b_frag,
                    &sB[buf_compute][0][warp_col * V8_FRAG_N * V8_WMMA_N + j * V8_WMMA_N],
                    V8_LDB);

                nvcuda::wmma::mma_sync(c_frag[i][j], a_frag, b_frag, c_frag[i][j]);  // 2 个独立 MMA 的计算量盖住异步拷贝延迟 ⭐
            }
        }

        // ④ 等本线程发出的拷贝到位 + 全 block 汇合
        if (has_next) __pipeline_wait_prior(0);  // 等 t+1 落地后换 buffer ⭐
        __syncthreads();
    }

    // 存回结果
    #pragma unroll
    for (int i = 0; i < V8_FRAG_M; i++) {
        #pragma unroll
        for (int j = 0; j < V8_FRAG_N; j++) {
            int row = block_row + warp_row * V8_FRAG_M * V8_WMMA_M + i * V8_WMMA_M;
            int col = block_col + warp_col * V8_FRAG_N * V8_WMMA_N + j * V8_WMMA_N;
            nvcuda::wmma::store_matrix_sync(C + row * N + col, c_frag[i][j], N, nvcuda::wmma::mem_row_major);
        }
    }
}

inline void launch_v8_wmma_opt(const __half* d_A, const __half* d_B, float* d_C,
                                int M, int N, int K)
{
    dim3 block(V8_WARPS_M * V8_WARPS_N * 32);  // 256 threads = 8 warps
    dim3 grid((N + V8_BLOCK_N - 1) / V8_BLOCK_N,
              (M + V8_BLOCK_M - 1) / V8_BLOCK_M);
    gemm_v8_wmma_opt<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}
