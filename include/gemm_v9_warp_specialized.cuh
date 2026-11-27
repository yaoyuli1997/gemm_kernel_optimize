#pragma once
#include "gemm_utils.cuh"
#include <cuda_pipeline.h>
#include <mma.h>

// V9: Warp Specialization (生产者/消费者 warp 分工)

#define V9_WMMA_M 16
#define V9_WMMA_N 16
#define V9_WMMA_K 16

#define V9_CONSUMER_WARPS_M 4   // 消费者 warp 在 M 方向排 4 个
#define V9_CONSUMER_WARPS_N 2   // 消费者 warp 在 N 方向排 2 个
#define V9_FRAG_M 1             // 每消费者 warp 在 M 方向做 1 个 WMMA
#define V9_FRAG_N 2             // 每消费者 warp 在 N 方向做 2 个 WMMA

#define V9_NUM_PRODUCERS 2      // 生产者: warp 0 搬 A, warp 1 搬 B
#define V9_NUM_CONSUMERS (V9_CONSUMER_WARPS_M * V9_CONSUMER_WARPS_N)  // 8
#define V9_NUM_WARPS (V9_NUM_PRODUCERS + V9_NUM_CONSUMERS)            // 10

#define V9_BLOCK_M (V9_CONSUMER_WARPS_M * V9_FRAG_M * V9_WMMA_M)  // 64
#define V9_BLOCK_N (V9_CONSUMER_WARPS_N * V9_FRAG_N * V9_WMMA_N)  // 64
#define V9_TILE_K 16
#define V9_PAD 8
#define V9_LDA (V9_TILE_K + V9_PAD)   // sA 行步长 (half): 24 -> 48 字节
#define V9_LDB (V9_BLOCK_N + V9_PAD)  // sB 行步长 (half): 72 -> 144 字节

// ────────────────────────────────────────────────────────────
// A tile 异步加载: 64x16 = 2048 B, 1 条生产者 warp (32 线程)
//   每线程 8 次 cp.async x 8 字节 = 64 字节, 32 线程合计 2048 B ✓
//   线程->元素映射与 V8 的 v8_load_a 同构 (都是 4 线程填满 1 个 sector),
//   只是 V8 用 256 线程各做 1 次, 这里用 32 线程各做 8 次。
// ────────────────────────────────────────────────────────────
__device__ __forceinline__ void v9_load_a(__half* sA_buf, const __half* __restrict__ A,
                                            int M, int K, int bk, int lane, int block_row)
{
    int a_col  = (lane & 3) * 4;   // 0,4,8,12  —— 4 个连续 lane 填满一行
    int a_row0 = (lane >> 2);      // 0..7, 每次迭代前进 8 行

    // 整块一次判断, 让热路径里不留任何谓词寄存器 (V8 是每线程判一次,
    // 大尺寸下两者都走 fast path, 行为等价)
    if (block_row + V9_BLOCK_M <= M && bk + V9_TILE_K <= K && (K & 3) == 0) {
        const __half* ga = A + (block_row + a_row0) * K + bk + a_col;
        __half*       sa = sA_buf + a_row0 * V9_LDA + a_col;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            __pipeline_memcpy_async(sa, ga, 8);  // 生产者 warp 发射 cp.async ⭐
            sa += 8 * V9_LDA;   // 下 8 行
            ga += 8 * K;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int a_row  = a_row0 + i * 8;
            int ga_row = block_row + a_row;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int k = bk + a_col + e;
                sA_buf[a_row * V9_LDA + a_col + e] =
                    (ga_row < M && k < K) ? A[ga_row * K + k] : __float2half(0.0f);
            }
        }
    }
}

// ────────────────────────────────────────────────────────────
// B tile 异步加载: 16x64 = 2048 B, 1 条生产者 warp (32 线程)
//   每线程 8 次 cp.async x 8 字节 = 64 字节, 32 线程合计 2048 B ✓
// ────────────────────────────────────────────────────────────
__device__ __forceinline__ void v9_load_b(__half* sB_buf, const __half* __restrict__ B,
                                            int N, int K, int bk, int lane, int block_col)
{
    int b_col  = (lane & 15) * 4;   // 0,4,...,60 —— 16 个连续 lane 填满一行 128 B
    int b_row0 = (lane >> 4);       // 0..1, 每次迭代前进 2 行

    if (bk + V9_TILE_K <= K && block_col + V9_BLOCK_N <= N && (N & 3) == 0) {
        const __half* gb = B + bk * N + block_col + b_col;
        __half*       sb = sB_buf + b_row0 * V9_LDB + b_col;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            __pipeline_memcpy_async(sb, gb, 8);
            sb += 2 * V9_LDB;   // 下 2 行
            gb += 2 * N;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int b_row = b_row0 + i * 2;
            int k0    = bk + b_row;
            int n0    = block_col + b_col;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int n = n0 + e;
                sB_buf[b_row * V9_LDB + b_col + e] =
                    (k0 < K && n < N) ? B[k0 * N + n] : __float2half(0.0f);
            }
        }
    }
}

// launch_bounds(320, 4): 320 线程/block, 目标 4 block/SM
//   -> 每线程寄存器上限 65536/(4*320) = 51, 取 8 的粒度 -> 48
//   -> 4 block x 320 = 1280 resident 线程/SM, 与 V8 的 5 x 256 = 1280 完全一致
// 这么做是为了让「占用率」在两个版本之间不再是变量, 否则 V8->V9 的差值里
// 会混进一截由寄存器压力导致的 block 数变化, 而不是特化本身。
__global__ void __launch_bounds__(V9_NUM_WARPS * 32, 4)
gemm_v9_warp_specialized(const __half* __restrict__ A,
                           const __half* __restrict__ B,
                           float* __restrict__ C,
                           int M, int N, int K)
{
    // 双缓冲共享内存 —— 布局与 V8 逐字节相同
    // sA[2][64][24] : 2 buffers, 64 行, 16 列 + 8 padding
    // sB[2][16][72] : 2 buffers, 16 行, 64 列 + 8 padding
    __shared__ __align__(16) __half sA[2][V9_BLOCK_M][V9_LDA];
    __shared__ __align__(16) __half sB[2][V9_TILE_K][V9_LDB];

    int warp_id  = threadIdx.x / 32;
    int lane     = threadIdx.x % 32;
    bool is_prod = (warp_id < V9_NUM_PRODUCERS);  // 角色划分: 搬运与计算分离 ⭐

    int block_row = blockIdx.y * V9_BLOCK_M;
    int block_col = blockIdx.x * V9_BLOCK_N;
    int num_tiles = (K + V9_TILE_K - 1) / V9_TILE_K;

    // 累加器: 与 V8 同构, 每消费者 warp 持 1x2 个片段
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, V9_WMMA_M, V9_WMMA_N, V9_WMMA_K, float> c_frag[V9_FRAG_M][V9_FRAG_N];

    // 消费者在 V8 中的位置: warp_row = warp_id/2, warp_col = warp_id%2
    int cw = warp_id - V9_NUM_PRODUCERS;   // 消费者编号 0..7
    int warp_row = cw / V9_CONSUMER_WARPS_N;
    int warp_col = cw % V9_CONSUMER_WARPS_N;

    if (!is_prod) {
        #pragma unroll
        for (int i = 0; i < V9_FRAG_M; i++)
            #pragma unroll
            for (int j = 0; j < V9_FRAG_N; j++)
                nvcuda::wmma::fill_fragment(c_frag[i][j], 0.0f);
    }

    // ① 预加载 tile 0 到 buffer 0 (流水线填充)
    if (is_prod) {
        if (warp_id == 0) {
            v9_load_a(&sA[0][0][0], A, M, K, 0, lane, block_row);
        } else {
            v9_load_b(&sB[0][0][0], B, N, K, 0, lane, block_col);
        }
        __pipeline_commit();
        __pipeline_wait_prior(0);
    }
    __syncthreads();

    for (int t = 0; t < num_tiles; t++) {
        int  buf_compute = t % 2;
        int  buf_load    = (t + 1) % 2;
        int  bk_next     = (t + 1) * V9_TILE_K;
        bool has_next    = (t + 1 < num_tiles);

        // ② 生产者: 发出 tile t+1 的异步拷贝并等它落地。
        //    这一步等价于 V8 循环里的「② issue + ④ wait」两步连起来,
        //    中间那段「③ compute」被搬到了消费者 warp 上。
        if (is_prod && has_next) {
            if (warp_id == 0) {
                v9_load_a(&sA[buf_load][0][0], A, M, K, bk_next, lane, block_row);
            } else {
                v9_load_b(&sB[buf_load][0][0], B, N, K, bk_next, lane, block_col);
            }
            __pipeline_commit();
            __pipeline_wait_prior(0);
        }

        // ③ 消费者: 从共享内存取片段做 WMMA —— 代码与 V8 逐行对应
        if (!is_prod) {  // 消费者只做 MMA: 不发搬运, 指令流里没有 wait_prior ⭐
            #pragma unroll
            for (int i = 0; i < V9_FRAG_M; i++) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, V9_WMMA_M, V9_WMMA_N, V9_WMMA_K, __half, nvcuda::wmma::row_major> a_frag;
                nvcuda::wmma::load_matrix_sync(a_frag,
                    &sA[buf_compute][warp_row * V9_FRAG_M * V9_WMMA_M + i * V9_WMMA_M][0],
                    V9_LDA);

                #pragma unroll
                for (int j = 0; j < V9_FRAG_N; j++) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, V9_WMMA_M, V9_WMMA_N, V9_WMMA_K, __half, nvcuda::wmma::row_major> b_frag;
                    nvcuda::wmma::load_matrix_sync(b_frag,
                        &sB[buf_compute][0][warp_col * V9_FRAG_N * V9_WMMA_N + j * V9_WMMA_N],
                        V9_LDB);

                    nvcuda::wmma::mma_sync(c_frag[i][j], a_frag, b_frag, c_frag[i][j]);  // 消费者 warp 只发射 MMA ⭐
                }
            }
        }

        // ④ 全 block 汇合: 生产者的写 / 消费者的读都已完成, 可以换 buffer
        __syncthreads();
    }

    // 消费者存回结果 (守卫与 V8 相同)
    if (!is_prod) {
        #pragma unroll
        for (int i = 0; i < V9_FRAG_M; i++) {
            #pragma unroll
            for (int j = 0; j < V9_FRAG_N; j++) {
                int row = block_row + warp_row * V9_FRAG_M * V9_WMMA_M + i * V9_WMMA_M;
                int col = block_col + warp_col * V9_FRAG_N * V9_WMMA_N + j * V9_WMMA_N;
                nvcuda::wmma::store_matrix_sync(C + row * N + col, c_frag[i][j], N, nvcuda::wmma::mem_row_major);
            }
        }
    }
}

inline void launch_v9_warp_specialized(const __half* d_A, const __half* d_B, float* d_C,
                                         int M, int N, int K)
{
    dim3 block(V9_NUM_WARPS * 32);  // 320 threads = 10 warps (2 生产者 + 8 消费者)
    dim3 grid((N + V9_BLOCK_N - 1) / V9_BLOCK_N,
              (M + V9_BLOCK_M - 1) / V9_BLOCK_M);

    gemm_v9_warp_specialized<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}
