#pragma once
#include "gemm_utils.cuh"
#include <cuda_pipeline.h>
#include <mma.h>
#include <cuda/ptx>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;
namespace ptx = cuda::ptx;

// B2c: CLC 持久化 —— 硬件 work stealing 替代软件 atomicAdd

#define B2C_CLC_WMMA_M 16
#define B2C_CLC_WMMA_N 16
#define B2C_CLC_WMMA_K 16
#define B2C_CLC_WARPS_M 4
#define B2C_CLC_WARPS_N 2
#define B2C_CLC_FRAG_M 2
#define B2C_CLC_FRAG_N 2
#define B2C_CLC_BLOCK_M (B2C_CLC_WARPS_M * B2C_CLC_FRAG_M * B2C_CLC_WMMA_M)  // 128
#define B2C_CLC_BLOCK_N (B2C_CLC_WARPS_N * B2C_CLC_FRAG_N * B2C_CLC_WMMA_N)  // 64
#define B2C_CLC_TILE_K 16
#define B2C_CLC_PAD 8
#define B2C_CLC_LDA (B2C_CLC_TILE_K + B2C_CLC_PAD)   // 24
#define B2C_CLC_LDB (B2C_CLC_BLOCK_N + B2C_CLC_PAD)   // 72
#define B2C_CLC_THREADS (B2C_CLC_WARPS_M * B2C_CLC_WARPS_N * 32)  // 256

// ---- 搬运 (与 B2b 逐字节相同, 只改了前缀) ----
__device__ __forceinline__ void b2c_clc_load_a(__half* sA_buf, const __half* __restrict__ A,
                                                int M, int K, int bk, int tid, int block_row)
{
    int a_t_col = (tid & 3) * 4;
    int a_t_row = tid >> 2;
    #pragma unroll
    for (int chunk = 0; chunk < 2; chunk++) {
        int row    = chunk * 64 + a_t_row;
        int ga_row = block_row + row;
        int k0     = bk + a_t_col;
        if (ga_row < M && k0 + 3 < K && (K & 3) == 0) {
            __pipeline_memcpy_async(sA_buf + row * B2C_CLC_LDA + a_t_col,
                                    A + ga_row * K + k0, 8);
        } else {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int k = k0 + e;
                sA_buf[row * B2C_CLC_LDA + a_t_col + e] =
                    (ga_row < M && k < K) ? A[ga_row * K + k] : __float2half(0.0f);
            }
        }
    }
}

__device__ __forceinline__ void b2c_clc_load_b(__half* sB_buf, const __half* __restrict__ B,
                                                int N, int K, int bk, int tid, int block_col)
{
    int b_row = tid >> 4;
    int b_col = (tid & 15) * 4;
    int k0    = bk + b_row;
    int n0    = block_col + b_col;
    if (k0 < K && n0 + 3 < N && (N & 3) == 0) {
        __pipeline_memcpy_async(sB_buf + b_row * B2C_CLC_LDB + b_col,
                                B + k0 * N + n0, 8);
    } else {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int n = n0 + e;
            sB_buf[b_row * B2C_CLC_LDB + b_col + e] =
                (k0 < K && n < N) ? B[k0 * N + n] : __float2half(0.0f);
        }
    }
}

// ============================================================
// 计算一个完整的 output tile (与 B2c 的计算逻辑逐字节相同,
// 但每个 block 独占整个 tile —— 不需要 atomicAdd 部分和)
// ============================================================
__device__ void b2c_clc_compute_tile(
    const __half* __restrict__ A, const __half* __restrict__ B,
    float* __restrict__ C, int M, int N, int K,
    int block_row, int block_col)
{
    __shared__ __align__(16) __half sA[2][B2C_CLC_BLOCK_M][B2C_CLC_LDA];
    __shared__ __align__(16) __half sB[2][B2C_CLC_TILE_K][B2C_CLC_LDB];

    const int tid      = threadIdx.x;
    const int warp_id  = tid / 32;
    const int warp_row = warp_id / B2C_CLC_WARPS_N;
    const int warp_col = warp_id % B2C_CLC_WARPS_N;


    const int k_tiles = (K + B2C_CLC_TILE_K - 1) / B2C_CLC_TILE_K;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, B2C_CLC_WMMA_M, B2C_CLC_WMMA_N, B2C_CLC_WMMA_K, float>
        c_frag[B2C_CLC_FRAG_M][B2C_CLC_FRAG_N];
    #pragma unroll
    for (int i = 0; i < B2C_CLC_FRAG_M; i++)
        #pragma unroll
        for (int j = 0; j < B2C_CLC_FRAG_N; j++)
            nvcuda::wmma::fill_fragment(c_frag[i][j], 0.0f);

    // 灌流水线
    b2c_clc_load_a(&sA[0][0][0], A, M, K, 0, tid, block_row);
    b2c_clc_load_b(&sB[0][0][0], B, N, K, 0, tid, block_col);
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();

    for (int t = 0; t < k_tiles; t++) {
        const int buf_compute = t % 2;
        const int buf_load    = (t + 1) % 2;
        const bool has_next   = (t + 1 < k_tiles);

        if (has_next) {
            const int bk_next = (t + 1) * B2C_CLC_TILE_K;
            b2c_clc_load_a(&sA[buf_load][0][0], A, M, K, bk_next, tid, block_row);
            b2c_clc_load_b(&sB[buf_load][0][0], B, N, K, bk_next, tid, block_col);
            __pipeline_commit();
        }

        #pragma unroll
        for (int i = 0; i < B2C_CLC_FRAG_M; i++) {
            #pragma unroll
            for (int j = 0; j < B2C_CLC_FRAG_N; j++) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, B2C_CLC_WMMA_M, B2C_CLC_WMMA_N, B2C_CLC_WMMA_K, __half, nvcuda::wmma::row_major> a_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, B2C_CLC_WMMA_M, B2C_CLC_WMMA_N, B2C_CLC_WMMA_K, __half, nvcuda::wmma::row_major> b_frag;
                nvcuda::wmma::load_matrix_sync(a_frag,
                    &sA[buf_compute][warp_row * B2C_CLC_FRAG_M * B2C_CLC_WMMA_M + i * B2C_CLC_WMMA_M][0],
                    B2C_CLC_LDA);
                nvcuda::wmma::load_matrix_sync(b_frag,
                    &sB[buf_compute][0][warp_col * B2C_CLC_FRAG_N * B2C_CLC_WMMA_N + j * B2C_CLC_WMMA_N],
                    B2C_CLC_LDB);
                nvcuda::wmma::mma_sync(c_frag[i][j], a_frag, b_frag, c_frag[i][j]);
            }
        }

        if (has_next) __pipeline_wait_prior(0);
        __syncthreads();
    }

    // 直接 store (每个 block 独占整个 tile, 不需要 atomicAdd)
    #pragma unroll
    for (int i = 0; i < B2C_CLC_FRAG_M; i++) {
        #pragma unroll
        for (int j = 0; j < B2C_CLC_FRAG_N; j++) {
            int row = block_row + warp_row * B2C_CLC_FRAG_M * B2C_CLC_WMMA_M + i * B2C_CLC_WMMA_M;
            int col = block_col + warp_col * B2C_CLC_FRAG_N * B2C_CLC_WMMA_N + j * B2C_CLC_WMMA_N;
            nvcuda::wmma::store_matrix_sync(C + row * N + col, c_frag[i][j], N, nvcuda::wmma::mem_row_major);
        }
    }
    __syncthreads();  // 保护 sA/sB 在下一个 tile 被重新灌入
}

// CLC 持久化主 kernel: 每个 block 算完 tile 后 try_cancel 窃取下一个, 不需要 cooperative launch
__global__ void gemm_b2c_clc(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, int tiles_n)
{
    // ---- CLC 响应缓冲 + mbarrier ----
    __shared__ uint4 clc_result;       // 16 bytes: try_cancel 的响应
    __shared__ uint64_t clc_bar;       // mbarrier
    int phase = 0;

    if (threadIdx.x == 0) {
        ptx::mbarrier_init(&clc_bar, 1);  // 到达计数 = 1 (只有 thread 0 arrive)
    }
    __syncthreads();

    // ---- 初始 tile: 由 blockIdx 决定 ----
    int tile_idx = blockIdx.x;  // 1-D grid, 每个 block 一个 tile
    int tile_row = tile_idx / tiles_n;
    int tile_col = tile_idx % tiles_n;
    int block_row = tile_row * B2C_CLC_BLOCK_M;
    int block_col = tile_col * B2C_CLC_BLOCK_N;

    // ---- 持久化循环: 算完一个 tile 就 try_cancel 窃取下一个 ----
    while (true) {
        // 保护 clc_result 免受下一次迭代覆盖
        __syncthreads();

        // ---- 计算当前 tile ----
        b2c_clc_compute_tile(A, B, C, M, N, K, block_row, block_col);

        // ---- try_cancel: 由 thread 0 提交异步取消请求 ----
        if (threadIdx.x == 0) {
            // 获取 clc_result 的写入权限 (异步代理)
            ptx::fence_proxy_async_generic_sync_restrict(
                ptx::sem_acquire, ptx::space_cluster, ptx::scope_cluster);

            cg::invoke_one(cg::coalesced_threads(), [&]() {
                ptx::clusterlaunchcontrol_try_cancel(&clc_result, &clc_bar);  // ⭐ 硬件窃取后续 CTA，免软件 atomicAdd
            });

            // 设置期望事务计数 (16 bytes = sizeof(uint4))
            ptx::mbarrier_arrive_expect_tx(
                ptx::sem_relaxed, ptx::scope_cta,
                ptx::space_shared, &clc_bar, sizeof(uint4));
        }

        // ---- 等待 CLC 响应到达 ----
        while (!ptx::mbarrier_try_wait_parity(
                ptx::sem_acquire, ptx::scope_cta, &clc_bar, phase))
        {}
        phase ^= 1;

        // ---- 解码响应: 是否成功取消? ----
        bool canceled = ptx::clusterlaunchcontrol_query_cancel_is_canceled(clc_result);  // ⭐ 查询窃取结果，决定继续或退出

        if (!canceled) {
            break;  // 没有更多 block 可窃取, 退出
        }

        // ---- 获取被取消 block 的 CTA 坐标 → 新的 tile ----
        tile_idx = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_x<int>(clc_result);  // ⭐ 取被取消 CTA 号作下一 tile
        tile_row = tile_idx / tiles_n;
        tile_col = tile_idx % tiles_n;
        block_row = tile_row * B2C_CLC_BLOCK_M;
        block_col = tile_col * B2C_CLC_BLOCK_N;

        // 释放 clc_result 的读取 (异步代理)
        ptx::fence_proxy_async_generic_sync_restrict(
            ptx::sem_release, ptx::space_shared, ptx::scope_cluster);
    }
}

// Launcher: grid = num_tiles (不是 num_sm * blocks_per_sm)
// CLC 不需要查 occupancy — 多出来的 block 排在硬件队列里, 由 try_cancel 自动窃取
inline void launch_b2c_clc(const __half* d_A, const __half* d_B, float* d_C,
                            int M, int N, int K)
{
    const int tiles_m = (M + B2C_CLC_BLOCK_M - 1) / B2C_CLC_BLOCK_M;
    const int tiles_n = (N + B2C_CLC_BLOCK_N - 1) / B2C_CLC_BLOCK_N;
    const int num_tiles = tiles_m * tiles_n;

    // CLC 不需要 memset —— 每个 tile 由一个 block 独占, 直接 store
    // (与 B2b Stream-K 的关键区别)

    // grid = num_tiles: 多出来的 block 排在硬件队列里等 try_cancel 窃取
    gemm_b2c_clc<<<num_tiles, B2C_CLC_THREADS>>>(d_A, d_B, d_C, M, N, K, tiles_n);
    CUDA_CHECK_LAST_KERNEL();
}
