#pragma once
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_pipeline.h>
#include "gemm_utils.cuh"   // smem_u32, CUDA_CHECK_LAST_KERNEL

// B1a: cp.async + 三级缓冲 —— 在 V8 双缓冲基础上加深流水

#define B1A_BM 128
#define B1A_BN 128
#define B1A_TILE_K 32
#define B1A_STAGES 3
#define B1A_PAD 8
#define B1A_LDA (B1A_TILE_K + B1A_PAD)               // 40 half
#define B1A_LDB (B1A_BN + B1A_PAD)                   // 136 half
#define B1A_WARPS_M 4
#define B1A_WARPS_N 2
#define B1A_FRAG_M 2
#define B1A_FRAG_N 4
#define B1A_K_STEPS (B1A_TILE_K / 16)                // 2
#define B1A_THREADS (B1A_WARPS_M * B1A_WARPS_N * 32) // 256

// 3 级 x (A 10240 B + B 8704 B) = 56832 B -> 超过 48 KB 静态上限, 走动态共享内存。
#define B1A_SMEM_A (B1A_STAGES * B1A_BM * B1A_LDA)
#define B1A_SMEM_B (B1A_STAGES * B1A_TILE_K * B1A_LDB)
#define B1A_SMEM_BYTES ((B1A_SMEM_A + B1A_SMEM_B) * (int)sizeof(__half))

typedef nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> b1a_acc_t;

// A tile (128x32 = 8192 B): 256 线程 x 2 次 16B 拷贝
__device__ __forceinline__ void b1a_load_a(__half* sA, const __half* __restrict__ A,
                                            int M, int K, int bk, int tid, int block_row)
{
    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        int chunk = tid + pass * B1A_THREADS;
        int row   = chunk >> 2;
        int col   = (chunk & 3) * 8;
        int gr    = block_row + row;
        int k0    = bk + col;
        if (gr < M && k0 + 7 < K) {
            // cp.async.cg: 16 字节 global→shared, 绕过 L1 直通 L2
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"  // ⭐ 16B 异步直搬，绕过 L1 不占寄存器
                         :: "r"(smem_u32(sA + row * B1A_LDA + col)),
                            "l"(A + (size_t)gr * K + k0) : "memory");
        } else {
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                int k = k0 + e;
                sA[row * B1A_LDA + col + e] =
                    (gr < M && k < K) ? A[(size_t)gr * K + k] : __float2half(0.0f);
            }
        }
    }
}

// B tile (32x128 = 8192 B)
__device__ __forceinline__ void b1a_load_b(__half* sB, const __half* __restrict__ B,
                                            int N, int K, int bk, int tid, int block_col)
{
    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        int chunk = tid + pass * B1A_THREADS;
        int brow  = chunk >> 4;
        int col   = (chunk & 15) * 8;
        int k     = bk + brow;
        int n0    = block_col + col;
        if (k < K && n0 + 7 < N) {
            // cp.async.cg: 16 字节 global→shared, 绕过 L1 直通 L2
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(smem_u32(sB + brow * B1A_LDB + col)),
                            "l"(B + (size_t)k * N + n0) : "memory");
        } else {
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                int n = n0 + e;
                sB[brow * B1A_LDB + col + e] =
                    (k < K && n < N) ? B[(size_t)k * N + n] : __float2half(0.0f);
            }
        }
    }
}

// 算一块: 8 warp x 2x4 个 16x16x16 WMMA
__device__ __forceinline__ void b1a_compute(const __half* sA, const __half* sB,
                                             int warp_row, int warp_col,
                                             b1a_acc_t (&c)[B1A_FRAG_M][B1A_FRAG_N])
{
    #pragma unroll
    for (int ks = 0; ks < B1A_K_STEPS; ks++) {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a_frag[B1A_FRAG_M];
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b_frag[B1A_FRAG_N];
        #pragma unroll
        for (int i = 0; i < B1A_FRAG_M; i++)
            nvcuda::wmma::load_matrix_sync(a_frag[i],
                &sA[(warp_row * B1A_FRAG_M + i) * 16 * B1A_LDA + ks * 16], B1A_LDA);
        #pragma unroll
        for (int j = 0; j < B1A_FRAG_N; j++)
            nvcuda::wmma::load_matrix_sync(b_frag[j],
                &sB[(ks * 16) * B1A_LDB + (warp_col * B1A_FRAG_N + j) * 16], B1A_LDB);
        #pragma unroll
        for (int i = 0; i < B1A_FRAG_M; i++)
            #pragma unroll
            for (int j = 0; j < B1A_FRAG_N; j++)
                nvcuda::wmma::mma_sync(c[i][j], a_frag[i], b_frag[j], c[i][j]);
    }
}

__global__ void __launch_bounds__(B1A_THREADS)
gemm_b1a_triple(const __half* __restrict__ A, const __half* __restrict__ B,
                 float* __restrict__ C, int M, int N, int K)
{
    extern __shared__ __align__(16) unsigned char b1a_smem[];
    __half* sA0 = reinterpret_cast<__half*>(b1a_smem);
    __half* sB0 = sA0 + B1A_SMEM_A;

    const int tid       = threadIdx.x;
    const int warp_id   = tid >> 5;
    const int warp_row  = warp_id / B1A_WARPS_N;
    const int warp_col  = warp_id % B1A_WARPS_N;
    const int block_row = blockIdx.y * B1A_BM;
    const int block_col = blockIdx.x * B1A_BN;
    const int num_tiles = (K + B1A_TILE_K - 1) / B1A_TILE_K;

    b1a_acc_t c_frag[B1A_FRAG_M][B1A_FRAG_N];
    #pragma unroll
    for (int i = 0; i < B1A_FRAG_M; i++)
        #pragma unroll
        for (int j = 0; j < B1A_FRAG_N; j++)
            nvcuda::wmma::fill_fragment(c_frag[i][j], 0.0f);

    // 预填前 2 块 (第 3 级留空给循环里的补发)
    #pragma unroll
    for (int s = 0; s < B1A_STAGES - 1; s++) {
        if (s < num_tiles) {
            b1a_load_a(sA0 + s*(B1A_BM*B1A_LDA), A, M, K, s * B1A_TILE_K, tid, block_row);
            b1a_load_b(sB0 + s*(B1A_TILE_K*B1A_LDB), B, N, K, s * B1A_TILE_K, tid, block_col);
        }
        __pipeline_commit();
    }

    for (int t = 0; t < num_tiles; t++) {
        const int buf = t % B1A_STAGES;

        // 深度感知等待: 等第 t 块, 留更新的先飞
        const int G = min(t + B1A_STAGES, num_tiles);  // ⭐ 限定等待深度，尾部批次不越界
        __pipeline_wait_prior(G - 1 - t);  // ⭐ 只等必要批次，更新 tile 继续在途
        __syncthreads();   // 全体都拿到第 t 块, 且都算完了第 t-1 块

        // 补发第 t+2 块: 落在 (t+2)%3 == (t-1)%3 这一级, 上面那次同步已保证其空闲
        if (t + B1A_STAGES - 1 < num_tiles) {
            const int s = (t + B1A_STAGES - 1) % B1A_STAGES;  // ⭐ 补发落到刚释放的缓冲级
            b1a_load_a(sA0 + s*(B1A_BM*B1A_LDA), A, M, K, (t + B1A_STAGES - 1) * B1A_TILE_K, tid, block_row);
            b1a_load_b(sB0 + s*(B1A_TILE_K*B1A_LDB), B, N, K, (t + B1A_STAGES - 1) * B1A_TILE_K, tid, block_col);
            __pipeline_commit();
        }

        b1a_compute(sA0 + buf*(B1A_BM*B1A_LDA), sB0 + buf*(B1A_TILE_K*B1A_LDB), warp_row, warp_col, c_frag);
    }

    // ── 写回: 借已无用的 sA[0] 做越界片段的暂存 (每 warp 一块 16x16) ──
    float* stage = reinterpret_cast<float*>(sA0) + warp_id * 256;
    #pragma unroll
    for (int i = 0; i < B1A_FRAG_M; i++) {
        #pragma unroll
        for (int j = 0; j < B1A_FRAG_N; j++) {
            const int row = block_row + (warp_row * B1A_FRAG_M + i) * 16;
            const int col = block_col + (warp_col * B1A_FRAG_N + j) * 16;
            nvcuda::wmma::store_matrix_sync(C + (size_t)row * N + col, c_frag[i][j],
                                            N, nvcuda::wmma::mem_row_major);
        }
    }
}

inline void launch_b1a_triple(const __half* d_A, const __half* d_B, float* d_C,
                               int M, int N, int K)
{
    static bool smem_configured = false;
    if (!smem_configured) {
        cudaError_t e = cudaFuncSetAttribute(
            gemm_b1a_triple, cudaFuncAttributeMaxDynamicSharedMemorySize, B1A_SMEM_BYTES);
        if (e != cudaSuccess) {
            fprintf(stderr, "[B1a] cudaFuncSetAttribute failed: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        smem_configured = true;
    }

    dim3 block(B1A_THREADS);
    dim3 grid((N + B1A_BN - 1) / B1A_BN, (M + B1A_BM - 1) / B1A_BM);
    gemm_b1a_triple<<<grid, block, B1A_SMEM_BYTES>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}
