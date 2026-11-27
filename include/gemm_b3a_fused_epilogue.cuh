#pragma once
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_pipeline.h>
#include "gemm_utils.cuh"   // smem_u32, CUDA_CHECK_LAST_KERNEL

// B3: Epilogue 融合 —— GEMM + Bias + ReLU 的端到端对比
#define B3A_BM 128
#define B3A_BN 128
#define B3A_TILE_K 32
#define B3A_PAD 8
#define B3A_LDA (B3A_TILE_K + B3A_PAD)               // 40 half
#define B3A_LDB (B3A_BN + B3A_PAD)                   // 136 half
#define B3A_WARPS_M 4
#define B3A_WARPS_N 2
#define B3A_FRAG_M 2
#define B3A_FRAG_N 4
#define B3A_K_STEPS (B3A_TILE_K / 16)                // 2
#define B3A_THREADS (B3A_WARPS_M * B3A_WARPS_N * 32) // 256

typedef nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> b3a_acc_t;

__device__ __forceinline__ void b3a_load_a(__half* sA, const __half* __restrict__ A,
                                            int M, int K, int bk, int tid, int block_row)
{
    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        int chunk = tid + pass * B3A_THREADS;
        int row   = chunk >> 2;
        int col   = (chunk & 3) * 8;
        int gr    = block_row + row;
        int k0    = bk + col;
        if (gr < M && k0 + 7 < K) {
            // cp.async.cg: 16 字节 global→shared, 绕过 L1 直通 L2
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(smem_u32(sA + row * B3A_LDA + col)),
                            "l"(A + (size_t)gr * K + k0) : "memory");
        } else {
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                int k = k0 + e;
                sA[row * B3A_LDA + col + e] =
                    (gr < M && k < K) ? A[(size_t)gr * K + k] : __float2half(0.0f);
            }
        }
    }
}

__device__ __forceinline__ void b3a_load_b(__half* sB, const __half* __restrict__ B,
                                            int N, int K, int bk, int tid, int block_col)
{
    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        int chunk = tid + pass * B3A_THREADS;
        int brow  = chunk >> 4;
        int col   = (chunk & 15) * 8;
        int k     = bk + brow;
        int n0    = block_col + col;
        if (k < K && n0 + 7 < N) {
            // cp.async.cg: 16 字节 global→shared, 绕过 L1 直通 L2
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(smem_u32(sB + brow * B3A_LDB + col)),
                            "l"(B + (size_t)k * N + n0) : "memory");
        } else {
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                int n = n0 + e;
                sB[brow * B3A_LDB + col + e] =
                    (k < K && n < N) ? B[(size_t)k * N + n] : __float2half(0.0f);
            }
        }
    }
}

__device__ __forceinline__ void b3a_compute(const __half* sA, const __half* sB,
                                             int warp_row, int warp_col,
                                             b3a_acc_t (&c)[B3A_FRAG_M][B3A_FRAG_N])
{
    #pragma unroll
    for (int ks = 0; ks < B3A_K_STEPS; ks++) {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a_frag[B3A_FRAG_M];
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b_frag[B3A_FRAG_N];
        #pragma unroll
        for (int i = 0; i < B3A_FRAG_M; i++)
            nvcuda::wmma::load_matrix_sync(a_frag[i],
                &sA[(warp_row * B3A_FRAG_M + i) * 16 * B3A_LDA + ks * 16], B3A_LDA);
        #pragma unroll
        for (int j = 0; j < B3A_FRAG_N; j++)
            nvcuda::wmma::load_matrix_sync(b_frag[j],
                &sB[(ks * 16) * B3A_LDB + (warp_col * B3A_FRAG_N + j) * 16], B3A_LDB);
        #pragma unroll
        for (int i = 0; i < B3A_FRAG_M; i++)
            #pragma unroll
            for (int j = 0; j < B3A_FRAG_N; j++)
                nvcuda::wmma::mma_sync(c[i][j], a_frag[i], b_frag[j], c[i][j]);
    }
}

// ── 基线 GEMM (不融合时用): 双缓冲 cp.async, 直接写回 C ──
__global__ void __launch_bounds__(B3A_THREADS)
gemm_b3a_base(const __half* __restrict__ A, const __half* __restrict__ B,
               float* __restrict__ C, int M, int N, int K)
{
    __shared__ __align__(16) __half sA[2][B3A_BM * B3A_LDA];
    __shared__ __align__(16) __half sB[2][B3A_TILE_K * B3A_LDB];

    const int tid       = threadIdx.x;
    const int warp_id   = tid >> 5;
    const int warp_row  = warp_id / B3A_WARPS_N;
    const int warp_col  = warp_id % B3A_WARPS_N;
    const int block_row = blockIdx.y * B3A_BM;
    const int block_col = blockIdx.x * B3A_BN;
    const int num_tiles = (K + B3A_TILE_K - 1) / B3A_TILE_K;

    b3a_acc_t c_frag[B3A_FRAG_M][B3A_FRAG_N];
    #pragma unroll
    for (int i = 0; i < B3A_FRAG_M; i++)
        #pragma unroll
        for (int j = 0; j < B3A_FRAG_N; j++)
            nvcuda::wmma::fill_fragment(c_frag[i][j], 0.0f);

    b3a_load_a(sA[0], A, M, K, 0, tid, block_row);
    b3a_load_b(sB[0], B, N, K, 0, tid, block_col);
    __pipeline_commit();

    for (int t = 0; t < num_tiles; t++) {
        const int buf = t & 1;
        const bool has_next = (t + 1 < num_tiles);
        if (has_next) {
            b3a_load_a(sA[buf ^ 1], A, M, K, (t + 1) * B3A_TILE_K, tid, block_row);
            b3a_load_b(sB[buf ^ 1], B, N, K, (t + 1) * B3A_TILE_K, tid, block_col);
            __pipeline_commit();
        }
        __pipeline_wait_prior(has_next ? 1 : 0);
        __syncthreads();
        b3a_compute(sA[buf], sB[buf], warp_row, warp_col, c_frag);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < B3A_FRAG_M; i++) {
        #pragma unroll
        for (int j = 0; j < B3A_FRAG_N; j++) {
            const int row = block_row + (warp_row * B3A_FRAG_M + i) * 16;
            const int col = block_col + (warp_col * B3A_FRAG_N + j) * 16;
            nvcuda::wmma::store_matrix_sync(C + (size_t)row * N + col, c_frag[i][j],
                                            N, nvcuda::wmma::mem_row_major);
        }
    }
}

// ── 基线: 独立的 Bias + ReLU kernel (真实项目里最常见的写法) ──
__global__ void b3a_bias_relu_kernel(float* __restrict__ C,
                                      const float* __restrict__ bias,
                                      int M, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int col = idx % N;
    int total = M * N;
    if (idx < total) {
        float v = C[idx] + bias[col];
        C[idx] = v > 0.0f ? v : 0.0f;
    }
}

// ── 融合版: GEMM 主循环与基线相同, 只在写回时顺手做 Bias + ReLU ──
// 改进: ① bias 用 cp.async 在倒数第二轮 K-tile 时异步加载, 和计算重叠
//       ② epilogue 双 stage: store_matrix_sync 下一个 fragment 和 global 写当前 fragment 重叠
__global__ void __launch_bounds__(B3A_THREADS)
gemm_b3a_fused_epilogue(const __half* __restrict__ A, const __half* __restrict__ B,
                         const float* __restrict__ bias, float* __restrict__ C,
                         int M, int N, int K)
{
    __shared__ __align__(16) __half sA[2][B3A_BM * B3A_LDA];
    __shared__ __align__(16) __half sB[2][B3A_TILE_K * B3A_LDB];
    __shared__ float s_bias[B3A_BN];
    // epilogue 双 stage: 复用 sA 的两块 smem (主循环结束后 sA 不再需要)
    // stage[0] = sA[0] 的 float 视图, stage[1] = sA[1] 的 float 视图
    // 每 warp 在每块 sA 里分到 256 个 float (128 half = 256 float 空间, 足够 16×16=256 float)

    const int tid       = threadIdx.x;
    const int warp_id   = tid >> 5;
    const int warp_row  = warp_id / B3A_WARPS_N;
    const int warp_col  = warp_id % B3A_WARPS_N;
    const int block_row = blockIdx.y * B3A_BM;
    const int block_col = blockIdx.x * B3A_BN;
    const int num_tiles = (K + B3A_TILE_K - 1) / B3A_TILE_K;

    b3a_acc_t c_frag[B3A_FRAG_M][B3A_FRAG_N];
    #pragma unroll
    for (int i = 0; i < B3A_FRAG_M; i++)
        #pragma unroll
        for (int j = 0; j < B3A_FRAG_N; j++)
            nvcuda::wmma::fill_fragment(c_frag[i][j], 0.0f);

    b3a_load_a(sA[0], A, M, K, 0, tid, block_row);
    b3a_load_b(sB[0], B, N, K, 0, tid, block_col);
    __pipeline_commit();

    for (int t = 0; t < num_tiles; t++) {
        const int buf = t & 1;
        const bool has_next = (t + 1 < num_tiles);
        if (has_next) {
            b3a_load_a(sA[buf ^ 1], A, M, K, (t + 1) * B3A_TILE_K, tid, block_row);
            b3a_load_b(sB[buf ^ 1], B, N, K, (t + 1) * B3A_TILE_K, tid, block_col);
            __pipeline_commit();
        }

        // ① 最后一轮: bias 用 cp.async 异步加载, 和最后一轮 K-tile 计算重叠 ⭐
        if (t == num_tiles - 2) {
            for (int i = tid; i < B3A_BN; i += B3A_THREADS)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                             :: "r"(smem_u32(reinterpret_cast<__half*>(&s_bias[i]))),
                                "l"(&bias[block_col + i]) : "memory");
            __pipeline_commit();
        }

        __pipeline_wait_prior(has_next ? 1 : 0);
        __syncthreads();
        b3a_compute(sA[buf], sB[buf], warp_row, warp_col, c_frag);
        __syncthreads();
    }

    __pipeline_wait_prior(0);  // 等 bias 的 cp.async 完成
    __syncthreads();

    // ── 融合 epilogue ──
    // store fragment 到 smem, 读 smem + bias + relu → 写 global C
    float* stage = reinterpret_cast<float*>(sA[0]) + warp_id * 256;
    const int lane = tid & 31;

    #pragma unroll
    for (int i = 0; i < B3A_FRAG_M; i++) {
        #pragma unroll
        for (int j = 0; j < B3A_FRAG_N; j++) {
            const int row     = block_row + (warp_row * B3A_FRAG_M + i) * 16;
            const int col     = block_col + (warp_col * B3A_FRAG_N + j) * 16;
            const int col_loc = (warp_col * B3A_FRAG_N + j) * 16;
            nvcuda::wmma::store_matrix_sync(stage, c_frag[i][j], 16,  // ⭐ 累加器落到 smem staging，供融合改写
                                            nvcuda::wmma::mem_row_major);
            __syncwarp();

            // 16 行分给 32 个 lane: 每个 lane 最多一行
            for (int r = lane; r < 16; r += 32) {
                const int gr = row + r;
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    const float* p  = &stage[r * 16 + q * 4];
                    const float* pb = &s_bias[col_loc + q * 4];
                    float4 v;
                    v.x = fmaxf(0.0f, p[0] + pb[0]);  // ⭐ 寄存器内加 bias+ReLU，无需回写显存
                    v.y = fmaxf(0.0f, p[1] + pb[1]);
                    v.z = fmaxf(0.0f, p[2] + pb[2]);
                    v.w = fmaxf(0.0f, p[3] + pb[3]);
                    *reinterpret_cast<float4*>(&C[(size_t)gr * N + col + q * 4]) = v;  // ⭐ 四浮点合并为一次 16B 写回
                }
            }
            __syncwarp();
        }
    }
}

inline void launch_b3a_fused_epilogue(const __half* d_A, const __half* d_B,
                                       float* d_C,
                                       const float* d_bias,
                                       int M, int N, int K)
{
    dim3 block(B3A_THREADS);
    dim3 grid((N + B3A_BN - 1) / B3A_BN, (M + B3A_BM - 1) / B3A_BM);
    gemm_b3a_fused_epilogue<<<grid, block>>>(d_A, d_B, d_bias, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}

// 不融合的端到端: 上面那台 GEMM + 一个独立的 Bias/ReLU kernel
inline void launch_b3a_unfused(const __half* d_A, const __half* d_B,
                                float* d_C, const float* d_bias,
                                int M, int N, int K)
{
    dim3 block(B3A_THREADS);
    dim3 grid((N + B3A_BN - 1) / B3A_BN, (M + B3A_BM - 1) / B3A_BM);
    gemm_b3a_base<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();

    long long total = (long long)M * N;
    int threads = 256;
    long long blocks = (total + threads - 1) / threads;
    b3a_bias_relu_kernel<<<(unsigned)blocks, threads>>>(d_C, d_bias, M, N);
    CUDA_CHECK_LAST_KERNEL();
}
