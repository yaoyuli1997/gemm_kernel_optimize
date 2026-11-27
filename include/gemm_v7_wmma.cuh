#pragma once
#include "gemm_utils.cuh"
#include <mma.h>

// V7: WMMA (Tensor Core) - 基础版

#define V7_WMMA_M 16
#define V7_WMMA_N 16
#define V7_WMMA_K 16
#define V7_WARPS_M 4    // M 方向 4 个 warp
#define V7_WARPS_N 4    // N 方向 4 个 warp
// Block 输出: (4*16) x (4*16) = 64 x 64

__global__ void gemm_v7_wmma(const __half* __restrict__ A,
                              const __half* __restrict__ B,
                              float* __restrict__ C,
                              int M, int N, int K)
{
    int warp_id = threadIdx.x / 32;
    int warp_row = warp_id / V7_WARPS_N;   // 0..3
    int warp_col = warp_id % V7_WARPS_N;   // 0..3

    int row = blockIdx.y * (V7_WARPS_M * V7_WMMA_M) + warp_row * V7_WMMA_M;  // 4x4 warp 网格映射到 64x64 输出 ⭐
    int col = blockIdx.x * (V7_WARPS_N * V7_WMMA_N) + warp_col * V7_WMMA_N;

    // 声明 WMMA 片段
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, V7_WMMA_M, V7_WMMA_N, V7_WMMA_K, float> c_frag;

    // 初始化累加器为 0
    nvcuda::wmma::fill_fragment(c_frag, 0.0f);

    // 沿 K 维度迭代, 每步处理 16 个元素
    for (int k = 0; k < K; k += V7_WMMA_K) {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, V7_WMMA_M, V7_WMMA_N, V7_WMMA_K, __half, nvcuda::wmma::row_major> a_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, V7_WMMA_M, V7_WMMA_N, V7_WMMA_K, __half, nvcuda::wmma::row_major> b_frag;

        // 从全局内存加载 A 和 B 的 16x16 片段
        // A 的起始位置: (row, k), leading dim = K (行步长)
        // B 的起始位置: (k, col), leading dim = N (行步长)
        nvcuda::wmma::load_matrix_sync(a_frag, A + row * K + k, K);  // warp 内协作加载 16x16 A 分片 ⭐
        nvcuda::wmma::load_matrix_sync(b_frag, B + k * N + col, N);

        // 执行矩阵乘加: C += A * B
        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);  // 一次 nvcuda::wmma::mma_sync 调用 (编译为若干条 HMMA) 完成 16x16x16 = 4096 个乘加 ⭐
    }

    // 将结果存回全局内存
    // nvcuda::wmma::mem_row_major: C 按行主序存储, leading dim = N
    nvcuda::wmma::store_matrix_sync(C + row * N + col, c_frag, N, nvcuda::wmma::mem_row_major);  // epilogue: 累加器分片写回 ⭐
}

inline void launch_v7_wmma(const __half* d_A, const __half* d_B, float* d_C,
                            int M, int N, int K)
{
    // 512 threads = 16 warps (4x4), block tile 64x64
    dim3 block(V7_WARPS_M * V7_WARPS_N * 32);  // 512
    dim3 grid((N + V7_WARPS_N * V7_WMMA_N - 1) / (V7_WARPS_N * V7_WMMA_N),
              (M + V7_WARPS_M * V7_WMMA_M - 1) / (V7_WARPS_M * V7_WMMA_M));
    gemm_v7_wmma<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}
