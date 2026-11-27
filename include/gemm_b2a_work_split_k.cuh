#pragma once
#include "gemm_utils.cuh"
#include <mma.h>

// B2a: Split-K —— K 维度并行 + 二次规约

#define B2B_WMMA_M 16
#define B2B_WMMA_N 16
#define B2B_WMMA_K 16
#define B2B_WARPS_M 4
#define B2B_WARPS_N 2
#define B2B_BLOCK_M (B2B_WARPS_M * B2B_WMMA_M)  // 64
#define B2B_BLOCK_N (B2B_WARPS_N * B2B_WMMA_N)  // 32
#define B2B_TILE_K 16
#define B2B_PAD 8

__global__ void gemm_b2a_split_k(const __half* __restrict__ A,
                                   const __half* __restrict__ B,
                                   float* __restrict__ C_part,
                                   int M, int N, int K, int split_k)
{
    __shared__ __align__(16) __half sA[2][B2B_BLOCK_M][B2B_TILE_K + B2B_PAD];
    __shared__ __align__(16) __half sB[2][B2B_TILE_K][B2B_BLOCK_N + B2B_PAD];

    int warp_id = threadIdx.x / 32;
    int warp_row = warp_id / B2B_WARPS_N;
    int warp_col = warp_id % B2B_WARPS_N;

    int block_row = blockIdx.y * B2B_BLOCK_M;
    int block_col = blockIdx.x * B2B_BLOCK_N;

    // K 维度分段
    int k_per_split = (K + split_k - 1) / split_k;
    int k_start = blockIdx.z * k_per_split;  // 用 grid.z 切 K: Split-K 的工作定义 ⭐
    int k_end = min(k_start + k_per_split, K);
    int num_tiles = (k_end - k_start + B2B_TILE_K - 1) / B2B_TILE_K;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, B2B_WMMA_M, B2B_WMMA_N, B2B_WMMA_K, float> c_frag;
    nvcuda::wmma::fill_fragment(c_frag, 0.0f);

    // 预加载第一个 tile (cp.async)
    cp_async_load_a_tile(&sA[0][0][0], A, M, K, k_start, threadIdx.x, block_row);
    cp_async_load_b_tile(&sB[0][0][0], B, N, K, k_start, threadIdx.x, block_col);
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();

    for (int t = 0; t < num_tiles; t++) {
        int buf_compute = t % 2;
        int buf_load = (t + 1) % 2;
        int bk_next = k_start + (t + 1) * B2B_TILE_K;

        // cp.async 发出即返回, 写 buf_load, 与本轮计算的 buf_compute 物理隔离
        if (t + 1 < num_tiles) {
            cp_async_load_a_tile(&sA[buf_load][0][0], A, M, K, bk_next,
                                 threadIdx.x, block_row);
            cp_async_load_b_tile(&sB[buf_load][0][0], B, N, K, bk_next,
                                 threadIdx.x, block_col);
            __pipeline_commit();
        }

        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, B2B_WMMA_M, B2B_WMMA_N, B2B_WMMA_K, __half, nvcuda::wmma::row_major> a_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, B2B_WMMA_M, B2B_WMMA_N, B2B_WMMA_K, __half, nvcuda::wmma::row_major> b_frag;

        nvcuda::wmma::load_matrix_sync(a_frag, &sA[buf_compute][warp_row * B2B_WMMA_M][0], B2B_TILE_K + B2B_PAD);
        nvcuda::wmma::load_matrix_sync(b_frag, &sB[buf_compute][0][warp_col * B2B_WMMA_N], B2B_BLOCK_N + B2B_PAD);

        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);  // ⭐ 只累加本 z 切片 K，部分和留待规约

        // 等本线程发出的拷贝到位 + 全 block 汇合
        __pipeline_wait_prior(0);
        __syncthreads();
    }

    // 存回到 C_part[z][M][N]
    int row = block_row + warp_row * B2B_WMMA_M;
    int col = block_col + warp_col * B2B_WMMA_N;
    nvcuda::wmma::store_matrix_sync(C_part + blockIdx.z * M * N + row * N + col, c_frag, N, nvcuda::wmma::mem_row_major);  // 写部分和, 不写 C ⭐
}

// 规约 kernel: C[i][j] = sum_z C_part[z][i][j]
__global__ void gemm_b2a_reduce(const float* __restrict__ C_part,
                                  float* __restrict__ C,
                                  int M, int N, int split_k)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int z = 0; z < split_k; z++) {
            sum += C_part[z * M * N + row * N + col];  // 第二个 kernel 规约部分和 ⭐
        }
        C[row * N + col] = sum;  // ⭐ 规约完成的最终结果写回 C
    }
}

inline void launch_b2a_split_k(const __half* d_A, const __half* d_B, float* d_C,
                                 int M, int N, int K, int split_k = 4)
{
    dim3 block(B2B_WARPS_M * B2B_WARPS_N * 32);
    dim3 grid((N + B2B_BLOCK_N - 1) / B2B_BLOCK_N,
              (M + B2B_BLOCK_M - 1) / B2B_BLOCK_M,
              split_k);

    float* d_C_part;
    // cudaMalloc: 在 GPU 显存 (HBM) 上分配指定字节数, 返回设备指针
    CUDA_CHECK(cudaMalloc(&d_C_part, (size_t)split_k * M * N * sizeof(float)));
    // cudaMemset: GPU 端 memset (异步, 默认 stream), 把显存清零
    cudaMemset(d_C_part, 0, (size_t)split_k * M * N * sizeof(float));

    gemm_b2a_split_k<<<grid, block>>>(d_A, d_B, d_C_part, M, N, K, split_k);
    CUDA_CHECK_LAST_KERNEL();

    // 规约
    dim3 reduce_block(32, 32);
    dim3 reduce_grid((N + 31) / 32, (M + 31) / 32);
    gemm_b2a_reduce<<<reduce_grid, reduce_block>>>(d_C_part, d_C, M, N, split_k);
    CUDA_CHECK_LAST_KERNEL();

    // cudaFree: 释放 cudaMalloc 分配的显存
    cudaFree(d_C_part);
}
