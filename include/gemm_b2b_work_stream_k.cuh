#pragma once
#include "gemm_utils.cuh"
#include <cuda_pipeline.h>
#include <mma.h>

// B2b: Stream-K —— 工作单元均分 + atomicAdd 部分和

#define B2B_WMMA_M 16
#define B2B_WMMA_N 16
#define B2B_WMMA_K 16
#define B2B_WARPS_M 4
#define B2B_WARPS_N 2
#define B2B_FRAG_M 2
#define B2B_FRAG_N 2
#define B2B_BLOCK_M (B2B_WARPS_M * B2B_FRAG_M * B2B_WMMA_M)  // 128
#define B2B_BLOCK_N (B2B_WARPS_N * B2B_FRAG_N * B2B_WMMA_N)  // 64
#define B2B_TILE_K 16
#define B2B_PAD 8
#define B2B_LDA (B2B_TILE_K + B2B_PAD)   // 24
#define B2B_LDB (B2B_BLOCK_N + B2B_PAD)  // 72
#define B2B_THREADS (B2B_WARPS_M * B2B_WARPS_N * 32)  // 256
// 一个 warp_row 带 (32 行 x 64 列) 的 float 数; 必须放得下 sA 的存储
// (sA = 2 x 128 x 24 half = 3072 floats > 2048 ✓)
#define B2B_BAND_ROWS (B2B_FRAG_M * B2B_WMMA_M)      // 32
#define B2B_BAND_ELEMS (B2B_BAND_ROWS * B2B_BLOCK_N) // 2048

// ---- 搬运 (与 B2 逐字节相同, 只改了前缀; 见 B2 注释里的线程->元素映射) ----
__device__ __forceinline__ void b2b_load_a(__half* sA_buf, const __half* __restrict__ A,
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
            __pipeline_memcpy_async(sA_buf + row * B2B_LDA + a_t_col,
                                    A + ga_row * K + k0, 8);
        } else {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int k = k0 + e;
                sA_buf[row * B2B_LDA + a_t_col + e] =
                    (ga_row < M && k < K) ? A[ga_row * K + k] : __float2half(0.0f);
            }
        }
    }
}

__device__ __forceinline__ void b2b_load_b(__half* sB_buf, const __half* __restrict__ B,
                                            int N, int K, int bk, int tid, int block_col)
{
    int b_row = tid >> 4;
    int b_col = (tid & 15) * 4;
    int k0    = bk + b_row;
    int n0    = block_col + b_col;
    if (k0 < K && n0 + 3 < N && (N & 3) == 0) {
        __pipeline_memcpy_async(sB_buf + b_row * B2B_LDB + b_col,
                                B + k0 * N + n0, 8);
    } else {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int n = n0 + e;
            sB_buf[b_row * B2B_LDB + b_col + e] =
                (k0 < K && n < N) ? B[k0 * N + n] : __float2half(0.0f);
        }
    }
}

// ============================================================
// Stream-K 主 kernel
//   C 必须由 launcher 预先清零 (部分和走 atomicAdd)
// ============================================================
__global__ void gemm_b2b_stream_k(const __half* __restrict__ A,
                                  const __half* __restrict__ B,
                                  float* __restrict__ C,
                                  int M, int N, int K,
                                  int tiles_n, int k_tiles,
                                  long long total_units)
{
    __shared__ __align__(16) __half sA[2][B2B_BLOCK_M][B2B_LDA];
    __shared__ __align__(16) __half sB[2][B2B_TILE_K][B2B_LDB];

    const int tid      = threadIdx.x;
    const int warp_id  = tid / 32;
    const int warp_row = warp_id / B2B_WARPS_N;   // 0..3
    const int warp_col = warp_id % B2B_WARPS_N;   // 0..1


    // ---- 本 block 的单元区间: 连续均分 ----
    const long long units_per_block = (total_units + gridDim.x - 1) / gridDim.x;  // (tile, K-tile) 单元连续均分 ⭐
    long long begin = (long long)blockIdx.x * units_per_block;
    long long end   = min(begin + units_per_block, total_units);

    while (begin < end) {
        const int tile_idx  = (int)(begin / k_tiles);  // 单元号反解 tile, 可跨 tile 边界 ⭐
        const int kt_begin  = (int)(begin - (long long)tile_idx * k_tiles);
        const long long cap = ((long long)tile_idx + 1) * k_tiles;  // 该 tile 的单元上界
        const long long stop = min(end, cap);
        const int kt_end    = (int)(stop - (long long)tile_idx * k_tiles);
        // 独自拥有整个 tile -> 直接 store; 否则部分和 atomicAdd
        const bool owns_full_tile = (kt_begin == 0 && kt_end == k_tiles);  // ⭐ 独占整 tile 可直接 store，省原子累加

        const int block_row = (tile_idx / tiles_n) * B2B_BLOCK_M;
        const int block_col = (tile_idx % tiles_n) * B2B_BLOCK_N;
        const int nk        = kt_end - kt_begin;   // 本组的 k-tile 数

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, B2B_WMMA_M, B2B_WMMA_N, B2B_WMMA_K, float>
            c_frag[B2B_FRAG_M][B2B_FRAG_N];
        #pragma unroll
        for (int i = 0; i < B2B_FRAG_M; i++)
            #pragma unroll
            for (int j = 0; j < B2B_FRAG_N; j++)
                nvcuda::wmma::fill_fragment(c_frag[i][j], 0.0f);

        // ① 灌流水线 (本组第一个 k-tile)
        b2b_load_a(&sA[0][0][0], A, M, K, kt_begin * B2B_TILE_K, tid, block_row);
        b2b_load_b(&sB[0][0][0], B, N, K, kt_begin * B2B_TILE_K, tid, block_col);
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();

        for (int t = 0; t < nk; t++) {
            const int buf_compute = t % 2;
            const int buf_load    = (t + 1) % 2;
            const bool has_next   = (t + 1 < nk);

            if (has_next) {
                const int bk_next = (kt_begin + t + 1) * B2B_TILE_K;
                b2b_load_a(&sA[buf_load][0][0], A, M, K, bk_next, tid, block_row);
                b2b_load_b(&sB[buf_load][0][0], B, N, K, bk_next, tid, block_col);
                __pipeline_commit();
            }

            #pragma unroll
            for (int i = 0; i < B2B_FRAG_M; i++) {
                #pragma unroll
                for (int j = 0; j < B2B_FRAG_N; j++) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, B2B_WMMA_M, B2B_WMMA_N, B2B_WMMA_K, __half, nvcuda::wmma::row_major> a_frag;
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, B2B_WMMA_M, B2B_WMMA_N, B2B_WMMA_K, __half, nvcuda::wmma::row_major> b_frag;
                    nvcuda::wmma::load_matrix_sync(a_frag,
                        &sA[buf_compute][warp_row * B2B_FRAG_M * B2B_WMMA_M + i * B2B_WMMA_M][0],
                        B2B_LDA);
                    nvcuda::wmma::load_matrix_sync(b_frag,
                        &sB[buf_compute][0][warp_col * B2B_FRAG_N * B2B_WMMA_N + j * B2B_WMMA_N],
                        B2B_LDB);
                    nvcuda::wmma::mma_sync(c_frag[i][j], a_frag, b_frag, c_frag[i][j]);  // ⭐ 工作单元内只算分到的 K-tile 段
                }
            }

            if (has_next) __pipeline_wait_prior(0);
            __syncthreads();
        }

        // ② epilogue
        if (owns_full_tile) {
            #pragma unroll
            for (int i = 0; i < B2B_FRAG_M; i++) {
                #pragma unroll
                for (int j = 0; j < B2B_FRAG_N; j++) {
                    int row = block_row + warp_row * B2B_FRAG_M * B2B_WMMA_M + i * B2B_WMMA_M;
                    int col = block_col + warp_col * B2B_FRAG_N * B2B_WMMA_N + j * B2B_WMMA_N;
                    nvcuda::wmma::store_matrix_sync(C + row * N + col, c_frag[i][j], N, nvcuda::wmma::mem_row_major);  // ⭐ 独占路径直写，无 atomicAdd 开销
                }
            }
        } else {
            // 部分和: 累加器先落到 shared staging (复用 sA 的存储, 此时 sA/sB 已死),
            // 再由全 block 的线程 atomicAdd 出去。逐 warp_row 带做是为了把
            // staging 控制在 sA 的 3072 个 float 之内 (一个带只要 2048 个)。
            float* sStage = reinterpret_cast<float*>(&sA[0][0][0]);
            #pragma unroll
            for (int band = 0; band < B2B_WARPS_M; band++) {
                __syncthreads();                       // 上一带读完 staging / 本带写入前
                if (warp_row == band) {
                    #pragma unroll
                    for (int i = 0; i < B2B_FRAG_M; i++) {
                        #pragma unroll
                        for (int j = 0; j < B2B_FRAG_N; j++) {
                            nvcuda::wmma::store_matrix_sync(
                                sStage + (i * B2B_WMMA_M) * B2B_BLOCK_N
                                       + warp_col * B2B_FRAG_N * B2B_WMMA_N + j * B2B_WMMA_N,
                                c_frag[i][j], B2B_BLOCK_N, nvcuda::wmma::mem_row_major);
                        }
                    }
                }
                __syncthreads();                       // staging 就绪
                for (int e = tid; e < B2B_BAND_ELEMS; e += B2B_THREADS) {
                    const int lr = e / B2B_BLOCK_N;
                    const int lc = e % B2B_BLOCK_N;
                    const int row = block_row + band * B2B_BAND_ROWS + lr;
                    const int col = block_col + lc;
                    atomicAdd(&C[row * N + col], sStage[e]);  // 多 block 合并部分和 ⭐
                }
            }
        }

        __syncthreads();   // 保护 sA/sB 在下一组被重新灌入
        begin = stop;
    }
}

inline void launch_b2b_stream_k(const __half* d_A, const __half* d_B, float* d_C,
                                int M, int N, int K)
{
    const int tiles_m = (M + B2B_BLOCK_M - 1) / B2B_BLOCK_M;
    const int tiles_n = (N + B2B_BLOCK_N - 1) / B2B_BLOCK_N;
    const int k_tiles = (K + B2B_TILE_K - 1) / B2B_TILE_K;
    const long long total_units = (long long)tiles_m * tiles_n * k_tiles;

    // grid: occupancy 查询, 不写常数 (B2 的教训)
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));  // cudaGetDevice: 获取当前 GPU 编号
    int num_sm = 0;
    // cudaDeviceGetAttribute: 查询单个设备属性 (这里查 SM 数量)
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev));
    int blocks_per_sm = 0;
    // cudaOccupancyMaxActiveBlocksPerMultiprocessor: 查询一个 kernel 在每个 SM 上
    //   最多能同时驻留几个 block (由寄存器/smem 用量决定), 用于算 grid 上限
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, gemm_b2b_stream_k, B2B_THREADS, 0));
    if (blocks_per_sm < 1) blocks_per_sm = 1;
    long long grid = (long long)num_sm * blocks_per_sm;
    if (grid > total_units) grid = total_units;

    // 部分和是累加出来的, C 必须先清零 (这一步的流量要算进本档的总代价里)
    // cudaMemsetAsync: 异步 memset (不阻塞 CPU), 在默认 stream 上排队
    CUDA_CHECK(cudaMemsetAsync(d_C, 0, (size_t)M * N * sizeof(float)));

    gemm_b2b_stream_k<<<(int)grid, B2B_THREADS>>>(d_A, d_B, d_C, M, N, K,
                                                  tiles_n, k_tiles, total_units);
    CUDA_CHECK_LAST_KERNEL();
}

