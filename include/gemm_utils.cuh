#pragma once

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>

// ============================================================
// CUDA Error Checking Macros
// ============================================================

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error: %s at %s:%d\n",                      \
                    cudaGetErrorString(err), __FILE__, __LINE__);              \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_LAST_KERNEL()                                               \
    do {                                                                       \
        /* cudaGetLastError: 返回 kernel launch 后的异步错误 (如 illegal memory access) */ \
        cudaError_t err = cudaGetLastError();                                  \
        if (err != cudaSuccess) {                                              \
            /* cudaGetErrorString: 把 cudaError_t 枚举转成人可读的字符串 */      \
            fprintf(stderr, "CUDA Kernel Error: %s at %s:%d\n",               \
                    cudaGetErrorString(err), __FILE__, __LINE__);              \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// ============================================================
// CUDA Event Timer
// ============================================================
class CudaTimer {
private:
    cudaEvent_t start_, stop_;
public:
    CudaTimer() {
        // cudaEventCreate: 创建一个 GPU 端时间戳事件 (用于异步计时)
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~CudaTimer() {
        // cudaEventDestroy: 释放事件对象
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    // cudaEventRecord: 在 stream 中插入一个事件标记 (GPU 到达该点时记录时间戳)
    void start() { CUDA_CHECK(cudaEventRecord(start_)); }
    // cudaEventSynchronize: CPU 阻塞等待 GPU 执行到该事件 (用于同步)
    void stop()  { CUDA_CHECK(cudaEventRecord(stop_)); CUDA_CHECK(cudaEventSynchronize(stop_)); }
    float elapsed_ms() {
        float ms;
        // cudaEventElapsedTime: 计算两个事件之间的 GPU 时间 (毫秒)
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }
};

// ============================================================
// Matrix Utilities (row-major layout)
//   A: M x K, B: K x N, C: M x N
//   C[i][j] = sum_k A[i][k] * B[k][j]
// ============================================================

// Initialize matrix with random float values in [0, 1)
inline void init_matrix(float* mat, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) {
        mat[i] = static_cast<float>(rand()) / RAND_MAX;
    }
}

// 一次 8 字节读入 4 个 half 并转成 float —— fp16 输入下的"向量化访存"路径。
// (fp32 时代一条 16 字节 float4 读 4 个元素; 现在一条 8 字节读 4 个 half。)
// 对齐前提: 地址是 4 个 half (8 字节) 的整数倍。
__device__ __forceinline__ void ldg_half4_to_float(const __half* p, float out[4]) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    __half2 lo = *reinterpret_cast<const __half2*>(&raw.x);
    __half2 hi = *reinterpret_cast<const __half2*>(&raw.y);
    out[0] = __half2float(lo.x);
    out[1] = __half2float(lo.y);
    out[2] = __half2float(hi.x);
    out[3] = __half2float(hi.y);
}

// CPU 参考 GEMM (fp16 输入, fp32 累加) — 与 GPU 侧完全同一种运算
// 只算前 ref_rows 行: GEMM 每行独立内积, 抽样验证充分且便宜
// A: M x K, B: K x N, C: ref_rows x N (紧凑存放)
inline void cpu_gemm_f16(const __half* A, const __half* B, float* C,
                         int ref_rows, int N, int K) {
    for (int i = 0; i < ref_rows; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += __half2float(A[i * K + k]) * __half2float(B[k * N + j]);
            }
            C[i * N + j] = sum;
        }
    }
}

// Verify result against reference (with tolerance)
//   result:    M x N (行主序, leading dimension = N)
//   reference: ref_rows x N (紧凑存放), 由 cpu_gemm_f16 在 fp16 输入上算出
// 只比较前 ref_rows 行 —— 与 cpu_gemm_f16 的抽样策略保持一致。
// 两侧都是 fp16 输入 + fp32 累加, 误差只来自累加顺序, 因此容差可以放宽。
inline bool verify_result_f16(const float* result, const float* reference,
                                int ref_rows, int N, float tolerance = 5e-1f) {
    int mismatches = 0;
    for (int i = 0; i < ref_rows * N; i++) {
        float diff = fabsf(result[i] - reference[i]);
        float ref_abs = fmaxf(fabsf(reference[i]), 1.0f);
        if (diff / ref_abs > tolerance) {
            if (mismatches < 5) {
                fprintf(stderr, "  Mismatch at index %d: got %f, expected %f (diff=%f)\n",
                        i, result[i], reference[i], diff);
            }
            mismatches++;
        }
    }
    if (mismatches > 0) {
        fprintf(stderr, "  Total mismatches: %d / %d\n", mismatches, ref_rows * N);
    }
    return mismatches == 0;
}

// Calculate GFLOPS: 2*M*N*K FLOPs (1 multiply + 1 add per element of K)
inline double calculate_gflops(int M, int N, int K, double time_ms) {
    double flops = 2.0 * static_cast<double>(M) * N * K;
    return flops / (time_ms * 1e-3) / 1e9;
}

// Convert fp32 matrix to fp16
inline void convert_f32_to_f16(const float* src, __half* dst, int size) {
    for (int i = 0; i < size; i++) {
        dst[i] = __float2half(src[i]);
    }
}

// Convert fp16 matrix to fp32
inline void convert_f16_to_f32(const __half* src, float* dst, int size) {
    for (int i = 0; i < size; i++) {
        dst[i] = __half2float(src[i]);
    }
}

// cp.async tile 搬运: 数据通路 L2/L1 -> shared, 不经寄存器堆, 发出即返回
// 对齐要求: A 用 8 字节拷贝 (K%4==0), B 用 4 字节拷贝 (N%2==0), 不满足退回标量
// 越界补零 (不写守卫会在 K 非 16 倍数时残留旧值); 调用方保证 sA/sB __align__(16)
#define GEMM_CP_LDA 24   // sA 行步长 (half): TILE_K(16) + PAD(8)
#define GEMM_CP_LDB 40   // sB 行步长 (half): BLOCK_N(32) + PAD(8)

// A tile: 64x16 = 1024 个 half, 256 线程, 每线程 4 个 half (8 字节)
__device__ __forceinline__ void cp_async_load_a_tile(__half* sA_buf,
                                                     const __half* __restrict__ A,
                                                     int M, int K, int bk,
                                                     int tid, int block_row)
{
    int a_row  = tid / 4;            // 0..63
    int a_col  = (tid % 4) * 4;      // 0,4,8,12
    int ga_row = block_row + a_row;
    int k0     = bk + a_col;

    if (ga_row < M && k0 + 3 < K && (K & 3) == 0) {
        __pipeline_memcpy_async(sA_buf + a_row * GEMM_CP_LDA + a_col,
                                A + ga_row * K + k0, 8);
    } else {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int k = k0 + e;
            sA_buf[a_row * GEMM_CP_LDA + a_col + e] =
                (ga_row < M && k < K) ? A[ga_row * K + k] : __float2half(0.0f);
        }
    }
}

// B tile: 16x32 = 512 个 half, 256 线程, 每线程 2 个 half (4 字节)
__device__ __forceinline__ void cp_async_load_b_tile(__half* sB_buf,
                                                     const __half* __restrict__ B,
                                                     int N, int K, int bk,
                                                     int tid, int block_col)
{
    int b_row = tid / 16;            // 0..15
    int b_col = (tid % 16) * 2;      // 0,2,...,30
    int k0    = bk + b_row;
    int n0    = block_col + b_col;

    if (k0 < K && n0 + 1 < N && (N & 1) == 0) {
        __pipeline_memcpy_async(sB_buf + b_row * GEMM_CP_LDB + b_col,
                                B + k0 * N + n0, 4);
    } else {
        #pragma unroll
        for (int e = 0; e < 2; e++) {
            int n = n0 + e;
            sB_buf[b_row * GEMM_CP_LDB + b_col + e] =
                (k0 < K && n < N) ? B[k0 * N + n] : __float2half(0.0f);
        }
    }
}

// ============================================================
// mbarrier / cp.async PTX 辅助函数
// 被 B1 (软件流水线) 和 B4 (cluster) 复用
// ============================================================

// 共享内存指针 -> 32 位共享地址 (shared::cta 空间)
__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// Print device info
inline void print_device_info() {
    int device;
    // cudaGetDevice: 获取当前 active 的 GPU 设备编号 (0 = 第一块)
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop;
    // cudaGetDeviceProperties: 查询设备硬件属性 (SM 数、显存、寄存器等)
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("SMs: %d\n", prop.multiProcessorCount);
    printf("Memory: %.1f GB\n", prop.totalGlobalMem / 1e9);
    printf("L2 Cache: %.1f MB\n", prop.l2CacheSize / 1024.0 / 1024.0);
    printf("Shared Memory per Block: %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("Shared Memory per SM: %zu KB\n", prop.sharedMemPerMultiprocessor / 1024);
    printf("Registers per SM: %d\n", prop.regsPerMultiprocessor);
    printf("Max Threads per Block: %d\n\n", prop.maxThreadsPerBlock);
}
