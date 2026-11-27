#pragma once
#include "gemm_utils.cuh"
#include <cublas_v2.h>

// V11: cuBLAS Reference
inline cublasHandle_t create_cublas_handle() {
    cublasHandle_t handle;
    cublasStatus_t status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS initialization failed\n");
        exit(EXIT_FAILURE);
    }
    return handle;
}

// FP16 GEMM using cuBLAS (FP16 input, FP32 accumulate, FP32 output)
// 计算 C = A * B (row-major), 利用 cuBLAS 的 column-major 接口
// 等价于 cuBLAS 的: C_col = B_col^T * A_col^T (N, K, M 顺序)
inline void launch_cublas_fp16(cublasHandle_t handle,
                                const __half* d_A, const __half* d_B, float* d_C,
                                int M, int N, int K)
{
    // Row-major C[m][n] = sum_k A[m][k] * B[k][n]
    // = Col-major C^T[n][m] = sum_k B^T[n][k] * A^T[k][m]
    // 所以交换 A/B 并直接用 CUBLAS_OP_N: (N, M, K) 顺序
    // FP16 输入, FP32 累加, FP32 输出 (与手写内核运算一致)
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasGemmEx(handle,  // 库内 autotuning: 黑盒选择最优 kernel ⭐
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,  // 交换 A/B + 维度顺序, 绕过 column-major ⭐
        &alpha,
        d_B, CUDA_R_16F, N,
        d_A, CUDA_R_16F, K,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,  // 强制 fp32 累加, 匹配手写内核 ⭐
        CUBLAS_GEMM_DEFAULT);
}
