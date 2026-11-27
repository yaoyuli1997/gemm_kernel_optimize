#pragma once
#include "gemm_utils.cuh"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination.h"

// V12: CUTLASS — 工业级模板库
using V12ElementAccumulator = float;
using V12LayoutA = cutlass::layout::RowMajor;
using V12LayoutB = cutlass::layout::RowMajor;
using V12LayoutC = cutlass::layout::RowMajor;

// V12GemmFp16: CUTLASS device::Gemm 模板实例化
// 模板参数逐个说明 (按出现顺序):
//   ① half_t  ② LayoutA  ③ half_t  ④ LayoutB  ⑤ float  ⑥ LayoutC
//   ⑦ Accumulator(fp32)  ⑧ OpClassTensorOp  ⑨ Sm80
//   ⑩ ThreadblockShape<128,128,32>  ⑪ WarpShape<64,64,32>  ⑫ InstructionShape<16,8,16>
//   ⑬ LinearCombination (alpha*A*B + beta*C)  ⑭ GemmIdentitySwizzle  ⑮ Stages=2
// 约束: WarpShape 整除 ThreadblockShape; Stages × smem tile ≤ 48 KB
using V12GemmFp16 = cutlass::gemm::device::Gemm<
    cutlass::half_t,                           // ① A 元素类型: fp16
    V12LayoutA,                                // ② A 布局: RowMajor
    cutlass::half_t,                           // ③ B 元素类型: fp16
    V12LayoutB,                                // ④ B 布局: RowMajor
    float,                                     // ⑤ C/D 元素类型: fp32
    V12LayoutC,                                // ⑥ C/D 布局: RowMajor
    V12ElementAccumulator,                     // ⑦ 累加器类型: fp32
    cutlass::arch::OpClassTensorOp,            // ⑧ 计算单元: Tensor Core ⭐
    cutlass::arch::Sm80,                       // ⑨ 目标架构: Ampere
    cutlass::gemm::GemmShape<128, 128, 32>,    // ⑩ ThreadblockShape: block 级 tile — 决定 smem 与占用率 ⭐
    cutlass::gemm::GemmShape<64, 64, 32>,      // ⑪ WarpShape: warp 级 tile
    cutlass::gemm::GemmShape<16, 8, 16>,       // ⑫ InstructionShape: MMA 指令形状
    cutlass::epilogue::thread::LinearCombination<
        float, 4, float, float>,               // ⑬ Epilogue: alpha*A*B + beta*C
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,  // ⑭ block 映射策略, 决定 L2 局部性 ⭐
    2>;                                        // ⑮ 流水线级数 (双缓冲), 隐藏访存延迟 ⭐

// 启动封装: 构造 Arguments (矩阵尺寸+指针) 并启动; RowMajor 原生支持, 不需要转置技巧
inline void launch_v12_cutlass_fp16(const __half* d_A, const __half* d_B, float* d_C,
                                    int M, int N, int K)
{
    // 静态持有 Gemm 对象, 避免重复构造 (benchmark 会调用多次)
    // gemm_op 本身不存数据, 只是一个"可以启动 kernel 的对象"
    static V12GemmFp16 gemm_op;

    // cutlass::half_t 与 __half 二进制布局一致, 可直接 reinterpret
    const cutlass::half_t* A = reinterpret_cast<const cutlass::half_t*>(d_A);
    const cutlass::half_t* B = reinterpret_cast<const cutlass::half_t*>(d_B);

    // Arguments: 运行时参数 (矩阵尺寸 + 指针 + alpha/beta)
    //   {M,N,K} {A,K} {B,N} {d_C,N} {d_C,N} {alpha=1, beta=0}
    typename V12GemmFp16::Arguments args(
        {M, N, K},
        {A, K},          // A: M x K, row-major, lda = K
        {B, N},          // B: K x N, row-major, ldb = N
        {d_C, N},        // C: M x N, row-major, ldc = N
        {d_C, N},
        {1.0f, 0.0f});

    // ★ gemm_op(args): can_implement 检查 → initialize 写常量内存 → run() 启动 kernel
    cutlass::Status status = gemm_op(args);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "CUTLASS FP16 GEMM failed: %s\n",
                cutlass::cutlassGetStatusString(status));
        exit(EXIT_FAILURE);
    }
}
