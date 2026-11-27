#pragma once
#include <cuda.h>        // CUtensorMap / cuTensorMapEncodeTiled (driver API)
#include <cuda_runtime.h>
#include <mma.h>         // nvcuda::wmma
#include <cstdlib>
#include <cstdio>
#include "gemm_utils.cuh"   // smem_u32, CUDA_CHECK_LAST_KERNEL

// B1b: TMA + mbarrier + 双缓冲 —— V8 的机制升级版

#define B1B_BM 128
#define B1B_BN 128
#define B1B_TILE_K 32
#define B1B_WMMA_M 16
#define B1B_WMMA_N 16
#define B1B_WMMA_K 16
#define B1B_WARPS_M 4
#define B1B_WARPS_N 2
#define B1B_FRAG_M 2   // 每 warp 在 M 方向做 2 个 WMMA (32 行)
#define B1B_FRAG_N 4   // 每 warp 在 N 方向做 4 个 WMMA (64 列)
#define B1B_K_STEPS (B1B_TILE_K / B1B_WMMA_K)   // 2
#define B1B_THREADS (B1B_WARPS_M * B1B_WARPS_N * 32)   // 256
#define B1B_STAGES 2

// 一次 TMA 要搬的字节数: A tile (128x32) + B tile (32x128), 各 8192 字节
#define B1B_TX_BYTES_A ((unsigned)(B1B_BM * B1B_TILE_K * sizeof(__half)))
#define B1B_TX_BYTES_B ((unsigned)(B1B_TILE_K * B1B_BN * sizeof(__half)))
#define B1B_TX_BYTES   (B1B_TX_BYTES_A + B1B_TX_BYTES_B)

// 动态共享内存布局: sA[STAGES] | sB[STAGES] | bar[STAGES]
#define B1B_SMEM_AB   (B1B_STAGES * (B1B_BM * B1B_TILE_K + B1B_TILE_K * B1B_BN) * sizeof(__half))
#define B1B_SMEM_BAR  (B1B_STAGES * sizeof(unsigned long long))
#define B1B_SMEM_SIZE (B1B_SMEM_AB + B1B_SMEM_BAR)

#define B1B_SA(base, stage) ((base) + (size_t)(stage) * (B1B_BM * B1B_TILE_K))
#define B1B_SB(base, stage) ((base) + (size_t)(stage) * (B1B_TILE_K * B1B_BN))

// (b1b_mbar_expect_tx / b1b_tma_load_2d / b1b_issue_tile 已展开为内联 asm,
//  见预填段和主循环补发段)

__global__ void gemm_b1b_tma(const __grid_constant__ CUtensorMap tmapA,
                              const __grid_constant__ CUtensorMap tmapB,
                              float* __restrict__ C,
                              int M, int N, int K)
{
    // TMA 要求目标 16 字节对齐(无 swizzle), 用 128 最保险; 每级 16 KB 是 128 的倍数
    extern __shared__ __align__(128) unsigned char b1b_smem[];
    __half*             sA_base = reinterpret_cast<__half*>(b1b_smem);
    __half*             sB_base = sA_base + (size_t)B1B_STAGES * B1B_BM * B1B_TILE_K;
    unsigned long long* bar     = reinterpret_cast<unsigned long long*>(
                                      sB_base + (size_t)B1B_STAGES * B1B_TILE_K * B1B_BN);

    const int tid       = threadIdx.x;
    const int warp_id   = tid >> 5;
    const int warp_row  = warp_id / B1B_WARPS_N;   // 0..3
    const int warp_col  = warp_id % B1B_WARPS_N;   // 0..1
    const int block_row = blockIdx.y * B1B_BM;
    const int block_col = blockIdx.x * B1B_BN;
    const int num_tiles = (K + B1B_TILE_K - 1) / B1B_TILE_K;

    // 每 warp 8 个 16x16 累加器片段 -> 32 行 x 64 列 = 128x128 里的 1/8
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, B1B_WMMA_M, B1B_WMMA_N, B1B_WMMA_K, float> c_frag[B1B_FRAG_M][B1B_FRAG_N];
    #pragma unroll
    for (int i = 0; i < B1B_FRAG_M; i++)
        #pragma unroll
        for (int j = 0; j < B1B_FRAG_N; j++)
            nvcuda::wmma::fill_fragment(c_frag[i][j], 0.0f);

    // 每级 mbarrier: 1 次 expect_tx 的 arrive + 256 次线程汇合的 arrive
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < B1B_STAGES; s++) {
            // mbarrier.init: 设 count = 257 (1 次 expect_tx + 256 次线程 arrive)
            asm volatile("mbarrier.init.shared.b64 [%0], %1;"
                         :: "r"(smem_u32(&bar[s])), "r"(1 + B1B_THREADS));
            // fence: 让 init 对后续 async 操作可见
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
    }
    __syncthreads();

    // ── 流水线预填: 先发第 0 个 tile, 计算还没开始, 访存已经在跑 ──
    if (tid == 0) {
        if (0 < num_tiles) {
            // expect_tx: 登记 A+B 总字节数, TMA 传完后硬件自动 arrive 1 次 ⭐
            asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                         :: "r"(smem_u32(&bar[0])), "r"(B1B_TX_BYTES) : "memory");
            // TMA 搬 A: box {32,128}, 坐标 (x=bk=0, y=block_row)
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                " [%0], [%1, {%2, %3}], [%4];"
                :: "r"(smem_u32(B1B_SA(sA_base, 0))), "l"(&tmapA),
                   "r"(0), "r"(block_row), "r"(smem_u32(&bar[0]))
                : "memory");  // ⭐ 一条 TMA 搬整块，硬件算地址并填零
            // TMA 搬 B: box {128,32}, 坐标 (x=block_col, y=bk=0)
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                " [%0], [%1, {%2, %3}], [%4];"
                :: "r"(smem_u32(B1B_SB(sB_base, 0))), "l"(&tmapB),
                   "r"(block_col), "r"(0), "r"(smem_u32(&bar[0]))
                : "memory");
        }
    }

    unsigned phase[B1B_STAGES];
    #pragma unroll
    for (int s = 0; s < B1B_STAGES; s++) phase[s] = 0u;

    for (int t = 0; t < num_tiles; t++) {
        const int buf = t % B1B_STAGES;

        // ── ① 等本级的 TMA 落地 + 全体线程到齐 (一次等待办两件事) ──
        //   mbar_arrive 既表示"我来消费本级", 也隐含"我算完了另一级"。
        //   线程贡献一次 arrive (release 语义)
        asm volatile("mbarrier.arrive.shared.b64 _, [%0];"
                     :: "r"(smem_u32(&bar[buf])) : "memory");
        //   等相位翻转 (try_wait 轮询)
        {
            unsigned addr = smem_u32(&bar[buf]);
            unsigned done = 0;
            while (!done) {
                asm volatile(
                    "{.reg .pred p;"
                    " mbarrier.try_wait.parity.shared.b64 p, [%1], %2;"
                    " selp.u32 %0, 1, 0, p;}"
                    : "=r"(done) : "r"(addr), "r"(phase[buf]));  // ⭐ 相位翻转才放行，防陈旧数据被消费
            }
        }
        phase[buf] ^= 1u;

        // ── ② 补发下一个 tile 到另一级缓冲 ──
        //   此刻全体线程都过了 ①, 说明上一轮用 buf_next 的计算已经做完,
        //   可以安全地被 TMA 覆盖。
        {
            const int t_next = t + 1;
            if (t_next < num_tiles) {
                const int buf_next = t_next % B1B_STAGES;
                const int bk_next = t_next * B1B_TILE_K;
                if (tid == 0) {
                    // expect_tx: 登记 A+B 总字节数, TMA 传完后硬件自动 arrive 1 次 ⭐
                    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                                 :: "r"(smem_u32(&bar[buf_next])), "r"(B1B_TX_BYTES) : "memory");
                    // TMA 搬 A: box {32,128}, 坐标 (x=bk_next, y=block_row)
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                        " [%0], [%1, {%2, %3}], [%4];"
                        :: "r"(smem_u32(B1B_SA(sA_base, buf_next))), "l"(&tmapA),
                           "r"(bk_next), "r"(block_row), "r"(smem_u32(&bar[buf_next]))
                        : "memory");
                    // TMA 搬 B: box {128,32}, 坐标 (x=block_col, y=bk_next)
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                        " [%0], [%1, {%2, %3}], [%4];"
                        :: "r"(smem_u32(B1B_SB(sB_base, buf_next))), "l"(&tmapB),
                           "r"(block_col), "r"(bk_next), "r"(smem_u32(&bar[buf_next]))
                        : "memory");
                }
            }
        }

        // ── ③ 算本级 (8 warp x 2x4 个 16x16x16 WMMA) ──
        const __half* sA_cur = B1B_SA(sA_base, buf);
        const __half* sB_cur = B1B_SB(sB_base, buf);

        #pragma unroll
        for (int ks = 0; ks < B1B_K_STEPS; ks++) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, B1B_WMMA_M, B1B_WMMA_N, B1B_WMMA_K, __half, nvcuda::wmma::row_major> a_frag[B1B_FRAG_M];
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, B1B_WMMA_M, B1B_WMMA_N, B1B_WMMA_K, __half, nvcuda::wmma::row_major> b_frag[B1B_FRAG_N];

            #pragma unroll
            for (int i = 0; i < B1B_FRAG_M; i++)
                nvcuda::wmma::load_matrix_sync(a_frag[i],
                    &sA_cur[(warp_row * B1B_FRAG_M + i) * B1B_WMMA_M * B1B_TILE_K
                             + ks * B1B_WMMA_K], B1B_TILE_K);
            #pragma unroll
            for (int j = 0; j < B1B_FRAG_N; j++)
                nvcuda::wmma::load_matrix_sync(b_frag[j],
                    &sB_cur[(ks * B1B_WMMA_K) * B1B_BN
                             + (warp_col * B1B_FRAG_N + j) * B1B_WMMA_N], B1B_BN);

            #pragma unroll
            for (int i = 0; i < B1B_FRAG_M; i++)
                #pragma unroll
                for (int j = 0; j < B1B_FRAG_N; j++)
                    nvcuda::wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);  // ⭐ 张量核累加，2x4 片段拼满 128x128
        }
    }

    // ── 写回结果 ──
    // 主循环结束后共享内存的 tile 已经没用了, 借 sA 做越界片段的 float 暂存区
    // (每 warp 一块 16x16, 步长 16 -> 8 warps x 256 floats = 2048 floats = sA 的一级)
    float* stage = reinterpret_cast<float*>(sA_base) + warp_id * (B1B_WMMA_M * B1B_WMMA_N);

    #pragma unroll
    for (int i = 0; i < B1B_FRAG_M; i++) {
        #pragma unroll
        for (int j = 0; j < B1B_FRAG_N; j++) {
            const int row = block_row + (warp_row * B1B_FRAG_M + i) * B1B_WMMA_M;
            const int col = block_col + (warp_col * B1B_FRAG_N + j) * B1B_WMMA_N;
            nvcuda::wmma::store_matrix_sync(C + (size_t)row * N + col, c_frag[i][j], N, nvcuda::wmma::mem_row_major);
        }
    }
}

// 描述符在 host 端构造 (地址计算挪出 kernel); 生产代码应缓存描述符避免每次 launch 重建
inline void launch_b1b_tma(const __half* d_A, const __half* d_B, float* d_C,
                            int M, int N, int K)
{
    // TMA 的硬性约束: 张量步长必须是 16 字节的倍数。
    // fp16 元素 2 字节 -> 行步长 K*2 / N*2, 所以要 8 的倍数。
    if ((K & 7) != 0 || (N & 7) != 0) {
        fprintf(stderr, "[B1b TMA] N/K 必须是 8 的倍数 (当前 N=%d K=%d)\n", N, K);
        std::exit(1);
    }

    // TMA 描述符: 一个 ~128 字节的结构体, 记录张量的形状/步长/box 大小/填充策略。
    // kernel 里 b1b_tma_load_2d 只给坐标 (x,y), 描述符负责算出实际地址 + 边界处理。
    // 构造好之后通过 __grid_constant__ 传进 kernel (走 const cache, 零开销)。
    CUtensorMap tmapA, tmapB;
    CUresult rs;   // driver API 的返回码 (CUDA_SUCCESS == 0)

    // ── A 描述符: M x K 行优先矩阵, 每次搬一个 {TILE_K, BM} = {32, 128} 的 box ──
    cuuint64_t dimsA[2] = {(cuuint64_t)K, (cuuint64_t)M};  // 张量形状: {内层维K, 外层维M}
    cuuint64_t strA[1]  = {(cuuint64_t)K * sizeof(__half)}; // 行步长(字节): K 个 fp16
    cuuint32_t boxA[2]  = {B1B_TILE_K, B1B_BM};             // 每次搬的 box: {32列, 128行}
    cuuint32_t elemA[2] = {1, 1};                           // 每"元素"含 1 个 fp16 (非交错)
    // cuTensorMapEncodeTiled: 把上面这些参数打包进 tmapA 这个 ~128B 的描述符。
    //   它是 CUDA driver API 的函数, 在 host 端调用, 把"张量长什么样 + 怎么切 box +
    //   越界怎么填"全部编码进去。之后 kernel 里的 TMA 指令只给一个坐标 (x,y),
    //   硬件就能自己算出全局地址、判断边界、填零 —— kernel 里零行地址计算。
    //   对比 cp.async: 每个线程都要自己算 row*stride+col, 还要 if 判断越界。
    rs = cuTensorMapEncodeTiled(&tmapA, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, // rank=2 维
                                const_cast<void*>(static_cast<const void*>(d_A)), // 全局指针
                                dimsA, strA, boxA, elemA,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,    // 不交错 (非 TC 的 4x4 交错)
                                CU_TENSOR_MAP_SWIZZLE_NONE,       // 不做 XOR swizzle (无 padding)
                                CU_TENSOR_MAP_L2_PROMOTION_L2_128B, // L2 用 128B sector
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE); // 越界填零 (替代 kernel 边界判断)
    if (rs != CUDA_SUCCESS) {
        fprintf(stderr, "[B1b] tmapA encode failed: CUresult=%d\n", (int)rs);
        std::exit(1);
    }

    // ── B 描述符: K x N 行优先矩阵, 每次搬一个 {BN, TILE_K} = {128, 32} 的 box ──
    cuuint64_t dimsB[2] = {(cuuint64_t)N, (cuuint64_t)K};  // 张量形状: {内层维N, 外层维K}
    cuuint64_t strB[1]  = {(cuuint64_t)N * sizeof(__half)}; // 行步长(字节): N 个 fp16
    cuuint32_t boxB[2]  = {B1B_BN, B1B_TILE_K};             // 每次搬的 box: {128列, 32行}
    cuuint32_t elemB[2] = {1, 1};                           // 每"元素"含 1 个 fp16
    rs = cuTensorMapEncodeTiled(&tmapB, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
                                const_cast<void*>(static_cast<const void*>(d_B)),
                                dimsB, strB, boxB, elemB,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_NONE,
                                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rs != CUDA_SUCCESS) {
        fprintf(stderr, "[B1b] tmapB encode failed: CUresult=%d\n", (int)rs);
        std::exit(1);
    }

    // 动态共享内存: 2 级 x (8KB + 8KB) + 2 个 mbarrier = 32784 B
    // (只设一次, 重复设置无副作用)
    static bool smem_configured = false;
    if (!smem_configured) {
        // cudaFuncSetAttribute: 设置 kernel 属性 (这里抬高每 block 动态 smem 上限,
        //   默认 48 KB, B1b 需要 64 KB, 必须显式 opt-in)
        cudaError_t e = cudaFuncSetAttribute(
            gemm_b1b_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, B1B_SMEM_SIZE);
        if (e != cudaSuccess) {
            fprintf(stderr, "[B1b] cudaFuncSetAttribute failed: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        smem_configured = true;
    }

    dim3 block(B1B_THREADS);                        // 8 warps = 4x2
    dim3 grid((N + B1B_BN - 1) / B1B_BN,
              (M + B1B_BM - 1) / B1B_BM);
    gemm_b1b_tma<<<grid, block, B1B_SMEM_SIZE>>>(tmapA, tmapB, d_C, M, N, K);
    CUDA_CHECK_LAST_KERNEL();
}
