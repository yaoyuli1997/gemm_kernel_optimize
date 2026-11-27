#pragma once
#include <cuda.h>        // CUtensorMap / cuTensorMapEncodeTiled (driver API)
#include <cuda_runtime.h>
#include <cooperative_groups.h>   // this_cluster() / cluster.sync()
#include <mma.h>         // nvcuda::wmma
#include <cstdlib>
#include <cstdio>
#include "gemm_utils.cuh"   // smem_u32, CUDA_CHECK_LAST_KERNEL

// ════════════════════════════════════════════════════════════
// B4: Block Group (Thread Block Cluster)
//   让 cluster 内相邻 block 共享输入 tile, 砍掉 L2→SMEM 的重复读。
//
//   B4a (DSMEM 分发):
//     cluster 2×2, 每个 block 只 TMA 读 1 个 tile (A 或 B),
//     另 1 个从邻居的 SMEM 拷过来 (走 cluster NoC, 不再过 L2)。
//     全局读量减半, 代价是 8KB 的跨 block SMEM 拷贝。
//
//   B4b (TMA 多播):
//     cluster 2×2, 一条 TMA 指令同时写多个 block 的 SMEM。
//     L2 只读一次, 硬件 fan-out 分发, 无软件拷贝。
//     ⚠ sm_121 (GB10) 无多播 fan-out 硬件, 走微码模拟, 慢 5 个数量级。
//
// 共享内存布局 (动态, 128B 对齐):
//   sA[STAGES][BM*TILE_K]  | sB[STAGES][TILE_K*BN]  | full[STAGES]  | ready[STAGES]
//   full  : TMA 完成屏障 (expect_tx 记账字节数)
//   ready : DSMEM 专用, 加载方通知拉取方"数据好了可以来拷"
//
// 角色分配 (cluster 2×2, rank = cr*CN + cc):
//   DSMEM 模式 — 对角线分工:
//     cc==cr (rank 0,3): 载 A, 从列邻居拉 B
//     cc!=cr (rank 1,2): 载 B, 从行邻居拉 A
//   MC 模式 — 边缘分工:
//     cc==0 的 rank 多播 A 给本行
//     cr==0 的 rank 多播 B 给本列
// ════════════════════════════════════════════════════════════

namespace cg = cooperative_groups;

#define B4_BM 128
#define B4_BN 128
#define B4_TILE_K 32
#define B4_WMMA_M 16
#define B4_WMMA_N 16
#define B4_WMMA_K 16
#define B4_WARPS_M 4
#define B4_WARPS_N 2
#define B4_FRAG_M 2
#define B4_FRAG_N 4
#define B4_K_STEPS (B4_TILE_K / B4_WMMA_K)        // 2
#define B4_THREADS (B4_WARPS_M * B4_WARPS_N * 32) // 256
#define B4_STAGES 3

#define B4_TX_A ((unsigned)(B4_BM * B4_TILE_K * sizeof(__half)))   // 8 KB
#define B4_TX_B ((unsigned)(B4_TILE_K * B4_BN * sizeof(__half)))   // 8 KB

// 两种分发模式
#define B4_MODE_DSMEM 0   // DSMEM 软件分发: 载入方 TMA 读, 拉取方跨 block 拷
#define B4_MODE_MC    1   // TMA 硬件多播: 一条指令写多个 block 的 smem

// 动态共享内存布局: sA[STAGES] | sB[STAGES] | full[STAGES] | ready[STAGES]
//   sA/sB : TMA 载入的 tile 数据 (3 级流水线)
//   full  : mbarrier, TMA 写完后减 expect_tx 到 0 → 放行
//   ready : mbarrier (仅 DSMEM), 加载方通知拉取方"可以来拷了"
#define B4_SMEM_TILES (B4_STAGES * (B4_BM * B4_TILE_K + B4_TILE_K * B4_BN) * (int)sizeof(__half))
#define B4_SMEM_BARS  (2 * B4_STAGES * (int)sizeof(unsigned long long))
#define B4_SMEM_SIZE  (B4_SMEM_TILES + B4_SMEM_BARS)

// ── 内核 ────────────────────────────────────────────────────
// 模板参数:
//   CM/CN : cluster 在 M/N 方向的边长 (对应 grid 的 y/x 维)
//   MODE  : B4_MODE_* 分发模式
// __cluster_dims__(CN, CM, 1): 编译期指定 cluster 形状, launch 时用 <<<>>>
template <int CM, int CN, int MODE>
__global__ void __cluster_dims__(CN, CM, 1) __launch_bounds__(B4_THREADS)
gemm_b4_cluster(const __grid_constant__ CUtensorMap tmapA,
                const __grid_constant__ CUtensorMap tmapB,
                float* __restrict__ C, int M, int N, int K)
{
    extern __shared__ __align__(128) unsigned char b4_smem[];
    __half*             sA_base = reinterpret_cast<__half*>(b4_smem);
    __half*             sB_base = sA_base + (size_t)B4_STAGES * B4_BM * B4_TILE_K;
    unsigned long long* full    = reinterpret_cast<unsigned long long*>(
                                      sB_base + (size_t)B4_STAGES * B4_TILE_K * B4_BN);
    unsigned long long* ready   = full + B4_STAGES;

    cg::cluster_group cluster = cg::this_cluster();
    const unsigned rank = cluster.block_rank();   // x 主序: rank = cr*CN + cc
    const unsigned cr   = rank / CN;              // cluster 行号 (M 方向)
    const unsigned cc   = rank % CN;              // cluster 列号 (N 方向)

    const int tid       = threadIdx.x;
    const int warp_id   = tid >> 5;
    const int warp_row  = warp_id / B4_WARPS_N;
    const int warp_col  = warp_id % B4_WARPS_N;
    const int block_row = blockIdx.y * B4_BM;
    const int block_col = blockIdx.x * B4_BN;
    const int num_tiles = (K + B4_TILE_K - 1) / B4_TILE_K;

    // ── 角色分配 (cluster 2x2) ──
    //  DSMEM: cc==cr 载本行 A(共享), 从列邻居拉 B; cc!=cr 载本列 B(共享), 从行邻居拉 A
    //  MC   : cc==0 多播本行 A, cr==0 多播本列 B
    const bool load_shared_a = (MODE == B4_MODE_DSMEM) ? (cc == cr) : false;
    const bool load_shared_b = (MODE == B4_MODE_DSMEM) ? (cc != cr) : false;
    const bool pull_a = (MODE == B4_MODE_DSMEM) ? (cc != cr) : false;
    const bool pull_b = (MODE == B4_MODE_DSMEM) ? (cc == cr) : false;
    const unsigned src_a_rank = cr * CN + (1 - cc);
    const unsigned src_b_rank = (1 - cr) * CN + cc;
    const unsigned notify_rank = load_shared_a ? (cr * CN + (1 - cc))
                                               : ((1 - cr) * CN + cc);
    const bool notify = (MODE == B4_MODE_DSMEM);

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, B4_WMMA_M, B4_WMMA_N, B4_WMMA_K, float> c_frag[B4_FRAG_M][B4_FRAG_N];
    #pragma unroll
    for (int i = 0; i < B4_FRAG_M; i++)
        #pragma unroll
        for (int j = 0; j < B4_FRAG_N; j++)
            nvcuda::wmma::fill_fragment(c_frag[i][j], 0.0f);

    // ── mbarrier 初始化 ──
    //   DSMEM 模式: full 和 ready 都 init(1) —— 只等 tid0 arrive
    //   MC    模式: full init(THREADS+2) —— 等 256 线程 arrive + 2 次 TMA expect_tx
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < B4_STAGES; s++) {
            if (MODE == B4_MODE_DSMEM) {
                asm volatile("mbarrier.init.shared.b64 [%0], %1;"
                             :: "r"(smem_u32(&full[s])), "r"(1));
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("mbarrier.init.shared.b64 [%0], %1;"
                             :: "r"(smem_u32(&ready[s])), "r"(1));
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            } else {
                asm volatile("mbarrier.init.shared.b64 [%0], %1;"
                             :: "r"(smem_u32(&full[s])), "r"(B4_THREADS + 2));
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            }
        }
    }
    __syncthreads();
    cluster.sync();  // 跨 block 屏障: 远程 arm/arrive 的前提 ⭐

    // 发第 ti 个 tile (落到第 ti%STAGES 级): 只由本块 tid0 执行
    //   DSMEM: 本块只发自己负责的那一个 (A 或 B), 邻居的由邻居自己发
    //   MC   : cc==0 发 A (多播给本行), cr==0 发 B (多播给本列)
    auto issue_tile = [&](int ti) {
        if (tid != 0) return;
        const int   s   = ti % B4_STAGES;
        const int   bk  = ti * B4_TILE_K;
        __half*     sA  = sA_base + (size_t)s * (B4_BM * B4_TILE_K);
        __half*     sB  = sB_base + (size_t)s * (B4_TILE_K * B4_BN);

        if (MODE == B4_MODE_MC) {
            // B4b: A 由 cc==0 的 rank 多播给本行, B 由 cr==0 的 rank 多播给本列
            if (cc == 0) {
                // 对本行每个 block 的 full[s] 远程登记 expect_tx (字节数)
                #pragma unroll
                for (unsigned j = 0; j < CN; j++)
                    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                                 :: "r"(smem_u32(cluster.map_shared_rank(&full[s], cr * CN + j))), "r"(B4_TX_A) : "memory");
                // 多播 mask: 本行 CN 个 block 全选 (bit cr*CN .. cr*CN+CN-1)
                const unsigned short mask_row =
                    (unsigned short)(((1u << CN) - 1u) << (cr * CN));
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                    " [%0], [%1, {%2, %3}], [%4], %5;"
                    :: "r"(smem_u32(sA)), "l"(&tmapA), "r"(bk), "r"(block_row), "r"(smem_u32(&full[s])),
                       "h"(mask_row) : "memory");  // ⭐ 一条 TMA 广播整行，L2 只读一次
            }
            if (cr == 0) {
                #pragma unroll
                for (unsigned i = 0; i < CM; i++)
                    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                                 :: "r"(smem_u32(cluster.map_shared_rank(&full[s], i * CN + cc))), "r"(B4_TX_B) : "memory");
                // 多播 mask: 本列 CM 个 block (bit i*CN+cc, i=0..CM-1)
                unsigned short mask_col = 0;
                #pragma unroll
                for (unsigned i = 0; i < CM; i++)
                    mask_col |= (unsigned short)(1u << (i * CN + cc));
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                    " [%0], [%1, {%2, %3}], [%4], %5;"
                    :: "r"(smem_u32(sB)), "l"(&tmapB), "r"(block_col), "r"(bk), "r"(smem_u32(&full[s])),
                       "h"(mask_col) : "memory");
            }
        } else {
            // B4a: 每个 rank 只全局读 1 个 tile, 另 1 个从邻居拉
            if (load_shared_a) {
                // 本块负责 A: 登记 expect_tx + 发 TMA 到自己的 smem
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(smem_u32(&full[s])), "r"(B4_TX_A) : "memory");
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                    " [%0], [%1, {%2, %3}], [%4];"
                    :: "r"(smem_u32(sA)), "l"(&tmapA), "r"(bk), "r"(block_row), "r"(smem_u32(&full[s])) : "memory");
            } else {
                // 本块负责 B: 同理
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(smem_u32(&full[s])), "r"(B4_TX_B) : "memory");
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                    " [%0], [%1, {%2, %3}], [%4];"
                    :: "r"(smem_u32(sB)), "l"(&tmapB), "r"(block_col), "r"(bk), "r"(smem_u32(&full[s])) : "memory");
            }
        }
    };

    // 预填前 STAGES-1 个 tile
    #pragma unroll
    for (int s = 0; s < B4_STAGES - 1; s++)
        if (s < num_tiles)
            issue_tile(s);

    unsigned ph_f_arr[B4_STAGES];
    unsigned ph_r_arr[B4_STAGES];
    unsigned ph_f_thr[B4_STAGES];
    #pragma unroll
    for (int s = 0; s < B4_STAGES; s++) {
        ph_f_arr[s] = 0u;
        ph_r_arr[s] = 0u;
        ph_f_thr[s] = 0u;
    }

    for (int t = 0; t < num_tiles; t++) {
        const int buf = t % B4_STAGES;

        cluster.sync();

        // 补发第 t+STAGES-1 个 tile
        {
            const int t_next = t + B4_STAGES - 1;
            if (t_next < num_tiles)
                issue_tile(t_next);
        }

        // 等数据到齐
        if (MODE == B4_MODE_DSMEM) {
            __half* sA_cur = sA_base + (size_t)buf * (B4_BM * B4_TILE_K);
            __half* sB_cur = sB_base + (size_t)buf * (B4_TILE_K * B4_BN);

            // 加载方 tid0: 等自己的 TMA 落地, 再远程通知拉取方
            //   full[buf] 由 expect_tx 减到 0 → TMA 完成 → tid0 醒来
            //   然后 arrive 到邻居的 ready[buf] → 邻居知道可以来拷了
            if (tid == 0) {
                unsigned addr = smem_u32(&full[buf]);
                unsigned done = 0;
                while (!done) {
                    asm volatile(
                        "{.reg .pred p;"
                        " mbarrier.try_wait.parity.shared.b64 p, [%1], %2;"
                        " selp.u32 %0, 1, 0, p;}"
                        : "=r"(done) : "r"(addr), "r"(ph_f_arr[buf]));
                }
                ph_f_arr[buf] ^= 1u;
                if (notify)
                    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];"
                                 :: "r"(smem_u32(cluster.map_shared_rank(&ready[buf], notify_rank))) : "memory");  // ⭐ 远程 arrive 通知邻居可来拉取
            }
            // 拉取方全体线程: 等源头就绪, 再从邻居 smem 拷 8KB
            //   ready[buf] 由加载方 arrive → 拉取方醒来 → 256 线程各拷 2 个 uint4
            if (pull_a) {
                unsigned addr = smem_u32(&ready[buf]);
                unsigned done = 0;
                while (!done) {
                    asm volatile(
                        "{.reg .pred p;"
                        " mbarrier.try_wait.parity.shared.b64 p, [%1], %2;"
                        " selp.u32 %0, 1, 0, p;}"
                        : "=r"(done) : "r"(addr), "r"(ph_r_arr[buf]));
                }
                ph_r_arr[buf] ^= 1u;
                // DSMEM 拉取: 256 线程各拷 2 个 uint4 (8KB tile / 256 / 16B = 2)
                uint4*       dst4 = reinterpret_cast<uint4*>(sA_cur);
                const uint4* src4 = reinterpret_cast<const uint4*>(
                    cluster.map_shared_rank(sA_cur, src_a_rank));  // ⭐ 映射到邻居 SMEM，走 NoC 免过 L2
                const int    idx  = tid * 2;
                dst4[idx]     = src4[idx];
                dst4[idx + 1] = src4[idx + 1];
            }
            if (pull_b) {
                unsigned addr = smem_u32(&ready[buf]);
                unsigned done = 0;
                while (!done) {
                    asm volatile(
                        "{.reg .pred p;"
                        " mbarrier.try_wait.parity.shared.b64 p, [%1], %2;"
                        " selp.u32 %0, 1, 0, p;}"
                        : "=r"(done) : "r"(addr), "r"(ph_r_arr[buf]));
                }
                ph_r_arr[buf] ^= 1u;
                uint4*       dst4 = reinterpret_cast<uint4*>(sB_cur);
                const uint4* src4 = reinterpret_cast<const uint4*>(
                    cluster.map_shared_rank(sB_cur, src_b_rank));
                const int    idx  = tid * 2;
                dst4[idx]     = src4[idx];
                dst4[idx + 1] = src4[idx + 1];
            }
            __syncthreads();
        } else {
            // MC: 本块 256 线程各 arrive 一次 (减 THREADS), TMA 写完减 2 (expect_tx)
            //   full[buf] init(THREADS+2) → 线程 arrive 减 THREADS + TMA 减 2 = 0 → 放行
            asm volatile("mbarrier.arrive.shared.b64 _, [%0];"
                         :: "r"(smem_u32(&full[buf])) : "memory");
            unsigned addr = smem_u32(&full[buf]);
            unsigned done = 0;
            while (!done) {
                asm volatile(
                    "{.reg .pred p;"
                    " mbarrier.try_wait.parity.shared.b64 p, [%1], %2;"
                    " selp.u32 %0, 1, 0, p;}"
                    : "=r"(done) : "r"(addr), "r"(ph_f_thr[buf]));
            }
            ph_f_thr[buf] ^= 1u;
        }

        // 计算 (8 warp × 2×4 个 16×16×16 WMMA, 每个 warp 负责 32×64 的 C tile)
        //   K 维拆成 K_STEPS 步 (TILE_K/WMMA_K = 32/16 = 2), 每步做一次 mma_sync
        const __half* sA_cur = sA_base + (size_t)buf * (B4_BM * B4_TILE_K);
        const __half* sB_cur = sB_base + (size_t)buf * (B4_TILE_K * B4_BN);

        #pragma unroll
        for (int ks = 0; ks < B4_K_STEPS; ks++) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, B4_WMMA_M, B4_WMMA_N, B4_WMMA_K, __half, nvcuda::wmma::row_major> a_frag[B4_FRAG_M];
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, B4_WMMA_M, B4_WMMA_N, B4_WMMA_K, __half, nvcuda::wmma::row_major> b_frag[B4_FRAG_N];

            #pragma unroll
            for (int i = 0; i < B4_FRAG_M; i++)
                nvcuda::wmma::load_matrix_sync(a_frag[i],
                    &sA_cur[(warp_row * B4_FRAG_M + i) * B4_WMMA_M * B4_TILE_K
                             + ks * B4_WMMA_K], B4_TILE_K);
            #pragma unroll
            for (int j = 0; j < B4_FRAG_N; j++)
                nvcuda::wmma::load_matrix_sync(b_frag[j],
                    &sB_cur[(ks * B4_WMMA_K) * B4_BN
                             + (warp_col * B4_FRAG_N + j) * B4_WMMA_N], B4_BN);

            #pragma unroll
            for (int i = 0; i < B4_FRAG_M; i++)
                #pragma unroll
                for (int j = 0; j < B4_FRAG_N; j++)
                    nvcuda::wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
        }
    }

    cluster.sync();

    // 写回
    #pragma unroll
    for (int i = 0; i < B4_FRAG_M; i++) {
        #pragma unroll
        for (int j = 0; j < B4_FRAG_N; j++) {
            const int row = block_row + (warp_row * B4_FRAG_M + i) * B4_WMMA_M;
            const int col = block_col + (warp_col * B4_FRAG_N + j) * B4_WMMA_N;
            nvcuda::wmma::store_matrix_sync(C + (size_t)row * N + col, c_frag[i][j], N, nvcuda::wmma::mem_row_major);
        }
    }
}

// ────────────────────────────────────────────────────────────
// 描述符构造 + cluster 启动
//   1. 构造 TMA 描述符 (CUtensorMap): 告诉 TMA 引擎矩阵的基地址/维度/box 大小
//   2. 设置动态共享内存上限 (opt-in 到 100KB)
//   3. <<<>>> 启动 (cluster 形状由 __cluster_dims__ 编译期指定)
// ────────────────────────────────────────────────────────────

template <int CM, int CN, int MODE>
inline bool launch_b4(const __half* d_A, const __half* d_B, float* d_C,
                      int M, int N, int K)
{
    // 形状约束: K/N 对齐 8 (TMA box 要求), grid 能被 cluster 整除
    if ((K & 7) != 0 || (N & 7) != 0) return false;
    const int grid_x = (N + B4_BN - 1) / B4_BN;
    const int grid_y = (M + B4_BM - 1) / B4_BM;
    if (grid_x % CN != 0 || grid_y % CM != 0) return false;

    // ── 构造 TMA 描述符 ──
    //   A: 行主序 [M, K], box = [TILE_K, BM] (取一个 BM×TILE_K 的 tile)
    //   B: 行主序 [K, N], box = [BN, TILE_K] (取一个 TILE_K×BN 的 tile)
    CUtensorMap tmapA, tmapB;
    CUresult rs;

    cuuint64_t dimsA[2] = {(cuuint64_t)K, (cuuint64_t)M};
    cuuint64_t strA[1]  = {(cuuint64_t)K * sizeof(__half)};
    cuuint32_t boxA[2]  = {B4_TILE_K, B4_BM};
    cuuint32_t elemA[2] = {1, 1};
    rs = cuTensorMapEncodeTiled(&tmapA, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
                                const_cast<void*>(static_cast<const void*>(d_A)),
                                dimsA, strA, boxA, elemA,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_NONE,
                                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rs != CUDA_SUCCESS) {
        fprintf(stderr, "[B4] tmapA encode failed: CUresult=%d\n", (int)rs);
        std::exit(1);
    }

    cuuint64_t dimsB[2] = {(cuuint64_t)N, (cuuint64_t)K};
    cuuint64_t strB[1]  = {(cuuint64_t)N * sizeof(__half)};
    cuuint32_t boxB[2]  = {B4_BN, B4_TILE_K};
    cuuint32_t elemB[2] = {1, 1};
    rs = cuTensorMapEncodeTiled(&tmapB, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
                                const_cast<void*>(static_cast<const void*>(d_B)),
                                dimsB, strB, boxB, elemB,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_NONE,
                                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rs != CUDA_SUCCESS) {
        fprintf(stderr, "[B4] tmapB encode failed: CUresult=%d\n", (int)rs);
        std::exit(1);
    }

    // ── 设置动态共享内存上限 ──
    //   默认 48KB, opt-in 到 100KB (GB10 上限)
    static bool smem_configured = false;
    if (!smem_configured) {
        cudaError_t e = cudaFuncSetAttribute(
            gemm_b4_cluster<CM, CN, MODE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, B4_SMEM_SIZE);
        if (e != cudaSuccess) {
            fprintf(stderr, "[B4] cudaFuncSetAttribute failed: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        smem_configured = true;
    }

    // ── cluster launch ──
    //   __cluster_dims__(CN, CM, 1) 已编译进 kernel, <<<>>> 自动按 cluster 分组
    gemm_b4_cluster<CM, CN, MODE><<<dim3(grid_x, grid_y), B4_THREADS, B4_SMEM_SIZE>>>(
        tmapA, tmapB, d_C, M, N, K);

    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "[B4] cluster launch failed: %s\n", cudaGetErrorString(e));
        return false;
    }
    CUDA_CHECK_LAST_KERNEL();
    return true;
}

// B4a: cluster 2x2 + DSMEM 分发 A+B
inline bool launch_b4a_dsmem(const __half* d_A, const __half* d_B, float* d_C,
                             int M, int N, int K)
{
    return launch_b4<2, 2, B4_MODE_DSMEM>(d_A, d_B, d_C, M, N, K);
}

// B4b: cluster 2x2 + TMA 硬件多播
inline bool launch_b4b_tma_mc(const __half* d_A, const __half* d_B, float* d_C,
                              int M, int N, int K)
{
    return launch_b4<2, 2, B4_MODE_MC>(d_A, d_B, d_C, M, N, K);
}
