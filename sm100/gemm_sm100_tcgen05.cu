// ============================================================================
//  gemm_sm100_tcgen05.cu
//
//  SM100（B200/B300, sm_100a）参考实现：
//      CTA pair（cta_group::2，2-SM MMA）+ 操作数互补切分 + TMEM 累加器。
//
//  这不是本仓库跑分体系里的一档。GB10 是 sm_121，既编不出 sm_100a 的指令，
//  也加载不了 sm_100a 的 cubin。本文件只回答一个问题：
//  "换到 SM100，用 2-SM MMA 的原生写法，主循环该长什么样"。
//
//  与仓库里 V13（sm_121 上的手写终点）的差异：
//      V13  : ldmatrix → 寄存器 → 每 warp 发 mma.sync → 累加器在寄存器 → 写 C
//      本文件: TMA 写 smem → pair 内单线程发 tcgen05.mma（描述符直接取 smem）
//              → 累加器在 TMEM → tcgen05.ld 读回 → 写 C
//
//  2-SM MMA（cta_group::2）的操作数切分 —— 关键：
//      一个 pair（rank 偶 + rank 奇）合起来算 256×256×64 的 MMA，但两个 CTA
//      各提供一半操作数、各持一半累加器（NVIDIA tilus 文档原话：
//      "each CTA provides half the operands and holds half the accumulator"）：
//        A = [a0; a1]  沿 M 切：CTA0 给 A[0:128,:]，CTA1 给 A[128:256,:]
//        B = [b0, b1]  沿 N 切：CTA0 给 B[:,0:128]，CTA1 给 B[:,128:256]
//        D = [d0; d1]  沿 M 切：每个 CTA 的 TMEM 存自己 128 行 × 完整 256 列
//      MMA 硬件自动从 pair 另一侧取互补半块 —— 这就是"直接读 pair 的 smem"。
//      因此不需要 SM90 的 multicast 把同一份 B 写两份：本写法里 B 的左右两半
//      本来就不同，multicast 在这里语义上就是错的。
//
//  编译（需要 sm_100a 的卡与 CUDA >= 12.8）：
//      nvcc -gencode arch=compute_100a,code=sm_100a -O3 -lcuda \
//           gemm_sm100_tcgen05.cu -o gemm_sm100
//
//  声明：本文件在本机无法验证运行。PTX 按 CUDA 12.8 / PTX ISA 8.7 书写；
//        描述符位域以 CUTLASS 的 UMMA::SmemDescriptor / InstrDescriptor 为准。
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace sm100 {

// ---------------------------------------------------------------------------
//  0. 规模与 tile
// ---------------------------------------------------------------------------
constexpr int MMA_TILE_M = 256;      // 2-SM MMA 的 M（pair 合计）
constexpr int PER_CTA_M  = 128;      // 每个 CTA 的 A 半块行数（沿 M 切）
constexpr int MMA_TILE_N = 256;      // 2-SM MMA 的 N（pair 合计）
constexpr int PER_CTA_N  = 128;      // 每个 CTA 的 B 半块列数（沿 N 切）
constexpr int TILE_K     = 64;
constexpr int STAGES     = 4;        // (16 + 16) KB/级 → 128 KB，落在 B200 的 227 KB 内
constexpr int CLUSTER_X  = 2;        // cluster 第一维必须是 2 的倍数（2-SM MMA 约束）

constexpr int A_BYTES = PER_CTA_M * TILE_K * 2;   // 16 KB，本 CTA 的 A 半块
constexpr int B_BYTES = TILE_K * PER_CTA_N * 2;   // 16 KB，本 CTA 的 B 半块（不是完整 B）
constexpr int SMEM_BYTES = STAGES * (A_BYTES + B_BYTES);

constexpr int TMEM_COLS = MMA_TILE_N;             // 每 CTA 存完整 N 列（128 行 × 256 列）
constexpr int NUM_WARPS = 4;                      // 1 producer + 1 mma + 2 epilogue helper
constexpr int THREADS = NUM_WARPS * 32;

// ---------------------------------------------------------------------------
//  1. tcgen05 的 PTX 封装（全部 cta_group::2）
// ---------------------------------------------------------------------------

// elect.sync：从活跃线程里选一个，返回本 lane 是否被选中 ⭐
// tcgen05 是"单线程发射"——一条指令代表整个 CTA（或 pair），
// 用 elect 从 warp 里挑出一个线程来发，其他线程跳过。
__device__ __forceinline__ bool elect_one_sync() {
    uint32_t pred = 0;
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "elect.sync _|p, 0xffffffff;\n\t"
                 "selp.b32 %0, 1, 0, p;\n\t"
                 "}\n"
                 : "+r"(pred));
    return pred != 0;
}

// 取 CTA 在 cluster 内的逻辑编号（0 或 1），不是物理 SM ID ⭐
// clusterDim={2,1,1} → 一个 cluster 两个 CTA，硬件把它们放到同一 TPC 的两个 SM；
// 但 rank 只是"cluster 内第几个 CTA"，物理 SM 编号要用 %%smid 读。
// pair 的定义就是 rank 最低位不同的两个 CTA，偶数是 leader、奇数是 follower。
__device__ __forceinline__ uint32_t cluster_ctarank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

// 分配 TMEM：warp 级 .sync.aligned 指令，必须在整个 warp 里执行。
// 结果写到 smem 再广播给全 block（只有 lane 0 的寄存器值有意义）。
__device__ __forceinline__ uint32_t tmem_alloc(uint32_t ncols, uint32_t* scratch) {
    if (elect_one_sync()) {
        uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(scratch));
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(addr), "r"(ncols) : "memory");  // ⭐ pair 两个 CTA 各有 TMEM
    }
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
    __syncwarp();
    return *scratch;
}

__device__ __forceinline__ void tmem_dealloc(uint32_t taddr, uint32_t ncols) {
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"
                 :: "r"(taddr), "r"(ncols) : "memory");  // ⭐ 用同样的 group 释放
}

// TMEM 与线程同步之间的可见性栅栏
__device__ __forceinline__ void tmem_fence_before() {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tmem_fence_after() {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

// smem 矩阵描述符（64 bit），字段与 CUTLASS UMMA::SmemDescriptor 一致：
//   bits  0-13  起始地址 >> 4
//   bits 16-29  leading byte offset >> 4
//   bits 32-45  stride  byte offset >> 4
//   bits 46-47  version（SM100 的 f16 A/B 取 1）
//   bits 56-63  layout type（0 = K-major，无 swizzle）
__device__ __forceinline__ uint64_t make_smem_desc(void const* ptr, int leading, int stride) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint64_t d = 0;
    d |= static_cast<uint64_t>((addr >> 4) & 0x3FFF);
    d |= static_cast<uint64_t>((leading >> 4) & 0x3FFF) << 16;
    d |= static_cast<uint64_t>((stride >> 4) & 0x3FFF) << 32;
    d |= static_cast<uint64_t>(1) << 46;
    return d;
}

// tcgen05.mma 的指令描述符（f16 输入 → f32 累加），字段与 CUTLASS InstrDescriptor 一致：
//   bits  4-5  D type（1 = f32）  bits 7-9 A type（0 = f16）  bits 10-12 B type
__device__ __forceinline__ uint32_t make_idesc_f16(int M, int N) {
    uint32_t d = 0;
    d |= (1u << 4);                                   // D = f32
    d |= (static_cast<uint32_t>(N >> 3) & 0x3F) << 17;
    d |= (static_cast<uint32_t>(M >> 4) & 0x1F) << 24;
    return d;
}

// 一条 2-SM MMA：pair 的 TMEM += A(smem) × B(smem)。acc=false 时覆盖（第一步 K 用）。
// 由 pair 内 elect 出的那一个线程发射；两个 CTA 各传自己的半块描述符，
// 硬件自动取对侧 CTA 的互补半块拼成完整 A/B —— 不需要 multicast。
// M 传整个 pair 的 MMA_TILE_M（256），不是单 CTA 的 128。
__device__ __forceinline__ void mma_f16(uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc,
                                        uint32_t idesc, bool acc) {
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
                 "}\n"
                 :: "r"(d_tmem), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(acc ? 1 : 0));  // ⭐ pair 内一条指令, 硬件取对侧半块
}

// MMA 完成通知：投递到 cluster 可见的 mbarrier ⭐
// 异步三件套：tcgen05.mma（发射, 立即返回）→ tcgen05.commit（登记完成点）
// → mbarrier try_wait（稍后等）。拆成三条指令是为了让发射线程能连续灌 MMA，
// 不必每条都等算完；对比 mma.sync 是同步的, 读到累加器时自动阻塞。
__device__ __forceinline__ void mma_commit(void const* mbar) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(addr) : "memory");  // ⭐ 只有 commit 用 cluster 作用域
}

// 从 TMEM 读回 32 行 × 32 列（32x32b shape，.x32 = 每 lane 32 个 b32）
__device__ __forceinline__ void tmem_ld_32x32b_x32(uint32_t taddr, float (&out)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                 : "=f"(out[0]),  "=f"(out[1]),  "=f"(out[2]),  "=f"(out[3]),
                   "=f"(out[4]),  "=f"(out[5]),  "=f"(out[6]),  "=f"(out[7]),
                   "=f"(out[8]),  "=f"(out[9]),  "=f"(out[10]), "=f"(out[11]),
                   "=f"(out[12]), "=f"(out[13]), "=f"(out[14]), "=f"(out[15]),
                   "=f"(out[16]), "=f"(out[17]), "=f"(out[18]), "=f"(out[19]),
                   "=f"(out[20]), "=f"(out[21]), "=f"(out[22]), "=f"(out[23]),
                   "=f"(out[24]), "=f"(out[25]), "=f"(out[26]), "=f"(out[27]),
                   "=f"(out[28]), "=f"(out[29]), "=f"(out[30]), "=f"(out[31])
                 : "r"(taddr));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

// ---------------------------------------------------------------------------
//  2. mbarrier 与 TMA
//  mbarrier 是每个 CTA 自己的（init / expect_tx / try_wait 用 shared::cta）；
//  只有 tcgen05.commit 用 shared::cluster 投递到 pair 可见的完成点。
//  每个 CTA 只用普通 TMA 加载自己的 A/B 半块，没有 multicast / 跨 CTA arrive。
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count));
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* mbar, uint32_t bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(addr), "r"(bytes));
}

// 相位等待：phase 在 0/1 之间翻转，由调用方按 (k / STAGES) & 1 维护
__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "LAB_WAIT_%=:\n\t"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
                 "@!p bra LAB_WAIT_%=;\n\t"
                 "}\n"
                 :: "r"(addr), "r"(phase) : "memory");
}

// 2D TMA（普通）：把全局 tile [x0, x0+W) × [y0, y0+H) 搬进本 CTA 的 smem。
// A 用本 CTA 的 M 行起点，B 用本 CTA 的 N 列起点 —— 各搬互补半块。
__device__ __forceinline__ void tma_load_2d(void const* tmap, void* dst,
                                            int32_t x0, int32_t y0, void const* mbar) {
    uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    uint32_t m = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global"
                 ".mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(d), "l"(tmap), "r"(x0), "r"(y0), "r"(m) : "memory");
}

// ---------------------------------------------------------------------------
//  3. 主 kernel
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(THREADS)
gemm_tcgen05_kernel(CUtensorMap const tmap_a, CUtensorMap const tmap_b,
                    float* __restrict__ C, int M, int N, int K) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];

    uint8_t*  sA   = smem_raw;                                  // STAGES × 16 KB
    uint8_t*  sB   = smem_raw + STAGES * A_BYTES;               // STAGES × 16 KB
    uint64_t* mbf  = reinterpret_cast<uint64_t*>(smem_raw + SMEM_BYTES);  // full[STAGES]
    uint64_t* mbm  = mbf + STAGES;                               // mma done[STAGES]
    uint64_t* mbd  = mbm + STAGES;                               // 全部完成
    uint32_t* tscr = reinterpret_cast<uint32_t*>(mbd + 1);       // TMEM 基址中转

    const int warp = threadIdx.x >> 5;
    const uint32_t rank = cluster_ctarank();
    const bool leader = (rank & 1u) == 0;           // ⭐ pair 内偶数 rank 发 MMA
    const int k_tiles = K / TILE_K;
    const uint64_t idesc = make_idesc_f16(MMA_TILE_M, MMA_TILE_N);

    // 互补切分：A 沿 M 折半、B 沿 N 折半 ⭐
    const int cta_m0 = blockIdx.x * PER_CTA_M;       // 本 CTA 的 A 行起点（rank 偶=上半, 奇=下半）
    const int pair_n0 = blockIdx.y * MMA_TILE_N;     // pair 共同负责的 N 列起点
    const int cta_n0 = pair_n0 + (rank & 1u) * PER_CTA_N;  // ⭐ 本 CTA 的 B 半块列起点

    if (threadIdx.x == 0) {
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(&mbf[s], 1);
            mbar_init(&mbm[s], 1);
        }
        mbar_init(mbd, 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    // TMEM 分配：warp 级指令，只由 warp 0 执行一次，结果经 smem 广播
    if (warp == 0) tmem_alloc(TMEM_COLS, tscr);
    __syncthreads();
    const uint32_t tmem = *tscr;

    if (warp == 0) {
        // ---- producer：单线程发 TMA，4 级环形缓冲 ----
        bool elected = elect_one_sync();
        if (elected) {
            for (int k = 0; k < k_tiles; ++k) {
                int s = k % STAGES;
                if (k >= STAGES) mbar_wait(&mbm[s], ((k / STAGES) - 1) & 1);
                mbar_expect_tx(&mbf[s], A_BYTES + B_BYTES);
                // ⭐ A: 本 CTA 的 128 行；B: 本 CTA 的 128 列，互补半块
                //    两个 CTA 地址不同 → 普通 TMA，没有 multicast ⭐
                tma_load_2d(&tmap_a, sA + s * A_BYTES, k * TILE_K, cta_m0, &mbf[s]);
                tma_load_2d(&tmap_b, sB + s * B_BYTES, k * TILE_K, cta_n0, &mbf[s]);
            }
        }
    } else if (warp == 1) {
        // ---- mma warp：单线程发射 + 异步完成 ----
        // elect 选 1 个线程，leader 再收窄到 pair 内偶数 rank → 整个 pair 只有 1 个线程发 MMA ⭐
        bool elected = elect_one_sync();
        for (int k = 0; k < k_tiles; ++k) {
            int s = k % STAGES;
            mbar_wait(&mbf[s], (k / STAGES) & 1);    // 本 CTA 的半块数据到位
            if (leader && elected) {                 // ⭐ 整个 pair 唯一的发射者
                // descriptor 只指向本地半块；硬件自动从 pair 对侧取互补半块 ⭐
                uint64_t a = make_smem_desc(sA + s * A_BYTES, TILE_K * 2, TILE_K * 2 * 8);
                uint64_t b = make_smem_desc(sB + s * B_BYTES, PER_CTA_N * 2, PER_CTA_N * 2 * 8);
                // ⭐ 异步发射: 发完立即返回, 这里没有 wait, 直接进下一轮 k
                mma_f16(tmem, a, b, idesc, k != 0);  // k==0 覆盖, 之后累加
            }
            // commit 只 arrive 本 CTA 的 mbarrier；两个 CTA 都要做，
            // 否则奇数 rank CTA 的 producer 等 mbm[s] 会死锁。
            if (elected) mma_commit(&mbm[s]);
        }
        if (elected) mma_commit(mbd);
    }

    // ---- epilogue：每个 CTA 从自己的 TMEM 读回 128 行 × 完整 256 列写 C ----
    mbar_wait(mbd, 0);
    tmem_fence_after();

    const int row = warp * 32 + (threadIdx.x & 31);            // 本 lane 负责的输出行（0..127）
    const int grow = cta_m0 + row;
    for (int c = 0; c < TMEM_COLS; c += 32) {
        float r[32];
        // TMEM 地址：bits 31-16 = lane，bits 15-0 = 列偏移
        tmem_ld_32x32b_x32(tmem + (static_cast<uint32_t>(row) << 16) + c, r);
        for (int j = 0; j < 32; ++j) {
            // 融合落点：bias / relu 直接在这里做，省掉一次 C 的往返
            C[static_cast<size_t>(grow) * N + pair_n0 + c + j] = r[j];
        }
    }

    __syncthreads();
    if (warp == 0) tmem_dealloc(tmem, TMEM_COLS);
}

// ---------------------------------------------------------------------------
//  4. host 端：TMA 描述符 + cluster launch
// ---------------------------------------------------------------------------
static CUtensorMap make_map_2d(void const* ptr, uint64_t x, uint64_t y,
                               uint64_t stride_bytes, uint32_t box_x, uint32_t box_y) {
    CUtensorMap tmap{};
    uint64_t dims[2]   = {x, y};              // dim0 是最快变化维
    uint64_t strides[1] = {stride_bytes};
    uint32_t box[2]    = {box_x, box_y};
    uint32_t elem[2]   = {1, 1};
    CUresult r = cuTensorMapEncodeTiled(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<void*>(ptr),
        dims, strides, box, elem,
        // 128B swizzle 要求 box 的内层维度 ≤ 64 个 fp16（128 字节）：
        // A 的 box 是 (TILE_K=64, PER_CTA_M=128)，正好 128 字节；
        // B 的 box 内层 128 个 fp16 = 256 字节，用 swizzle 会被判非法 → NONE。
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        std::fprintf(stderr, "cuTensorMapEncodeTiled failed: %d\n", static_cast<int>(r));
        std::exit(1);
    }
    return tmap;
}

// A: M×K（dim0 = K），B: K×N（dim0 = N），C: M×N fp32
void gemm_sm100_launch(__half const* A, __half const* B, float* C, int M, int N, int K) {
    CUtensorMap tmap_a = make_map_2d(A, K, M, K * 2, TILE_K, PER_CTA_M);
    CUtensorMap tmap_b = make_map_2d(B, N, K, N * 2, PER_CTA_N, TILE_K);

    static bool configured = false;
    size_t smem = SMEM_BYTES + (2 * STAGES + 1) * sizeof(uint64_t) + 16;
    if (!configured) {
        cudaFuncSetAttribute(gemm_tcgen05_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem));
        configured = true;
    }

    // grid.x 沿 M（每 CTA 128 行），cluster 第一维为 2 → pair 合计 256 行
    // grid.y 沿 N（每 pair 256 列，pair 内两个 CTA 各占 128 列）
    dim3 grid((M + PER_CTA_M - 1) / PER_CTA_M, (N + MMA_TILE_N - 1) / MMA_TILE_N);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim  = grid;
    cfg.blockDim = dim3(THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream   = nullptr;
    // 2-SM MMA 必须用 cluster 配对；第一维 = 2（CUTLASS 要求为 2 的倍数）
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {CLUSTER_X, 1, 1};   // ⭐ 第一维=2, 2-SM MMA 必须配成 pair
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    void* args[] = {const_cast<CUtensorMap*>(&tmap_a), const_cast<CUtensorMap*>(&tmap_b),
                    &C, &M, &N, &K};
    cudaError_t e = cudaLaunchKernelExC(&cfg, reinterpret_cast<void*>(gemm_tcgen05_kernel), args);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "launch failed: %s\n", cudaGetErrorString(e));
    }
}

}  // namespace sm100

// ---------------------------------------------------------------------------
//  5. 冒烟测试：正确性只看抽样，重点是把 launch 错误当场暴露出来
// ---------------------------------------------------------------------------
int main() {
    cudaFree(0);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("device: %s  (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    if (prop.major != 10) {
        std::printf("[SKIP] 本机没有 tcgen05 / TMEM，冒烟测试需要 SM100（B200/B300）。\n"
                    "       本文件的价值是写法参考，不是本机可运行的程序。\n");
        return 0;
    }

    const int M = 512, N = 512, K = 512;

    __half *dA, *dB;
    float* dC;
    cudaMalloc(&dA, sizeof(__half) * M * K);
    cudaMalloc(&dB, sizeof(__half) * K * N);
    cudaMalloc(&dC, sizeof(float) * M * N);

    __half* hA = new __half[M * K];
    __half* hB = new __half[K * N];
    for (int i = 0; i < M * K; ++i) hA[i] = __float2half((i % 7) * 0.125f);
    for (int i = 0; i < K * N; ++i) hB[i] = __float2half((i % 5) * 0.25f);

    cudaMemcpy(dA, hA, sizeof(__half) * M * K, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, sizeof(__half) * K * N, cudaMemcpyHostToDevice);
    cudaMemset(dC, 0, sizeof(float) * M * N);

    sm100::gemm_sm100_launch(dA, dB, dC, M, N, K);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "launch error: %s\n", cudaGetErrorString(e));
        return 1;
    }
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "exec error: %s\n", cudaGetErrorString(e));
        return 1;
    }

    float* hC = new float[M * N];
    cudaMemcpy(hC, dC, sizeof(float) * M * N, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            float ref = 0.f;
            for (int k = 0; k < K; ++k)
                ref += __half2float(hA[r * K + k]) * __half2float(hB[k * N + c]);
            float got = hC[r * N + c];
            if (std::abs(got - ref) > 0.5f) {
                std::printf("MISMATCH (%d,%d): got %.3f ref %.3f\n", r, c, got, ref);
                ++bad;
            }
        }
    }
    std::printf("%s  C[0][0] = %.3f\n", bad == 0 ? "[OK]" : "[FAIL]", hC[0]);
    return bad == 0 ? 0 : 1;
}
