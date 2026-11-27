// ===========================================================================
// wgmma 参考实现 —— Hopper (sm_90a) 的 warp group MMA
// ===========================================================================
// 本文件不参与编译（Makefile 不包含），仅作为写法参考。
// sm_121 (GB10) 的 ptxas 会拒绝 wgmma 指令，只有 sm_90a (H100) 才能编译。
//
// 和 mma.sync (WMMA) 的核心区别：
//   mma.sync:  smem → ldmatrix → GPR → mma.sync → Tensor Core
//   wgmma:     smem → wgmma → Tensor Core   (A/B 不经过 GPR)
//
// 因为跳过了 ldmatrix，硬件直接从 smem 取数，smem 布局必须满足硬件要求：
//   - A 矩阵: 4×4 交错布局 (INTERLEAVE_4)
//   - B 矩阵: 普通行优先即可 (wgmma 对 B 的布局要求较松)
//
// 布局转换从读侧 (ldmatrix) 挪到了写侧 (TMA INTERLEAVE_4)：
//   mma.sync: smem 普通行优先, ldmatrix 在读取时转换
//   wgmma:    TMA 搬数时就排成 4×4 交错, wgmma 直接读, 不用转
//
// 本文件演示：
//   1. wgmma.mma_async 的 PTX 内联写法
//   2. 4×4 交错的 TMA 描述符构造 (INTERLEAVE_4 + elem={4,1})
//   3. warpgroup (128 线程) 协作模型
//   4. wgmma.fence + wgmma.commit_group + wgmma.wait_group 的同步
// ===========================================================================

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace sm90 {

// ---------------------------------------------------------------------------
//  常量
// ---------------------------------------------------------------------------
// wgmma 的 tile 形状: m64 x n64 x k16 (一条指令算 64×64×16)
//   - m=64: 一个 warpgroup (4 warp) 覆盖 64 行
//   - n=64: N 方向 64 列
//   - k=16: K 方向 16 (fp16 的最小 K 粒度)
//
// 对比 mma.sync 的 m16n8k16: wgmma 一条指令算的面积是 64×64 = 4096,
// mma.sync 是 16×8 = 128, 差 32 倍。但 wgmma 需要 128 线程 (warpgroup),
// mma.sync 只需 32 线程 (warp), 所以每线程的算力密度是 4 倍。

constexpr int TILE_M = 64;       // wgmma.mma 的 m 维
constexpr int TILE_N = 64;       // wgmma.mma 的 n 维
constexpr int TILE_K = 32;       // 每 k-tile 搬 32 个 K (2 次 wgmma, 每次 k=16)
constexpr int THREADS = 128;     // 一个 warpgroup = 4 warp = 128 线程
constexpr int STAGES = 2;        // 双缓冲

// A tile: 64×32 fp16 = 4096 字节
// B tile: 32×64 fp16 = 4096 字节
constexpr int A_BYTES = TILE_M * TILE_K * sizeof(__half);
constexpr int B_BYTES = TILE_K * TILE_N * sizeof(__half);
constexpr int SMEM_BYTES = STAGES * (A_BYTES + B_BYTES);

// ---------------------------------------------------------------------------
//  1. wgmma PTX 指令
// ---------------------------------------------------------------------------

// wgmma.mma_async: warpgroup 级指令, 128 线程协作
//
// 语法:
//   wgmma.mma_async.sync.aligned.m64nNk16.f32.f16.f16
//       {d0, d1, ...},               // 累加器 (f32, 在 GPR 里)
//       desc_a,                       // A 的 smem 描述符 (64 位)
//       desc_b,                       // B 的 smem 描述符 (64 位)
//       scale_d,                      // 是否累加 (1=累加, 0=覆盖)
//       {a0, a1, ...};               // A 的寄存器布局 (通常空, 因为从 smem 读)
//
// 关键: A/B 的操作数是 smem 描述符, 不是寄存器。
// 硬件按描述符直接从 smem 取数进 Tensor Core, 不经过 GPR。
// 只有累加器 d 在 GPR 里。

// 构造 smem 描述符 (64 位)
// 描述符编码了: smem 地址、leading dimension、stride、swizzle 模式
__device__ __forceinline__ uint64_t make_smem_desc(void const* ptr,
                                                    int ldm,        // leading dim (元素数)
                                                    int stride)     // stride (元素数)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    // 描述符格式 (简化):
    //   bits [0:13]   = smem 地址 (14 位, 按 16 字节对齐)
    //   bits [16:29]  = leading dimension
    //   bits [32:45]  = stride
    //   bits [62]     = swizzle 模式 (0=none, 1=128B)
    //   bits [63]     = 保留
    uint64_t desc = 0;
    desc |= static_cast<uint64_t>(addr >> 4);           // 地址 (16 字节对齐)
    desc |= static_cast<uint64_t>(ldm) << 16;
    desc |= static_cast<uint64_t>(stride) << 32;
    // swizzle = 0 (本例用 INTERLEAVE_4 做布局, 不用 swizzle)
    return desc;
}

// wgmma.mma_async: m64n64k16, f32 = f16 × f16
// 累加器: 64×64 = 4096 个 f32, 分到 128 线程, 每线程 32 个 f32 = 32 个寄存器
// 但 wgmma 的寄存器分配不是连续的, 用 "register block" 描述
__device__ __forceinline__ void wgmma_m64n64k16_f32_f16(
    float* d,               // 累加器数组 (32 个 float)
    uint64_t desc_a,        // A 的 smem 描述符
    uint64_t desc_b,        // B 的 smem 描述符
    int scale_d)            // 1=累加, 0=覆盖
{
    // PTX 语法 (简化, 实际寄存器列表更长):
    //   wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16
    //     {%0, %1, %2, %3, %4, %5, %6, %7, ...},  // d[0..31]
    //     %8,    // desc_a
    //     %9,    // desc_b
    //     %10;   // scale_d
    //
    // 注意: A/B 不在寄存器列表里 —— 它们是 smem 描述符, 硬件自己读 smem。
    // 只有累加器 d 在寄存器里。

    asm volatile(  // ⭐ warpgroup 单线程发射, 一条 m64n64k16 = 4096 次乘加
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, %34;\n"
        :: "f"(d[0]),  "f"(d[1]),  "f"(d[2]),  "f"(d[3]),
           "f"(d[4]),  "f"(d[5]),  "f"(d[6]),  "f"(d[7]),
           "f"(d[8]),  "f"(d[9]),  "f"(d[10]), "f"(d[11]),
           "f"(d[12]), "f"(d[13]), "f"(d[14]), "f"(d[15]),
           "f"(d[16]), "f"(d[17]), "f"(d[18]), "f"(d[19]),
           "f"(d[20]), "f"(d[21]), "f"(d[22]), "f"(d[23]),
           "f"(d[24]), "f"(d[25]), "f"(d[26]), "f"(d[27]),
           "f"(d[28]), "f"(d[29]), "f"(d[30]), "f"(d[31]),
           "l"(desc_a), "l"(desc_b), "r"(scale_d)  // ⭐ A/B 是 smem 描述符, 不经 GPR
        : "memory");
}

// wgmma.fence: 保证之前的 smem 写对 wgmma 可见
//   类似 mbarrier 的 fence.proxy.async, 但针对 wgmma 的读路径
__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");  // ⭐ smem 写对 wgmma 读可见
}

// wgmma.commit_group: 把之前的 wgmma 打包成一个 group
//   类似 cp.async 的 commit_group, 但粒度是 wgmma 指令
__device__ __forceinline__ void wgmma_commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");  // ⭐ 把 wgmma 打包成 group
}

// wgmma.wait_group: 等 group 完成
//   N=0 等所有 group, N=1 等到只剩 1 个, ...
__device__ __forceinline__ void wgmma_wait_group(int N) {
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");  // ⭐ N=0 等所有 group 完成
}

// ---------------------------------------------------------------------------
//  2. mbarrier 与 TMA (和 tcgen05 case 相同)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_addr(void const* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_addr(mbar)), "r"(count));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* mbar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_addr(mbar)), "r"(bytes));
}

__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = smem_addr(mbar);
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "LAB_WAIT_%=:\n\t"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
                 "@!p bra LAB_WAIT_%=;\n\t"
                 "}\n"
                 :: "r"(addr), "r"(phase) : "memory");
}

// 2D TMA
__device__ __forceinline__ void tma_load_2d(void const* tmap, void* dst,
                                            int32_t x0, int32_t y0, void const* mbar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global"
                 ".mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_addr(dst)), "l"(tmap),
                    "r"(x0), "r"(y0), "r"(smem_addr(mbar))
                 : "memory");
}

// ---------------------------------------------------------------------------
//  3. 主 kernel
// ---------------------------------------------------------------------------
// 和 tcgen05 的结构类似, 但关键区别:
//   - tcgen05: 累加器在 TMEM (Tensor Memory), 需要 tmem_alloc/dealloc
//   - wgmma:   累加器在 GPR, 不需要 TMEM, 但占 32 个寄存器/线程
//
// 执行模型:
//   - warp 0: producer, 发 TMA (和 tcgen05 一样)
//   - warp 0-3: consumer, 全 warpgroup 一起发 wgmma
//   不像 tcgen05 那样 producer/consumer 分 warp, wgmma 要 128 线程一起发,
//   所以 producer (TMA) 和 consumer (wgmma) 在同一个 warpgroup 里交替执行。

__global__ void __launch_bounds__(THREADS)
gemm_wgmma_kernel(CUtensorMap const tmap_a, CUtensorMap const tmap_b,
                  float* __restrict__ C, int M, int N, int K)
{
    extern __shared__ __align__(128) uint8_t smem_raw[];

    uint8_t*  sA  = smem_raw;                                    // STAGES × 4 KB
    uint8_t*  sB  = smem_raw + STAGES * A_BYTES;                 // STAGES × 4 KB
    uint64_t* mbf = reinterpret_cast<uint64_t*>(
                        smem_raw + SMEM_BYTES);                  // full[STAGES]

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_tiles = K / TILE_K;

    // 累加器: 每线程 32 个 float (64×64 / 128 线程 = 32)
    float d[32] = {0.f};

    // 初始化 mbarrier
    if (threadIdx.x == 0) {
        for (int s = 0; s < STAGES; ++s)
            mbar_init(&mbf[s], 1);       // count=1: 只等 TMA (wgmma 用 wait_group 同步)
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    // 预填第 0 个 tile
    if (threadIdx.x == 0) {
        mbar_expect_tx(&mbf[0], A_BYTES + B_BYTES);
        tma_load_2d(&tmap_a, sA, 0, blockIdx.y * TILE_M, &mbf[0]);
        tma_load_2d(&tmap_b, sB, blockIdx.x * TILE_N, 0, &mbf[0]);
    }

    uint32_t phase = 0;

    for (int k = 0; k < k_tiles; ++k) {
        int s = k % STAGES;

        // ── 等 TMA 数据到位 ──
        mbar_wait(&mbf[s], phase);
        phase ^= 1;

        // ── 补发下一个 tile ──
        if (k + 1 < k_tiles && threadIdx.x == 0) {
            int s_next = (k + 1) % STAGES;
            mbar_expect_tx(&mbf[s_next], A_BYTES + B_BYTES);
            tma_load_2d(&tmap_a, sA + s_next * A_BYTES, (k+1) * TILE_K,
                        blockIdx.y * TILE_M, &mbf[s_next]);
            tma_load_2d(&tmap_b, sB + s_next * B_BYTES, blockIdx.x * TILE_N,
                        (k+1) * TILE_K, &mbf[s_next]);
        }

        // ── wgmma 计算 ──
        // 一个 k-tile = 32 个 K, wgmma 每次 k=16, 所以 2 次
        for (int kk = 0; kk < 2; ++kk) {
            // 构造 smem 描述符
            // A: 64×32, 4×4 交错布局, leading dim = TILE_K (32)
            // B: 32×64, 普通行优先, leading dim = TILE_N (64)
            uint64_t desc_a = make_smem_desc(
                sA + s * A_BYTES + kk * 16 * TILE_M * sizeof(__half),  // 偏移到第 kk 个 16-K
                TILE_K, TILE_K);
            uint64_t desc_b = make_smem_desc(
                sB + s * B_BYTES + kk * 16 * TILE_N * sizeof(__half),
                TILE_N, TILE_N);

            // fence: 保证 TMA 写入的 smem 对 wgmma 可见
            wgmma_fence();

            // 发 wgmma: scale_d = (k > 0 || kk > 0) ? 1 : 0
            //   第一次覆盖, 之后累加
            wgmma_m64n64k16_f32_f16(d, desc_a, desc_b, (k > 0 || kk > 0) ? 1 : 0);
        }

        // 等 wgmma 完成 (在下一轮 mbar_wait 之前)
        wgmma_commit_group();
        wgmma_wait_group(0);
    }

    // ── 写回 C ──
    // 累加器 64×64 分布在 128 线程里, 每线程 32 个 float
    // 寄存器到全局内存的映射由 wgmma 的硬件布局决定
    const int row_base = blockIdx.y * TILE_M;
    const int col_base = blockIdx.x * TILE_N;

    // wgmma 的寄存器布局: 每 warp 负责 16 行, 每 lane 在行内有固定偏移
    // 这里用简化写法, 实际映射更复杂 (需要查 PTX 手册的 register layout)
    for (int i = 0; i < 32; ++i) {
        int r = row_base + warp * 16 + (i % 16);  // 简化
        int c = col_base + lane + (i / 16) * 32;  // 简化
        if (r < M && c < N)
            C[(size_t)r * N + c] = d[i];
    }
}

// ---------------------------------------------------------------------------
//  4. host 端: TMA 描述符 + 启动
// ---------------------------------------------------------------------------
// 关键区别: A 的描述符用 INTERLEAVE_4 + elem={4,1}
//   让 TMA 搬数时就重排成 4×4 交错布局, wgmma 直接读

static CUtensorMap make_map_a(void const* ptr, uint64_t M, uint64_t K) {
    CUtensorMap tmap{};
    // A: M×K, dim0=K (内层), dim1=M (外层)
    uint64_t dims[2]    = {K, M};
    uint64_t strides[1] = {K * sizeof(__half)};
    uint32_t box[2]     = {static_cast<uint32_t>(TILE_K),
                           static_cast<uint32_t>(TILE_M)};  // {32, 64}
    // elem={4,1}: 内层维每 4 个 fp16 打包成 1 个"大元素" (4×4 交错)
    uint32_t elem[2]    = {4, 1};
    CUresult r = cuTensorMapEncodeTiled(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
        const_cast<void*>(ptr), dims, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_4,           // ⭐ 4×4 交错 (wgmma 需要)
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        std::fprintf(stderr, "tmap_a encode failed: %d\n", static_cast<int>(r));
        std::exit(1);
    }
    return tmap;
}

// B: 普通行优先, 不需要交错
static CUtensorMap make_map_b(void const* ptr, uint64_t K, uint64_t N) {
    CUtensorMap tmap{};
    uint64_t dims[2]    = {N, K};
    uint64_t strides[1] = {N * sizeof(__half)};
    uint32_t box[2]     = {static_cast<uint32_t>(TILE_N),
                           static_cast<uint32_t>(TILE_K)};  // {64, 32}
    uint32_t elem[2]    = {1, 1};                            // 普通布局
    CUresult r = cuTensorMapEncodeTiled(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
        const_cast<void*>(ptr), dims, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE,       // B 不需要交错
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        std::fprintf(stderr, "tmap_b encode failed: %d\n", static_cast<int>(r));
        std::exit(1);
    }
    return tmap;
}

void gemm_sm90_launch(__half const* A, __half const* B, float* C, int M, int N, int K) {
    CUtensorMap tmap_a = make_map_a(A, M, K);
    CUtensorMap tmap_b = make_map_b(B, K, N);

    static bool configured = false;
    size_t smem = SMEM_BYTES + STAGES * sizeof(uint64_t) + 16;
    if (!configured) {
        cudaFuncSetAttribute(gemm_wgmma_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem));
        configured = true;
    }

    dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
    gemm_wgmma_kernel<<<grid, THREADS, smem>>>(tmap_a, tmap_b, C, M, N, K);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        std::fprintf(stderr, "launch error: %s\n", cudaGetErrorString(e));
}

}  // namespace sm90

// ---------------------------------------------------------------------------
//  5. 冒烟测试
// ---------------------------------------------------------------------------
int main() {
    cudaFree(0);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("device: %s  (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    if (prop.major != 9 || prop.minor != 0) {
        std::printf("[SKIP] 本机不支持 wgmma (需要 sm_90a / H100)。\n"
                    "       本文件的价值是写法参考, 不是本机可运行的程序。\n"
                    "       wgmma 的核心变化:\n"
                    "         1. A/B 从 smem 直接读, 不经过 GPR\n"
                    "         2. smem 布局要求 4×4 交错 (TMA INTERLEAVE_4)\n"
                    "         3. 128 线程 (warpgroup) 协作发射\n"
                    "         4. 用 wgmma.fence/commit_group/wait_group 同步\n");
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

    sm90::gemm_sm90_launch(dA, dB, dC, M, N, K);
    cudaError_t e = cudaDeviceSynchronize();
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
