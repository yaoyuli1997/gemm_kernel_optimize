// GEMM Kernel Optimization Benchmark
// 用法: ./gemm_benchmark [M] [N] [K] [warmup] [repeats]
// 默认: M=N=K=4096, warmup=2, repeats=20 (取所有重复中的最小耗时)
// fp16 输入 -> fp32 累加 -> fp32 输出 (全仓库统一)

#include <cstdlib>

#include "gemm_utils.cuh"

// ---- 主线: 一级一级往上爬 (V1 -> V13) ----
#include "gemm_v1_naive.cuh"
#include "gemm_v2_smem_tiling.cuh"
#include "gemm_v3_1d_thread_tiling.cuh"
#include "gemm_v4_2d_thread_tiling.cuh"
#include "gemm_v5_coalescing.cuh"
#include "gemm_v6_vectorized.cuh"
#include "gemm_v7_wmma.cuh"
#include "gemm_v8_wmma_optimized.cuh"
#include "gemm_v9_warp_specialized.cuh"
#include "gemm_v10_large_tile.cuh"
#include "gemm_v11_cublas.cuh"
#ifdef HAVE_CUTLASS
#include "gemm_v12_cutlass.cuh"
#endif
#include "gemm_v13_peak.cuh"

// ---- 工程专题: B1 软件流水线 / B2 工作分配 / B3 算子融合 / B4 block group ----
#include "gemm_b1a_pipe_triple.cuh"   // 三级缓冲 (cp.async + commit-group)
#include "gemm_b1b_pipe_tma.cuh"      // TMA + mbarrier (双缓冲, V8 的机制升级)
#include "gemm_b2a_work_split_k.cuh"
#include "gemm_b2b_work_stream_k.cuh"
#include "gemm_b2c_clc.cuh"
#include "gemm_b3a_fused_epilogue.cuh"
#include "gemm_b4_cluster.cuh"

#include <vector>
#include <cstring>
#include <string>
#include <functional>
#include <algorithm>

// 只对前 VERIFY_ROWS 行做 CPU 参考验证 (大矩阵下完整参考不可行)
static constexpr int VERIFY_ROWS = 256;

// ---- Benchmark Helper ----
struct BenchmarkResult {
    std::string name;
    std::string optimization;
    double time_ms;
    double gflops;
    bool correct;
};

// 通用 benchmark 模板: warmup + timed runs, 取最小值 (最快的那次最接近真实性能)
template <typename LaunchFn>
double benchmark_kernel(LaunchFn launch, int warmup, int repeats) {
    CudaTimer timer;
    // Warmup
    for (int i = 0; i < warmup; i++) {
        launch();
    }
    // cudaDeviceSynchronize: 阻塞 CPU 直到 GPU 上所有 stream 的所有任务完成
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed runs (每次单独计时, 取最小)
    double best_ms = 1e30;
    for (int i = 0; i < repeats; i++) {
        timer.start();
        launch();
        timer.stop();
        double ms = timer.elapsed_ms();
        if (ms < best_ms) best_ms = ms;
    }
    return best_ms;
}

// ---- 报告排序: stable_sort 把同族 case 归到一块 (V* -> B1* -> B2* -> ...) ----
static int result_family(const std::string& n) {
    if (!n.empty() && n[0] == 'V') return 0;
    if (n.size() >= 2 && n[0] == 'B' && n[1] >= '0' && n[1] <= '9') return n[1] - '0';
    return 9;
}

static int result_number(const std::string& n) {
    int v = 0;
    size_t i = 0;
    while (i < n.size() && (n[i] < '0' || n[i] > '9')) i++;
    while (i < n.size() && n[i] >= '0' && n[i] <= '9') { v = v * 10 + (n[i] - '0'); i++; }
    return v;
}

// ---- 占用率对照表: B1 两档几何相同, 差别只在 SMEM -> Blk/SM ----
//   B1a 三级缓冲   56832 B  -> 每 SM 1 个 block
//   B1b TMA+mbar   32784 B  -> 每 SM 2 个 block
struct OccupancyEntry {
    const char*  name;
    const void*  func;
    int          threads;
    int          dyn_smem;
};

static void print_occupancy_table() {
    cudaDeviceProp prop;
    // cudaGetDeviceProperties: 查询设备硬件属性 (SM 数、smem、寄存器等)
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int smem_per_sm = (int)prop.sharedMemPerMultiprocessor;

    const OccupancyEntry entries[] = {
        {"B1a 3-stage",     (const void*)gemm_b1a_triple,     B1A_THREADS, B1A_SMEM_BYTES},
        {"B1b TMA+mbar",    (const void*)gemm_b1b_tma,        B1B_THREADS, B1B_SMEM_SIZE},
        {"B4a DSMEM 2x2",   (const void*)gemm_b4_cluster<2, 2, B4_MODE_DSMEM>, B4_THREADS, B4_SMEM_SIZE},
    };

    printf("------------------------------------------------------------\n");
    printf("  SMEM / occupancy 对照 (per-SM SMEM = %d B = %.0f KB, opt-in 上限 %.0f KB)\n",
           smem_per_sm, smem_per_sm / 1024.0, prop.sharedMemPerBlockOptin / 1024.0);
    printf("------------------------------------------------------------\n");
    printf("%-18s %10s %10s %10s %6s %8s %6s\n",
           "Kernel", "Static(B)", "Dyn(B)", "Total(KB)", "Regs", "Blk/SM", "Block");
    for (const auto& e : entries) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, e.func) != cudaSuccess) continue;
        // 与 launcher 一致: 先把 opt-in 上限抬到需求值, 否则超过 48 KB 的请求会被
        // occupancy 查询当成不可满足, 直接返回 0 个 block。
        if (e.dyn_smem > 0)
            // cudaFuncSetAttribute: 设置 kernel 属性 (这里抬高每 block 动态 smem 上限)
            cudaFuncSetAttribute(e.func, cudaFuncAttributeMaxDynamicSharedMemorySize, e.dyn_smem);
        int blocks = 0;
        // cudaOccupancyMaxActiveBlocksPerMultiprocessor: 查询 kernel 在每 SM 上
        //   最多同时驻留几个 block (由寄存器/smem 用量决定)
        cudaError_t oe = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, e.func, e.threads, e.dyn_smem);
        int total = (int)attr.sharedSizeBytes + e.dyn_smem;
        printf("%-18s %10d %10d %10.1f %6d %8d %6d%s\n",
               e.name, (int)attr.sharedSizeBytes, e.dyn_smem, total / 1024.0,
               attr.numRegs, blocks, e.threads,
               oe == cudaSuccess ? "" : " <err>");
    }
    printf("  Blk/SM 由 cudaOccupancyMaxActiveBlocksPerMultiprocessor 实测: TOTAL x Blk/SM <= %d B\n",
           smem_per_sm);
    printf("  -> B1a 三级缓冲因 padding 撑到 55.5 KB, 每 SM 只塞得下 1 个 block;\n");
    printf("     B1b 的 TMA 不需要 padding, 双缓冲只要 32 KB, 保住 2 个 block。\n\n");
}

// ---- B2 网格饿肚子形状 (512x512x8192, 16 tiles vs 48 SMs) ----
// 工作集 13 MB 装得进 L2, 隔离的是调度/负载均衡, 不是 DRAM 带宽
static void run_grid_starved_b2(const __half* d_A, const __half* d_B, float* d_C,
                                const std::vector<__half>& h_A_h,
                                const std::vector<__half>& h_B_h,
                                size_t cap_C,
                                int warmup, int repeats)
{
    const int Ms = 512, Ns = 512, Ks = 8192;
    const int vr = std::min(Ms, VERIFY_ROWS);
    const int tiles = ((Ms + 127) / 128) * ((Ns + 127) / 128);

    // 这一节是把现有 device/host 缓冲按新形状"重新解读", 所以必须先确认装得下:
    //   A 需 Ms*Ks 个 half (行主序, 步长 Ks), B 需 Ks*Ns 个, C 需 Ms*Ns 个 float。
    // 主形状比 512x8192 小的时候 (例如 1024^3 的 A/B 只有 1M 个 half) 直接跳过,
    // 否则就会越界读 host 内存。
    const size_t need_ab = (size_t)Ms * Ks;
    const size_t need_c  = (size_t)Ms * Ns;
    if (h_A_h.size() < need_ab || h_B_h.size() < need_ab || cap_C < need_c) {
        printf("------------------------------------------------------------\n");
        printf("  B2 补充: SKIPPED —— 需要 A/B 各 %zu 个 half、C %zu 个 float,\n"
               "           当前 A/B %zu 个 half、C %zu 个 float。\n"
               "           请用 M,K >= 512x8192 且 M*N >= 512*512 的形状 (如 4096^3) 运行。\n\n",
               need_ab, need_c, h_A_h.size(), cap_C);
        return;
    }

    // CPU 参考: 同一块 host 内存按新形状重新解读即可 (A 需 Ms*Ks, B 需 Ks*Ns)
    std::vector<float> ref((size_t)vr * Ns);
    cpu_gemm_f16(h_A_h.data(), h_B_h.data(), ref.data(), vr, Ns, Ks);

    struct Row {
        std::string name;
        std::string note;
        std::function<void()> run;
    };
    const std::vector<Row> rows = {
        {"B1a 3-stage",       "reference @ this shape",
            [&]{ launch_b1a_triple(d_A, d_B, d_C, Ms, Ns, Ks); }},
        {"B2a split-K x4",    "K split 4-way + reduce",
            [&]{ launch_b2a_split_k(d_A, d_B, d_C, Ms, Ns, Ks, 4); }},
        {"B2b stream-K",      "work units + atomic reduce",
            [&]{ launch_b2b_stream_k(d_A, d_B, d_C, Ms, Ns, Ks); }},
        {"B2c CLC",           "hardware work stealing",
            [&]{ launch_b2c_clc(d_A, d_B, d_C, Ms, Ns, Ks); }},
    };

    printf("------------------------------------------------------------\n");
    printf("  B2 补充: 网格饿肚子的形状  %dx%dx%d  (%d 个 tile vs 48 个 SM)\n",
           Ms, Ns, Ks, tiles);
    printf("------------------------------------------------------------\n");
    printf("%-20s %-30s %10s %10s %10s %8s\n",
           "Kernel", "Optimization", "Time(ms)", "GFLOPS", "vs B1a", "Correct");

    std::vector<float> h_C_s((size_t)vr * Ns);
    double base_gf = 0.0;
    for (const auto& r : rows) {
        double ms = benchmark_kernel(r.run, warmup, repeats);
        // cudaMemcpy: 在 host/device 间拷贝数据 (cudaMemcpyDeviceToHost = GPU→CPU, 同步)
        CUDA_CHECK(cudaMemcpy(h_C_s.data(), d_C, (size_t)vr * Ns * sizeof(float),
                              cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_s.data(), ref.data(), vr, Ns);
        double gf = calculate_gflops(Ms, Ns, Ks, ms);
        if (base_gf == 0.0) base_gf = gf;
        printf("%-20s %-30s %10.3f %10.1f %9.2fx %8s\n",
               r.name.c_str(), r.note.c_str(), ms, gf, gf / base_gf, ok ? "YES" : "NO");
    }
    printf("  -> tile 数只有 SM 数的 1/3 时, 静态划分的三种做法都会被拖住;\n");
    printf("     只有真正按 work unit 静态切分的 Stream-K 把 16 个 tile 摊平到 48 个 SM 上。\n\n");
}

    // ---- Main ----
int main(int argc, char** argv) {
    int M = 4096, N = 4096, K = 4096;
    int warmup = 2;
    int repeats = 20;

    if (argc >= 4) {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
        K = atoi(argv[3]);
    }
    if (argc >= 5) warmup = atoi(argv[4]);
    if (argc >= 6) repeats = atoi(argv[5]);

    printf("============================================================\n");
    printf("  GEMM Kernel Optimization Benchmark\n");
    printf("  Matrix: A[%d x %d] x B[%d x %d] = C[%d x %d]\n", M, K, K, N, M, N);
    printf("  Warmup: %d, Repeats: %d\n", warmup, repeats);
    printf("============================================================\n\n");

    print_device_info();
    print_occupancy_table();

    // ---- 1. Allocate and Initialize Matrices ----
    size_t size_A = (size_t)M * K;
    size_t size_B = (size_t)K * N;
    size_t size_C = (size_t)M * N;

    // ---- L2 行为提示: 判断工作集是否会被 L2 完全缓存 ----
    // 小矩阵 (工作集 < L2) 会让结果被 cache 主导, 测不到真实的 DRAM 带宽性能。
    {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        double l2_mb    = prop.l2CacheSize / 1024.0 / 1024.0;
        // A/B 是 fp16 输入, C 是 fp32 输出
        double ws_bytes = (double)(size_A + size_B) * sizeof(__half)
                        + (double)size_C * sizeof(float);
        double ws_mb    = ws_bytes / 1024.0 / 1024.0;
        printf("Working set (A+B+C): %.1f MB | L2 cache: %.1f MB (ratio %.2fx)\n",
               ws_mb, l2_mb, ws_mb / l2_mb);
        if (ws_mb < l2_mb) {
            printf("  [WARN] Working set FITS in L2 -> results are cache-dominated, NOT DRAM-bound.\n"
                   "         Use a larger size (e.g. 2048 or 4096) to measure true memory performance.\n\n");
        } else if (ws_mb < 2.0 * l2_mb) {
            printf("  [NOTE] Working set is comparable to L2 -> partial cache reuse may inflate results.\n"
                   "         Consider 4096 for a cleaner DRAM-bound measurement.\n\n");
        } else {
            printf("  [OK]   Working set exceeds L2 -> measurement is DRAM-bound (recommended).\n\n");
        }
    }

    // ---- 验证规模: 只对前 verify_rows 行做 CPU 参考 ----
    const int verify_rows = std::min(M, VERIFY_ROWS);

    // Host matrices: 先生成 fp32, 再取整成 fp16 —— 这就是全仓库统一运算的输入口径。
    std::vector<float>  h_A(size_A), h_B(size_B);
    std::vector<__half> h_A_h(size_A), h_B_h(size_B);
    std::vector<float> h_C_ref((size_t)verify_rows * N);  // CPU reference: verify_rows x N

    srand(42);  // 固定随机种子, 保证可复现
    init_matrix(h_A.data(), M, K);
    init_matrix(h_B.data(), K, N);
    convert_f32_to_f16(h_A.data(), h_A_h.data(), size_A);
    convert_f32_to_f16(h_B.data(), h_B_h.data(), size_B);

    // CPU reference GEMM —— 在"已经取整成 fp16 的输入"上计算 (与 GPU 同一种运算)
    printf("Computing CPU reference GEMM (fp16 input, fp32 accumulate; first %d rows, %.1f GFLOP)...\n",
           verify_rows, 2.0 * verify_rows * (double)N * K / 1e9);
    cpu_gemm_f16(h_A_h.data(), h_B_h.data(), h_C_ref.data(), verify_rows, N, K);
    printf("Done.\n\n");

    // Device matrices: A/B 是 fp16 输入, C 是 fp32 输出
    __half *d_A_h, *d_B_h;
    float*  d_C;
    // cudaMalloc: 在 GPU 显存上分配 (返回设备指针, 不能直接在 CPU 端解引用)
    CUDA_CHECK(cudaMalloc(&d_A_h, size_A * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_B_h, size_B * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_C, size_C * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A_h, h_A_h.data(), size_A * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B_h, h_B_h.data(), size_B * sizeof(__half), cudaMemcpyHostToDevice));

    // Bias for B3a fused epilogue
    float* d_bias;
    CUDA_CHECK(cudaMalloc(&d_bias, N * sizeof(float)));
    std::vector<float> h_bias(N);  // 保留在 host, 供 B3a 的正确性验证使用
    {
        srand(123);
        for (int i = 0; i < N; i++) h_bias[i] = static_cast<float>(rand()) / RAND_MAX;
        CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Host buffer for verification
    std::vector<float> h_C_gpu(size_C);

    // cuBLAS handle
    cublasHandle_t cublas_handle = create_cublas_handle();

    std::vector<BenchmarkResult> results;

    // ---- 2. Run Each Kernel ----
    double baseline_gflops = 0.0;

    // --- V1: Naive ---
    {
        printf("[V1] Naive GEMM (1 thread = 1 FMA, global memory only)...\n");
        double ms = benchmark_kernel([&]() {
            launch_v1_naive(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        baseline_gflops = gflops;
        printf("  Time: %.3f ms, GFLOPS: %.1f, Correct: %s\n\n", ms, gflops, ok ? "YES" : "NO");
        results.push_back({"V1 Naive", "Baseline (no optimization)", ms, gflops, ok});
    }

    // --- V2: Shared Memory Tiling ---
    {
        printf("[V2] Shared Memory Tiling...\n");
        double ms = benchmark_kernel([&]() {
            launch_v2_smem(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"V2 Smem Tiling", "+ Shared memory tiling", ms, gflops, ok});
    }

    // --- V3: 1D Thread Tiling ---
    {
        printf("[V3] 1D Thread Tiling...\n");
        double ms = benchmark_kernel([&]() {
            launch_v3_1d_tiling(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"V3 1D Tiling", "+ 1D thread tiling", ms, gflops, ok});
    }

    // --- V4: 2D Thread Tiling ---
    {
        printf("[V4] 2D Thread Tiling...\n");
        double ms = benchmark_kernel([&]() {
            launch_v4_2d_tiling(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"V4 2D Tiling", "+ 2D thread tiling", ms, gflops, ok});
    }

    // --- V5: Coalescing Fix (纯标量重映射) ---
    {
        printf("[V5] Coalescing Fix (B tile remap, scalar)...\n");
        double ms = benchmark_kernel([&]() {
            launch_v5_coalescing(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"V5 Coalescing", "+ B tile remap (scalar)", ms, gflops, ok});
    }

    // --- V6: Vectorized Memory Access ---
    {
        printf("[V6] Vectorized Memory Access (half4 read / float4 store)...\n");
        double ms = benchmark_kernel([&]() {
            launch_v6_vectorized(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"V6 Vectorized", "+ Vectorized memory (half4)", ms, gflops, ok});
    }

    // --- V7: WMMA (Tensor Core) ---
    {
        printf("[V7] WMMA Tensor Core (FP16 input, FP32 accumulate)...\n");
        double ms = benchmark_kernel([&]() {
            launch_v7_wmma(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        // FP16 has lower precision, use larger tolerance
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"V7 WMMA", "+ Tensor Core (WMMA)", ms, gflops, ok});
    }

    // --- V8: WMMA Optimized ---
    {
        printf("[V8] WMMA Optimized (Smem 64x64 + cp.async Double Buffer)...\n");
        double ms = benchmark_kernel([&]() {
            launch_v8_wmma_opt(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"V8 WMMA Opt", "+ WMMA smem 64x64 tiling + cp.async double buf", ms, gflops, ok});
    }

    // --- V9: Warp Specialization ---
    {
        printf("[V9] Warp Specialization (Producer/Consumer warps)...\n");
        double ms = benchmark_kernel([&]() {
            launch_v9_warp_specialized(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"V9 Warp Spec", "+ Warp specialization (prod/cons)", ms, gflops, ok});
    }

    // --- V10: Large Tile + Warp Specialization ---
    {
        printf("[V10] Large Tile 128x64 + Warp Specialization (320 threads)...\n");
        double ms = benchmark_kernel([&]() {
            launch_v10_large_tile(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"V10 Large+WS", "+ Large tile 128x64 + warp spec", ms, gflops, ok});
    }

    // --- V11: cuBLAS (FP16 输入 / FP32 累加 / FP32 输出) ---
    {
        printf("[V11] cuBLAS (cublasGemmEx, FP16->FP32)...\n");
        double ms = benchmark_kernel([&]() {
            launch_cublas_fp16(cublas_handle, d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"V11 cuBLAS", "cuBLAS library (FP16->FP32)", ms, gflops, ok});
    }

#ifdef HAVE_CUTLASS
    // --- V12: CUTLASS (FP16 输入 / FP32 累加 / FP32 输出) ---
    {
        printf("[V12] CUTLASS (Tensor Core, threadblock 128x128x32)...\n");
        double ms = benchmark_kernel([&]() {
            launch_v12_cutlass_fp16(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"V12 CUTLASS", "CUTLASS Tensor Core (FP16->FP32)", ms, gflops, ok});
    }
#endif

    // --- V13: 手写巅峰 128x128x32 ---
    {
        printf("[V13] Handwritten peak (128x128x32, warp spec, 2x4 frags, cp.async 16B)...\n");
        double ms = benchmark_kernel([&]() {
            launch_v13_peak(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"V13 Peak", "handwritten peak: 128x128x32 + 2x4 frags", ms, gflops, ok});
    }

    // 2b. 工程专题 B1-B5

    // --- B1a: cp.async + 3 级缓冲 ---
    // V8 用双缓冲, 每轮要 2 次 __syncthreads (缓冲深度只有 2, 被迫加一次
    // "等人算完"的同步)。三级缓冲多出一级, 第 t+2 块落在第 t-1 块上,
    // 而"全体算完第 t-1 块"已被本轮的 syncthreads 顺带保证 -> 每轮 1 次 sync。
    {
        printf("[B1a] cp.async + 3-stage pipeline (one barrier per iter)...\n");
        double ms = benchmark_kernel([&]() {
            launch_b1a_triple(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"B1a cp.async 3-stage", "3-level buffer, 1 barrier per iter", ms, gflops, ok});
    }

    // --- B1b: TMA + mbarrier + 双缓冲 (V8 的机制升级) ---
    // V8: cp.async (16 条 warp 指令/tile) + wait_prior + __syncthreads (2 次同步/轮)
    // B1b: TMA (tid==0 发 2 条 bulk 指令) + mbarrier (1 次等待覆盖数据+人到齐)
    {
        printf("[B1b] TMA + mbarrier + double buffer (V8 mechanism swap)...\n");
        // TMA 描述符要求张量步长是 16 字节的倍数; fp16 元素 2 字节 -> N 和 K 必须是 8 的倍数
        if ((N & 7) || (K & 7)) {
            printf("  SKIPPED: TMA needs N%%8==0 and K%%8==0 (got N=%d K=%d)\n\n", N, K);
        } else {
            double ms = benchmark_kernel([&]() {
                launch_b1b_tma(d_A_h, d_B_h, d_C, M, N, K);
            }, warmup, repeats);

            CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
            bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
            double gflops = calculate_gflops(M, N, K, ms);
            printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
                   ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
            results.push_back({"B1b TMA", "TMA bulk load + mbarrier sync", ms, gflops, ok});
        }
    }

    // --- B2a: Split-K ---
    {
        printf("[B2a] Split-K (K-dim parallel + reduction)...\n");
        double ms = benchmark_kernel([&]() {
            launch_b2a_split_k(d_A_h, d_B_h, d_C, M, N, K, 4);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"B2a split-K", "split-K + parallel reduction", ms, gflops, ok});
    }

    // --- B2b: 真 Stream-K (工作单元均分 + atomicAdd 部分和) ---
    {
        printf("[B2b] Stream-K (work units + atomicAdd reduce)...\n");
        double ms = benchmark_kernel([&]() {
            launch_b2b_stream_k(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"B2b stream-K", "work units + atomic reduce", ms, gflops, ok});
    }

    // --- B2c: CLC 持久化 (Blackwell 硬件 work stealing) ---
    {
        printf("[B2c] CLC persistent (hardware work stealing)...\n");
        double ms = benchmark_kernel([&]() {
            launch_b2c_clc(d_A_h, d_B_h, d_C, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"B2c CLC", "hardware work stealing (Blackwell)", ms, gflops, ok});
    }

    // --- B2 补充: 换一个"tile 数填不满 GPU"的形状, 让调度法有用武之地 ---
    run_grid_starved_b2(d_A_h, d_B_h, d_C, h_A_h, h_B_h, size_C, warmup, repeats);

    // --- B3a: Fused Epilogue (GEMM + Bias + ReLU) ---
    {
        printf("[B3a] Fused epilogue: GEMM+Bias+ReLU in ONE kernel...\n");
        double ms = benchmark_kernel([&]() {
            launch_b3a_fused_epilogue(d_A_h, d_B_h, d_C, d_bias, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));

        // 参考: fused[i][j] = max(GEMM_ref[i][j] + bias[j], 0)
        // GEMM 部分来自 FP16 输入, 因此用 f16 容差比对
        std::vector<float> h_C_ref_fused((size_t)verify_rows * N);
        for (int i = 0; i < verify_rows; i++) {
            for (int j = 0; j < N; j++) {
                float v = h_C_ref[(size_t)i * N + j] + h_bias[j];
                h_C_ref_fused[(size_t)i * N + j] = fmaxf(v, 0.0f);
            }
        }
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref_fused.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"B3a fused", "GEMM+Bias+ReLU in one kernel", ms, gflops, ok});
    }

    // --- B3a 对照: 同一台 GEMM + 独立的 Bias/ReLU kernel (端到端) ---
    {
        printf("[B3a] Unfused: same GEMM + separate Bias/ReLU kernel (end to end)...\n");
        double ms = benchmark_kernel([&]() {
            launch_b3a_unfused(d_A_h, d_B_h, d_C, d_bias, M, N, K);
        }, warmup, repeats);

        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> h_C_ref_fused((size_t)verify_rows * N);
        for (int i = 0; i < verify_rows; i++)
            for (int j = 0; j < N; j++) {
                float v = h_C_ref[(size_t)i * N + j] + h_bias[j];
                h_C_ref_fused[(size_t)i * N + j] = fmaxf(v, 0.0f);
            }
        bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref_fused.data(), verify_rows, N);
        double gflops = calculate_gflops(M, N, K, ms);
        printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
               ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
        results.push_back({"B3a unfused", "GEMM then a 2nd Bias/ReLU kernel", ms, gflops, ok});
    }

    // B4: Block Group (Thread Block Cluster)
    //   B4a: cluster 2x2 + DSMEM 分发   B4b: cluster 2x2 + TMA 多播
    {
        struct B4Case {
            const char* name;
            const char* opt;
            bool (*launch)(const __half*, const __half*, float*, int, int, int);
            const char* note;
            int warm;
            int rep;
        };
        const B4Case b4_cases[] = {
            {"B4a DSMEM",        "cluster 2x2, DSMEM distribute A+B",
                launch_b4a_dsmem,       "每 block 读 1 个 tile, 拉 1 个", warmup, repeats},
            {"B4b TMA multicast", "cluster 2x2, TMA multicast A+B",
                launch_b4b_tma_mc,      "硬件多播 (sm_121 慢速路径!)", 1, 1},
        };

        for (const auto& c : b4_cases) {
            printf("[B4] %s (%s)...\n", c.name, c.note);
            bool ok_launch = false;
            double ms = benchmark_kernel([&]() {
                ok_launch = c.launch(d_A_h, d_B_h, d_C, M, N, K);
            }, c.warm, c.rep);
            if (!ok_launch) {
                printf("  SKIPPED: shape constraint (need K%%8==0, N%%8==0, "
                       "N%%256==0, M%%256==0)\n\n");
                continue;
            }

            CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
            bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
            double gflops = calculate_gflops(M, N, K, ms);
            printf("  Time: %.3f ms, GFLOPS: %.1f, Speedup: %.2fx, Correct: %s\n\n",
                   ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
            results.push_back({c.name, c.opt, ms, gflops, ok});
        }
    }

    // B5: 统一内存 — 和 V13 用同一个 kernel, 只换数据存放方式
    //   V13:  cudaMalloc + cudaMemcpy(H2D) + launch_v13_peak
    //   B5a:  cudaMallocManaged + host memcpy + launch_v13_peak  (驱动按需迁移)
    //   B5b:  直接用 host 指针 + launch_v13_peak                  (ATS 共享页表)
    {
        printf("[B5] Unified memory: drop the H2D copy...\n");
        const size_t ba = (size_t)size_A * sizeof(__half);
        const size_t bb = (size_t)size_B * sizeof(__half);

        // ── 对照: V13 传统写法 (cudaMalloc + H2D) ──────────────
        //   这就是 B5 要省掉的东西: 先分配 device 显存, 再搬一份数据过去
#if 0
        __half *d_A, *d_B;
        cudaMalloc(&d_A, ba);
        cudaMalloc(&d_B, bb);
        cudaMemcpy(d_A, h_A_h.data(), ba, cudaMemcpyHostToDevice);  // H2D 搬一整份
        cudaMemcpy(d_B, h_B_h.data(), bb, cudaMemcpyHostToDevice);
        launch_v13_peak(d_A, d_B, d_C, M, N, K);  // kernel 读的是 device 副本
        cudaFree(d_A); cudaFree(d_B);
#endif

        // B5a: cudaMallocManaged
        //   vs V13: cudaMalloc → cudaMallocManaged, cudaMemcpy(H2D) → 不搬
        //   正确用法: 数据直接写进 um_A (如从文件读到 um_A, 或前一个 kernel 输出到 um_A)
        //   不需要额外的 host buffer h_A, 也不需要 H2D 拷贝
        //   kernel 访问时驱动按需迁移页; 显存不够时自动换页 (oversubscription)
        //   benchmark 里为校验一致, 从 h_A_h 拷相同数据 (真实场景不会有这次拷贝)
        {
            __half *um_A, *um_B;
            cudaMallocManaged(&um_A, ba);
            cudaMallocManaged(&um_B, bb);
            std::memcpy(um_A, h_A_h.data(), ba);  // benchmark 专用: 拷相同数据用于校验
            std::memcpy(um_B, h_B_h.data(), bb);

            double ms = benchmark_kernel([&]() { launch_v13_peak(um_A, um_B, d_C, M, N, K); }, warmup, repeats);
            CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
            bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
            double gflops = calculate_gflops(M, N, K, ms);
            printf("  B5a managed       Time: %8.3f ms, GFLOPS: %8.1f, Speedup: %.2fx, Correct: %s\n",
                   ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
            results.push_back({"B5a managed", "cudaMallocManaged, no copy", ms, gflops, ok});

            cudaFree(um_A);
            cudaFree(um_B);
        }

        // B5b: pageable 直读 — 连分配都省了
        //   vs V13: 什么都不做, 直接把 host 指针传给 kernel
        //   GPU 走 ATS 共享页表访问 host 内存
        {
            int pageable = 0;
            cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, 0);
            if (pageable) {
                double ms = benchmark_kernel([&]() { launch_v13_peak(h_A_h.data(), h_B_h.data(), d_C, M, N, K); }, warmup, repeats);
                CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, size_C * sizeof(float), cudaMemcpyDeviceToHost));
                bool ok = verify_result_f16(h_C_gpu.data(), h_C_ref.data(), verify_rows, N);
                double gflops = calculate_gflops(M, N, K, ms);
                printf("  B5b pageable      Time: %8.3f ms, GFLOPS: %8.1f, Speedup: %.2fx, Correct: %s\n",
                       ms, gflops, gflops / baseline_gflops, ok ? "YES" : "NO");
                results.push_back({"B5b pageable", "pageable host via ATS, no copy", ms, gflops, ok});
            } else {
                printf("  B5b pageable      SKIPPED: no pageable memory access\n");
            }
        }

        printf("\n");
    }

    // ---- 3. Summary Table ----
    // 按族归一 (V* 主线 -> B1 -> B2 -> B3 -> B5), 同族内保持执行顺序
    std::stable_sort(results.begin(), results.end(),
        [](const BenchmarkResult& a, const BenchmarkResult& b) {
            int fa = result_family(a.name), fb = result_family(b.name);
            if (fa != fb) return fa < fb;
            return result_number(a.name) < result_number(b.name);
        });

    printf("============================================================\n");
    printf("  Summary: GEMM Optimization Journey (%dx%dx%d)\n", M, N, K);
    printf("============================================================\n");
    printf("%-20s %-35s %10s %10s %8s %8s\n",
           "Kernel", "Optimization", "Time(ms)", "GFLOPS", "Speedup", "Correct");
    printf("%-20s %-35s %10s %10s %8s %8s\n",
           "------", "------------", "--------", "------", "-------", "-------");
    for (const auto& r : results) {
        printf("%-20s %-35s %10.3f %10.1f %8.2fx %8s\n",
               r.name.c_str(), r.optimization.c_str(),
               r.time_ms, r.gflops,
               r.gflops / baseline_gflops,
               r.correct ? "YES" : "NO");
    }
    // 找出最快的正确版本 (不假设最后一个)
    const BenchmarkResult* best = &results[0];
    for (const auto& r : results) {
        if (r.correct && r.gflops > best->gflops) best = &r;
    }

    printf("============================================================\n");
    printf("  Baseline (V1) GFLOPS: %.1f\n", baseline_gflops);
    printf("  Best [%s] GFLOPS: %.1f\n", best->name.c_str(), best->gflops);
    printf("  Overall Speedup: %.2fx\n", best->gflops / baseline_gflops);
    printf("============================================================\n");

    // Cleanup
    cublasDestroy(cublas_handle);
    cudaFree(d_A_h);
    cudaFree(d_B_h);
    cudaFree(d_C);
    cudaFree(d_bias);

    return 0;
}
