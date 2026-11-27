// ============================================================
// 02. CUDA Event —— 事件计时与跨流同步
// ============================================================
//
// cudaEvent 是 CUDA 里最精确的 GPU 计时工具, 也是跨流同步的手段。
//
// 核心API:
//   cudaEventCreate / cudaEventDestroy  — 创建/销毁
//   cudaEventRecord(event, stream)      — 在 stream 里插入事件
//   cudaEventSynchronize(event)         — host 等事件完成
//   cudaEventElapsedTime(&ms, a, b)     — 算两个事件间的 GPU 时间
//   cudaStreamWaitEvent(stream, event)  — 让 stream 等某事件 (跨流依赖)
//
// 为什么不能用 CPU 计时:
//   kernel 启动是异步的, <<<>>> 立刻返回, CPU 测到的是"启动开销"不是"执行时间"
//
// 用法: ./demo_event
// ============================================================

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { printf("ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } \
} while(0)

// 一个耗时的 kernel (故意做大量计算)
__global__ void busy_kernel(float* out, int n, int iters)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = (float)idx;
        for (int i = 0; i < iters; i++) {
            val = sinf(val) * cosf(val) + sqrtf(fabsf(val));
        }
        out[idx] = val;
    }
}

// ============================================================
// Demo 1: CPU 计时 vs Event 计时 —— 为什么需要 Event
// ============================================================
void demo_cpu_vs_event()
{
    printf("=== Demo 1: CPU 计时 vs Event 计时 ===\n");

    const int N = 1 << 20;
    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));

    // ---- CPU 计时 (不 sync) ----
    // kernel 启动是异步的, <<<>>> 立刻返回
    auto t0 = std::chrono::high_resolution_clock::now();
    busy_kernel<<<N / 256, 256>>>(d_out, N, 1000);
    auto t1 = std::chrono::high_resolution_clock::now();
    float ms_cpu_nosync = std::chrono::duration<float, std::milli>(t1 - t0).count();

    // ---- CPU 计时 (加 sync) ----
    CUDA_CHECK(cudaDeviceSynchronize());  // 先等上面跑完
    t0 = std::chrono::high_resolution_clock::now();
    busy_kernel<<<N / 256, 256>>>(d_out, N, 1000);
    CUDA_CHECK(cudaDeviceSynchronize());  // 等 kernel 真正完成
    t1 = std::chrono::high_resolution_clock::now();
    float ms_cpu_sync = std::chrono::duration<float, std::milli>(t1 - t0).count();

    // ---- Event 计时 ----
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));                        // 记录起点
    busy_kernel<<<N / 256, 256>>>(d_out, N, 1000);
    CUDA_CHECK(cudaEventRecord(stop));                         // 记录终点
    CUDA_CHECK(cudaEventSynchronize(stop));                    // 等终点事件完成
    float ms_event;
    CUDA_CHECK(cudaEventElapsedTime(&ms_event, start, stop));  // 算间隔

    printf("  CPU 计时 (不 sync): %.2f ms  ← 只量到启动开销, 不是执行时间!\n", ms_cpu_nosync);
    printf("  CPU 计时 (加 sync): %.2f ms  ← 正确, 但 sync 会阻塞 host\n", ms_cpu_sync);
    printf("  Event 计时:         %.2f ms  ← 精确, host 可以在 record 后做别的事\n\n", ms_event);

    printf("  结论: kernel 启动是异步的, <<<>>> 立刻返回\n");
    printf("        CPU 不 sync 只量到 ~0.01ms 的启动开销 (假的)\n");
    printf("        Event 在 GPU 端打时间戳, 不阻塞 host, 是标准做法\n\n");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_out));
}

// ============================================================
// Demo 2: Event 的异步特性 —— record 后不用立刻等
// ============================================================
void demo_async_event()
{
    printf("=== Demo 2: Event 的异步特性 ===\n");

    const int N = 1 << 20;
    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // record 后, host 可以继续做别的事, 不用等
    CUDA_CHECK(cudaEventRecord(start));
    busy_kernel<<<N / 256, 256>>>(d_out, N, 500);
    CUDA_CHECK(cudaEventRecord(stop));

    printf("  [host] event 已 record, kernel 在 GPU 上跑着\n");
    printf("  [host] host 可以在这里做别的事 (比如准备下一次 kernel 的参数)\n");

    // 模拟 host 做别的事
    volatile int dummy = 0;
    for (int i = 0; i < 1000000; i++) dummy += i;
    printf("  [host] host 忙等了一阵\n");

    // 现在才等结果
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("  [host] stop 完成, kernel 跑了 %.2f ms\n\n", ms);

    printf("  对比 CPU sync: cudaDeviceSynchronize 会阻塞 host 直到所有 GPU 工作完成\n");
    printf("  Event sync: 只等到 stop 事件, 之前的其他工作可以还没完成\n\n");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_out));
}

// ============================================================
// Demo 3: 跨流同步 —— 用 Event 让 stream B 等 stream A
// ============================================================
void demo_cross_stream_sync()
{
    printf("=== Demo 3: 跨流同步 (cudaStreamWaitEvent) ===\n");

    const int N = 1 << 18;
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, N * sizeof(float)));

    cudaStream_t s1, s2;
    CUDA_CHECK(cudaStreamCreate(&s1));
    CUDA_CHECK(cudaStreamCreate(&s2));

    cudaEvent_t e_done_a;
    CUDA_CHECK(cudaEventCreate(&e_done_a));

    // s1: 算 d_a
    CUDA_CHECK(cudaEventRecord(e_done_a, s1));  // 先记录 (此时 s1 还没东西, 事件立刻完成)
    busy_kernel<<<N / 256, 256, 0, s1>>>(d_a, N, 300);
    CUDA_CHECK(cudaEventRecord(e_done_a, s1));  // d_a 算完后事件完成

    // s2: 等 s1 的 d_a 完成, 再用 d_a 算 d_c
    CUDA_CHECK(cudaStreamWaitEvent(s2, e_done_a));  // s2 阻塞直到 e_done_a 完成
    busy_kernel<<<N / 256, 256, 0, s2>>>(d_c, N, 100);  // 这条一定在 d_a 之后执行

    // s2: 同时可以并行算 d_b (不依赖 d_a)
    busy_kernel<<<N / 256, 256, 0, s2>>>(d_b, N, 200);

    // 计时
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    // (上面已经提交了, 这里重新跑一遍计时)
    busy_kernel<<<N / 256, 256, 0, s1>>>(d_a, N, 300);
    CUDA_CHECK(cudaEventRecord(e_done_a, s1));
    CUDA_CHECK(cudaStreamWaitEvent(s2, e_done_a));
    busy_kernel<<<N / 256, 256, 0, s2>>>(d_c, N, 100);
    CUDA_CHECK(cudaEventRecord(t1, s2));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

    printf("  s1: kernel_a (300 iters) → event\n");
    printf("  s2: wait(event) → kernel_c (100 iters)  ← 等 s1 完成后才开始\n");
    printf("  跨流同步耗时: %.2f ms\n\n", ms);

    printf("  cudaStreamWaitEvent 的作用:\n");
    printf("    让 stream 等待某个 event 完成后才继续执行后续操作\n");
    printf("    这是跨流建立依赖的标准方式 (不用 cudaDeviceSynchronize)\n\n");

    CUDA_CHECK(cudaStreamDestroy(s1));
    CUDA_CHECK(cudaStreamDestroy(s2));
    CUDA_CHECK(cudaEventDestroy(e_done_a));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
}

// ============================================================
// Demo 4: Event 开销 —— 不要在热循环里频繁 record
// ============================================================
void demo_event_overhead()
{
    printf("=== Demo 4: Event 开销 ===\n");

    cudaEvent_t evt;
    CUDA_CHECK(cudaEventCreate(&evt));

    const int N = 10000;

    // 测量 event record 本身的开销
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; i++) {
        cudaEventRecord(evt);
    }
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    float us_per_record = std::chrono::duration<float, std::micro>(t1 - t0).count() / N;

    printf("  cudaEventRecord 开销: %.2f us/次\n", us_per_record);
    printf("  cudaEventSynchronize 开销: ~几 us + 实际等待时间\n\n");

    printf("  建议:\n");
    printf("    - 计时: 每次测量只需 record start + stop 两次, 开销可忽略\n");
    printf("    - 跨流同步: 每个依赖点一次 event, 没问题\n");
    printf("    - 不要在 kernel 内循环或每条指令都 record (那是 Nsight 的事)\n\n");

    CUDA_CHECK(cudaEventDestroy(evt));
}

// ============================================================
// main
// ============================================================
int main()
{
    demo_cpu_vs_event();
    demo_async_event();
    demo_cross_stream_sync();
    demo_event_overhead();

    printf("=== 总结 ===\n");
    printf("  cudaEvent 是 GPU 端的精确计时工具 (不受异步启动影响)\n");
    printf("  cudaEventRecord + cudaEventSynchronize = 异步计时标准流程\n");
    printf("  cudaStreamWaitEvent = 跨流依赖 (不用全局 sync)\n");
    printf("  开销很小 (~几 us), 但不要在热循环里滥用\n");

    return 0;
}
