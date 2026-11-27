// ============================================================
// 01. CUDA Stream —— 多流并行与计算/拷贝重叠
// ============================================================
//
// 本演示不测性能, 只演示 stream 的行为:
//   1. 默认流 (stream 0): 所有操作串行
//   2. 多流: 不同 stream 上的 kernel 可以并行执行
//   3. cudaMemcpyAsync: 异步拷贝可以和计算重叠
//
// 用法: ./demo_stream
// ============================================================

#include <cstdio>
#include <cuda_runtime.h>

// ------------------------------------------------------------
// 一个简单的 kernel: 让 SM 忙一会儿 (做无意义的循环)
// ------------------------------------------------------------
__global__ void busy_kernel(float* out, int n, int iters)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float val = 0.0f;
    for (int i = 0; i < iters; i++) {
        val += sinf(idx * 0.001f + i);
    }
    out[idx] = val;  // 写一次, 防止编译器优化掉整个循环
}

// ------------------------------------------------------------
// 工具: 用 event 计时
// ------------------------------------------------------------
float time_event(cudaStream_t stream)
{
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, stream);
    // 调用者在这里插入要计时的操作
    return 0.0f;  // 占位, 实际计时在各 demo 函数里完成
}

// ============================================================
// Demo 1: 默认流 —— 两个 kernel 串行执行
// ============================================================
void demo_default_stream()
{
    printf("=== Demo 1: 默认流 (串行) ===\n");

    const int N = 1 << 20;  // 1M 个元素
    const int ITERS = 100000;

    float* d_a;
    float* d_b;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMalloc(&d_b, N * sizeof(float));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // 两个 kernel 都在默认流 (stream 0) 上
    cudaEventRecord(start);
    busy_kernel<<<(N + 255) / 256, 256>>>(d_a, N, ITERS);
    busy_kernel<<<(N + 255) / 256, 256>>>(d_b, N, ITERS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    printf("  两个 kernel 在默认流上: %.2f ms (串行, 耗时叠加)\n\n", ms);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

// ============================================================
// Demo 2: 多流 —— 两个 kernel 在不同 stream 上, 可以并行
// ============================================================
void demo_multi_stream()
{
    printf("=== Demo 2: 多流 (并行) ===\n");

    const int N = 1 << 20;
    const int ITERS = 100000;

    float* d_a;
    float* d_b;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMalloc(&d_b, N * sizeof(float));

    cudaStream_t s1, s2;
    cudaStreamCreate(&s1);
    cudaStreamCreate(&s2);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // kernel A 在 s1, kernel B 在 s2 —— 它们可以并行
    cudaEventRecord(start);
    busy_kernel<<<(N + 255) / 256, 256, 0, s1>>>(d_a, N, ITERS);
    busy_kernel<<<(N + 255) / 256, 256, 0, s2>>>(d_b, N, ITERS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    printf("  两个 kernel 在不同 stream 上: %.2f ms (并行, 耗时接近单个)\n\n", ms);

    // 关键: 如果两个 kernel 都没占满 SM, 并行才有意义
    // 如果一个 kernel 已经占满所有 SM, 多流也排不上去

    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

// ============================================================
// Demo 3: 计算/拷贝重叠 —— s1 算, s2 同时搬数据
// ============================================================
__global__ void scale_kernel(float* data, int n, float factor)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) data[idx] *= factor;
}

void demo_compute_copy_overlap()
{
    printf("=== Demo 3: 计算/拷贝重叠 ===\n");

    const int N = 1 << 22;  // 4M floats = 16 MB
    const int ITERS = 50000;

    // host 端缓冲 (pinned memory, 异步拷贝必须用)
    float* h_src;
    float* h_dst;
    cudaMallocHost(&h_src, N * sizeof(float));
    cudaMallocHost(&h_dst, N * sizeof(float));
    for (int i = 0; i < N; i++) h_src[i] = 1.0f;

    // device 端缓冲
    float* d_work;  // s1 在上面算
    float* d_buf;   // s2 往里搬
    cudaMalloc(&d_work, N * sizeof(float));
    cudaMalloc(&d_buf, N * sizeof(float));
    cudaMemset(d_work, 0, N * sizeof(float));

    cudaStream_t s_compute, s_copy;
    cudaStreamCreate(&s_compute);
    cudaStreamCreate(&s_copy);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // ── 方式 A: 串行 (默认流) ──
    // 先搬数据, 再算, 全串行
    cudaEventRecord(start);
    cudaMemcpy(d_buf, h_src, N * sizeof(float), cudaMemcpyHostToDevice);
    busy_kernel<<<(N + 255) / 256, 256>>>(d_work, N, ITERS);
    cudaMemcpy(h_dst, d_buf, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms_serial;
    cudaEventElapsedTime(&ms_serial, start, stop);

    // ── 方式 B: 重叠 (两条 stream) ──
    // s_compute: 算 (不依赖 d_buf)
    // s_copy:    H2D 拷贝 (不依赖 d_work)
    // 两者没有数据依赖, 可以同时跑
    cudaEventRecord(start);
    busy_kernel<<<(N + 255) / 256, 256, 0, s_compute>>>(d_work, N, ITERS);
    cudaMemcpyAsync(d_buf, h_src, N * sizeof(float),
                    cudaMemcpyHostToDevice, s_copy);
    cudaEventRecord(stop, s_compute);
    cudaEventRecord(stop, s_copy);  // stop 取两个 stream 的较晚结束
    cudaEventSynchronize(stop);

    float ms_overlap;
    cudaEventElapsedTime(&ms_overlap, start, stop);

    printf("  串行 (默认流):      %.2f ms\n", ms_serial);
    printf("  重叠 (双 stream):   %.2f ms\n", ms_overlap);
    printf("  重叠省了:           %.2f ms\n\n", ms_serial - ms_overlap);

    // 注意: 重叠的前提是两个操作占用的资源不冲突
    //   - busy_kernel 占 SM (计算单元)
    //   - cudaMemcpyAsync 占 DMA 引擎 (拷贝单元)
    //   两者是不同的硬件, 所以能真正并行

    cudaStreamDestroy(s_compute);
    cudaStreamDestroy(s_copy);
    cudaFree(d_work);
    cudaFree(d_buf);
    cudaFreeHost(h_src);
    cudaFreeHost(h_dst);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

// ============================================================
// Demo 4: stream 间的依赖 —— cudaStreamWaitEvent
// ============================================================
void demo_stream_dependency()
{
    printf("=== Demo 4: stream 间依赖 (cudaStreamWaitEvent) ===\n");

    const int N = 1 << 20;
    float* d_a;
    float* d_b;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMalloc(&d_b, N * sizeof(float));
    cudaMemset(d_a, 0, N * sizeof(float));

    cudaStream_t s1, s2;
    cudaStreamCreate(&s1);
    cudaStreamCreate(&s2);

    cudaEvent_t a_done;
    cudaEventCreate(&a_done);

    // s1: 先算 d_a (写)
    busy_kernel<<<(N + 255) / 256, 256, 0, s1>>>(d_a, N, 10000);
    cudaEventRecord(a_done, s1);  // s1 算完后记录 event

    // s2: 等 s1 的 event, 然后才能读 d_a
    // 没有 cudaStreamWaitEvent 的话, s2 可能在 s1 写完之前就读 d_a —— 数据竞争
    cudaStreamWaitEvent(s2, a_done);
    scale_kernel<<<(N + 255) / 256, 256, 0, s2>>>(d_a, N, 2.0f);

    cudaStreamSynchronize(s2);
    printf("  s2 通过 cudaStreamWaitEvent 等待 s1 完成, 保证了读 d_a 时数据已就绪\n\n");

    cudaEventDestroy(a_done);
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);
    cudaFree(d_a);
    cudaFree(d_b);
}

// ============================================================
// main
// ============================================================
int main()
{
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    printf("GPU: %s, SM 数: %d\n\n", prop.name, prop.multiProcessorCount);

    demo_default_stream();
    demo_multi_stream();
    demo_compute_copy_overlap();
    demo_stream_dependency();

    printf("=== 总结 ===\n");
    printf("  stream = 一条命令队列, 队列内串行, 队列间可并行\n");
    printf("  默认流 (stream 0) 和所有其他 stream 同步 —— 慎用\n");
    printf("  计算/拷贝重叠的前提: 两者用不同的硬件单元 (SM vs DMA)\n");
    printf("  跨 stream 有数据依赖时, 必须用 event 做同步\n");

    return 0;
}
