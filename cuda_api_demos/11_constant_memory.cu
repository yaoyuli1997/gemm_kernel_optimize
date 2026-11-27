// ============================================================
// 11. Constant Memory & Read-Only Cache —— 常量内存与只读缓存
// ============================================================

#include <cstdio>
#include <cuda_runtime.h>

__constant__ float d_transform[16];

__global__ void use_constant(float* out, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
        out[idx] = d_transform[0] + d_transform[5] + d_transform[10] + d_transform[15];
}

void demo_constant_memory()
{
    printf("=== Demo 1: __constant__ Memory ===\n");

    float h_transform[16];
    for (int i = 0; i < 16; i++) h_transform[i] = i;
    cudaMemcpyToSymbol(d_transform, h_transform, sizeof(h_transform));

    const int N = 1 << 20;
    float* d_out;
    cudaMalloc(&d_out, N * sizeof(float));

    printf("  __constant__ 64KB, 有专用缓存, 广播高效\n");
    printf("  写入: cudaMemcpyToSymbol\n");
    printf("  适合: 小数据 + 所有线程读相同值\n\n");

    cudaFree(d_out);
}

__global__ void read_normal(const float* in, float* out, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = in[idx] * 2.0f;
}

__global__ void read_ldg(const float* in, float* out, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = __ldg(in + idx) * 2.0f;
}

__global__ void read_restrict(const float* __restrict__ in,
                               float* __restrict__ out, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = in[idx] * 2.0f;
}

void demo_ldg()
{
    printf("=== Demo 2: __ldg() Read-Only Cache ===\n");

    const int N = 1 << 22;
    float* d_in;
    float* d_out;
    cudaMalloc(&d_in, N * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(float));
    cudaMemset(d_in, 1, N * sizeof(float));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const int REPEATS = 200;

    cudaEventRecord(start);
    for (int i = 0; i < REPEATS; i++)
        read_normal<<<N / 256, 256>>>(d_in, d_out, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms_normal;
    cudaEventElapsedTime(&ms_normal, start, stop);

    cudaEventRecord(start);
    for (int i = 0; i < REPEATS; i++)
        read_ldg<<<N / 256, 256>>>(d_in, d_out, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms_ldg;
    cudaEventElapsedTime(&ms_ldg, start, stop);

    printf("  普通 load:     %.2f ms\n", ms_normal);
    printf("  __ldg():       %.2f ms\n", ms_ldg);
    printf("  const __restrict__ 让编译器自动选择最优路径\n\n");

    printf("  __ldg 优势: 走 texture cache, 不挤 L1, 分散读取更友好\n\n");

    cudaFree(d_in);
    cudaFree(d_out);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

void demo_memory_comparison()
{
    printf("=== Demo 3: CUDA 内存类型对比 ===\n\n");

    printf("  %-16s %-14s %-12s %s\n", "类型", "容量", "延迟", "用途");
    printf("  %-16s %-14s %-12s %s\n", "----", "----", "----", "----");
    printf("  %-16s %-14s %-12s %s\n", "register", "256/线程", "1 cycle", "局部变量");
    printf("  %-16s %-14s %-12s %s\n", "shared mem", "48-164KB/SM", "~20 cyc", "block 内共享");
    printf("  %-16s %-14s %-12s %s\n", "constant", "64KB", "~20 cyc", "只读, 广播");
    printf("  %-16s %-14s %-12s %s\n", "L1/L2 cache", "自动", "~20/200", "透明缓存");
    printf("  %-16s %-14s %-12s %s\n", "texture cache", "自动", "~20 cyc", "只读, __ldg");
    printf("  %-16s %-14s %-12s %s\n", "global", "显存", "~400-800", "主数据");
    printf("  %-16s %-14s %-12s %s\n", "local", "显存", "~400-800", "寄存器溢出");
    printf("  %-16s %-14s %-12s %s\n", "pinned host", "内存", "PCIe", "异步传输");
    printf("\n");
}

int main()
{
    demo_constant_memory();
    demo_ldg();
    demo_memory_comparison();

    printf("=== 总结 ===\n");
    printf("  __constant__: 64KB 只读, 广播高效, 适合小数据\n");
    printf("  __ldg(): 强制走 texture cache, 不挤 L1\n");
    printf("  const __restrict__: 编译器自动优化只读访问\n");
    printf("  GEMM 中: A/B 用 const __restrict__ + __ldg, 配置参数用 __constant__\n");

    return 0;
}
