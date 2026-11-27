// ============================================================
// 06. Warp Shuffle —— 线程间数据交换与归约
// ============================================================
//
// Warp shuffle 让同一 warp 内的 32 个线程直接交换寄存器值,
// 不经过 shared memory, 延迟极低 (1 cycle 级)。
//
// 核心指令:
//   __shfl_sync(mask, val, src_lane)   — 从指定 lane 取值 (广播)
//   __shfl_up_sync(mask, val, delta)   — 从 lane-delta 取值 (向上)
//   __shfl_down_sync(mask, val, delta) — 从 lane+delta 取值 (向下)
//   __shfl_xor_sync(mask, val, laneMask) — 交叉交换 (蝴蝶网络)
//
// 用法: ./demo_shuffle
// ============================================================

#include <cstdio>
#include <cuda_runtime.h>

// ============================================================
// Demo 1: __shfl_sync —— 从指定 lane 广播
// ============================================================
__global__ void demo_broadcast(int* out)
{
    int lane = threadIdx.x & 31;

    int val = lane * 10;  // lane 0=0, lane 1=10, lane 2=20 ...

    int from_lane0 = __shfl_sync(0xffffffff, val, 0);
    int from_lane5 = __shfl_sync(0xffffffff, val, 5);

    if (lane < 4) {
        printf("  lane %d: val=%d, from_lane0=%d, from_lane5=%d\n",
               lane, val, from_lane0, from_lane5);
    }
}

void demo_shfl_broadcast()
{
    printf("=== Demo 1: __shfl_sync (广播) ===\n");
    int* d_out;
    cudaMalloc(&d_out, 32 * sizeof(int));
    demo_broadcast<<<1, 32>>>(d_out);
    cudaDeviceSynchronize();
    printf("\n");
    cudaFree(d_out);
}

// ============================================================
// Demo 2: __shfl_up_sync —— 前缀和 (inclusive scan)
// ============================================================
__global__ void demo_scan(int* out)
{
    int lane = threadIdx.x & 31;
    int val = lane + 1;  // 1, 2, 3, ..., 32

    for (int delta = 1; delta < 32; delta *= 2) {
        int neighbor = __shfl_up_sync(0xffffffff, val, delta);
        if (lane >= delta) val += neighbor;
    }

    out[lane] = val;
    if (lane < 8) printf("  lane %d: prefix_sum=%d\n", lane, val);
}

void demo_shfl_scan()
{
    printf("=== Demo 2: __shfl_up_sync (前缀和) ===\n");
    printf("  输入: 1, 2, 3, 4, 5, 6, 7, 8, ...\n");
    int* d_out;
    cudaMalloc(&d_out, 32 * sizeof(int));
    demo_scan<<<1, 32>>>(d_out);
    cudaDeviceSynchronize();
    printf("  期望: 1, 3, 6, 10, 15, 21, 28, 36, ...\n\n");
    cudaFree(d_out);
}

// ============================================================
// Demo 3: __shfl_xor_sync —— warp 归约 (蝴蝶网络)
// ============================================================
__global__ void demo_warp_reduce(float* out)
{
    int lane = threadIdx.x & 31;
    float val = lane + 1;  // 1.0, 2.0, ..., 32.0, 总和 = 528

    val += __shfl_xor_sync(0xffffffff, val, 1);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 16);

    if (lane == 0) {
        printf("  warp 归约结果: %.0f (期望 528)\n", val);
        out[0] = val;
    }
}

void demo_shfl_reduce()
{
    printf("=== Demo 3: __shfl_xor_sync (warp 归约) ===\n");
    float* d_out;
    cudaMalloc(&d_out, sizeof(float));
    demo_warp_reduce<<<1, 32>>>(d_out);
    cudaDeviceSynchronize();
    printf("\n");
    cudaFree(d_out);
}

// ============================================================
// Demo 4: shuffle vs shared memory 归约对比
// ============================================================
__global__ void reduce_smem(float* input, float* output, int n)
{
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    sdata[tid] = (idx < n) ? input[idx] : 0.0f;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    // 最后一个 warp 用 shuffle 归约 (不需要 __syncthreads)
    if (tid < 32) {
        float val = sdata[tid];
        val += __shfl_xor_sync(0xffffffff, val, 16);
        val += __shfl_xor_sync(0xffffffff, val, 8);
        val += __shfl_xor_sync(0xffffffff, val, 4);
        val += __shfl_xor_sync(0xffffffff, val, 2);
        val += __shfl_xor_sync(0xffffffff, val, 1);
        if (tid == 0) output[blockIdx.x] = val;
    }
}

void demo_shuffle_vs_smem()
{
    printf("=== Demo 4: Shuffle vs Shared Memory 归约 ===\n");
    printf("  混合归约: block 级用 smem, 最后 warp 用 shuffle\n");
    printf("  好处: 最后 5 步不需要 __syncthreads, 省同步开销\n\n");
}

// ============================================================
// main
// ============================================================
int main()
{
    demo_shfl_broadcast();
    demo_shfl_scan();
    demo_shfl_reduce();
    demo_shuffle_vs_smem();

    printf("=== 总结 ===\n");
    printf("  shuffle = warp 内寄存器直接交换, 不经过 smem\n");
    printf("  __shfl_sync: 从指定 lane 取值 (广播)\n");
    printf("  __shfl_up_sync: 前缀和 / scan\n");
    printf("  __shfl_xor_sync: 蝴蝶归约 (warp reduce 最常用)\n");
    printf("  归约最后一步用 shuffle 比 smem 快 (省 __syncthreads)\n");

    return 0;
}
