# <font color="#f0f6fc">GEMM Kernel 优化：从朴素到峰值</font>

fp16 GEMM kernel 优化教学项目，目标硬件 NVIDIA GB10（sm_121，Blackwell）。
每一级只改一个变量，数字能归因到那一个改动。

主线 V1→V13 追求峰值路径；工程专题 B1→B5 覆盖真实项目里绕不开的问题。

---

## <font color="#58a6ff">目录</font>

- [性能数据（4096×4096×4096, FP16→FP32）](#性能数据409640964096-fp16fp32)
- [主线：V1 → V13](#主线v1--v13)
  - [V1：朴素 GEMM（基线）](#v1朴素-gemm基线)
  - [V2：Shared Memory Tiling](#v2shared-memory-tiling)
  - [V3：1D Thread Tiling](#v31d-thread-tiling)
  - [V4：2D Thread Tiling](#v42d-thread-tiling)
  - [V5：Coalescing 修复](#v5coalescing-修复)
  - [V6：向量化访存](#v6向量化访存)
  - [V7：WMMA（Tensor Core）](#v7wmmatensor-core)
  - [V8：SMEM Tiling + cp.async 双缓冲](#v8smem-tiling--cpasync-双缓冲)
  - [V9：Warp Specialization](#v9warp-specialization)
  - [V10：Large Tile（128×64）](#v10large-tile12864)
  - [V11：cuBLAS 对照](#v11cublas-对照)
  - [V12：CUTLASS](#v12cutlass)
  - [V13：峰值（128×128×32 + 2×4 warp 分配）](#v13峰值12812832--24-warp-分配)
- [工程专题](#工程专题)
  - [B1a：cp.async 三级缓冲](#b1acpasync-三级缓冲)
  - [B1b：TMA + mbarrier](#b1btma--mbarrier)
  - [B2a：Split-K](#b2asplit-k)
  - [B2b：Stream-K](#b2bstream-k)
  - [B2c：CLC 持久化（Blackwell 硬件 work stealing）](#b2cclc-持久化blackwell-硬件-work-stealing)
  - [B3a：Epilogue 融合](#b3aepilogue-融合)
  - [B4：Block Group（Cluster / DSMEM / TMA 多播）](#b4block-groupcluster--dsmem--tma-多播)
  - [B5：统一内存（数据到达方式）](#b5统一内存数据到达方式)
- [SM100 适配（独立章节）](#sm100-适配独立章节)
  - [硬件前提：sm_121 缺了什么](#硬件前提sm_121-缺了什么)
  - [三代 MMA 指令总览](#三代-mma-指令总览)
  - [wgmma（sm_90a）：A/B 不再过 GPR](#wgmmasm_90aab-不再过-gpr)
  - [tcgen05.mma（sm_100a）：累加器搬进 TMEM](#tcgen05mmasm_100a累加器搬进-tmem)
  - [独立代码文件](#独立代码文件)
- [附录：访存路径速查](#附录访存路径速查)
- [附录：CUDA API 速查](#附录cuda-api-速查)

---

## <font color="#58a6ff">GB10 硬件参数</font>

| 参数 | 值 |
|------|-----|
| 架构 | Blackwell consumer SM (sm_121)，不是数据中心 SM (sm_100) |
| SM 数 | 48（4 GPC × 12 SM/GPC） |
| 算力 | 官方 1 PFLOPS（FP4 稀疏峰值） |
| 显存带宽 | 273 GB/s（LPDDR5X，256-bit，CPU/GPU 共享物理内存） |
| L2 Cache | 24.0 MB |
| 显存 | 128.5 GB（SoC，CPU/GPU 共享物理内存） |
| Shared Memory / Block | 48 KB（默认）/ 100 KB（opt-in 上限 99 KB） |
| Shared Memory / SM | 100 KB |
| Registers / SM | 65536 |
| Max Threads / Block | 1024 |
| Tensor Core | 第 4 代（**只有 `mma.sync` m16n8k16**，fp16×fp16→fp32） |
| TMA | 支持 2D bulk load + mbarrier；**不支持 multicast fan-out**（走微码模拟，慢 5 个数量级） |
| Cluster / DSMEM | 支持，portable 上限 8 CTA（须在同一个 GPC 内）；本项目 B4a 用 2×2=4 CTA。CUTLASS 在 consumer SM 上固定 1×1×1 |
| Tensor Memory (TMEM) | **不支持**（consumer SM 没有 TMEM，这是 tcgen05 编不过的根因） |
| tcgen05 / wgmma | 不支持（tcgen05 需 sm_100a + TMEM；wgmma 需 sm_90a，sm_121 全拒） |

**为什么 cluster 上限是 8 而不是 16**：cluster 不能跨 GPC，GB10 每个 GPC 有 12 个 SM，portable cluster 上限取 8（CUDA 对 consumer SM 的保证值）。B4a 的 2×2 cluster 落在单个 GPC 内。而 TMEM 的缺失是硬件层面的——consumer SM 用 `mma.sync` + 寄存器累加器，数据中心 SM (sm_100) 才有 TMEM + 单线程 `tcgen05.mma` + 2-SM CTA pair，详见 [SM100 适配](#sm100-适配独立章节)。

---

## <font color="#58a6ff">性能数据（4096×4096×4096, FP16→FP32）</font>

测试环境：GB10 (sm_121), 48 SM, 128.5 GB 共享显存, CUDA 12.x。`warmup=5, repeats=20`。

### <font color="#39d0d8">主线 V1 → V13</font>

| Case | 优化点 | Time (ms) | GFLOPS | vs V1 |
|------|--------|-----------|--------|-------|
| V1 | 朴素（基线） | 104.98 | 1309 | 1.00x |
| V2 | + Shared Memory Tiling | 67.13 | 2048 | 1.56x |
| V3 | + 1D Thread Tiling | 29.19 | 4708 | 3.60x |
| V4 | + 2D Thread Tiling | 11.82 | 11624 | 8.88x |
| V5 | + Coalescing 修复 | 11.05 | 12439 | 9.50x |
| V6 | + 向量化访存 | 10.82 | 12705 | 9.70x |
| V7 | + WMMA Tensor Core | 10.12 | 13586 | 10.38x |
| V8 | + cp.async 双缓冲 | 5.08 | 27070 | 20.68x |
| V9 | + Warp Specialization | 4.25 | 32362 | 24.72x |
| V10 | + Large Tile 128×64 | 3.57 | 38541 | 29.44x |
| V11 | cuBLAS（工业级对照） | 2.27 | 60646 | 46.32x |
| V12 | CUTLASS | 3.13 | 43931 | 33.56x |
| V13 | 手写峰值 128×128×32 | 2.67 | 51497 | 39.34x |

### <font color="#39d0d8">工程专题</font>

| Case | 机制 | Time (ms) | GFLOPS | vs V1 |
|------|------|-----------|--------|-------|
| B1a | cp.async 三级缓冲 | 3.92 | 35050 | 26.77x |
| B1b | TMA + mbarrier | 3.08 | 44692 | 34.14x |
| B2a | Split-K | 20.40 | 6739 | 5.15x |
| B2b | Stream-K | 10.64 | 12918 | 9.87x |
| B2c | CLC 持久化 | 4.04 | 34013 | 25.98x |
| B4a | Cluster DSMEM | 10.95 | 12557 | 9.59x |
| B4b | TMA Multicast | 137876 | 1.0 | 0.00x |
| B5a | cudaMallocManaged | 2.75 | 50020 | 39.95x |
| B5b | pageable 直读 (ATS) | 3.91 | 35182 | 28.10x |

**B3a 单独对照（基线 = unfused）**：

| Case | Time (ms) | GFLOPS | vs unfused |
|------|-----------|--------|------------|
| B3a unfused | 3.07 | 44705 | 1.00x |
| B3a fused | 2.60 | 52855 | 1.18x |

---

## <font color="#58a6ff">Case 设计</font>

**矩阵形状**：默认 `M=N=K=4096`（方阵），可缩放到 2048/1024。

**数据类型**：输入 A/B 为 `__half`（fp16），累加器和输出 C 为 `float`（fp32）。这是 Tensor Core 最典型的配置——fp16 乘法 + fp32 累加，兼顾精度和算力。

**为什么选 4096**：GB10 的 L2 是 24 MB。A+B+C 三个矩阵在 fp16/fp32 下：
- A + B（fp16）：`2 × 4096 × 4096 × 2B = 64 MB`
- C（fp32）：`4096 × 4096 × 4B = 64 MB`
- Working set = 128 MB，是 L2 的 **5.3 倍**

这保证了数据**无法被 L2 兜底**。如果矩阵太小（如 1024，working set 仅 8 MB，完全在 L2 里），所有 global load 都命中 cache，coalescing、smem tiling、cp.async 双缓冲等优化的效果会被 L2 的延迟掩盖——看不出差异。4096 让 working set 远超 L2，每次 global load 都真打 DRAM，优化的每一点改进都直接反映在数字上。

**K=4096**：保证 K 维足够长，让流水线（双缓冲/三级缓冲）有足够的轮数摊薄 fill/drain 开销。K 太短（如 64）时流水线还没填满就结束了，看不出流水线的效果。

**方阵 M=N**：简化对照，避免 M≠N 时 tile 形状选择引入额外变量。教学项目每次只改一个变量。

---

## <font color="#58a6ff">主线：V1 → V13</font>

### <font color="#39d0d8">V1：朴素 GEMM（基线）</font>

**缘由**：最直白的实现——每个线程算 C 的一个元素，三重循环。建立基线：后面所有优化都拿 V1 当分母，所以这里故意不用任何技巧，让每个数字都能归因到单一改动。

**核心**：
```cpp
int row = blockIdx.y * 16 + threadIdx.y;   // 线程直接映射到 C 的一个元素 ⭐
int col = blockIdx.x * 16 + threadIdx.x;   // 没有 tile、没有复用、没有 smem ⭐
float sum = 0;
for (int k = 0; k < K; k++)
    sum += __half2float(A[row*K+k]) * __half2float(B[k*N+col]);  // 2 次全局 load / 1 次 FMA ⭐
C[row*N+col] = sum;
```

**本质**：每个线程读 `A[i][0..K]` 和 `B[0..K][j]` 各一遍，算一个 `C[i][j]`。A 的同一行被 N 个线程重复读，B 的同一列被 M 个线程重复读——global memory 流量是 `O(M×N×K)`，计算也是 `O(M×N×K)`，计算/访存比 = 1。GPU 的算力远高于带宽，这个比值太低，完全卡在访存上。

**解决**：无。起点。

**性能**：104.98 ms, 1309 GFLOPS, 1.00x

---

### <font color="#39d0d8">V2：Shared Memory Tiling</font>

**缘由**：V1 每次读 A/B 都走 global memory，同一个 A 元素被 N 个线程重复读。把 tile 放进 shared memory，让一个 block 内的线程协作加载一次、然后反复复用——用片上 SRAM 的容量换掉 L2/HBM 的带宽。

**核心**：
```cpp
__shared__ float sA[BLOCK_M][BLOCK_K];   // 片上暂存, 一个 tile 全 block 共享 ⭐
__shared__ float sB[BLOCK_K][BLOCK_N];

for (int bk = 0; bk < K; bk += BLOCK_K) {
    sA[ty][tk] = A[...];  sB[tk][tx] = B[...];  // 协作加载: 全 block 一起搬一个 tile ⭐
    __syncthreads();                             // 等 tile 写完才能读 ⭐
    for (int k = 0; k < BLOCK_K; k++)
        sum += sA[ty][k] * sB[k][tx];           // 同一个 A/B 值被多次复用 ⭐
    __syncthreads();                             // 等所有人读完才能覆盖下一 tile ⭐
}
```

**本质**：用 smem 容量换 global 带宽。一个 `BLOCK_M×BLOCK_K` 的 A tile 被 `BLOCK_N` 个线程复用，一个 `BLOCK_K×BLOCK_N` 的 B tile 被 `BLOCK_M` 个线程复用。global memory 流量从 `O(M×N×K)` 降到 `O(M×K + K×N)`（每个 A/B 元素全局只读一次），计算/访存比从 1 提升到 `BLOCK_M×BLOCK_N / 2`。

**解决**：global memory 带宽瓶颈。每个 A/B 元素从全局只读一次，在 smem 里复用 `BLOCK_K` 次。

**性能**：67.13 ms, 2048 GFLOPS, 1.56x

---

### <font color="#39d0d8">V3：1D Thread Tiling</font>

**缘由**：V2 虽然数据进了 smem，但每个线程仍只算一个输出元素——读一次 A 只做一次乘加。让每个线程沿 N 方向多算几个元素，把读进寄存器的一次 A 值摊到多个输出上。

**核心**：每个线程负责 `TM` 个输出列，在 smem tile 内做微型 GEMM。

```cpp
float acc[TM] = {0};        // 累加器放寄存器, 不占 smem ⭐
for (int k = 0; k < BLOCK_K; k++) {
    float a = sA[ty][k];    // 读一次 A 到寄存器 ⭐
    for (int i = 0; i < TM; i++)
        acc[i] += a * sB[k][tx + i];  // 同一份 a 复用 TM 次, 算 TM 个输出 ⭐
}
```

**本质**：用寄存器换 smem 带宽。一个线程读一次 smem 的 A 行/B 列，用它算 `TM` 个输出——smem 读次数从 `O(M×N×K)` 降到 `O(M×N×K / TM)`。累加器 `acc[TM]` 放在寄存器里，不占 smem。代价是寄存器压力上升（每线程多 `TM` 个 float 寄存器）。

**解决**：提高每线程的计算/访存比。

**性能**：29.19 ms, 4708 GFLOPS, 3.60x

---

### <font color="#39d0d8">V4：2D Thread Tiling</font>

**缘由**：V3 只沿一个方向展开，A 复用 `TM` 次但 B 仍然每个输出读一遍。2D tiling 让每线程同时负责一个 `TM×TN` 的输出块，用外积让 A 和 B 各读一次就产出整块结果——两个维度同时复用。

**核心**：
```cpp
float acc[TM][TN] = {0};           // 4×4 = 16 个累加器全在寄存器 ⭐
for (int k = 0; k < BLOCK_K; k++) {
    float a = sA[ty][k];  float b = sB[k][tx];  // A/B 各读一次 ⭐
    for (int i = 0; i < TM; i++)
        for (int j = 0; j < TN; j++)
            acc[i][j] += a_frag[i] * b_frag[j];  // 外积: 一次读, TM×TN 次用 ⭐
}
```

**本质**：用 GPR（寄存器）换 smem 访存次数。外积的核心是：读一次 A 的 `TM` 个值和 B 的 `TN` 个值，做 `TM×TN` 次乘加——A 和 B 各只读一次，复用 `TN`/`TM` 次。V3 里 A 读一次只复用 1 次（算一个输出），V4 里 A 读一次复用 `TN` 次。代价是 `TM×TN` 个寄存器存累加器（如 4×4 = 16 个 float = 64 字节寄存器）。

**解决**：进一步提高计算/访存比——从 V3 的 `TM` 倍提升到 `TM×TN` 倍。

**性能**：11.82 ms, 11624 GFLOPS, 8.88x

---

### <font color="#39d0d8">V5：Coalescing 修复</font>

**缘由**：V4 里 B 的加载映射让 warp 内 32 线程读到不连续的 global 地址——原本一次 128B 事务能取回的数据，被拆成 32 次独立事务，带宽利用率掉到 1/32。这只是访存模式的问题，算法不用改。

**核心**：修正线程→元素的映射，让一个 warp 的 32 个线程读连续地址。

```cpp
// V4 (非合并): 线程按行号映射, warp 内地址跨步 N → 32 个独立事务
float b = sB[k][tx];  // 地址步长不对, 一次 load 变成 32 次 ⭐

// V5 (合并): 把连续列分配给 warp 内相邻线程
int col = blockIdx.x * BLOCK_N + (threadIdx.x % 32) * 4;  // 相邻线程读相邻地址 ⭐
sB[ty][tx] = B[row * N + col];                            // 32 线程一次 128B 事务取回 ⭐
__syncthreads();
float b = sB[k][tx];  // smem 侧读
```

**本质**：GPU 的 global memory 按 128 字节事务传输。32 线程各读 4 字节，如果地址连续（128 字节内），一个事务就完成；如果不连续，每个线程触发一个事务，带宽利用率掉到 1/32。这不是算法问题，是硬件对访存模式的硬性要求——warp 内 32 线程必须访问连续地址才能合并成一个事务。

**解决**：global memory 合并访问，带宽利用率从 1/32 恢复到 1。

**性能**：11.05 ms, 12439 GFLOPS, 9.50x

---

### <font color="#39d0d8">V6：向量化访存</font>

**缘由**：V5 已经合并访问，但每条 load 指令仍只搬 4 字节。LSU 每周期能发射一条 128 位 load，只用 32 位等于浪费 75% 的发射槽。用 `half4`/`float4` 把 4 个元素打包成一次访问。

**核心**：
```cpp
half4 a4 = *reinterpret_cast<const half4*>(&A[...]);   // 一条指令读 4 个 half = 8B ⭐
float4 out4 = ...;
*reinterpret_cast<float4*>(&C[...]) = out4;            // 一条指令写 4 个 float = 16B ⭐
// 前提: 地址 16B 对齐, 否则 CUDA 会退回标量路径 ⭐
```

**本质**：用一条指令读 4 个元素，减少指令发射开销和地址计算开销。数据量没变（还是 4×4=16 字节），但指令数从 4 条降到 1 条。GPU 的 LSU（Load/Store Unit）每个周期每线程能发射一条 128 位 load，向量化让它满载——不向量化时每条指令只搬 32 位，LSU 利用率 25%。

**解决**：减少访存指令数，提高 LSU 利用率。

**性能**：10.82 ms, 12705 GFLOPS, 9.70x

---

### <font color="#39d0d8">V7：WMMA（Tensor Core）</font>

**缘由**：V1-V6 再怎么优化访存，用的还是 CUDA Core 的标量 FMA，峰值算力远低于 Tensor Core。V7 换赛道——用 WMMA API 发射 `mma.sync`，让专用矩阵乘加单元干活。这是整条主线里第一次换硬件单元。

**核心**：
```cpp
using namespace nvcuda;
wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

wmma::load_matrix_sync(a_frag, A + ..., K);   // 数据按 fragment 布局装进寄存器 ⭐
wmma::load_matrix_sync(b_frag, B + ..., N);   // B 要求列优先布局 ⭐
wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);  // 一条指令 = 16×16×16 矩阵乘加 ⭐
wmma::store_matrix_sync(C + ..., c_frag, N, wmma::mem_row_major);
```

**本质**：从标量 FMA 切到矩阵 FMA。一条 `mma.sync m16n8k16` 指令算 16×8×16 = 2048 次乘加，而 CUDA Core 的 FMA 一条只算 1 次。Tensor Core 是专用矩阵乘加单元，一个 SM 里有 4 个，每个周期算 2048 次乘加——CUDA Core 一个周期算 32 次（32 线程 × 1 FMA）。算力差距 64 倍。代价是数据必须按 fragment 的布局要求排好（A 行优先、B 列优先等），不能像标量 FMA 那样任意访问。

**解决**：从 CUDA Core 切换到 Tensor Core，峰值算力提升一个量级。

**性能**：10.12 ms, 13586 GFLOPS, 10.38x

---

### <font color="#39d0d8">V8：SMEM Tiling + cp.async 双缓冲</font>

**缘由**：V7 从 global memory 直接读到 fragment，每次都用计算等待访存。V8 引入三个改动叠加：smem tile 做缓冲、`cp.async` 异步搬运（global→smem 不经寄存器）、双缓冲让加载与计算流水线重叠。

**核心**：
```cpp
__shared__ __half sA[2][BLOCK_M][TILE_K];  // 双缓冲: 两份 smem 轮流用 ⭐
__shared__ __half sB[2][TILE_K][BLOCK_N];

__pipeline_memcpy_async(sA[buf] + ..., A + ..., 8);  // global→smem 直达, 不占寄存器 ⭐
__pipeline_commit();

wmma::mma_sync(c_frag, a_frag[1-buf], b_frag[1-buf], c_frag);  // 算当前 tile ⭐
__pipeline_wait_prior(1);  // 只等最老的那次搬运, 新的还在飞 ⭐
```

**本质**：用 smem 容量（2 倍）换延迟隐藏。双缓冲让"加载第 N 轮"和"计算第 N-1 轮"同时进行——加载走 TMA/LSU 通路，计算走 Tensor Core，两条通路硬件独立，可以真正并行。`cp.async` 的关键是不经寄存器中转（global → smem 直达），否则加载会占用寄存器读写端口，和计算抢资源。代价是 smem 用量翻倍。

**解决**：访存延迟隐藏（加载与计算重叠）。

**性能**：5.08 ms, 27070 GFLOPS, 20.68x

---

### <font color="#39d0d8">V9：Warp Specialization</font>

**缘由**：V8 里每个 warp 既要发 cp.async 又要发 mma，两条通路互相打断——加载时 Tensor Core 空转，计算时 LSU 空转。把 warp 按角色拆开：生产者只加载、消费者只计算，让 LSU 和 Tensor Core 各自满载。

**核心**：2 个 warp 生产（cp.async 加载 smem），8 个 warp 消费（WMMA 计算），用 `__syncthreads()` 协调。

```cpp
const int PRODUCER_WARPS = 2, CONSUMER_WARPS = 8;
const int warp_id = threadIdx.x / 32;

if (warp_id < PRODUCER_WARPS) {
    // 生产者: 只发 cp.async, 不碰 Tensor Core ⭐
    for (int bk = buf; bk < K_tiles; bk += 2) {
        __pipeline_memcpy_async(sA[bk % 2] + ..., A + ..., 8);  // LSU 持续满载 ⭐
        __pipeline_commit();
        __syncthreads();  // 通知消费者: 这一级数据就绪 ⭐
    }
} else {
    // 消费者: 只发 mma_sync, 不管加载 ⭐
    for (int bk = 0; bk < K_tiles; bk++) {
        __syncthreads();  // 等生产者就绪信号 ⭐
        wmma::load_matrix_sync(a_frag, sA[bk % 2] + ..., 16);
        wmma::load_matrix_sync(b_frag, sB[bk % 2] + ..., 16);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);  // Tensor Core 持续满载 ⭐
    }
}
```

**本质**：用 warp 间的分工换流水线深度。V8 里每个 warp 既要加载又要计算，加载时计算单元空转，计算时加载单元空转。Warp specialization 让生产者 warp 一直发 cp.async（LSU 满载），消费者 warp 一直发 mma（Tensor Core 满载）——两条通路各自满载，不互相打断。代价是同步开销增加，且生产者 warp 不参与计算，少了 2/10 的计算吞吐。

**解决**：流水线效率——生产者和消费者各自专注，减少 warp 间的互相等待。

**性能**：4.25 ms, 32362 GFLOPS, 24.72x

---

### <font color="#39d0d8">V10：Large Tile（128×64）</font>

**缘由**：V9 的流水线已经跑顺，但 64×64 的 tile 太小——启动时灌满流水（fill）和结束时排空（drain）的轮数占比过高，主循环太短。把 tile 放大到 128×64，主循环轮数翻倍，fill/drain 的占比减半。

**核心**：
```cpp
const int BLOCK_M = 128, BLOCK_N = 64, BLOCK_K = 16;  // tile 面积翻倍 ⭐
const int WARP_M = 2, WARP_N = 1;  // 每 warp 多算 fragment, 提高计算密度 ⭐

nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>
    c_frag[WARP_M][WARP_N];  // 累加器仍在寄存器, 但每 warp 多一份 ⭐
```

**本质**：用 tile 面积换流水线 fill/drain 占比。流水线启动时要先灌满 N 级缓冲（fill），结束时最后 N 级要排空（drain），这两段没有计算重叠。tile 越大，主循环轮数越多，fill/drain 占比越低。64×64 tile 有 4 轮 K-tile，fill/drain 占 2/4 = 50%；128×64 有 8 轮，占 2/8 = 25%。代价是 smem 和寄存器用量增加。

**解决**：增大 tile 面积，提高计算/流水线开销比。

**性能**：3.57 ms, 38541 GFLOPS, 29.44x

---

### <font color="#39d0d8">V11：cuBLAS 对照</font>

**缘由**：写一个能打的 GEMM，得知道工业级基线在哪。cuBLAS 内部预编译了几百个针对不同形状调优的 kernel，运行时查表选最快的——这是手写 kernel 要对标的上限。代价是它只认列主序，行主序输入得用转置性质绕路。

**核心**：
```cpp
// 行主序 C=A×B 等价于列主序 C^T = B^T × A^T ⭐
cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
             N, M, K,            // M/N 交换: 用列主序表达行主序 ⭐
             &alpha, dB, N,      // B 放前面 (变成 B^T) ⭐
             dA, K, &beta, dC, N,
             CUBLAS_COMPUTE_32F, ...);  // fp32 累加, 口径和手写一致 ⭐
```

**本质**：行主序的 `A[M×K] × B[K×N]` 在内存里和列主序的 `A^T[K×M] × B^T[N×K]` 是同一块数据。利用矩阵转置性质 `(A×B)^T = B^T × A^T`，把行主序 GEMM 转成 cuBLAS 的列主序调用——A 和 B 交换位置，M 和 N 交换。cuBLAS 内部预编译了几百个针对不同形状优化的 kernel，运行时查表选最快的。

**解决**：提供工业级性能对照。

**性能**：2.27 ms, 60646 GFLOPS, 46.32x

---

### <font color="#39d0d8">V12：CUTLASS</font>

**缘由**：cuBLAS 是黑盒，看不到它为什么快。CUTLASS 把同样的优化做成 C++ 模板——tile 形状、warp 分配、MMA 指令、流水线级数全部是模板参数，编译期实例化成专属 kernel。用它对比"手写调参"和"模板生成"的差距。

**核心**：
```cpp
using Gemm = cutlass::gemm::device::Gemm<
    half_t, RowMajor,        // A 的类型 + 布局
    half_t, RowMajor,        // B 的类型 + 布局
    float,   RowMajor,       // C
    float,                   // accumulator 类型: fp32 ⭐
    OpClassTensorOp, Sm80,   // 走 Tensor Core, 架构标签 ⭐
    GemmShape<128,128,32>,   // Threadblock tile ⭐
    GemmShape<64,64,32>,     // Warp tile: 每 warp 分摊的份额 ⭐
    GemmShape<16,8,16>,      // InstructionShape: 决定底层 MMA 指令 ⭐
    LinearCombination<...>,  // epilogue 可融合 Bias/ReLU ⭐
    GemmIdentitySwizzle<...>,// block→tile 映射, 影响 L2 局部性
    2                        // stages: 双缓冲 ⭐
>;
```

#### CUTLASS 3.x 写法（CollectiveBuilder）

2.x 的 `device::Gemm` 要手工填 10 个模板参数（tile/warp/instruction shape、swizzle、stages...），填错一个就编译失败或性能塌方。3.x 改成用两个 **CollectiveBuilder** 分别构造 mainloop 和 epilogue，只给"架构 + 数据类型 + tile 形状"，其余由 builder 按架构推导。下面是 CUTLASS 仓库 `examples/71_blackwell_gemm_with_collective_builder.cu` 的骨架（架构标签按本机 sm_121 写成 `Sm120`；示例原版是 `Sm100` 数据中心卡）：

> **本机（GB10 / sm_121）限制**：CUTLASS 4.8 支持 3.x 框架（`arch::Sm120` + `KernelScheduleAuto`），但 `sm120_mma_builder` 的 TMA warp-specialized mainloop **只实现了 F8F6F4 MMA**——fp8（e4m3）走 3.x 编译通过，fp16→f32 编译报错 `SM120 TmaWarpSpecialized builder currently only supports F8F6F4 MMA`。所以本项目的 fp16 GEMM（V12）只能用 2.x `device::Gemm` + `Sm80` tag；下面的 3.x 示例在本机需要把 `ElementA/B` 换成 `float_e4m3_t` 才能编。

```cpp
// 1) 只指定架构、数据类型、MMA tile、cluster 形状；调度和 stages 交给 builder 自动推 ⭐
//    本机 fp8 示例：fp16 在 sm_121 上不支持 3.x mainloop ⭐
using ElementA = cutlass::float_e4m3_t;
using LayoutA  = cutlass::layout::RowMajor;
constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;  // 16B 对齐才能用 TMA ⭐
using MmaTileMNK    = cute::Shape<cute::_128, cute::_128, cute::_64>;   // MMA tile ⭐
using ClusterShapeMNK = cute::Shape<cute::_1, cute::_1, cute::_1>;      // cluster 形状 ⭐

// 2) mainloop builder：给数据类型 + tile，自动推导 MMA 指令 / smem 布局 / 流水线级数 ⭐
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp,   // 架构 + op class: 本机是 Sm120 ⭐
    ElementA, LayoutA, AlignmentA,                          // A: 类型/布局/对齐
    cutlass::float_e4m3_t, LayoutB, AlignmentB,             // B: sm_121 只支持 F8F6F4 ⭐
    float,                                                  // accumulator 类型 ⭐
    MmaTileMNK, ClusterShapeMNK,                            // tile + cluster ⭐
    cutlass::gemm::collective::StageCountAuto,              // stages 自动推导 ⭐
    cutlass::gemm::collective::KernelScheduleAuto           // 调度自动推导 ⭐
>::CollectiveOp;

// 3) epilogue builder：给 Element/布局 + 融合操作，自动推导 epilogue 调度和 tile ⭐
using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp,   // 与 mainloop 同架构 ⭐
    MmaTileMNK, ClusterShapeMNK,
    cutlass::epilogue::collective::EpilogueTileAuto,        // epilogue tile 自动 ⭐
    float, float,                                          // accumulator / compute 类型
    ElementC, LayoutC, AlignmentC,
    ElementD, LayoutD, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto,    // 调度自动 ⭐
    cutlass::epilogue::fusion::LinearCombination<...>       // 融合操作 (Bias/ReLU) ⭐
>::CollectiveOp;

// 4) 拼成 kernel + device 适配器
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    cute::Shape<int,int,int,int>, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;  // ⭐
```

**哪些参数可以不传（交给 builder 自动推导）**：

| 2.x 里手工填的参数 | 3.x 里怎么省 |
|---|---|
| InstructionShape（底层 MMA 指令） | builder 按架构 + 数据类型自动选（Sm100 选 `tcgen05`，Sm90 选 `wgmma`，Sm80 选 `mma.sync`）⭐ |
| WarpShape（warp 分工） | 由 `KernelScheduleAuto` 推导 ⭐ |
| stages（流水线级数） | `StageCountAuto` / `StageCountAutoCarveout` 根据 smem 剩余空间自动算 ⭐ |
| smem 布局 / swizzle 模式 | 由 builder 按 tile 和架构选，不用手写 ⭐ |
| mainloop / epilogue 调度 | `KernelScheduleAuto` / `EpilogueScheduleAuto` 按架构选（warp-specialized 等）⭐ |
| epilogue tile | `EpilogueTileAuto` 自动 ⭐ |

**仍必须显式给的**：架构标签（`Sm100`/`Sm90`/`Sm80`）、Element 类型、Layout、16B 对齐值、accumulator 类型、MMA tile 形状、cluster 形状。这些决定 kernel 的正确性/收益，builder 不替你猜。

**本质**：编译期决策 vs 运行时决策。CUTLASS 用 C++ 模板把 tile 大小、流水线级数、MMA 指令类型等全部推到编译期——编译器实例化出针对这组参数的专属 kernel，没有运行时分支。3.x 的 CollectiveBuilder 更进一步：只给架构标签 + 数据类型 + tile 形状，自动推导出该架构的正确 MMA 指令、smem 布局、流水线级数。代价是编译时间长，且换参数要重新编译。

#### CUTLASS profiler：找最优 tile 配置

手写 or builder 都要选 tile。profiler 能一次扫出某个形状下所有编译进去的 GEMM kernel 的实测性能，按 GFLOPS 排序——直接告诉你哪个 tile 配置最快，不用手工试。

**编译**（profiler 不是默认目标，要单独 make）：
```bash
cd third_party/cutlass
cmake -S . -B build -DCUTLASS_NVCC_ARCHS=121   # 本机 GB10 是 sm_121 ⭐
make -C build cutlass_profiler -j$(nproc)
```

**运行**（扫 4096³ fp16→fp32，只测 tensorop，输出到 CSV）：
```bash
./build/tools/profiler/cutlass_profiler \
    --operation=Gemm \
    --m=4096 --n=4096 --k=4096 \
    --A=f16:row --B=f16:column --C=f32:column \
    --accum=f32 --op_class=tensorop \
    --providers=cutlass \
    --profiling-iterations=20 \
    --output=gemm_4096.csv
```

**预期输出**（CSV，每行一个 kernel，按耗时排序，`Runtime` 单位是 ms）：

```csv
Problem,Provider,OperationKind,Operation,Disposition,Status,gemm_kind,m,n,k,A,B,C,alpha,beta,...,op_class,accum,cta_m,cta_n,cta_k,stages,cluster_m,cluster_n,...,Runtime,GFLOPs
Problem-1,CUTLASS,gemm,cutlass_tensorop_s1688f16gemm_128x128_32x4_nn_align8,passed,success,universal,4096,4096,4096,f16:row,f16:column,f32:column,1,0,...,tensorop,f32,128,128,32,4,1,1,...,2.31,59588
Problem-1,CUTLASS,gemm,cutlass_tensorop_s1688f16gemm_256x128_32x3_nn_align8,passed,success,universal,4096,4096,4096,f16:row,f16:column,f32:column,1,0,...,tensorop,f32,256,128,32,3,1,1,...,2.44,56402
```

读法：
- `Operation` 字段里的 `128x128_32x4` 就是 tile M/N/K 和 stages——profiler 直接告诉你哪个组合最快 ⭐
- `Runtime` 是该 kernel 耗时（ms），`GFLOPs` 是实测算力；排最前面的就是最优配置
- `Disposition=passed` 表示正确性验证通过；`failed` 的要排除
- 用 `--kernels=` 可以只看匹配的 kernel 名（如 `--kernels=.*f16gemm.*`），避免扫太多

**解决**：展示模板库如何自动生成最优 kernel；profiler 提供 tile 配置的实测选型手段。

**性能**：3.13 ms, 43931 GFLOPS, 33.56x

---

### <font color="#39d0d8">V13：峰值（128×128×32 + 2×4 warp 分配）</font>

**缘由**：V10 的 128×64 tile 还没把 Tensor Core 和寄存器/smem 吃满。V13 放大到 128×128×32，让每 warp 扛 2×4 个 fragment，把 smem 和寄存器同时推到上限——这是手工调参能到的终点。

**核心**：
```cpp
const int BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32;  // tile 再翻倍 ⭐
const int WARP_M = 2, WARP_N = 4;  // 每 warp 8 个 fragment ⭐

nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>
    c_frag[WARP_M][WARP_N];  // 8 份累加器, 逼近寄存器墙 ⭐

// K-tile=32: 每轮 16KB smem, 双缓冲 32KB → 逼近 smem 上限 ⭐
// tile 再大就放不下了, 这是硬件资源的天花板 ⭐
```

**本质**：tile 大小逼近寄存器/smem 上限。128×128 的输出 tile 需要 8 个 warp 各算 16×16 的 fragment，每 warp 累加器占 8×16×4 = 512 字节寄存器——8 个 warp 共 4 KB，加上 A/B fragment 的寄存器，逼近每 SM 64 KB 寄存器墙。K-tile=32 让每轮 cp.async 搬 128×32+32×128 = 16 KB smem，双缓冲要 32 KB——逼近 smem 上限。tile 再大就放不下了，这是硬件资源的天花板。

**解决**：逼近硬件峰值算力。

**性能**：2.67 ms, 51497 GFLOPS, 39.34x

---

## <font color="#58a6ff">工程专题</font>

### <font color="#39d0d8">B1a：cp.async 三级缓冲</font>

**缘由**：V8 双缓冲只有一轮余量——如果某次加载比计算慢，算完当前 tile 就得干等下一轮加载完。三级缓冲让加载领先计算两轮，即使偶尔一次加载慢了，还有中间那一轮顶上。

**核心**：
```cpp
__shared__ __half sA[3][BLOCK_M][TILE_K];  // 三缓冲, 多一份 smem ⭐
// 启动时预加载 2 轮, 之后每轮:
__pipeline_wait_prior(2);              // 只等最旧的那次搬运, 新的 2 次还在飞 ⭐
__pipeline_memcpy_async(sA[t+2], ...); // 补发第 t+2 轮, 维持三级不断流 ⭐
mma_sync(...);                         // 算第 t 轮, 用计算盖住搬运延迟 ⭐
```

**本质**：用更多 smem（3 倍）换零气泡。双缓冲的问题：计算第 N 轮时加载第 N+1 轮——但第 N 轮算完后，第 N+1 轮可能还没加载完（加载比计算慢），要等。三级缓冲让加载领先计算两轮：计算第 N 轮时第 N+1 轮已就绪、第 N+2 轮在加载——即使某轮加载慢了，计算还有一轮余量可以继续。代价是 smem 用量 3 倍。

**解决**：双缓冲的流水线气泡。

**性能**：3.92 ms, 35050 GFLOPS, 26.77x

---

### <font color="#39d0d8">B1b：TMA + mbarrier</font>

**缘由**：`cp.async` 搬一个 tile 要线程发几十条指令（逐行算地址、逐行发 load）。TMA（Tensor Memory Accelerator）把整个 tile 的维度、步长、边界编码进 host 端描述符，kernel 里一条指令就搬完——地址计算和边界处理由硬件做。

**核心**：
```cpp
// host 端: 把 tile 形状编码进描述符, kernel 里不用再算地址 ⭐
cuTensorMapEncodeTiled(&tmapA, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
                       A, dims, strides, box, elem, ...);

// kernel 里单线程发一条指令搬整个 tile ⭐
cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
    [smem_ptr], [tmap, {x, y}], [mbar];  // 硬件算地址/判边界/填零 ⭐
mbarrier.try_wait.parity(...)            // 精确等这块 smem 的数据到齐 ⭐
```

**本质**：把地址计算挪到 host 端，kernel 只发一条指令。`cp.async` 每搬一行要线程算地址、发指令、等完成——128 行要 128 条指令。TMA 把整个 tile 的形状（维度、步长、边界）编码进描述符，host 端构造好，kernel 里一条指令搬整个 tile——地址计算、边界处理全由 TMA 引擎硬件完成。mbarrier 替代 `__pipeline_wait_prior`，精确跟踪"这块 smem 的数据到齐了没"。代价是 host 端要预构造描述符（不能动态改形状）。

**解决**：`cp.async` 的逐行开销 + 地址计算开销（挪到 host 端描述符）。

**性能**：3.08 ms, 44692 GFLOPS, 34.14x

---

### <font color="#39d0d8">B2a：Split-K</font>

**缘由**：当 tile 数 < SM 数时（如 512×512 只有 16 个 tile vs 48 个 SM），GPU 饿肚子。把 K 也切开，多个 block 各算一段 K，最后规约。

**核心**：
```cpp
dim3 grid(tiles_n, tiles_m, split_k);  // grid.z 多一维, 用 z 切 K ⭐
int k_start = blockIdx.z * (K / split_k);
int k_end   = k_start + K / split_k;   // 每个 block 只算这段 K ⭐
for (int k = k_start; k < k_end; k += BK) mma_sync(...);
C_part[blockIdx.z * M * N + ...] = partial;  // 部分和写到独立缓冲 ⭐
// 第二个 kernel: C[i] = sum_z C_part[z][i] ⭐
```

**代价**：`split_k` 是写死的参数——猜大了多付一份部分和规约，猜小了补不出并行度。额外要 `split_k × M × N × 4` 字节显存。

**本质**：用额外显存 + reduce kernel 换并行度。tile 数不够时 SM 空转——把 K 切开让多个 block 算同一个 tile 的不同 K 段，grid 从 `tiles_m×tiles_n` 涨到 `tiles_m×tiles_n×split_k`，填满 SM。代价两方面：①额外 `split_k×M×N×4` 字节显存存部分和；②第二个 kernel 要读 `split_k` 份部分和求和（reduce），这是纯开销——没有计算，只有读写。`split_k` 是写死的参数，猜大了多付 reduce，猜小了补不出并行度。

**解决**：tile 数 < SM 数时的并行度不足。

**性能**：20.40 ms, 6739 GFLOPS, 5.15x

---

### <font color="#39d0d8">B2b：Stream-K</font>

**缘由**：Split-K 的 `split_k` 是个要猜的全局参数——猜错就浪费。Stream-K 干脆不猜：把 `(tile, K-tile)` 当最小工作单元，总单元数按 block 数均分，每个 block 拿到的区间可以跨 tile 边界，长度不必整除。

**核心**：
```cpp
long long units_per_block = total_units / gridDim.x;      // 均分, 不用猜 ⭐
long long begin = blockIdx.x * units_per_block;
long long end = min(begin + units_per_block, total_units);

while (begin < end) {
    int tile_idx = begin / k_tiles;                        // 区间可能跨 tile 边界 ⭐
    bool owns_full_tile = (本 block 独占该 tile 的所有 K 段);
    if (owns_full_tile) store_matrix_sync(C + ..., c_frag, ...);  // 独占直接写 ⭐
    else atomicAdd(&C[row * N + col], partial);            // 跨界才 atomic 合并 ⭐
}
```

**本质**：用 memset + atomic 换掉静态猜测。Split-K 的 `split_k` 是全局统一的切分粒度——K=8192 切 4 份每段 2048，但如果最优切分是 3.5 份（K 不能整除），只能选 3 或 4，都不最优。Stream-K 不固定切分粒度，而是把 `(tile, K-tile)` 作为最小单元（16384 个），按 `total_units / grid` 均分给每个 block——每个 block 拿到的区间可以跨 tile 边界，长度不必相同，不需要 K 整除。代价是跨边界的 block 要用 `atomicAdd` 合并部分和到 C（不能直接 store），所以 C 要预先 memset 清零。

**代价**：memset 清零 C + 分界 tile 的 atomic 竞争 + 每换 tile 的流水线 fill/drain。

**解决**：Split-K 的静态猜测问题。tile < SM 时补并行度，tile > SM 时也能用（代价高于朴素 GEMM）。

**性能**：10.64 ms, 12918 GFLOPS, 9.87x

---

### <font color="#39d0d8">B2c：CLC 持久化（Blackwell 硬件 work stealing）</font>

**缘由**：B2b Stream-K 的三项代价（memset、atomicAdd、fill/drain）都源于软件在调度工作。Blackwell 的 CLC（Cluster Launch Control）提供硬件指令，让运行中的 block 直接取消队列里还没启动的 block、接管它的 tile——不需要软件计数器。

**核心**：
```cpp
while (true) {                                    // 持久化 block, 不退出 ⭐
    compute_tile(A, B, C, ...);                   // 独占整个 tile, 直接 store ⭐
    clusterlaunchcontrol_try_cancel(&result, &bar);  // 硬件取消一个 pending block ⭐
    if (!canceled) break;                         // 队列空了才退出
    tile_idx = get_canceled_ctaid(result);        // 拿到被取消 block 的 tile, 继续算 ⭐
}
```

**CLC 实际只省了两件事**：
1. **block 启动开销**：被取消的 block 不启动，省寄存器/smem 初始化。
2. **不需要 atomicAdd/memset**：每个 block 独占整个 tile，直接 store。

**CLC 不做什么**：
- 不做负载均衡（硬件调度器本来就会把 pending block 塞到空闲 SM）
- 不做 smem 复用（try_cancel 抢到的 tile 随机，不保证相邻）
- 不能抢占运行中的 block（只取消队列里没启动的）

**本质**：用硬件指令取消 block，省启动开销。GPU launch 一个 block 要分配寄存器、初始化 smem、建线程调度上下文（约 1-5μs）。朴素 GEMM 的 1024 个 block 各启动一次；CLC launch 1024 个 block，但 48 个 SM 上先启动的 block 算完后用 `try_cancel` 取消队列里没启动的 block，拿走它的 tile 继续算——实际只有 48 个 block 真正启动，省掉 976 次启动开销。`try_cancel` 是硬件指令，不走 global memory，不需要 atomic 计数器。在标准方阵 GEMM 上几乎没有额外价值（和基准持平），主要展示 Blackwell 硬件 work stealing 指令的用法。

**解决**：省 block 启动开销 + 避免 atomicAdd。

**性能**：4.04 ms, 34013 GFLOPS, 25.98x

---

### <font color="#39d0d8">B3a：Epilogue 融合</font>

**缘由**：真实网络里 GEMM 后面几乎总跟着 bias + ReLU。分开写要三个 kernel、C 被反复读写；把后处理折叠进 GEMM 的 epilogue，累加结果还在寄存器里时就做完，只写回一次全局内存。

**核心**：
```cpp
// 不融合: GEMM 写 C → bias kernel 读 C 写 C → ReLU kernel 读 C 写 C (5 次全局访存)
// 融合: 累加器还在寄存器里就做完后处理 ⭐
float v = alpha * dot(A, B) + beta * C[i] + bias[i];  // bias 从 global 读一次 ⭐
C[i] = fmaxf(0.0f, v);                                 // ReLU 在寄存器完成 ⭐
float4 out = ...;  *reinterpret_cast<float4*>(&C[i]) = out;  // 一次写 4 个结果 ⭐
```

**本质**：把 epilogue 的全局读写折叠成一次写。不融合时，GEMM kernel 写 C（一次写），bias kernel 读 C + 写 C（一次读 + 一次写），ReLU kernel 读 C + 写 C（又一次读 + 一次写）——C 的每个元素被读写 5 次。融合后，GEMM 的累加结果在寄存器里直接做 bias + ReLU，只写 C 一次——5 次全局访存变 1 次。bias 从 global memory 读一次（每个元素只读一次，不重复）。

**解决**：减少 epilogue 的全局内存往返。

**性能**：fused 2.60 ms / 52855 GFLOPS / 40.37x，unfused 3.07 ms / 44705 GFLOPS / 34.15x

---

### <font color="#39d0d8">B4：Block Group（Cluster / DSMEM / TMA 多播）</font>

**缘由**：相邻 tile 共享 A 的行、B 的列，朴素 GEMM 里每个 block 各自从 L2 读一遍，L2 读被放大。cluster 让同一 cluster 内的 block 互相共享已经搬进 SMEM 的数据，L2 只读一次。两档各改一个变量：

| 档 | 机制 | 做法 |
|----|------|------|
| B4a | 2×2 + DSMEM 分发 A+B | 每个 block 全局读 1 个 tile，从邻居 SMEM 拉 1 个 |
| B4b | 2×2 + TMA 硬件多播 | 一条 TMA 指令同时写多个 block 的 SMEM |

**DSMEM vs TMA 多播的区别**：
- **DSMEM**：block 1 的线程用 `cluster.map_shared_rank()` 访问 block 0 的 SMEM，走 SMEM NoC，软件搬运
- **TMA 多播**：TMA 引擎从 L2 读一份数据，内部 fan-out 硬件同时写多个 block 的 SMEM，不经线程

**核心**：
```cpp
// B4a: DSMEM 软件分发 — 加载方 TMA 读, 拉取方跨 block 拷
if (load_shared_a) {
    // 本 block 负责从 global 加载 A tile 到自己的 smem ⭐
    asm volatile("cp.async.bulk.tensor.2d...mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];" :: ...);
    mbarrier.arrive.shared::cluster(...)  // 远程唤醒邻居: 我这份数据就绪了 ⭐
} else {
    // 把邻居 smem 映射成本地可访问地址, 走 SMEM NoC 拷 ⭐
    uint4* dst4 = (uint4*)sA_cur;
    const uint4* src4 = (const uint4*)cluster.map_shared_rank(sA_cur, src_rank);  // ⭐
    dst4[idx]     = src4[idx];             // 256 线程各拷 2 个 uint4, 不走 L2 ⭐
    dst4[idx + 1] = src4[idx + 1];
}

// B4b: TMA 硬件多播 — 一条指令同时写 cluster 内多个 block 的 smem
asm volatile(
    "cp.async.bulk.tensor.2d...multicast::cluster"  // L2 读一份, 硬件 fan-out ⭐
    " [%0], [%1, {%2, %3}], [%4], %5;"
    :: "r"(smem_ptr), "l"(tmap), "r"(x), "r"(y),
       "r"(mbar), "h"(multicast_mask)  // mask 指定写到哪些 block ⭐
);
```

**本机限制**：sm_121（GB10）有 DSMEM 但没有 TMA 多播的 fan-out 硬件。TMA 多播指令被接受但走微码模拟（34690 μs/op vs 普通 TMA 0.7 μs/op），慢 5 个数量级。sm_100 上是硬件 fan-out 真实支持。

**本质**：用 cluster 内共享换 L2 读放大。朴素 GEMM 里相邻 tile 各自从 L2 读 A/B 的重叠行/列——tile(0,0) 和 tile(0,1) 共享 A 的行，但各自从 L2 读一遍。cluster 让一个 block 读、另一个 block 从它的 SMEM 拷（DSMEM）或 TMA 同时写两份（多播），L2 只读一次。

**解决**：cluster 内 A/B tile 的 L2 读放大。

**性能**：B4a DSMEM 10.95 ms / 12557 GFLOPS / 9.59x；B4b TMA multicast 137876 ms / 1.0 GFLOPS / 0.00x（sm_121 微码模拟，慢 5 个数量级）

---

### <font color="#39d0d8">B5：统一内存（数据到达方式）</font>

**缘由**：传统写法 `cudaMalloc + cudaMemcpy` 要一次性搬完再算。GB10 是 integrated + hardware-coherent 的片上系统，统一内存可以零拷贝。

**和 V13 的关系**：kernel 完全不变（都是 `launch_v13_peak`），只换 A/B 的存放方式。保留 3 个代表性变体：

```text
V13 流程:  cudaMalloc → cudaMemcpy(H2D) → launch_v13_peak
B5 不写显式 H2D 拷贝:
  B5a managed:     cudaMallocManaged + host memcpy (驱动按需迁移; 离散 GPU 上仍会搬数据)
  B5b pageable:    直接用 host 指针 (ATS 共享页表直读, 连分配都省, 真不搬)
```

| 档 | 做法 | vs V13 改了什么 |
|----|------|----------------|
| B5a | cudaMallocManaged | 分配 + 填数据方式 |
| B5b | host 指针直读 | 连分配都省了 |

**三档原理**：

- **B5a cudaMallocManaged**：`cudaMallocManaged` 分配的内存，CPU 和 GPU 共用同一个虚拟指针。host 侧用 `memcpy` 填数据（不触发迁移），kernel 访问时驱动按需把页迁移到 GPU。和 V13 的区别：V13 先 `cudaMemcpy(H2D)` 把整份数据**显式预拷**过去；B5a 不预拷，改成 kernel 真正读到那页时才由驱动**隐式迁移**（demand paging）。注意：**不是"不搬"**——离散 GPU 上首次访问仍然触发缺页 + host→device 真搬数据，只是从"整块预拷"变成"按页按需搬"。GB10 共享 DRAM 上驱动可能只做页表重映射（GPU 页表直接指向 host 已有的物理页），那才是不拷数据——前提是 GPU 的访存总线通过一致性互联能到达 host 页帧，离散 GPU 没有这个前提。B5a 真正省掉的是程序员写的那次显式 `cudaMemcpy` 调用及其同步，以及"搬了但 kernel 可能不立刻用"的浪费；这个收益在端到端流程里，不体现在 benchmark 的 kernel 计时里（两者的 `cudaMemcpy` / `memcpy` 都在计时外，跑的是同一个 kernel）。

  访存通路：
  ```
  kernel 访问 um_A[i]
    → GPU L1/L2 cache miss
    → GPU MMU 查页表: 这页在 device 还是 host?
    → 第一次访问: 页在 host, 触发缺页 (page fault)
    → 驱动把整页 (4KB) 从 host 迁移到 device 显存
    → 更新页表: 这页现在映射到 device 物理地址
    → GPU 从 device 显存读 (后续命中就在 device, 不再走 host)
  ```
  迁移后数据在 device 显存里，后续访问走正常 device 显存通路，和 `cudaMalloc` 分配的数据没区别。代价是第一次访问的缺页 + 迁移开销。

  需要硬件支持：
  - **统一内存 (Unified Memory)**：`cudaMallocManaged` API，驱动管理页迁移
  - **GPU 缺页处理 (page fault handling)**：GPU MMU 能触发缺页中断，驱动响应迁移
  - GB10 (sm_121) 支持；离散 GPU (sm_70+) 也支持，但迁移走 PCIe，开销大

- **B5b pageable 直读**：连 `cudaMallocManaged` 都不调，直接把 host 的 `std::vector` 指针传给 kernel。GB10 的 GPU 支持 pageable memory access（通过 ATS，Address Translation Service），GPU 的 MMU 直接走 host 的页表访问 host 内存。没有迁移、没有拷贝、没有额外分配——数据始终在 host，GPU 按需读。代价是每次访问都走 ATS（比读 device 显存慢），适合数据只用一次的场景。

  访存通路：
  ```
  kernel 访问 h_A[i]
    → GPU L1/L2 cache miss
    → GPU MMU 查页表: 这页映射到 host 物理地址
    → 通过 ATS (Address Translation Service) 向 host MMU 请求翻译
    → host MMU 返回物理地址
    → GPU 通过 SoC 互联直接读 host 物理内存
    → 数据进 GPU L2 cache → SMEM → 寄存器
    (不迁移, 每次 L2 miss 都走这条路)
  ```
  数据始终在 host，不迁移。每次 L2 miss 都要走 ATS 翻译 + 跨互联读 host 内存。比读 device 显存慢，但省掉了迁移开销。

  需要硬件支持：
  - **UVA (Unified Virtual Addressing)**：CPU 和 GPU 共享同一个虚拟地址空间，host 指针对 GPU 有效
  - **ATS (Address Translation Service)**：GPU MMU 能查 host 页表，翻译 host 虚拟地址到物理地址
  - **Pageable Memory Access**：GPU 能直接访问 host 的 pageable 内存（不是所有 GPU 都支持）
  - GB10 (sm_121) 支持；离散 GPU 一般不支持 pageable 直读（没有 ATS 或不支持 host 页表查询）

**核心**（流程化，kernel 完全不变，只换数据的到达方式）：
```cpp
// B5a: cudaMallocManaged — vs V13 只把 cudaMalloc 换成 cudaMallocManaged
__half *um_A, *um_B;
cudaMallocManaged(&um_A, ba);   // CPU/GPU 一个虚拟指针, 驱动按需迁移页 ⭐
cudaMallocManaged(&um_B, bb);
std::memcpy(um_A, h_A, ba);     // host memcpy 填数据, 不是 H2D 拷贝 ⭐
std::memcpy(um_B, h_B, bb);
launch_v13_peak(um_A, um_B, d_C, M, N, K);  // kernel 完全不变 ⭐

// B5b: pageable 直读 — vs V13 连分配都省了
launch_v13_peak(h_A, h_B, d_C, M, N, K);  // 直接传 host 指针, GPU 走 ATS 读 ⭐
```

**本质**：integrated GPU 上 host/device 共享物理内存。**注意"各占各的"是分配归属，不是物理隔离**：GB10 只有一块 DRAM，`malloc` 和 `cudaMalloc` 分配的是这块 DRAM 上不同的页帧池（分别由 OS / 驱动管理），但 GPU 的访存总线通过一致性互联能到达**所有**物理页帧，包括 `malloc` 的那些。所以驱动只需把 GPU 页表项改成 host 页帧号，GPU 就能直接读到 CPU 写的数据——这就是 B5a "页表重映射不拷数据"的物理基础。离散 GPU 做不到：GPU 总线上根本没有 host 物理地址，页表项指过去也访问不到，只能真拷贝（PCIe 传输）。

所以在 GB10 上 `cudaMemcpy(H2D)` 是把数据从 DRAM 的 host 页池拷进 device 页池，让 GPU 用"自己预留的那部分"——但 GPU 直接读 host 页池在物理上完全可行，所以 B5a（页表重映射）/ B5b（ATS 直读）能省掉它，只是可能失去 device 页池的 NUMA 亲和性。统一内存让驱动按需迁移页；pageable 直读让 GPU 通过 ATS 直接查 host 页表，连迁移都省了。

**解决**：H2D 拷贝的开销（integrated GPU 上可以完全省掉）。

**性能**：B5a managed 2.75 ms / 50020 GFLOPS / 39.95x；B5b pageable 3.91 ms / 35182 GFLOPS / 28.10x

## <font color="#58a6ff">SM100 适配（独立章节）</font>

本章与前文独立：涉及的机制在 GB10（sm_121）上要么编译不过、要么加载不了、要么走微码模拟。按实际演进顺序讲：**wgmma（sm_90a）→ tcgen05（sm_100a）**。

### <font color="#39d0d8">硬件前提：sm_121 缺了什么</font>

| 机制 | 在本机的实际表现 |
|------|-----------------|
| wgmma | sm_90a 通过，sm_100a/sm_121a 全拒（需 warpgroup + smem 描述符） |
| tcgen05 / TMEM | **硬件上无 Tensor Memory**（consumer SM），ptxas 拒绝 sm_121a；编成 sm_100a 的 cubin 能过编译但加载不了 |
| CTA pair（2-SM MMA） | 随 tcgen05 一起不可用（需 TMEM + cluster pair） |
| TMA 硬件多播 | 能编能跑，但走微码路径（慢 50000 倍）；CUTLASS 在 consumer SM 上固定 1×1×1 |
| 大 SMEM | 100 KB/SM（B200 是 ~227 KB/SM） |

**本机上可用的张量指令只有 `mma.sync`（WMMA）**，累加器只能在寄存器里——这正是 tile 面积到 128×128 就到顶的根因。

### <font color="#39d0d8">三代 MMA 指令总览</font>

| 指令 | 发射者 | 操作数来源 | 累加器 | 首次可用 |
|------|--------|------------|--------|----------|
| `mma.sync` m16n8k16 | 每个 warp（32 线程） | 寄存器（`ldmatrix` 搬入） | 寄存器 | sm_80 |
| `wgmma` m64nNk16 | warpgroup（128 线程） | smem 描述符 | 寄存器 | sm_90a |
| `tcgen05.mma` | 单线程（或 CTA pair 内单线程） | smem 描述符 | TMEM（256 KB/SM） | sm_100a |

三代之间**互不继承**：换架构不是"多一组指令"，是换一套执行模型。下面按 wgmma → tcgen05 的顺序展开。

---

### <font color="#39d0d8">wgmma（sm_90a）：A/B 不再过 GPR</font>

#### 为什么需要它

`mma.sync` 的数据路径是 `smem → ldmatrix → GPR → mma.sync → Tensor Core`。`ldmatrix` 把 smem 里的碎片搬到寄存器，再喂给 Tensor Core。这条路有两个瓶颈：
- 每线程都要持有一份操作数 + 累加器，寄存器压力限制 tile 面积（128×128 就到顶）
- `ldmatrix` 本身是额外的指令和延迟

wgmma 砍掉中间环节：`smem → wgmma → Tensor Core`。A/B 用 **smem 描述符**直接告诉硬件"数据在哪"，硬件自己读；只有**累加器留在 GPR**。

#### 发射模型

- 一个 **warpgroup = 4 warp = 128 线程**协同工作，不是单 warp
- 指令由 warpgroup 里的一个线程发射（同步语义由 `.sync.aligned` 保证整个 warpgroup 参与）
- 一条 `wgmma.m64n64k16` 算 64×64×16，面积 4096；`mma.sync.m16n8k16` 算 128，差 32 倍。但线程数也差 4 倍，所以每线程算力密度是 4 倍

#### 代价：smem 布局变成硬约束

`mma.sync` 用 `ldmatrix` 在**读取时**转换布局，smem 可以用普通行优先。wgmma 跳过 `ldmatrix`，数据必须**提前**排成硬件要的布局：
- **A 矩阵**：4×4 交错布局（TMA 描述符的 `CU_TENSOR_MAP_INTERLEAVE_4` + `elem={4,1}`）
- **B 矩阵**：普通行优先即可

布局转换从读侧挪到了写侧——TMA 搬数时就排好，wgmma 直接读。

#### 关键代码示例

```cpp
// 1) A 的 TMA 描述符：INTERLEAVE_4 + elem={4,1} 让 TMA 搬数时做 4×4 交错
uint32_t elem[2] = {4, 1};                    // 内层每 4 个 fp16 打包成 1 个"大元素" ⭐
cuTensorMapEncodeTiled(&tmap_a, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2,
                       A, dims, strides, box, elem,
                       CU_TENSOR_MAP_INTERLEAVE_4,      // wgmma 跳过 ldmatrix, A 必须这样排 ⭐
                       CU_TENSOR_MAP_SWIZZLE_NONE, ...);

// 2) smem 描述符（64 bit）：编码 smem 地址 + leading dim + stride
uint64_t make_smem_desc(void const* ptr, int ldm, int stride) {
    uint32_t addr = __cvta_generic_to_shared(ptr);        // 描述符存 smem 地址, 不是数据 ⭐
    uint64_t d = (addr >> 4) | (uint64_t(ldm) << 16) | (uint64_t(stride) << 32);  // 硬件按它取数 ⭐
    return d;
}

// 3) wgmma.mma_async：A/B 是描述符（"l" 约束 = 64 位），累加器 d 在寄存器（"f"）
asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,...%31}, %32, %33, %34;"
    :: "f"(d[0]), ..., "f"(d[31]),       // 累加器：64×64 / 128 线程 = 每线程 32 个 f32 ⭐
       "l"(desc_a), "l"(desc_b),        // A/B 是描述符, 不经过 GPR ⭐
       "r"(scale_d)                     // 1=累加, 0=覆盖 ⭐
    : "memory");

// 4) 异步同步三件套（类似 cp.async 的 commit/wait，但粒度是 wgmma）
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");        // smem 写对 wgmma 可见 ⭐
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); // 把 wgmma 打包成 group ⭐
asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(0));   // 等 group 完成, N 表示留几个 ⭐
```

#### 主循环结构

跟 V8 的 cp.async 流水类似，但发射者不同：
```text
thread 0 发 TMA（A 交错 + B 普通）→ mbarrier 等数据到位
→ warpgroup 全体执行 wgmma.fence + mma_async（K 方向拆成若干次 k=16）
→ wgmma.commit_group / wait_group → 写回 C
```

**那 32 个 `%0..%31` 是什么**：累加器 D fragment——**一个线程**分到的 32 个 fp32 累加值，不是整个累加器只有 32 个。注意 PTX 汇编是**单线程视角**：指令文本里的 `{%0,...%31}` 是"每个线程各出 32 个寄存器"，warpgroup 的 128 个线程执行同一条指令、各带自己那份，128 × 32 = 4096 = 完整 64×64 tile。这和 `mma.sync m16n8k16` 里 D 只写 `{%0,%1,%2,%3}` 是同一个道理（32 线程 × 4 个 = 128 = 16×8）。推导：一条 `m64n64` 产出 4096 个 fp32，warpgroup 128 线程，4096 / 128 = **每线程 32 个**。这 32 个不是连续 32 行，而是按硬件布局分散在 64×64 tile 里：CUTLASS 的布局张量 `tCrC` 形状是 `((2,2,8),2,2)`——每线程内部 32 = 2×2×8 个值，warp 间再按 2×2 分布（4 个 warp 各管一块）。所以 `mma_async` 把这 32 个寄存器读出来、加上 A×B、结果**写回同一批寄存器**（D 和 C 是同一个 `c_frag`），`scale_d` 控制是覆盖（0）还是累加（1）。epilogue 写回 C 时必须按这个布局反向映射，不能按行线性地 `C[r*N+c] = d[i]`——代码里那句是简化写法。

完整可编译参考：`sm100/gemm_sm90_wgmma.cu`（`compute_90a`）。

---

### <font color="#39d0d8">tcgen05.mma（sm_100a）：累加器搬进 TMEM</font>

#### 为什么需要它

wgmma 的累加器还在寄存器里，每线程 32 个 f32，tile 再大寄存器就不够。tcgen05 把累加器搬到 **TMEM（Tensor Memory，每 SM 256 KB 专用 SRAM）**：
- 寄存器压力不再限制 tile 面积，tile 可以做得更大（256×256×K）
- 发射者从 warpgroup（128 线程）缩小到**一个线程**——一条指令搞定整个 tile
- A/B 仍是 smem 描述符（不经过 GPR），累加器走 TMEM 专用读写通路

**单线程发射 + 异步完成**：`elect.sync` 从 warp 里挑一个线程发 `tcgen05.mma`，其余线程跳过——一条指令代表整个 CTA（或 pair）。而且它是**异步**的：发射后**立即返回，不等待算完**，靠显式三件套解耦：

```text
tcgen05.mma        ← 发射, 立即返回 (发射线程可以连续灌多条)
tcgen05.commit     ← 把这一批 MMA 登记到 mbarrier (完成点)
mbarrier.try_wait  ← 稍后才等 (在 producer 复用 smem / epilogue 读结果时)
```

对比 `mma.sync`：发射后读到累加器时自动阻塞，是同步的；`wgmma` 是 warpgroup 级异步（`commit_group`/`wait_group`）；`tcgen05` 把异步粒度推到单线程单指令。代码里"看不出异步"是因为 `mma_f16()` 发完就直接进下一轮 `k`，中间没有 wait——wait 被挪到了 producer 等 smem 可覆盖（267 行）和 epilogue 等全部完成（295 行）。

#### 1-SM 与 2-SM 两档（cta_group）

| 档 | 指令 | 参与 CTA | MMA tile | 每 CTA 提供 |
|----|------|----------|----------|-------------|
| 1-SM | `cta_group::1` | 1 个 CTA | 128×N | 完整 A/B，全部累加器 |
| 2-SM | `cta_group::2` | 2 个 CTA 配成 pair | 256×256 | A 的一半行 + B 的一半列 + 一半累加器 |

2-SM MMA 是 SM100 的关键升级。NVIDIA 官方描述（tilus 文档原话）：**"each CTA provides half the operands and holds half the accumulator"**。pair 由 cluster 第一维配成（rank 偶 + rank 奇），launch 必须带 `clusterDim = {2,1,1}`。硬件只要求 pair 里**一个线程**发 MMA（偶数 rank CTA 发）。

**操作数是互补切分，不是广播副本**（这是 2SM MMA 和 SM90 multicast 的根本区别）：

```text
A = [a0; a1]   沿 M 切：CTA0 给 a0 = A[0:128, :]，  CTA1 给 a1 = A[128:256, :]
B = [b0, b1]   沿 N 切：CTA0 给 b0 = B[:, 0:128]，  CTA1 给 b1 = B[:, 128:256]
D = [d0; d1]   沿 M 切：CTA0 的 TMEM 存 d0 = D[0:128, :]，CTA1 存 d1 = D[128:256, :]
```

每个 CTA 只把**自己的半块**搬进本地 smem，descriptor 也只指向本地半块。MMA 硬件在 pair 内自动取对侧 CTA 的互补半块，拼成完整的 A/B 计算——这就是"tcgen05 直接读 pair 的 shared memory"。

**所以这里不需要 TMA multicast**：两个 CTA 的 B 半块是**不同的列**（左半 vs 右半），不是同一份数据，multicast 把完整 B 写两份在这里语义上就是错的。multicast 是 SM90 wgmma 时代的做法（每个 CTA 独立发射、需要完整 B 副本）；SM100 的 2SM MMA 用互补切分替代了它。

**省在哪**：一个 256×256×64 的 MMA tile，朴素做法（每个 CTA 独立算 128×256）要读 A `128×64×2×2 = 32 KB` + B `64×256×2×2 = 64 KB`（B 两份完整副本）= 96 KB。2SM 互补切分后 A 仍 32 KB，B 变成 `64×128×2×2 = 32 KB`（各半块）= 64 KB，**B 的 L2→SMEM 流量减半**，因为每个 CTA 只搬自己那一半列。累加器也分摊到两个 CTA 的 TMEM，单 CTA 的 TMEM 占用减半。

#### 关键代码示例

```cpp
// 1) TMEM 分配/释放：warp 级 .sync.aligned，结果经 smem 广播
asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
             :: "r"(addr), "r"(ncols));            // cta_group::2: pair 两个 CTA 各有 TMEM ⭐
asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"
             :: "r"(tmem), "r"(ncols));            // 用同样的 group 释放 ⭐

// 2) 2-SM MMA：偶数 rank CTA 的一个线程发射，描述符直接取 smem，累加器在 pair 的 TMEM
asm volatile("tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;"
             :: "r"(tmem), "l"(a_desc), "l"(b_desc), "r"(idesc));  // 一条指令管 pair 的 TMEM ⭐

// 3) 互补切分：每个 CTA 普通 TMA 只搬自己的半块（A 半行 + B 半列）
//    CTA0: A[0:128,:], B[:,0:128]；CTA1: A[128:256,:], B[:,128:256] ⭐
//    没有 multicast —— 两个 CTA 的 B 是不同列，不是同一份数据 ⭐
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global"
             ".mbarrier::complete_tx::bytes"
             " [%0], [%1, {%2, %3}], [%4];"
             :: "r"(smem_a), "l"(tmap_a), "r"(k0), "r"(cta_m0), "r"(mbar));
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global"
             ".mbarrier::complete_tx::bytes"
             " [%0], [%1, {%2, %3}], [%4];"
             :: "r"(smem_b), "l"(tmap_b), "r"(k0), "r"(cta_n0), "r"(mbar));  // cta_n0 = pair_n0 + rank*128 ⭐

// 4) 完成通知：投递到 cluster 可见的 mbarrier
asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [%0];"
             :: "r"(mbar_addr));                   // 只有 commit 用 cluster 作用域 ⭐

// 5) epilogue：从 TMEM 读回（32×32b，每 lane 32 个 f32）
asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
             "{%0,%1,...%31}, [%32];" : "=f"(out[0]), ... : "r"(tmem_addr));  // TMEM→GPR 专用通路 ⭐

// 6) launch：2-SM MMA 必须带 cluster 维
cudaLaunchAttribute attr{};
attr.id = cudaLaunchAttributeClusterDimension;
attr.val.clusterDim = {2, 1, 1};                   // 第一维=2, 配成 CTA pair ⭐
cfg.attrs = &attr; cfg.numAttrs = 1;
```

注意 mbarrier 的作用域：`init / expect_tx / try_wait` 用 `shared::cta`（每个 CTA 自己的 barrier），只有 `tcgen05.commit` 用 `shared::cluster` 投递到 pair 可见的完成点。

#### 主循环结构

```text
warp0 单线程发普通 TMA：每个 CTA 搬自己的 A 半行 + B 半列，四级环形缓冲
→ warp1 偶数 rank 的单线程发 cta_group::2 MMA（描述符只指向本地半块）
→ MMA 硬件从 pair 对侧取互补半块拼成完整 A/B，累加到各自 TMEM
→ tcgen05.commit 通知 mbarrier，两个 CTA 都等完成
→ 全体从 TMEM 读回写 C（每个 CTA 写自己 128 行 × 完整 256 列）
```

**本质**：两件事叠加。一是累加器从 GPR 搬到专用 SRAM（TMEM），寄存器压力不再限制 tile 面积；二是 CTA pair 用**互补切分**而非广播——两个 CTA 各提供一半 A 行、一半 B 列、各持一半累加器，MMA 硬件自动访问对侧 CTA 的 smem 半块拼成完整操作数。这样 MMA 面积翻倍但每个 CTA 的 smem/TMEM 占用不增。代价是 TMEM 是新硬件资源、读写走专用通路，且必须按 cluster pair 的约束启动。

完整可编译参考：`sm100/gemm_sm100_tcgen05.cu`（`compute_100a`）。

---

### <font color="#39d0d8">独立代码文件</font>

| 文件 | 架构 | 核心机制 | 本机状态 |
|------|------|----------|----------|
| `sm100/gemm_sm90_wgmma.cu` | sm_90a | wgmma + TMA 4×4 交错 | ptxas 拒绝 |
| `sm100/gemm_sm100_tcgen05.cu` | sm_100a | CTA pair + tcgen05 + 互补切分（A 半行 / B 半列） | 能编不能跑（cubin 加载失败） |

两个文件都只作写法参考，用 `sm100/build.sh` 里的命令可以复现"能编不能跑"这件事。

**TMA 多播**：sm_100 上是硬件 fan-out 真实支持；sm_121 走微码模拟，慢 5 个数量级。

---

## <font color="#58a6ff">附录：访存路径速查</font>

| 访问方式 | 经过 GPR？ | 经过 L1？ | 经过 L2？ | 说明 |
|---|---|---|---|---|
| 普通全局读 `A[i]` | ✅ | ✅ | ✅ | L1 命中即返回，miss 去 L2 再到 DRAM |
| `__ldg` / `const __restrict__` | ✅ | ✅ 只读 | ✅ | `ld.global.nc`，不改缓存一致性 |
| 全局写 `C[i] = x` | ✅ | ⚠️ 过但不驻留 | ✅ | L1 是 write-through |
| `atomicAdd` | ✅ | ❌ | ✅ | 原子操作在 L2 执行 |
| `cp.async` | ❌ | 过 L1TEX | ✅ | global → smem，不经寄存器堆 |
| TMA bulk copy | ❌ | ❌ | ✅ | global → L2 → smem，一条指令搬整个 tile |
| 共享内存读 `LDS` | ✅ | ❌ | ❌ | 直接访问片上 SRAM |
| cluster DSMEM | ✅ | ❌ | ❌ | SM 间直连网络，不过缓存 |

三条速记：
1. **全局访存默认 L1 → L2 → DRAM；L2 miss 才碰 DRAM。**
2. **"绕过寄存器"和"绕过 L1"是两件事。** cp.async 绕过寄存器堆；TMA 连 L1 逐行缓存也绕开。
3. **原子操作在 L2 执行，不过 L1。**

---

## <font color="#58a6ff">附录：CUDA API 速查</font>

本项目用到的 CUDA Runtime API，按功能分组。

### <font color="#39d0d8">内存分配 / 释放</font>

| API | 作用 | 物理位置 | 谁能访问 |
|-----|------|----------|----------|
| `cudaMalloc(&p, bytes)` | 在 device 显存分配 | device DRAM | 仅 GPU（CPU 解引用会段错误） |
| `cudaFree(p)` | 释放 `cudaMalloc` / `cudaMallocManaged` 分配的内存 | — | — |
| `cudaMallocManaged(&p, bytes)` | 统一内存分配，CPU/GPU 共享一个虚拟指针 | 初始在 host，按需迁移到 device | CPU 和 GPU 都能直接访问 |
| `cudaMallocHost(&p, bytes)` / `cudaHostAlloc` | 分配 pinned（页锁定）host 内存 | host DRAM（不可换页） | CPU 直接；GPU 可通过 UVA 访问 |

### <font color="#39d0d8">数据拷贝</font>

| API | 作用 | 同步/异步 |
|-----|------|-----------|
| `cudaMemcpy(dst, src, bytes, kind)` | host↔device / device↔device 拷贝 | 同步（阻塞到拷贝完成） |
| `cudaMemcpyAsync(dst, src, bytes, kind, stream)` | 同上，绑定 stream | 异步（提交后立即返回） |

`kind` 取值：`cudaMemcpyHostToDevice`（H2D）、`cudaMemcpyDeviceToHost`（D2H）、`cudaMemcpyDeviceToDevice`（D2D）、`cudaMemcpyDefault`（驱动自动判断）。

### <font color="#39d0d8">设备查询</font>

| API | 作用 | 本项目用途 |
|-----|------|-----------|
| `cudaGetDeviceProperties(&prop, dev)` | 查询设备硬件属性（SM 数、smem、寄存器、架构名等） | 打印硬件参数表 |
| `cudaDeviceGetAttribute(&val, attr, dev)` | 查询单个设备属性 | 检测 `cudaDevAttrPageableMemoryAccess`（B5b 能否直读 host 指针） |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, func, bs, dyn_smem)` | 实测给定 kernel 在单 SM 上能同时驻留的 block 数 | 打印 occupancy 对照表 |

### <font color="#39d0d8">同步</font>

| API | 作用 |
|-----|------|
| `cudaDeviceSynchronize()` | 阻塞 CPU 直到 GPU 上所有 stream 的所有任务完成 |
| `cudaStreamSynchronize(stream)` | 阻塞 CPU 直到指定 stream 完成 |
| `cudaEventRecord(event, stream)` | 在 stream 中插入一个 event 标记点 |
| `cudaEventSynchronize(event)` | 阻塞 CPU 直到 event 完成 |
| `cudaEventQuery(event)` | 非阻塞查询 event 是否完成 |
| `cudaEventElapsedTime(&ms, start, stop)` | 计算两个 event 之间的耗时（毫秒） |

本项目 `benchmark_kernel` 用 `cudaEventRecord` + `cudaEventSynchronize` + `cudaEventElapsedTime` 精确计时。

### <font color="#39d0d8">Kernel 属性</font>

| API | 作用 | 本项目用途 |
|-----|------|-----------|
| `cudaFuncSetAttribute(func, attr, val)` | 设置 kernel 属性 | 抬高每 block 动态 smem 上限（`cudaFuncAttributeMaxDynamicSharedMemorySize`），V8+ 需要超过 48 KB 默认 smem |
| `cudaFuncGetAttributes(&attr, func)` | 查询 kernel 属性（寄存器数、smem 等） | — |

### <font color="#39d0d8">错误处理</font>

| API | 作用 |
|-----|------|
| `cudaGetLastError()` | 返回最后一次 CUDA 调用的错误码（异步 kernel 错误也在这里捕获） |
| `cudaGetErrorString(err)` | 把错误码转成可读字符串 |

本项目 `CUDA_CHECK` 宏封装了 `cudaGetLastError` + `cudaGetErrorString` + `assert`。

### <font color="#39d0d8">Stream / Event 管理</font>

| API | 作用 |
|-----|------|
| `cudaStreamCreate(&stream)` / `cudaStreamCreateWithFlags(&stream, flags)` | 创建 stream |
| `cudaStreamDestroy(stream)` | 销毁 stream |
| `cudaEventCreate(&event)` / `cudaEventCreateWithFlags(&event, flags)` | 创建 event（`cudaEventDisableTiming` flag 可关闭计时以降低开销） |
| `cudaEventDestroy(event)` | 销毁 event |

### <font color="#39d0d8">本项目未使用但值得了解</font>

仓库 `cuda_api_demos/` 下有 4 个独立可运行的演示程序，覆盖 stream / event / warp shuffle / constant memory。下面前 9 行是这些 demo 涉及的 API，后 5 行是其他值得了解但项目没用的 API。

| API | 作用 | 演示位置 / 为什么没用 |
|-----|------|----------------------|
| `cudaStreamWaitEvent(stream, event)` | 让 stream 等到某个 event 完成后才继续，跨流建立依赖 | `01_stream.cu` Demo4 / `02_event.cu` Demo3；主 benchmark 单 stream 不需要 |
| `cudaMemcpyAsync(dst, src, bytes, kind, stream)` | 异步拷贝，绑定 stream，可与计算重叠 | `01_stream.cu` Demo3；第一步 H2D 单项搬运，异步无收益 |
| `cudaMallocHost(&p, bytes)` / `cudaFreeHost(p)` | 分配 pinned（页锁定）host 内存，异步拷贝的前提 | `01_stream.cu` Demo3；benchmark 用普通 `std::vector` |
| `__shfl_sync(mask, val, src_lane)` | warp 内从指定 lane 广播寄存器值 | `06_warp_shuffle.cu` Demo1；GEMM 不做 warp 内数据交换 |
| `__shfl_up_sync(mask, val, delta)` | warp 内从 `lane-delta` 取值，用于前缀和（scan） | `06_warp_shuffle.cu` Demo2；同上 |
| `__shfl_down_sync(mask, val, delta)` | warp 内从 `lane+delta` 取值 | `06_warp_shuffle.cu`；同上 |
| `__shfl_xor_sync(mask, val, laneMask)` | 蝴蝶交换，warp 归约最常用；最后 5 步不用 `__syncthreads` | `06_warp_shuffle.cu` Demo3/Demo4；同上 |
| `__constant__ float d_val[16]` + `cudaMemcpyToSymbol` | 64 KB 只读常量内存，专用缓存，所有线程读同一值时广播高效 | `11_constant_memory.cu` Demo1；GEMM 的 scale/alpha 直接按值传参 |
| `__ldg(ptr)` | 强制走只读/texture cache，不挤 L1，分散读取更友好 | `11_constant_memory.cu` Demo2；主线用 `const __restrict__` 让编译器自动选 `ld.global.nc` |
| `cudaMemset(p, val, bytes)` | 把 device 内存清零 | 项目里用 `std::memset` 或 kernel 初始化 |
| `cudaMemPrefetchAsync(p, bytes, device, stream)` | 预取 managed 内存到指定 device | B5a 故意不预取，测 demand paging 的真实开销 |
| `cudaMemAdvise(p, bytes, advice, device)` | 给 managed 内存设置访问提示（如 `cudaMemAdviseSetPreferredLocation`） | 同上 |
| `cudaStreamAttachMemAsync(stream, p, bytes, flags)` | 把 managed 内存绑定到 stream | 单 stream 场景不需要 |
| `cudaProfilerStart()` / `cudaProfilerStop()` | Nsight Compute profiling 区间标记 | 用 `nsys` / `ncu` 命令行代替 |

四个 demo 文件一览：

| 文件 | 演示内容 |
|------|----------|
| `cuda_api_demos/01_stream.cu` | 默认流串行 vs 多流并行、计算/拷贝重叠、`cudaStreamWaitEvent` 跨流依赖 |
| `cuda_api_demos/02_event.cu` | CPU 计时 vs event 计时、event 异步特性、跨流同步、event 本身开销 |
| `cuda_api_demos/06_warp_shuffle.cu` | 广播、前缀和、蝴蝶归约、shuffle vs smem 归约 |
| `cuda_api_demos/11_constant_memory.cu` | `__constant__` + `cudaMemcpyToSymbol`、`__ldg` 只读缓存、CUDA 内存类型对比 |
