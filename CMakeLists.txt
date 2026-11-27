cmake_minimum_required(VERSION 3.18)
project(gemm_kernel_optimize LANGUAGES CXX CUDA)

# 导出 compile_commands.json 供 clangd 使用
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# GB10 = compute capability 12.1
set(CMAKE_CUDA_ARCHITECTURES 121)

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O2 --use_fast_math --ptxas-options=-v")
# CUTLASS/CuTe 需要 relaxed constexpr
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# ------------------------------------------------------------
# cuBLAS (V20)
# ------------------------------------------------------------
find_library(CUBLAS_LIB cublas HINTS ${CUDA_TOOLKIT_ROOT_DIR}/lib64 /usr/local/cuda/lib64)

# ------------------------------------------------------------
# CUDA driver API -- V18 (TMA) 需要 cuTensorMapEncodeTiled
# ------------------------------------------------------------
find_library(CUDA_DRIVER_LIB cuda HINTS ${CUDA_TOOLKIT_ROOT_DIR}/lib64 /usr/local/cuda/lib64)

# ------------------------------------------------------------
# CUTLASS (V21) -- header-only, 可选依赖
# ------------------------------------------------------------
# 获取方式:
#   git clone --depth 1 https://github.com/NVIDIA/cutlass.git third_party/cutlass
set(CUTLASS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass)

if(EXISTS ${CUTLASS_DIR}/include/cutlass/cutlass.h)
    set(HAVE_CUTLASS ON)
    message(STATUS "CUTLASS found: ${CUTLASS_DIR}")
else()
    set(HAVE_CUTLASS OFF)
    message(WARNING
        "CUTLASS not found at ${CUTLASS_DIR} -- V21 (CUTLASS) will be SKIPPED.\n"
        "  To enable: git clone --depth 1 https://github.com/NVIDIA/cutlass.git third_party/cutlass")
endif()

# ------------------------------------------------------------
# Benchmark executable
# ------------------------------------------------------------
add_executable(gemm_benchmark
    src/benchmark.cu
)

target_link_libraries(gemm_benchmark ${CUBLAS_LIB} ${CUDA_DRIVER_LIB})

if(HAVE_CUTLASS)
    target_include_directories(gemm_benchmark PRIVATE
        ${CUTLASS_DIR}/include
        ${CUTLASS_DIR}/tools/util/include)
    target_compile_definitions(gemm_benchmark PRIVATE HAVE_CUTLASS=1)
endif()

# ============================================================
# CUDA API 教学演示集 (不做性能测试, 只做概念演示)
# ============================================================
# 只保留 GEMM kernel 代码中未使用的 CUDA API 概念:
#   demo_stream         — 多流并行 / 计算-拷贝重叠 / 跨流同步
#   demo_event          — Event 计时 / 异步特性 / 跨流同步
#   demo_shuffle        — Warp shuffle / 蝴蝶归约 / 前缀和
#   demo_const          — __constant__ / __ldg / 只读缓存
#
# 其余概念 (pinned/workspace/smem/coalesced/atomic/error/sync/unified)
# 已在 GEMM kernel 代码中实际使用, 不重复演示.
# ============================================================

add_executable(demo_stream      cuda_api_demos/01_stream.cu)
add_executable(demo_event       cuda_api_demos/02_event.cu)
add_executable(demo_shuffle     cuda_api_demos/06_warp_shuffle.cu)
add_executable(demo_const       cuda_api_demos/11_constant_memory.cu)
