#!/bin/bash
# 参考文件面向 sm_100a。本机是 sm_121：
#   - 编译：ptxas 接受 compute_100a，能产出 cubin
#   - 加载：GB10 上没有对应硬件，launch 时报 "no kernel image"
# 这里保留可复现的入口，让"能编不能跑"这件事有据可查，而不是只写在文档里。
set -u
cd "$(dirname "$0")"

echo "=== gemm_sm100_tcgen05 @ sm_100a（含冒烟测试，可链接成可执行文件）==="
if nvcc -gencode arch=compute_100a,code=sm_100a -O3 -lcuda gemm_sm100_tcgen05.cu \
     -o /tmp/gemm_sm100_tcgen05 2>/tmp/tc05.err; then
    echo "  COMPILE+LINK OK -> /tmp/gemm_sm100_tcgen05"
    echo "  RUN（本机是 sm_121，冒烟测试会自报设备并跳过）:"
    /tmp/gemm_sm100_tcgen05 2>&1 | sed 's/^/    /'
else
    echo "  COMPILE FAILED"; grep -m3 error /tmp/tc05.err | sed 's/^/    /'
fi
