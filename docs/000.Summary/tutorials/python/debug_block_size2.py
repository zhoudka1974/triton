#!/usr/bin/env python3
"""
测试极端 BLOCK_SIZE 在不同 GPU 上的表现
========================================
BLOCK_SIZE 范围: 8,16,32,64,128,1024,2048,10240,20480,102400,204800
测试哪些能编译通过，哪些能运行，以及耗时。
"""

import os, sys
os.environ["TRITON_ALWAYS_COMPILE"] = "1"
# 关闭 MLIR dump 避免干扰
os.environ["MLIR_ENABLE_DUMP"] = "0"

import torch
import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()
target = triton.runtime.driver.active.get_current_target()
print(f"GPU: backend={target.backend}, arch={target.arch}, warp_size={target.warp_size}")

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)

SIZE = 98432
x = torch.rand(SIZE, device=DEVICE)
y = torch.rand(SIZE, device=DEVICE)

for bs in [8, 16, 32, 64, 128, 1024, 2048, 10240, 20480, 102400, 204800]:
    try:
        output = torch.empty(SIZE, device=DEVICE)
        grid = lambda meta: (triton.cdiv(SIZE, meta['BLOCK_SIZE']),)
        add_kernel[grid](x, y, output, SIZE, BLOCK_SIZE=bs)
        diff = torch.max(torch.abs((x + y) - output))
        n_blocks = triton.cdiv(SIZE, bs)
        n_threads = 4 * 32  # num_warps=4, warp_size=32
        print(f"  BLOCK_SIZE={bs:>6d}  |  grid={n_blocks:>5d} blocks  |  {n_threads} threads/block  |  max_diff={diff:.2e}  ✅")
    except Exception as e:
        msg = str(e).split('\n')[0][:100]
        print(f"  BLOCK_SIZE={bs:>6d}  |  FAIL: {msg}  ❌")

print()
print("=" * 60)
print("分析: 哪些因素限制了 BLOCK_SIZE")
print("=" * 60)

print()
print("1. CUDA 硬件限制 (max_threads_per_block = 1024)")
print("   BLOCK_SIZE 不等于线程数，它是每个线程处理的元素数。")
print("   线程数 = num_warps * warp_size = 4 * 32 = 128")
print("   所以 CUDA 的 max_threads_per_block 不直接限制 BLOCK_SIZE。")
print()

print("2. 真正的限制因素:")
props = triton.runtime.driver.active.utils.get_device_properties(0)
print(f"   - max_shared_mem: {props['max_shared_mem']/1024:.0f} KB (vector-add 不用)")
print(f"   - max_num_regs:   {props['max_num_regs']} (每个 block 最多寄存器)")
print(f"   - warp_size:      {props['warpSize']}")
print()
print("   对于 vector-add (无共享内存):")
print("   限制来自: 寄存器压力 + 编译器向量化能力")
print("   BLOCK_SIZE 越大 → 每线程处理越多元素 → 用更多寄存器/向量化")
print("   超出寄存器 → 寄存器溢出到 local memory → 性能骤降或编译失败")
print()

print("3. autotuner 的选择逻辑:")
print("   对所有 config benchmark → 选耗时最短的")
print("   sm_75 上 vector-add: BLOCK_SIZE 越大越快 (memory-bound)")
print("   但 sm_90 (Hopper) 上 WGMMA 可能使中等 BLOCK_SIZE 更优")
print()

print("4. 用户手写架构分支:")
print("   Triton 无内置 GPU→BLOCK_SIZE 映射")
print("   用户通过 triton.runtime.driver.active.get_current_target() 实现:")
target = triton.runtime.driver.active.get_current_target()
print(f'   target = triton.runtime.driver.active.get_current_target()')
print(f'   target.arch = {target.arch}')
print()
print("   autotune 中常见的 GPU 条件分支:")
print("""
   def get_configs():
       target = triton.runtime.driver.active.get_current_target()
       if target.backend == 'cuda':
           if target.arch >= 90:     # Hopper
               return [Config({'BLOCK_SIZE': 128}, num_stages=4), ...]
           elif target.arch >= 80:   # Ampere
               return [Config({'BLOCK_SIZE': 64}, num_stages=3), ...]
           else:                     # Turing/Volta
               return [Config({'BLOCK_SIZE': 32}, num_stages=2), ...]
   """)
