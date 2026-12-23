#!/usr/bin/env python3
"""
调试 BLOCK_SIZE 选择逻辑
======================
测试 vector-add kernel 在不同 BLOCK_SIZE 下，各 NVIDIA GPU 版本的选择逻辑。
"""

import os, sys, re, json
os.environ["TRITON_ALWAYS_COMPILE"] = "1"

import torch
import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()
target = triton.runtime.driver.active.get_current_target()
print(f"GPU: backend={target.backend}, arch={target.arch}, warp_size={target.warp_size}")
print()

# ---------------------------------------------------------------
# 1. 测试 vector-add 在不同 BLOCK_SIZE 下的编译行为
# ---------------------------------------------------------------

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)

def run_vector_add(BLOCK_SIZE):
    size = 98432
    x = torch.rand(size, device=DEVICE)
    y = torch.rand(size, device=DEVICE)
    output = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(size, meta['BLOCK_SIZE']),)
    add_kernel[grid](x, y, output, size, BLOCK_SIZE=BLOCK_SIZE)
    return torch.max(torch.abs((x + y) - output))

# ---------------------------------------------------------------
# 2. 使用 autotuner 查看自动选择结果
# ---------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 8},   num_warps=4),
        triton.Config({'BLOCK_SIZE': 16},  num_warps=4),
        triton.Config({'BLOCK_SIZE': 32},  num_warps=4),
        triton.Config({'BLOCK_SIZE': 64},  num_warps=4),
        triton.Config({'BLOCK_SIZE': 128}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 256}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 512}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 1024},num_warps=4),
    ],
    key=['n_elements'],
)
@triton.jit
def add_kernel_auto(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)

# ===============================================================
# 分析: BLOCK_SIZE 的约束来源
# ===============================================================

print("=" * 70)
print("1. BLOCK_SIZE 不受 GPU 架构直接限制")
print("=" * 70)
print()
print("Triton 编译器内部对 BLOCK_SIZE 没有任何 GPU-架构相关的限制。")
print("BLOCK_SIZE 是用户传入的 constexpr 参数，直接嵌入 IR。")
print()

print("验证: 对 vector-add 测试所有 BLOCK_SIZE")
print()

for bs in [8, 16, 32, 64, 128, 256, 512, 1024]:
    diff = run_vector_add(bs)
    n_blocks = triton.cdiv(98432, bs)
    print(f"  BLOCK_SIZE={bs:5d}  →  grid={n_blocks:4d} blocks  →  max_diff={diff:.2e}")

print()
print("所有 BLOCK_SIZE 都可正常运行 — Triton 不做 GPU 架构限制。")

# ===============================================================
# 3. autotuner 的实际选择
# ===============================================================

print()
print("=" * 70)
print("2. Autotuner 的 BLOCK_SIZE 选择")
print("=" * 70)
print()
print("Autotuner 通过实际 benchmark 选择最快的 BLOCK_SIZE。")
print("选择逻辑: benchmark 所有 config，选耗时最短的。")
print()

size = 98432
x = torch.rand(size, device=DEVICE)
y = torch.rand(size, device=DEVICE)
output = torch.empty_like(x)
add_kernel_auto[lambda m: (triton.cdiv(size, m['BLOCK_SIZE']),)](x, y, output, size)

# 查看 autotuner 的选择结果
print(f"  自动选择结果:")
if hasattr(add_kernel_auto, 'best_config'):
    print(f"  Best config: {add_kernel_auto.best_config}")
if hasattr(add_kernel_auto, 'configs_timings'):
    print(f"  各 config 耗时 (ms):")
    for cfg, timing in add_kernel_auto.configs_timings.items():
        kw = cfg.kwargs if hasattr(cfg, 'kwargs') else {}
        bs = kw.get('BLOCK_SIZE', '?')
        t = timing[0] if isinstance(timing, (list, tuple)) else timing
        print(f"    BLOCK_SIZE={str(bs):>4s}  →  {t*1000:.3f} ms")
else:
    print(f"  (无 timing 信息)")
    if hasattr(add_kernel_auto, 'cache'):
        for k, v in add_kernel_auto.cache.items():
            print(f"  cache: {k} → {v}")

# ===============================================================
# 4. 文档中常见的 GPU 条件分支模式
# ===============================================================

print()
print("=" * 70)
print("3. 用户代码中基于 GPU 型号选择 BLOCK_SIZE 的方式")
print("=" * 70)
print()
print("Triton 本身无 GPU→BLOCK_SIZE 映射。开发者手动判断：")
print()

def get_configs(target_arch: int):
    """演示不同 GPU 型号下用户可能选择的 BLOCK_SIZE"""
    if target_arch >= 90:
        # Hopper: 大共享内存, WGMMA, 可用大 block
        print(f"  sm_{target_arch} (Hopper):  推荐 BLOCK_SIZE=128/256, num_stages=4+")
        print(f"    理由: 228KB shared mem, WGMMA 支持, 大 block 利用率更高")
    elif target_arch >= 80:
        # Ampere: 中等共享内存, MMAv2
        print(f"  sm_{target_arch} (Ampere):  推荐 BLOCK_SIZE=64/128, num_stages=3-4")
        print(f"    理由: 164KB shared mem (A100), MMAv2, block 适中")
    elif target_arch >= 75:
        # Turing: 较小共享内存
        print(f"  sm_{target_arch} (Turing):  推荐 BLOCK_SIZE=32/64, num_stages=2-3")
        print(f"    理由: 96KB shared mem, 无 async copy, block 不宜过大")
    else:
        print(f"  sm_{target_arch} (Volta):   推荐 BLOCK_SIZE=16/32")
        print(f"    理由: MMAv1 deprecated, FMA fallback, block 不宜过大")

for arch in [70, 75, 80, 86, 89, 90, 100]:
    get_configs(arch)

# ===============================================================
# 5. 真正限制 BLOCK_SIZE 的硬件因素
# ===============================================================

print()
print("=" * 70)
print("4. 真正限制 BLOCK_SIZE 的硬件因素 (非 Triton 编译时检查)")
print("=" * 70)
print()

props = triton.runtime.driver.active.utils.get_device_properties(0)
print(f"  当前 GPU (sm_{target.arch}) 硬件限制:")
print(f"    max_shared_mem:    {props['max_shared_mem']/1024:.0f} KB")
print(f"    max_num_regs:      {props['max_num_regs']}")
print(f"    multiprocessors:   {props['multiprocessor_count']}")
print(f"    warp_size:         {props['warpSize']}")
print()

print("  限制 BLOCK_SIZE 的因素:")
print("    - 寄存器压力: kernel 用寄存器数 < max_num_regs")
print("    - 共享内存:   kernel 用共享内存 < max_shared_mem")
print("    - 线程数:     BLOCK_SIZE * items_per_thread ≤ max_threads_per_block")
print("    - occupancy:  block 大小影响 SM 上同时运行的 block 数")
print()
print("  但 vector-add 极轻量，以上限制均不构成问题。")
print("  对于 matmul kenerl，共享内存是主要限制。")
