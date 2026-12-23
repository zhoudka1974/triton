# Triton CUDA 编译流水线 — 完整总结

> 2026-07-16 21:47:09 | Kernel: vector-add | GPU: NVIDIA CUDA

## 流水线总览

```text
Python 源码
   │ ast.parse() → Python AST  (→ before_ast_to_ttir.md)
   ▼ code_generator.ast_to_ttir()
Python AST → [1:make_ttir] → TTIR → [2:make_ttgir] → TTGIR
  → [3:make_llir] → LLVM IR → [4:make_ptx] → PTX → [5:make_cubin] → cubin
```

### 额外 Dump 文件
- `before_ast_to_ttir.md` — Python AST (ast.parse 解析结果，进入 ast_to_ttir 前)

---
## Stage1:make_ttir

|属性|值|
|---|---|
|Key|`ttir`|
|IR类型|MLIR|
|Dialects|tt,arith,math,scf,cf|
|源码|`compiler.py:230`|

### Pass列表 (8 passes)

|#|Pass|功能|
|---|---|---|
|1|`add_inliner`|函数内联|
|2|`add_rewrite_tensor_pointer`|tensor_ptr改写|
|3|`add_canonicalizer`|规范化|
|4|`add_combine`|Triton Combine|
|5|`add_reorder_broadcast`|broadcast重排|
|6|`add_cse`|CSE|
|7|`add_symbol_dce`|死符号消除|
|8|`add_loop_unroll`|循环展开|

### Dump文件
- `before_pipeline_01_ttir.md`
- `after_pipeline_01_ttir.md`

---
## Stage2:make_ttgir

|属性|值|
|---|---|
|Key|`ttgir`|
|IR类型|MLIR|
|Dialects|ttg+tt+ttng,arith,math,scf,cf|
|源码|`compiler.py:247`|

### Pass列表 (38 passes)

|#|Pass|功能|
|---|---|---|
|1|`add_convert_to_ttgpuir`|★TTIR→TTGIR:layout encoding|
|2|`add_coalesce`|合并访存|
|3|`add_f32_dot_tc`|F32 dot→TC|
|4|`add_plan_cta`|CTA规划|
|5|`add_remove_layout_conversions`|消冗余LC(1)|
|6|`add_optimize_thread_locality`|线程局部优化|
|7|`add_accelerate_matmul`|matmul加速|
|8|`add_remove_layout_conversions`|消冗余LC(2)|
|9|`add_optimize_dot_operands`|dot操作数优化|
|10|`add_optimize_descriptor_encoding`|descriptor encoding|
|11|`add_loop_aware_cse`|循环CSE|
|12|`[H]add_fuse_nested_loops`|嵌套循环融合|
|13|`[H]add_canonicalizer`|规范化|
|14|`[H]add_triton_licm`|LICM|
|15|`[H]add_canonicalizer`|规范化|
|16|`[H]add_combine_tensor_select_and_if`|select/if合并|
|17|`[H]add_hopper_warpspec`|warp spec|
|18|`[H]add_assign_latencies`|延迟分配|
|19|`[H]add_schedule_loops`|循环调度|
|20|`[H]add_pipeline`|sw pipeline|
|21|`add_canonicalizer`|规范化|
|22|`add_loop_aware_cse`|循环CSE|
|23|`add_prefetch`|prefetch|
|24|`add_optimize_dot_operands`|dot操作数(2)|
|25|`add_coalesce_async_copy`|async copy合并|
|26|`add_optimize_tmem_layouts`|TMEM layout|
|27|`add_tma_lowering`|TMA lowering(SM90+)|
|28|`add_remove_layout_conversions`|消冗余LC(3)|
|29|`add_interleave_tmem`|TMEM交错|
|30|`add_reduce_data_duplication`|减少数据重复|
|31|`add_reorder_instructions`|指令重排|
|32|`add_loop_aware_cse`|循环CSE(2)|
|33|`add_symbol_dce`|死符号消除|
|34|`add_fence_insertion`|fence插入|
|35|`add_lower_mma`|MMA lowering|
|36|`add_sccp`|SCCP|
|37|`add_cse`|CSE|
|38|`add_canonicalizer`|最终规范化|

### Dump文件
- `before_pipeline_02_ttgir.md`
- `after_pipeline_02_ttgir.md`

---
## Stage3:make_llir

|属性|值|
|---|---|
|Key|`llir`|
|IR类型|LLVM IR|
|Dialects|nvg→nvvm→llvm,scf→cf|
|源码|`compiler.py:339`|

### Pass列表 (20 passes)

|#|Pass|功能|
|---|---|---|
|1|`add_combine_tensor_select_and_if`|select/if合并|
|2|`add_allocate_warp_groups`|warp group分配|
|3|`add_scf_to_cf`|SCF→CF|
|4|`add_inliner`|内联|
|5|`add_allocate_shared_memory_nv`|共享内存分配|
|6|`add_allocate_tensor_memory`|TMEM分配|
|7|`add_check_matmul_two_cta`|matmul检查|
|8|`add_allocate_global_scratch_memory`|global scratch分配|
|9|`add_proxy_fence_insertion`|proxy fence|
|10|`★add_to_llvmir`|★TTGIR→LLVM:20+op converter|
|11|`add_canonicalizer`|规范化|
|12|`add_cse`|CSE|
|13|`add_nvgpu_to_llvm`|NVGPU→LLVM|
|14|`add_warp_specialize_to_llvm`|warp_spec→LLVM|
|15|`add_canonicalizer`|规范化|
|16|`add_cse`|CSE|
|17|`add_symbol_dce`|死符号消除|
|18|`add_nvvm_to_llvm`|NVVM→LLVM|
|19|`add_di_scope`|调试信息|
|20|`llvm.optimize_module(O3)`|LLVM O3|

### Dump文件
- `before_pipeline_03_llir.md`
- `after_pipeline_03_llir.md`

---
## Stage4:make_ptx

|属性|值|
|---|---|
|Key|`ptx`|
|IR类型|PTX|
|Dialects|(LLVM NVPTX)|
|源码|`compiler.py:435`|

### Pass列表 (2 passes)

|#|Pass|功能|
|---|---|---|
|1|`llvm.translate_to_asm`|NVPTX|
|2|`post-process`|重写version/target|

### Dump文件
- `before_pipeline_04_ptx.md`
- `after_pipeline_04_ptx.md`

---
## Stage5:make_cubin

|属性|值|
|---|---|
|Key|`cubin`|
|IR类型|binary|
|Dialects|(ptxas)|
|源码|`compiler.py:461`|

### Pass列表 (1 passes)

|#|Pass|功能|
|---|---|---|
|1|`ptxas`|NVIDIA PTX assembler|

### Dump文件
- `before_pipeline_05_cubin.md`
- `after_pipeline_05_cubin.md`
