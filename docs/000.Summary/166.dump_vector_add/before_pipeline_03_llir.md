# Stage3:make_llir — BEFORE Pipeline

> 2026-07-16 21:47:12

|属性|值|
|---|---|
|Stage|Stage3:make_llir|
|时机|进入Stage前|
|IR类型|LLVM IR|
|Dialects|nvg→nvvm→llvm,scf→cf|

## 即将执行的Pass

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

## IR内容

```mlir
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#loc = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":307:0)
#loc15 = loc("x_ptr"(#loc))
#loc16 = loc("y_ptr"(#loc))
#loc17 = loc("o_ptr"(#loc))
#loc18 = loc("n"(#loc))
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:75", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @add_kernel(%x_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("x_ptr"(#loc)), %y_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("y_ptr"(#loc)), %o_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("o_ptr"(#loc)), %n: i32 {tt.divisibility = 16 : i32} loc("n"(#loc))) attributes {noinline = false} {
    %c1024_i32 = arith.constant 1024 : i32 loc(#loc1)
    %pid = tt.get_program_id x : i32 loc(#loc19)
    %off = arith.muli %pid, %c1024_i32 : i32 loc(#loc20)
    %off_0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked> loc(#loc21)
    %off_1 = tt.splat %off : i32 -> tensor<1024xi32, #blocked> loc(#loc22)
    %off_2 = arith.addi %off_1, %off_0 : tensor<1024xi32, #blocked> loc(#loc22)
    %m = tt.splat %n : i32 -> tensor<1024xi32, #blocked> loc(#loc23)
    %m_3 = arith.cmpi slt, %off_2, %m : tensor<1024xi32, #blocked> loc(#loc23)
    %x = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc24)
    %x_4 = tt.addptr %x, %off_2 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked> loc(#loc24)
    %x_5 = tt.load %x_4, %m_3 : tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc25)
    %y = tt.splat %y_ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc26)
    %y_6 = tt.addptr %y, %off_2 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked> loc(#loc26)
    %y_7 = tt.load %y_6, %m_3 : tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc27)
    %0 = tt.splat %o_ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc11)
    %1 = tt.addptr %0, %off_2 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked> loc(#loc11)
    %2 = arith.addf %x_5, %y_7 : tensor<1024xf32, #blocked> loc(#loc12)
    tt.store %1, %2, %m_3 : tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc13)
    tt.return loc(#loc14)
  } loc(#loc)
} loc(#loc)
#loc1 = loc(unknown)
#loc2 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":308:22)
#loc3 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":309:12)
#loc4 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":309:35)
#loc5 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":309:23)
#loc6 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":310:10)
#loc7 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":311:20)
#loc8 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":311:14)
#loc9 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":312:20)
#loc10 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":312:14)
#loc11 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":313:19)
#loc12 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":313:25)
#loc13 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":313:23)
#loc14 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":313:4)
#loc19 = loc("pid"(#loc2))
#loc20 = loc("off"(#loc3))
#loc21 = loc("off"(#loc4))
#loc22 = loc("off"(#loc5))
#loc23 = loc("m"(#loc6))
#loc24 = loc("x"(#loc7))
#loc25 = loc("x"(#loc8))
#loc26 = loc("y"(#loc9))
#loc27 = loc("y"(#loc10))

```