# Stage2:make_ttgir — BEFORE Pipeline

> 2026-07-16 21:47:12

|属性|值|
|---|---|
|Stage|Stage2:make_ttgir|
|时机|进入Stage前|
|IR类型|MLIR|
|Dialects|ttg+tt+ttng,arith,math,scf,cf|

## 即将执行的Pass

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

## IR内容

```mlir
#loc = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":307:0)
#loc15 = loc("x_ptr"(#loc))
#loc16 = loc("y_ptr"(#loc))
#loc17 = loc("o_ptr"(#loc))
#loc18 = loc("n"(#loc))
module {
  tt.func public @add_kernel(%x_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("x_ptr"(#loc)), %y_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("y_ptr"(#loc)), %o_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("o_ptr"(#loc)), %n: i32 {tt.divisibility = 16 : i32} loc("n"(#loc))) attributes {noinline = false} {
    %c1024_i32 = arith.constant 1024 : i32 loc(#loc1)
    %pid = tt.get_program_id x : i32 loc(#loc19)
    %off = arith.muli %pid, %c1024_i32 : i32 loc(#loc20)
    %off_0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32> loc(#loc21)
    %off_1 = tt.splat %off : i32 -> tensor<1024xi32> loc(#loc22)
    %off_2 = arith.addi %off_1, %off_0 : tensor<1024xi32> loc(#loc22)
    %m = tt.splat %n : i32 -> tensor<1024xi32> loc(#loc23)
    %m_3 = arith.cmpi slt, %off_2, %m : tensor<1024xi32> loc(#loc23)
    %x = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>> loc(#loc24)
    %x_4 = tt.addptr %x, %off_2 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32> loc(#loc24)
    %x_5 = tt.load %x_4, %m_3 : tensor<1024x!tt.ptr<f32>> loc(#loc25)
    %y = tt.splat %y_ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>> loc(#loc26)
    %y_6 = tt.addptr %y, %off_2 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32> loc(#loc26)
    %y_7 = tt.load %y_6, %m_3 : tensor<1024x!tt.ptr<f32>> loc(#loc27)
    %0 = tt.splat %o_ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>> loc(#loc11)
    %1 = tt.addptr %0, %off_2 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32> loc(#loc11)
    %2 = arith.addf %x_5, %y_7 : tensor<1024xf32> loc(#loc12)
    tt.store %1, %2, %m_3 : tensor<1024x!tt.ptr<f32>> loc(#loc13)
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