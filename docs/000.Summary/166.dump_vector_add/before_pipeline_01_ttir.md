# Stage1:make_ttir — BEFORE Pipeline

> 2026-07-16 21:47:12

|属性|值|
|---|---|
|Stage|Stage1:make_ttir|
|时机|进入Stage前|
|IR类型|MLIR|
|Dialects|tt,arith,math,scf,cf|

## 即将执行的Pass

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

## IR内容

```mlir
#loc = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":307:0)
#loc14 = loc("x_ptr"(#loc))
#loc15 = loc("y_ptr"(#loc))
#loc16 = loc("o_ptr"(#loc))
#loc17 = loc("n"(#loc))
module {
  tt.func public @add_kernel(%x_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("x_ptr"(#loc)), %y_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("y_ptr"(#loc)), %o_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("o_ptr"(#loc)), %n: i32 {tt.divisibility = 16 : i32} loc("n"(#loc))) attributes {noinline = false} {
    %pid = tt.get_program_id x : i32 loc(#loc18)
    %off = arith.constant 1024 : i32 loc(#loc19)
    %off_0 = arith.constant 1024 : i32 loc(#loc19)
    %off_1 = arith.extsi %pid : i32 to i64 loc(#loc19)
    %off_2 = arith.extsi %off_0 : i32 to i64 loc(#loc19)
    %off_3 = arith.muli %off_1, %off_2 : i64 loc(#loc19)
    %off_4 = arith.constant 2147483647 : i64 loc(#loc19)
    %off_5 = arith.constant -2147483648 : i64 loc(#loc19)
    %off_6 = arith.cmpi sle, %off_3, %off_4 : i64 loc(#loc19)
    %off_7 = arith.cmpi sge, %off_3, %off_5 : i64 loc(#loc19)
    %off_8 = arith.andi %off_6, %off_7 : i1 loc(#loc19)
    %off_9 = arith.muli %pid, %off_0 : i32 loc(#loc19)
    %off_10 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32> loc(#loc20)
    %off_11 = tt.splat %off_9 : i32 -> tensor<1024xi32> loc(#loc21)
    %off_12 = arith.extsi %off_11 : tensor<1024xi32> to tensor<1024xi64> loc(#loc21)
    %off_13 = arith.extsi %off_10 : tensor<1024xi32> to tensor<1024xi64> loc(#loc21)
    %off_14 = arith.addi %off_12, %off_13 : tensor<1024xi64> loc(#loc21)
    %off_15 = arith.constant 2147483647 : i64 loc(#loc21)
    %off_16 = arith.constant -2147483648 : i64 loc(#loc21)
    %off_17 = arith.constant dense<2147483647> : tensor<1024xi64> loc(#loc21)
    %off_18 = arith.cmpi sle, %off_14, %off_17 : tensor<1024xi64> loc(#loc21)
    %off_19 = arith.constant dense<-2147483648> : tensor<1024xi64> loc(#loc21)
    %off_20 = arith.cmpi sge, %off_14, %off_19 : tensor<1024xi64> loc(#loc21)
    %off_21 = arith.andi %off_18, %off_20 : tensor<1024xi1> loc(#loc21)
    %off_22 = arith.addi %off_11, %off_10 : tensor<1024xi32> loc(#loc21)
    %m = tt.splat %n : i32 -> tensor<1024xi32> loc(#loc22)
    %m_23 = arith.cmpi slt, %off_22, %m : tensor<1024xi32> loc(#loc22)
    %x = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>> loc(#loc23)
    %x_24 = tt.addptr %x, %off_22 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32> loc(#loc23)
    %x_25 = tt.load %x_24, %m_23 : tensor<1024x!tt.ptr<f32>> loc(#loc24)
    %y = tt.splat %y_ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>> loc(#loc25)
    %y_26 = tt.addptr %y, %off_22 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32> loc(#loc25)
    %y_27 = tt.load %y_26, %m_23 : tensor<1024x!tt.ptr<f32>> loc(#loc26)
    %0 = tt.splat %o_ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>> loc(#loc10)
    %1 = tt.addptr %0, %off_22 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32> loc(#loc10)
    %2 = arith.addf %x_25, %y_27 : tensor<1024xf32> loc(#loc11)
    tt.store %1, %2, %m_23 : tensor<1024x!tt.ptr<f32>> loc(#loc12)
    tt.return loc(#loc13)
  } loc(#loc)
} loc(#loc)
#loc1 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":308:22)
#loc2 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":309:12)
#loc3 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":309:35)
#loc4 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":309:23)
#loc5 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":310:10)
#loc6 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":311:20)
#loc7 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":311:14)
#loc8 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":312:20)
#loc9 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":312:14)
#loc10 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":313:19)
#loc11 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":313:25)
#loc12 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":313:23)
#loc13 = loc("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add/run_vector_add_debug.py":313:4)
#loc18 = loc("pid"(#loc1))
#loc19 = loc("off"(#loc2))
#loc20 = loc("off"(#loc3))
#loc21 = loc("off"(#loc4))
#loc22 = loc("m"(#loc5))
#loc23 = loc("x"(#loc6))
#loc24 = loc("x"(#loc7))
#loc25 = loc("y"(#loc8))
#loc26 = loc("y"(#loc9))

```