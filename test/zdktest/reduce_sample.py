# reduce_sample.py
import triton
import triton.language as tl
import torch

# =========重点：combine_fn必须单独定义 + @triton.jit =========
@triton.jit
def add_combine(a, b):
    return a + b

@triton.jit
def reduce_sum_kernel(x_ptr, out_ptr):
    BLOCK_ROW : tl.constexpr = 8
    BLOCK_COL : tl.constexpr = 16
    # 生成二维block索引
    offs_row = tl.arange(0, BLOCK_ROW)[:, None]
    offs_col = tl.arange(0, BLOCK_COL)[None, :]
    x = tl.load(x_ptr + offs_row * BLOCK_COL + offs_col)
    # 传入预定义jit函数，不再用lambda
    sum_x = tl.reduce(x, axis=1, combine_fn=add_combine)
    tl.store(out_ptr + tl.arange(0, BLOCK_ROW), sum_x)

if __name__ == "__main__":
    x = torch.randn((8,16), device="cuda", dtype=torch.float32)
    out = torch.zeros((8,), device="cuda", dtype=torch.float32)
    grid = (1,)

    kernel = reduce_sum_kernel[grid](x, out)

    print("===== TTIR (TT_ReduceOp / tt.reduce) =====")
    print(kernel.asm["ttir"])

    # 打印Python AST
    import ast, inspect
    src = inspect.getsource(reduce_sum_kernel.fn)
    tree = ast.parse(src)
    print("\n==== Python AST ====")
    print(ast.dump(tree, indent=2))

