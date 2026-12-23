# Python AST — 进入 ast_to_ttir 前

> 生成时间: 2026-07-16 21:47:12
> Kernel 名称: `add_kernel`

## 说明

此文件是 Python 源码经 `ast.parse()` 解析后、传入 `ast_to_ttir()` 之前的 AST 结构。
AST (Abstract Syntax Tree) 是 Python 源码的语法树表示，Triton 的 `code_generator.py`
遍历此 AST 树，将其转换为 MLIR TTIR (Triton IR)。

## 源码

```python
def add_kernel(x_ptr,y_ptr,o_ptr,n,BLOCK_SIZE:tl.constexpr):
    pid=tl.program_id(0)
    off=pid*BLOCK_SIZE+tl.arange(0,BLOCK_SIZE)
    m=off<n
    x=tl.load(x_ptr+off,mask=m)
    y=tl.load(y_ptr+off,mask=m)
    tl.store(o_ptr+off,x+y,mask=m)

```

## AST Dump

```python
Module(
  body=[
    FunctionDef(
      name='add_kernel',
      args=arguments(
        posonlyargs=[],
        args=[
          arg(arg='x_ptr'),
          arg(arg='y_ptr'),
          arg(arg='o_ptr'),
          arg(arg='n'),
          arg(
            arg='BLOCK_SIZE',
            annotation=Attribute(
              value=Name(id='tl', ctx=Load()),
              attr='constexpr',
              ctx=Load()))],
        kwonlyargs=[],
        kw_defaults=[],
        defaults=[]),
      body=[
        Assign(
          targets=[
            Name(id='pid', ctx=Store())],
          value=Call(
            func=Attribute(
              value=Name(id='tl', ctx=Load()),
              attr='program_id',
              ctx=Load()),
            args=[
              Constant(value=0)],
            keywords=[])),
        Assign(
          targets=[
            Name(id='off', ctx=Store())],
          value=BinOp(
            left=BinOp(
              left=Name(id='pid', ctx=Load()),
              op=Mult(),
              right=Name(id='BLOCK_SIZE', ctx=Load())),
            op=Add(),
            right=Call(
              func=Attribute(
                value=Name(id='tl', ctx=Load()),
                attr='arange',
                ctx=Load()),
              args=[
                Constant(value=0),
                Name(id='BLOCK_SIZE', ctx=Load())],
              keywords=[]))),
        Assign(
          targets=[
            Name(id='m', ctx=Store())],
          value=Compare(
            left=Name(id='off', ctx=Load()),
            ops=[
              Lt()],
            comparators=[
              Name(id='n', ctx=Load())])),
        Assign(
          targets=[
            Name(id='x', ctx=Store())],
          value=Call(
            func=Attribute(
              value=Name(id='tl', ctx=Load()),
              attr='load',
              ctx=Load()),
            args=[
              BinOp(
                left=Name(id='x_ptr', ctx=Load()),
                op=Add(),
                right=Name(id='off', ctx=Load()))],
            keywords=[
              keyword(
                arg='mask',
                value=Name(id='m', ctx=Load()))])),
        Assign(
          targets=[
            Name(id='y', ctx=Store())],
          value=Call(
            func=Attribute(
              value=Name(id='tl', ctx=Load()),
              attr='load',
              ctx=Load()),
            args=[
              BinOp(
                left=Name(id='y_ptr', ctx=Load()),
                op=Add(),
                right=Name(id='off', ctx=Load()))],
            keywords=[
              keyword(
                arg='mask',
                value=Name(id='m', ctx=Load()))])),
        Expr(
          value=Call(
            func=Attribute(
              value=Name(id='tl', ctx=Load()),
              attr='store',
              ctx=Load()),
            args=[
              BinOp(
                left=Name(id='o_ptr', ctx=Load()),
                op=Add(),
                right=Name(id='off', ctx=Load())),
              BinOp(
                left=Name(id='x', ctx=Load()),
                op=Add(),
                right=Name(id='y', ctx=Load()))],
            keywords=[
              keyword(
                arg='mask',
                value=Name(id='m', ctx=Load()))]))],
      decorator_list=[])],
  type_ignores=[])
```

## AST 节点类型统计

| AST 节点类型 | 出现次数 |
|---:|:---|
| 28 | `Load` |
| 27 | `Name` |
| 6 | `Attribute` |
| 6 | `BinOp` |
| 5 | `arg` |
| 5 | `Assign` |
| 5 | `Store` |
| 5 | `Call` |
| 5 | `Add` |
| 3 | `keyword` |
| 2 | `Constant` |
| 1 | `Module` |
| 1 | `FunctionDef` |
| 1 | `arguments` |
| 1 | `Mult` |
| 1 | `Compare` |
| 1 | `Lt` |
| 1 | `Expr` |