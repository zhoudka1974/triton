#!/usr/bin/env python3
"""
Triton CUDA 编译流水线调试脚本
================================
对 vector-add kernel 进行编译，捕获每个 pipeline stage 前后的 IR，
并生成详细的 Markdown 日志文件到 DUMP_DIR。

用法:
    python run_vector_add_debug.py
"""

import os
import ast
from pathlib import Path
from datetime import datetime

DUMP_DIR = Path("/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add")
DUMP_DIR.mkdir(parents=True, exist_ok=True)

os.environ["TRITON_ALWAYS_COMPILE"] = "1"
os.environ["MLIR_ENABLE_DUMP"] = "1"

_STAGE_COUNTER = [0]
_CAPTURED = {}


# ============================================================================
# 流水线元数据 (基于源码分析)
# ============================================================================
def pipeline_meta(cap=90):
    arch = cap // 10
    ttir = [
        ("add_inliner","函数内联"),("add_rewrite_tensor_pointer","tensor_ptr改写"),
    ]
    if cap // 10 < 9:
        ttir.append(("add_rewrite_tensor_descriptor_to_pointer","tensor_descriptor改写(sm<90)"))
    ttir += [
        ("add_canonicalizer","规范化"),("add_combine","Triton Combine"),
        ("add_reorder_broadcast","broadcast重排"),("add_cse","CSE"),
        ("add_symbol_dce","死符号消除"),("add_loop_unroll","循环展开"),
    ]
    tgc = [
        ("add_convert_to_ttgpuir","★TTIR→TTGIR:layout encoding"),
        ("add_coalesce","合并访存"),("add_f32_dot_tc","F32 dot→TC"),
        ("add_plan_cta","CTA规划"),("add_remove_layout_conversions","消冗余LC(1)"),
        ("add_optimize_thread_locality","线程局部优化"),
        ("add_accelerate_matmul","matmul加速"),("add_remove_layout_conversions","消冗余LC(2)"),
        ("add_optimize_dot_operands","dot操作数优化"),
        ("add_optimize_descriptor_encoding","descriptor encoding"),
        ("add_loop_aware_cse","循环CSE"),
    ]
    if arch in [8,9]:
        tga = [
            ("[H]add_fuse_nested_loops","嵌套循环融合"),("[H]add_canonicalizer","规范化"),
            ("[H]add_triton_licm","LICM"),("[H]add_canonicalizer","规范化"),
            ("[H]add_combine_tensor_select_and_if","select/if合并"),
            ("[H]add_hopper_warpspec","warp spec"),("[H]add_assign_latencies","延迟分配"),
            ("[H]add_schedule_loops","循环调度"),("[H]add_pipeline","sw pipeline"),
        ]
    elif arch >= 10:
        tga = [
            ("[B]add_fuse_nested_loops","嵌套循环融合"),("[B]add_canonicalizer","规范化"),
            ("[B]add_triton_licm","LICM"),("[B]add_optimize_accumulator_init","acc init优化"),
            ("[B]add_hoist_tmem_alloc","TMEM提升"),("[B]add_promote_lhs_to_tmem","LHS→TMEM"),
            ("[B]add_assign_latencies","延迟"),("[B]add_schedule_loops","调度"),
            ("[B]add_warp_specialize","auto warp spec"),("[B]add_pipeline","sw pipeline"),
            ("[B]add_optimize_partition_warps","partition优化"),
            ("[B]add_combine_tensor_select_and_if","select/if合并"),
            ("[B]add_hoist_tmem_alloc","TMEM提升(2)"),
            ("[B]add_remove_tmem_tokens","TMEM token移除"),
        ]
    else:
        tga = [("add_triton_licm","LICM")]
    tgt = [
        ("add_canonicalizer","规范化"),("add_loop_aware_cse","循环CSE"),
        ("add_prefetch","prefetch"),("add_optimize_dot_operands","dot操作数(2)"),
        ("add_coalesce_async_copy","async copy合并"),
        ("add_optimize_tmem_layouts","TMEM layout"),
    ]
    if arch >= 9: tgt.append(("add_tma_lowering","TMA lowering(SM90+)"))
    tgt += [
        ("add_remove_layout_conversions","消冗余LC(3)"),("add_interleave_tmem","TMEM交错"),
        ("add_reduce_data_duplication","减少数据重复"),("add_reorder_instructions","指令重排"),
        ("add_loop_aware_cse","循环CSE(2)"),("add_symbol_dce","死符号消除"),
        ("add_fence_insertion","fence插入"),("add_lower_mma","MMA lowering"),
        ("add_sccp","SCCP"),("add_cse","CSE"),("add_canonicalizer","最终规范化"),
    ]
    ttgir = tgc + tga + tgt
    llir = [
        ("add_combine_tensor_select_and_if","select/if合并"),
        ("add_allocate_warp_groups","warp group分配"),("add_scf_to_cf","SCF→CF"),
        ("add_inliner","内联"),("add_allocate_shared_memory_nv","共享内存分配"),
        ("add_allocate_tensor_memory","TMEM分配"),
        ("add_check_matmul_two_cta","matmul检查"),
        ("add_allocate_global_scratch_memory","global scratch分配"),
        ("add_proxy_fence_insertion","proxy fence"),
        ("★add_to_llvmir","★TTGIR→LLVM:20+op converter"),
        ("add_canonicalizer","规范化"),("add_cse","CSE"),
        ("add_nvgpu_to_llvm","NVGPU→LLVM"),
        ("add_warp_specialize_to_llvm","warp_spec→LLVM"),
        ("add_canonicalizer","规范化"),("add_cse","CSE"),
        ("add_symbol_dce","死符号消除"),("add_nvvm_to_llvm","NVVM→LLVM"),
        ("add_di_scope","调试信息"),("llvm.optimize_module(O3)","LLVM O3"),
    ]
    return {
        "ttir": dict(key="ttir",name="Stage1:make_ttir",itype="MLIR",passes=ttir,
                     dialects="tt,arith,math,scf,cf",src="compiler.py:230"),
        "ttgir":dict(key="ttgir",name="Stage2:make_ttgir",itype="MLIR",passes=ttgir,
                     dialects="ttg+tt+ttng,arith,math,scf,cf",src="compiler.py:247"),
        "llir": dict(key="llir",name="Stage3:make_llir",itype="LLVM IR",passes=llir,
                     dialects="nvg→nvvm→llvm,scf→cf",src="compiler.py:339"),
        "ptx":  dict(key="ptx",name="Stage4:make_ptx",itype="PTX",
                     passes=[("llvm.translate_to_asm","NVPTX"),("post-process","重写version/target")],
                     dialects="(LLVM NVPTX)",src="compiler.py:435"),
        "cubin":dict(key="cubin",name="Stage5:make_cubin",itype="binary",
                     passes=[("ptxas","NVIDIA PTX assembler")],
                     dialects="(ptxas)",src="compiler.py:461"),
    }

META = pipeline_meta()


def write_summary():
    L = ["# Triton CUDA 编译流水线 — 完整总结","",
         f"> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Kernel: vector-add | GPU: NVIDIA CUDA","",
         "## 流水线总览","",
         "```text",
         "Python 源码",
         "   │ ast.parse() → Python AST  (→ before_ast_to_ttir.md)",
         "   ▼ code_generator.ast_to_ttir()",
         "Python AST → [1:make_ttir] → TTIR → [2:make_ttgir] → TTGIR",
         "  → [3:make_llir] → LLVM IR → [4:make_ptx] → PTX → [5:make_cubin] → cubin",
         "```","",
         "### 额外 Dump 文件",
         "- `before_ast_to_ttir.md` — Python AST (ast.parse 解析结果，进入 ast_to_ttir 前)",
         ""]
    for i,(k,s) in enumerate(META.items()):
        idx=i+1
        L+=["---",f"## {s['name']}","",
            f"|属性|值|","|---|---|",f"|Key|`{k}`|",f"|IR类型|{s['itype']}|",
            f"|Dialects|{s['dialects']}|",f"|源码|`{s['src']}`|","",
            f"### Pass列表 ({len(s['passes'])} passes)","",
            "|#|Pass|功能|","|---|---|---|"]
        for j,(pn,pd) in enumerate(s['passes']):
            L.append(f"|{j+1}|`{pn}`|{pd}|")
        L+=["",f"### Dump文件",
            f"- `before_pipeline_{idx:02d}_{k}.md`",
            f"- `after_pipeline_{idx:02d}_{k}.md`",""]
    (DUMP_DIR/"summary-total.md").write_text("\n".join(L))
    print(f"[OK] summary-total.md")


def ser(mod, sk):
    try:
        if hasattr(mod,'operation') and hasattr(mod.operation,'get_asm'):
            try: return str(mod.operation.get_asm(large_elements_limit=500,enable_debug_info=True,pretty_debug_info=True))
            except: pass
        if hasattr(mod,'get_asm'):
            try: return str(mod.get_asm())
            except: pass
        return str(mod)
    except Exception as e: return f"[序列化错误:{e}]"


def write_dump(sk, timing, idx, txt):
    s = META.get(sk)
    if not s: return
    fn = f"{timing}_pipeline_{idx:02d}_{sk}.md"
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    L = [f"# {s['name']} — {timing.upper()} Pipeline","",f"> {ts}","",
         f"|属性|值|","|---|---|",f"|Stage|{s['name']}|",
         f"|时机|{'进入Stage前' if timing=='before' else 'Stage完成后'}|",
         f"|IR类型|{s['itype']}|",f"|Dialects|{s['dialects']}|",""]
    if timing=="before":
        L+=["## 即将执行的Pass","","|#|Pass|功能|","|---|---|---|"]
        for j,(pn,pd) in enumerate(s['passes']): L.append(f"|{j+1}|`{pn}`|{pd}|")
        L.append("")
    L+=["## IR内容","",f"```{'mlir' if s['itype'] in ('MLIR','LLVM IR') else 'text'}"]
    lines=txt.split("\n")
    if len(lines)>3000:
        L.extend(lines[:3000]); L.append(f"...(截断,共{len(lines)}行)")
    else: L.append(txt)
    L.append("```")
    (DUMP_DIR/fn).write_text("\n".join(L))
    print(f"[OK] {fn}")


# ============================================================================
# ★ 核心注入: 使用官方 add_stages_inspection_hook
# ============================================================================
def inject():
    import triton.knobs as knobs
    def hook(backend_self, stages, options, language, capability):
        print(f"[HOOK] stages: {list(stages.keys())}, cap={capability}")
        for key in list(stages.keys()):
            if key in META:
                orig = stages[key]
                stages[key] = _wrap(key, orig)
                print(f"  [HOOK] wrapped: {key}")
    knobs.runtime.add_stages_inspection_hook = hook
    print("[INJECT] add_stages_inspection_hook registered")

def _wrap(sk, orig):
    def w(mod, meta):
        _STAGE_COUNTER[0] += 1
        idx = _STAGE_COUNTER[0]
        b4 = ser(mod, sk)
        _CAPTURED[(sk,"before")] = b4
        write_dump(sk, "before", idx, b4)
        res = orig(mod, meta)
        af = ser(res, sk)
        _CAPTURED[(sk,"after")] = af
        write_dump(sk, "after", idx, af)
        return res
    return w


# ============================================================================
# ★ AST 捕获: Monkey-patch JITFunction.parse()
# ============================================================================
def inject_ast_hook():
    """
    在 JITFunction.parse() 上注入 hook，使得每次编译前的
    Python AST 被 dump 到 before_ast_to_ttir.md。
    """
    import triton.runtime.jit as jit_mod

    _original_parse = jit_mod.JITFunction.parse

    def patched_parse(self):
        tree = _original_parse(self)
        _write_ast_dump(tree, self)
        return tree

    jit_mod.JITFunction.parse = patched_parse
    print("[INJECT] JITFunction.parse patched — AST dump enabled")


def _write_ast_dump(tree, jit_fn):
    """将 Python AST dump 写入 before_ast_to_ttir.md"""
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    fn_name = getattr(jit_fn, '__name__', 'unknown')
    src = getattr(jit_fn, '_src', '<unavailable>')

    L = [
        "# Python AST — 进入 ast_to_ttir 前",
        "",
        f"> 生成时间: {ts}",
        f"> Kernel 名称: `{fn_name}`",
        "",
        "## 说明",
        "",
        "此文件是 Python 源码经 `ast.parse()` 解析后、传入 `ast_to_ttir()` 之前的 AST 结构。",
        "AST (Abstract Syntax Tree) 是 Python 源码的语法树表示，Triton 的 `code_generator.py`",
        "遍历此 AST 树，将其转换为 MLIR TTIR (Triton IR)。",
        "",
        "## 源码",
        "",
        "```python",
        src,
        "```",
        "",
        "## AST Dump",
        "",
        "```python",
        ast.dump(tree, indent=2),
        "```",
        "",
        "## AST 节点类型统计",
        "",
    ]

    # 统计各节点类型出现次数
    node_counts = {}
    def count_nodes(node):
        name = type(node).__name__
        node_counts[name] = node_counts.get(name, 0) + 1
        for child in ast.iter_child_nodes(node):
            count_nodes(child)
    count_nodes(tree)

    L.append("| AST 节点类型 | 出现次数 |")
    L.append("|---:|:---|")
    for name, count in sorted(node_counts.items(), key=lambda x: -x[1]):
        L.append(f"| {count} | `{name}` |")

    fp = DUMP_DIR / "before_ast_to_ttir.md"
    fp.write_text("\n".join(L), encoding="utf-8")
    print(f"[OK] before_ast_to_ttir.md  ({fn_name})")


# ============================================================================
# Main
# ============================================================================
def main():
    print("="*60); print(f"Triton CUDA Pipeline Debug Runner\nDump: {DUMP_DIR}"); print("="*60)
    print()
    print("[1/4] summary-total.md ..."); write_summary(); print()
    print("[2/4] Injecting pipeline hook ..."); inject(); print()
    print("[3/4] Injecting AST hook ..."); inject_ast_hook(); print()
    print("[4/4] Running vector-add ...")
    import torch, triton, triton.language as tl
    DEV = triton.runtime.driver.active.get_active_torch_device()
    print(f"  Device: {DEV}")

    @triton.jit
    def add_kernel(x_ptr,y_ptr,o_ptr,n,BLOCK_SIZE:tl.constexpr):
        pid=tl.program_id(0)
        off=pid*BLOCK_SIZE+tl.arange(0,BLOCK_SIZE)
        m=off<n
        x=tl.load(x_ptr+off,mask=m)
        y=tl.load(y_ptr+off,mask=m)
        tl.store(o_ptr+off,x+y,mask=m)

    def add(x,y):
        o=torch.empty_like(x)
        n=o.numel()
        add_kernel[lambda m:(triton.cdiv(n,m['BLOCK_SIZE']),)](x,y,o,n,BLOCK_SIZE=1024)
        return o

    torch.manual_seed(0)
    size=98432
    x=torch.rand(size,device=DEV); y=torch.rand(size,device=DEV)
    ref=x+y; out=add(x,y)
    d=torch.max(torch.abs(ref-out))
    print(f"  Max diff: {d}")
    assert d<1e-5, f"Mismatch! {d}"
    print("  ✓ OK")
    print(); print("="*60); print("Generated:")
    for f in sorted(DUMP_DIR.glob("*.md")):
        print(f"  {f.name} ({f.stat().st_size/1024:.1f}KB)")
    print("="*60); print("Done!")

if __name__=="__main__": main()
