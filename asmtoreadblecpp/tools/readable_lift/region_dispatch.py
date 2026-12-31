#!/usr/bin/env python3
"""region_dispatch.py -- Return/tail emission, live-out flushing, switch blocks, and
0-goto structured while/switch dispatchers split out of region_struct.py.
"""
from __future__ import annotations


from .cfg_ir import BasicBlock, FunctionCFG
from .expr_fold import BlockFolder
from .expr_mem import build_xmm_args_stmt
from .xmm_abi_infer import TAIL, site_sig


def returns_nothing(cfg: FunctionCFG) -> bool:
    return cfg.values is not None and cfg.values.ret == 0


def _finish(cfg: FunctionCFG, indent: str, xpfx: str, call: str) -> str:
    """The last call of a function: its result is this function's result, if there is one."""
    return f"{indent}{xpfx}{call}; return 0ULL;" if returns_nothing(cfg) else f"{indent}{xpfx}return {call};"


def emit_ret(bf: BlockFolder, indent: str) -> str:
    pfx = "det_set_xmm_ret(x_xmm0); " if getattr(bf, "writes_xmm0_ret", False) else ""
    return f"{indent}{pfx}return to_u64({bf.regs.get('r_rax', '0')});"


def _build_tail_args(bf: Any, tail_arity: int | None) -> list[str]:
    base = [f"to_u64({bf.regs.get(r, '0')})" for r in ("r_rcx", "r_rdx", "r_r8", "r_r9")]
    if tail_arity is None:
        return base
    out = base[:min(4, max(0, tail_arity))]
    # A tail call reuses this function's own stack arguments; stores to them were lifted as writes to a5, a6, ...
    return out + [f"a{i}" for i in range(5, tail_arity + 1)]


def _xmm_prefix(bf: BlockFolder) -> str:
    if not getattr(bf, "xmm_abi_active", False):
        return ""
    st = build_xmm_args_stmt(bf, site_sig(getattr(bf, "xmm_sites", None), bf.bid, TAIL).takes)
    return st + " " if st else ""


def emit_tail(
    bf: BlockFolder, tail_sym: str, cfg: FunctionCFG, indent: str,
    call_resolver=None, tail_arity: int | None = None,
) -> str:
    if not tail_sym:
        return emit_ret(bf, indent)
    cfg.matched_rules.add("ABI-04_TAIL_CALL_RETURN")
    xpfx = _xmm_prefix(bf)
    a_list = _build_tail_args(bf, tail_arity)
    if tail_sym not in bf.ext_calls:
        bf.ext_calls.append(tail_sym)
    if call_resolver is not None:
        ce = call_resolver(tail_sym, a_list)
        if ce.startswith("@void:"):
            return f"{indent}{xpfx}{ce[6:]}; return 0ULL;"
        return _finish(cfg, indent, xpfx, ce)
    return f"{indent}{xpfx}return (ops && ops->{tail_sym}) ? ops->{tail_sym}({', '.join((a_list + ['0ULL'] * 4)[:4])}) : 0ULL;"


def emit_ret_or_tail(
    bf: BlockFolder, bb: BasicBlock, cfg: FunctionCFG, indent: str,
    call_resolver=None, tail_arities: dict[int, int] | None = None,
) -> str:
    if bb.term_kind != "tail":
        return emit_ret(bf, indent) if not returns_nothing(cfg) or getattr(bf, "writes_xmm0_ret", False) else f"{indent}return 0ULL;"
    t_ar = tail_arities.get(bb.bid) if tail_arities is not None else None
    xpfx = _xmm_prefix(bf)
    if bb.tail_reg:
        cfg.matched_rules.update({"ABI-04_TAIL_CALL_RETURN", "ABI-06_INDIRECT_CALL", "ABI-07_INDIRECT_TAIL_JUMP"})
        fn_e = bf._read(bb.tail_reg, 64)
        a_list = _build_tail_args(bf, t_ar)
        a_sfx = (", " + ", ".join(a_list)) if a_list else ""
        return _finish(cfg, indent, xpfx, f"call_fn_ptr({fn_e}{a_sfx})")
    if bb.tail_indirect_global and bb.tail_raw_sym and bf.allow_globals:
        gn = f"{bf.global_prefix}{bb.tail_sym}"
        bf.used_globals[gn] = bb.tail_raw_sym
        cfg.matched_rules.update({"ABI-04_TAIL_CALL_RETURN", "ABI-06_INDIRECT_CALL", "EXPR-07_STATIC_GLOBAL_TABLE"})
        a_list = _build_tail_args(bf, t_ar)
        a_sfx = (", " + ", ".join(a_list)) if a_list else ""
        return _finish(cfg, indent, xpfx, f"call_fn_ptr(read_field<uint64_t>(to_u64({gn}), 0x0){a_sfx})")
    return emit_tail(bf, bb.tail_sym, cfg, indent, call_resolver, tail_arity=t_ar)


def flush_live_out(bf: BlockFolder, live_out: set[str], indent: str, cond: str | None = None, bid: int = 0, cond_type: str = "bool") -> tuple[list[str], str]:
    to_write = sorted(bf.dirty_regs & live_out)
    out: list[str] = []
    cond_expr = cond or ""
    if cond is not None and to_write and any(f"v_{r[2:]}" in cond for r in to_write):
        cond_expr = f"cond_b{bid}"
        # A switch index is a number: storing it as bool would turn every case above 1 into case 1.
        out.append(f"{indent}const {cond_type} {cond_expr} = {cond};")
    # Parallel assignment: one `std::tie(...) = std::make_tuple(...)` when a sibling RHS reads a
    # register another assignment overwrites (e.g. `p++` vs `*p`).
    if len(to_write) > 1:
        names = {f"v_{r[2:]}" for r in to_write}
        if any(any(nm in bf.regs.get(r, "") for nm in names) for r in to_write):
            lhs = ", ".join(f"v_{r[2:]}" for r in to_write)
            rhs = ", ".join(f"to_u64({bf.regs.get(r, '0')})" for r in to_write)
            bf.rules.add("EXPR-16_PARALLEL_ASSIGN_TIE")
            out.append(f"{indent}std::tie({lhs}) = std::make_tuple({rhs});")
            return out, cond_expr
    for r in to_write:
        out.append(f"{indent}v_{r[2:]} = to_u64({bf.regs.get(r, '0')});")
    return out, cond_expr


def emit_switch_block(
    bb: BasicBlock, bf: BlockFolder, live_out: set[str],
    indent: str, target_action_fn,
) -> list[str]:
    idx_e = getattr(bf, "switch_idx_expr", None) or bf._read(bb.switch_idx_reg, 32)
    fl, expr = flush_live_out(bf, live_out, indent, idx_e, bb.bid, "uint32_t")
    lines = [f"{indent}{s}" for s in bf.stmts] + fl
    by_tgt: dict[int, list[int]] = {}
    for c_i, t_bid in enumerate(bb.switch_targets):
        by_tgt.setdefault(t_bid, []).append(c_i)
    lines.append(f"{indent}switch (static_cast<uint32_t>({expr})) {{")
    for t_bid, idxs in by_tgt.items():
        lbls = " ".join(f"case {ci}U:" for ci in idxs)
        lines.append(f"{indent}    {lbls} {target_action_fn(t_bid)}")
    lines.append(f"{indent}    default: return 0ULL;")
    lines.append(f"{indent}}}")
    return lines

