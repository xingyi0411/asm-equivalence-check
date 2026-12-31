#!/usr/bin/env python3
"""structurer.py -- Sound CFG structurer orchestrator with cross-block GPR liveness.

Uses `region_struct.structure_cfg_regions()` for general goto-free natural loops,
COFF switch jump tables, guards, diamonds, and minimal structured DAG dispatchers.
Sets `is_idiomatic = True` only when 100% of instructions are handled with zero raw
flags, `stack_frame[]`, or `goto`s.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import det_lifter as dl  # noqa: E402
from .call_arity import analyze_call_sites, classify_cpp_symbol, stored_arg_slots, variadic_save_area  # noqa: E402
from .cfg_ir import FunctionCFG, MEM_RE  # noqa: E402
from .expr_fold import BlockFolder, CANON_ARG  # noqa: E402
from .expr_mem import _RBP_DISP_RE, _RSP_DISP_RE, p_int  # noqa: E402
from .liveness import compute_gpr_liveness  # noqa: E402
from .liveness_xmm import ALL_XMM_MEM_OPS, analyze_xmm_abi, calls_with_live_ret, xmm_mem_width  # noqa: E402
from .xmm_abi_infer import UNKNOWN  # noqa: E402
from .region_dispatch import returns_nothing
from .region_struct import structure_cfg_regions  # noqa: E402
from .simplify import format_clean_function  # noqa: E402


def _analyze_stack_frame(cfg: FunctionCFG) -> tuple[bool, dict[int, int]]:
    uses_v_rsp = False
    addr_taken = False
    xmm_stack = False
    slot_widths: dict[int, set[int]] = {}
    base_arg = cfg.entry_stack_arg_base
    for bb in cfg.blocks:
        for it in bb.insns:
            op = it["op"]
            parts = it["parts"]
            is_xmm_op = op in ALL_XMM_MEM_OPS
            for idx_p, pt in enumerate(parts):
                ps = pt.strip()
                mm = MEM_RE.match(ps)
                if not mm:
                    continue
                inner = mm.group(3).strip().lower()
                disp: int | None = None
                if (mr := _RSP_DISP_RE.match(inner)):
                    disp = p_int(mr.group(1) or "0")
                elif cfg.rbp_offset is not None and (mb := _RBP_DISP_RE.match(inner)):
                    off = p_int(mb.group(2) or "0") * (-1 if mb.group(1) == "-" else 1)
                    if cfg.rbp_offset + off >= 0:
                        disp = cfg.rbp_offset + off
                elif re.search(r"\brsp\b", inner) or (cfg.rbp_offset is not None and re.search(r"\brbp\b", inner)):
                    uses_v_rsp = True
                if disp is None:
                    continue
                if base_arg >= 0 and disp >= base_arg + 0x28 and ((disp - base_arg - 0x28) % 8 == 0):
                    if 5 <= 5 + (disp - base_arg - 0x28) // 8 <= 16:
                        continue
                if op == "lea" and idx_p == 1:
                    addr_taken = True
                    slot_widths.setdefault(disp, set())
                    continue
                if is_xmm_op:
                    xmm_stack = True
                    slot_widths.setdefault(disp, set()).add(xmm_mem_width(op))
                    continue
                if mm.group(1) and mm.group(1).lower() in dl.PTR_WIDTH:
                    mw = dl.PTR_WIDTH[mm.group(1).lower()]
                elif op == "movzx":
                    mw = 8
                elif op in ("movsx", "movsxd"):
                    mw = 32
                else:
                    mw = dl._op_width(parts[0], parts[1] if len(parts) > 1 else parts[0])
                slot_widths.setdefault(disp, set()).add(mw)
    disps = sorted(slot_widths)
    has_overlap = any(disps[i] + max((w for w in slot_widths[disps[i]] if w <= 64), default=64) // 8 > disps[i + 1] for i in range(len(disps) - 1))
    has_close = any(disps[i + 1] - disps[i] < 8 for i in range(len(disps) - 1))
    has_multi_w = any(len(ws) > 1 or (128 in ws) for ws in slot_widths.values())
    need_buf = uses_v_rsp or addr_taken or xmm_stack or has_overlap or has_close or has_multi_w
    if not need_buf:
        return False, {d: 64 for d in disps}
    slot_bits: dict[int, int] = {}
    for i, d in enumerate(disps):
        nxt_d = disps[i + 1] if i + 1 < len(disps) else (d + 8)
        gap = max(1, nxt_d - d)
        align_b = 8 if d % 8 == 0 else (4 if d % 4 == 0 else (2 if d % 2 == 0 else 1))
        while align_b > gap:
            align_b //= 2
        ws_b = [w // 8 for w in slot_widths[d] if w in (8, 16, 32, 64)]
        cap_b = min(align_b, max(ws_b)) if ws_b else align_b
        sb = 8 if cap_b >= 8 else (4 if cap_b >= 4 else (2 if cap_b >= 2 else 1))
        slot_bits[d] = sb * 8
    return True, slot_bits


def _detect_whole_fn_idiom(cfg: FunctionCFG, bf: BlockFolder) -> None:
    if len(cfg.blocks) != 1 or bf.unsupported or bf.has_call or cfg.blocks[0].term_kind != "ret":
        return
    rax = bf.regs.get("r_rax", "")
    if not bf.stmts and "r_rax" in bf.dirty_regs:
        if re.match(r"^(?:-?0x[0-9a-fA-F]+|-?\d+|\"[^\"]*\")$", rax) or rax.startswith("read_field<"):
            cfg.matched_rules.add("FN-01_CONST_OR_FIELD_GETTER")
    elif len(bf.stmts) == 1 and bf.stmts[0].startswith("write_field<") and "r_rax" not in bf.dirty_regs:
        cfg.matched_rules.add("FN-02_FIELD_SETTER")


def _check_idiomatic(body_text: str, any_unsupported: bool) -> bool:
    if any_unsupported or any(tok in body_text for tok in ("/*flag:", "// unhandled:", "stack_frame[")):
        return False
    return not (re.search(r"\bgoto\s+(?!L\d+_(?:\d+|end|break);)", body_text) or re.search(r"\bf_(?:cf|zf|sf|of|pf)\b", body_text))


def structure_function(
    cfg: FunctionCFG,
    *,
    type_fields: dict[int, tuple[str, str]] | None = None,
    allow_globals: bool = False,
    global_prefix: str = "g_rip_",
    used_globals: dict[str, str] | None = None,
    call_resolver=None,
    sym_resolver=None,
    callee_arity_fn=None,
    xmm_sites=None,
    xmm_sig=None,
    max_entry_args: int = 4,
    gt_symbol: str = "",
    out_blocks: list | None = None,
) -> tuple[str, str, bool, list[str]]:
    stack_locals: dict[int, str] = {}
    pre_need_buf, slot_bits = _analyze_stack_frame(cfg)
    stack_arg_stores = stored_arg_slots(cfg)
    is_multi = len(cfg.blocks) > 1 or bool(cfg.back_edges)
    if callee_arity_fn is not None:
        cfg.matched_rules.add("ABI-11_EXACT_CALLEE_ARITY_LINK")
    fn_kind, _owner_cls = classify_cpp_symbol(gt_symbol or cfg.fn_name)
    if fn_kind in ("method", "ctor", "dtor"):
        cfg.matched_rules.add("TYPE-02_CPP_CLASS_THIS_VTABLE")
    elif fn_kind == "lambda":
        cfg.matched_rules.add("FN-05_CPP_LAMBDA_CLOSURE")
    elif fn_kind == "funclet":
        cfg.matched_rules.add("FN-06_OUTLINED_BLOCK_FUNCTION")
    call_arities, tail_arities, _ = analyze_call_sites(
        cfg, callee_arity_fn=callee_arity_fn, max_entry_args=max_entry_args,
    )
    live_in, live_out, cross_regs = compute_gpr_liveness(
        cfg, call_arities=call_arities, tail_arities=tail_arities, returns=not returns_nothing(cfg),
    )
    if not is_multi:
        cross_regs = set()
    entry_live = live_in.get(0, set())
    base_seed = {r: f"v_{r[2:]}" for r in cross_regs} if is_multi else dict(CANON_ARG)
    bfs: dict[int, BlockFolder] = {}
    # A jump through a table that was not recovered would become a call to a wrong address.
    any_unsupported = any(bb.term_kind == "tail" and bb.tail_reg and dl.switch_dispatch_at(bb.insns, len(bb.insns) - 1) for bb in cfg.blocks)

    # Analyze Win64 XMM liveness, entry args, and return marshaling.
    cross_xmms, entry_live_xmms, xmm_abi_active, writes_xmm0_ret = analyze_xmm_abi(cfg, xmm_sites, xmm_sig)
    if any(s != UNKNOWN for s in (xmm_sites or {}).values()):
        cfg.matched_rules.add("ABI-18_XMM_SITE_SIGNATURES")
    xmm_ret_calls = calls_with_live_ret(cfg, xmm_sites, writes_xmm0_ret)

    for bb in cfg.blocks:
        seed = dict(base_seed)
        if bb.bid == 0 and is_multi:
            for r, a in CANON_ARG.items():
                if r not in cross_regs:
                    seed[r] = a if r in entry_live else "0"
        bf = BlockFolder(
            cfg.data_syms, cfg.matched_rules,
            type_fields=type_fields, stack_locals=stack_locals, seed_regs=seed, bid=bb.bid,
            entry_stack_arg_base=cfg.entry_stack_arg_base, rbp_offset=cfg.rbp_offset,
            allow_globals=allow_globals, global_prefix=global_prefix,
            used_globals=used_globals, call_resolver=call_resolver,
            sym_resolver=sym_resolver, call_arities=call_arities,
            slot_bits=slot_bits, need_buf=pre_need_buf,
        )
        bf.cross_xmms, bf.stack_arg_stores = cross_xmms, stack_arg_stores  # type: ignore[attr-defined]
        bf.xmm_abi_active = xmm_abi_active  # type: ignore[attr-defined]
        bf.xmm_sites, bf.xmm_ret_calls = xmm_sites, xmm_ret_calls  # type: ignore[attr-defined]
        bf.writes_xmm0_ret = writes_xmm0_ret  # type: ignore[attr-defined]
        run_insns = bb.insns[:-bb.switch_dispatch_len] if (bb.term_kind == "switch" and bb.switch_dispatch_len > 0) else bb.insns
        for insn in run_insns:
            bf.step(insn)
        if bb.term_kind == "switch":
            bf.switch_idx_expr = bf._read(bb.switch_idx_reg, 32)  # type: ignore[attr-defined]
        bfs[bb.bid] = bf
        if bb.bid == 0 or bb.preds:
            any_unsupported |= bool(bf.unsupported)

    # Cross-block flag propagation for adc/sbb, jcc, cmovcc, and setcc.
    flag_decls: list[str] = []
    flag_tok_re = re.compile(r"/\*flag:([a-z]+)\*/ false")
    for bb in cfg.blocks:
        if bb.insns and bb.insns[0]["op"] in ("adc", "sbb") and bb.preds:
            pred_cf = [(bfs[p], bfs[p].fold_cond("b")) for p in bb.preds if bfs[p].last_flags is not None and "/*flag:" not in bfs[p].fold_cond("b")]
            if len(pred_cf) == len(bb.preds):
                fv = f"_cf_b{bb.bid}"
                flag_decls.append(f"    bool {fv} = false; (void){fv};")
                for pbf, ce in pred_cf: pbf.stmts.append(f"{fv} = {ce};")
                for k_r, v_r in list(bfs[bb.bid].regs.items()):
                    if "/*flag:b*/ false" in v_r: bfs[bb.bid].regs[k_r] = v_r.replace("/*flag:b*/ false", fv)
                bfs[bb.bid].stmts = [s.replace("/*flag:b*/ false", fv) for s in bfs[bb.bid].stmts]
        # General cross-block flag tokens left by cmovcc/setcc at block entry.
        lf_parts = list(bfs[bb.bid].last_flags[:3]) if bfs[bb.bid].last_flags else []
        blob = "\n".join(bfs[bb.bid].stmts + list(bfs[bb.bid].regs.values()) + lf_parts)
        for cc in sorted(set(flag_tok_re.findall(blob))):
            if not bb.preds: continue
            pred_e = [(bfs[p], bfs[p].fold_cond(cc)) for p in bb.preds if bfs[p].last_flags is not None and "/*flag:" not in bfs[p].fold_cond(cc)]
            if len(pred_e) == len(bb.preds):
                fv = f"_flg_b{bb.bid}_{cc}"
                flag_decls.append(f"    bool {fv} = false; (void){fv};")
                for pbf, ce in pred_e: pbf.stmts.append(f"{fv} = {ce};")
                tok = f"/*flag:{cc}*/ false"
                for k_r, v_r in list(bfs[bb.bid].regs.items()):
                    if tok in v_r: bfs[bb.bid].regs[k_r] = v_r.replace(tok, fv)
                bfs[bb.bid].stmts = [s.replace(tok, fv) for s in bfs[bb.bid].stmts]
                if bfs[bb.bid].last_flags is not None:
                    lk, ll, lr, lw = bfs[bb.bid].last_flags
                    bfs[bb.bid].last_flags = (lk, ll.replace(tok, fv), lr.replace(tok, fv), lw)
                cfg.matched_rules.add("EXPR-14_CROSS_BLOCK_CMOV_FLAGS")
        if bb.term_kind == "jcc" and bfs[bb.bid].last_flags is None and bb.preds:
            pred_exprs = []
            for p in bb.preds:
                pbf = bfs[p]
                if pbf.last_flags is not None:
                    ce = pbf.fold_cond(bb.cond_op)
                    if "/*flag:" not in ce:
                        pred_exprs.append((pbf, ce))
            if len(pred_exprs) == len(bb.preds):
                fv = f"_flg_b{bb.bid}"
                flag_decls.append(f"    bool {fv} = false; (void){fv};")
                for pbf, ce in pred_exprs:
                    pbf.stmts.append(f"{fv} = {ce};")
                bfs[bb.bid].last_flags = ("pre_bool", fv, "0", 8)

    if len(cfg.blocks) == 1 and not cfg.back_edges and cfg.blocks[0].term_kind == "ret":
        _detect_whole_fn_idiom(cfg, bfs[0])
    if any(it["op"] == "test" and len(it["parts"]) == 2 and it["parts"][0].lower() == it["parts"][1].lower() for bb in cfg.blocks for it in bb.insns) and \
       any(it["op"] == "call" and not it["target"] and it["parts"] and "[" in it["parts"][0] for bb in cfg.blocks for it in bb.insns):
        cfg.matched_rules.add("FN-03_VTABLE_SAFE_RELEASE")

    def _tail_writes_rax(bb) -> bool:
        if bb.tail_reg:
            return True
        if bb.tail_sym and call_resolver is not None:
            return not str(call_resolver(bb.tail_sym, [])).startswith("@void:")
        return bool(bb.tail_sym)

    has_rax_write = not returns_nothing(cfg) and any("r_rax" in bf.dirty_regs for bf in bfs.values()) or not returns_nothing(cfg) and any(_tail_writes_rax(bb) for bb in cfg.blocks)
    body_lines, ok = structure_cfg_regions(
        cfg, bfs, live_out, call_resolver=call_resolver,
        tail_arities=tail_arities, is_void=not has_rax_write, out_blocks=out_blocks,
    )
    ext_calls = list(dict.fromkeys([c for bf in bfs.values() for c in bf.ext_calls] + [bb.tail_sym for bb in cfg.blocks if bb.tail_sym]))
    if not ok or not body_lines:
        return "", "", False, ext_calls
    if not body_lines[-1].lstrip().startswith("return "):
        body_lines.append("    return 0ULL;")

    body_text = "\n".join(body_lines)
    # Declare cross-block regs initialized from entry args ONLY if live at block 0!
    decls = [
        f"    uint64_t v_{r[2:]} = {CANON_ARG[r] if (r in CANON_ARG and r in entry_live) else '0'}; (void)v_{r[2:]};"
        for r in sorted(cross_regs)
    ] if is_multi else []
    all_x_names = sorted(cross_xmms | set(entry_live_xmms) | set(re.findall(r"\bxmm(?:[0-9]|1[0-5])\b", body_text)))
    if all_x_names:
        if len(all_x_names) >= 2:
            cfg.matched_rules.add("SIMD-15_XMM_REG_INITIALIZER_LIST")
        x_inits = ", ".join(f"x_{xm}{{}}" for xm in all_x_names)
        decls.append(f"    [[maybe_unused]] XmmReg {x_inits};")
    if entry_live_xmms:
        x_ptrs = [f"&x_xmm{i}" if f"xmm{i}" in entry_live_xmms else "nullptr" for i in range(4)]
        while x_ptrs and x_ptrs[-1] == "nullptr":
            x_ptrs.pop()
        decls.append(f"    consume_xmm_args({', '.join(x_ptrs)});")
    decls += flag_decls
    disps = sorted(stack_locals)
    uses_v_rsp = bool(re.search(r"\bv_rsp\b", body_text))
    uses_v_rbp = cfg.rbp_offset is not None and bool(re.search(r"\bv_rbp\b", body_text))
    need_buf = pre_need_buf or uses_v_rsp or uses_v_rbp or (bool(disps) and (
        "&local_" in body_text
        or any(disps[i + 1] - disps[i] < 8 for i in range(len(disps) - 1))
        or bool(re.search(r"std::mem(?:cpy|move|set)\([^;]*&local_", body_text))
    ))
    if need_buf:
        cfg.matched_rules.add("ABI-08_CONTIGUOUS_STACK_STRUCT")
        max_ms = max(
            (int(m.group(1), 16) if m.group(1).lower().startswith("0x") else int(m.group(1))
             for m in re.finditer(r"memset\([^,]+,\s*0,\s*(0x[0-9a-fA-F]+|\d+)", body_text)),
            default=0,
        )
        max_d = max(disps) if disps else 0
        raw_sz = max(max_d + 0x80, cfg.frame_size + 0x80, max_d + max_ms + 0x40)
        buf_sz = (min(raw_sz, 0x200000) + 15) & ~15
        decls.append(f"    alignas(16) uint8_t _locals[0x{buf_sz:x}];")
        if uses_v_rsp:
            decls = [d for d in decls if not d.startswith("    uint64_t v_rsp =")]
            decls.append("    uint64_t v_rsp = to_u64(_locals); (void)v_rsp;")
        if uses_v_rbp:
            decls = [d for d in decls if not d.startswith("    uint64_t v_rbp =")]
            decls.append(f"    uint64_t v_rbp = to_u64(_locals + 0x{cfg.rbp_offset:x}); (void)v_rbp;")
        for d in disps:
            nm = stack_locals[d]
            ety = dl.WIDTH_TYPES[slot_bits.get(d, 64)][0]
            decls.append(f"    {ety}& {nm} = *reinterpret_cast<{ety}*>(_locals + 0x{d:x}); (void){nm};")
    else:
        decls += [f"    uint64_t {nm} = 0; (void){nm};" for _d, nm in sorted(stack_locals.items())]
    if need_buf and (va := variadic_save_area(cfg)) is not None:
        cfg.matched_rules.add("ABI-19_VARIADIC_SAVE_AREA")
        decls.append(f"    const uint64_t _va[8] = {{a5, a6, a7, a8, a9, a10, a11, a12}}; std::memcpy(_locals + 0x{va:x}, _va, sizeof _va);")
    for vr in sorted(set(re.findall(r"\bv_(?:rax|rbx|rcx|rdx|rsi|rdi|rbp|rsp|r[89]|r1[0-5])\b", body_text))):
        cn = "r_" + vr[2:]
        init_v = (
            "to_u64(_locals)" if vr == "v_rsp"
            else (f"to_u64(_locals + 0x{cfg.rbp_offset:x})" if (vr == "v_rbp" and cfg.rbp_offset is not None)
                  else (CANON_ARG[cn] if (cn in CANON_ARG and cn in entry_live) else "0"))
        )
        line = f"    uint64_t {vr} = {init_v}; (void){vr};"
        if not any(d.startswith(f"    uint64_t {vr} =") for d in decls):
            decls.append(line) if vr in ("v_rsp", "v_rbp") else decls.insert(0, line)
    for xv in sorted(set(re.findall(r"\bx_xmm(?:[0-9]|1[0-5])\b", body_text))):
        if not any(re.search(rf"\b{re.escape(xv)}\b", d) for d in decls):
            decls.append(f"    [[maybe_unused]] XmmReg {xv}{{}};")
    all_body = "\n".join(decls + body_lines)
    if not _check_idiomatic(all_body, any_unsupported):
        return "", "", False, ext_calls

    rules_note = ", ".join(sorted(cfg.matched_rules)) if cfg.matched_rules else "none"
    clean_code, thunk_code = format_clean_function(cfg.rva, cfg.fn_name, rules_note, decls, body_lines, has_rax_write, cfg.matched_rules, cfg.values)
    return clean_code, thunk_code, True, ext_calls
