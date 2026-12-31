#!/usr/bin/env python3
"""region_loop.py -- Natural loop discovery, clean while/for emission, shared-exit
block predicates, and else-if chain flattening. Zero AI / Zero API.
"""
from __future__ import annotations

import re
from collections import Counter

from .cfg_ir import BasicBlock, FunctionCFG
from .expr_fold import BlockFolder, negate_cond
from .region_dispatch import emit_ret_or_tail, flush_live_out

_ASSIGN_RE = re.compile(r"^\s*(v_[a-z0-9]+)\s*=\s*(.+);\s*$")


def find_natural_loops(cfg: FunctionCFG) -> dict[int, set[int]]:
    by_hdr: dict[int, list[int]] = {}
    for latch, hdr in cfg.back_edges:
        by_hdr.setdefault(hdr, []).append(latch)
    blocks = {b.bid: b for b in cfg.blocks}
    loops: dict[int, set[int]] = {}
    for hdr, latches in by_hdr.items():
        body: set[int] = {hdr}
        stack = list(latches)
        while stack:
            cur = stack.pop()
            if cur in body or cur not in blocks:
                continue
            body.add(cur)
            for p in blocks[cur].preds:
                if p not in body:
                    stack.append(p)
        loops[hdr] = body
    return loops


def reachable_within(blocks: list[BasicBlock], entry: int, allowed: set[int], stops: set[int]) -> set[int]:
    seen: set[int] = set()
    stack = [entry]
    while stack:
        u = stack.pop()
        if u in seen or u in stops or u not in allowed:
            continue
        seen.add(u)
        for s in blocks[u].succs:
            if s not in seen and s not in stops and s in allowed:
                stack.append(s)
    return seen


def is_tiny_exit(bb: BasicBlock) -> bool:
    return bb.term_kind in ("ret", "tail") and (len(bb.preds) <= 1 or len(bb.insns) <= 7)


def is_shared_exit_block(bb: BasicBlock) -> bool:
    return bb.term_kind in ("ret", "tail") and 8 <= len(bb.insns) <= 28 and len(bb.preds) >= 2


def outline_shared_exits(
    cfg: FunctionCFG, bfs: dict[int, BlockFolder], *, call_resolver=None,
    tail_arities: dict[int, int] | None = None, is_void: bool = False,
    out_blocks: list | None = None,
) -> tuple[list[str], dict[int, str]]:
    outlined_defs: list[str] = []
    block_fns: dict[int, str] = {}
    ret_sig = "void" if is_void else "uint64_t"
    for bb in cfg.blocks:
        if bb.bid > 0 and is_shared_exit_block(bb):
            gbf = bfs[bb.bid]
            if gbf.unsupported: continue
            fn_nm = f"block_fn_b{bb.bid}"
            block_fns[bb.bid] = fn_nm
            cfg.matched_rules.add("FN-06_OUTLINED_BLOCK_FUNCTION")
            outlined_defs.append(f"    auto {fn_nm} = [&]() -> {ret_sig} {{")
            outlined_defs.extend(f"        {s}" for s in gbf.stmts)
            ret_ln = emit_ret_or_tail(gbf, bb, cfg, "        ", call_resolver, tail_arities)
            if is_void:
                if "det_set_xmm_ret(" in ret_ln:
                    ret_ln = re.sub(r"\breturn\s+[^;]+;", "return;", ret_ln)
                else:
                    ret_ln = ret_ln.replace("return 0ULL;", "return;").replace("return to_u64(", "return; // ")
            outlined_defs.extend([ret_ln, "    };"])
            if out_blocks is not None and bb.insns:
                out_blocks.append((cfg.rva, bb.start_addr, bb.insns[-1]["addr"], fn_nm, 0, ret_sig, "outlined_block"))
    return outlined_defs, block_fns


def filter_used_block_fns(outlined_defs: list[str], body: list[str]) -> list[str]:
    if not outlined_defs: return []
    joined, kept, keep = "\n".join(body), [], False
    for ln in outlined_defs:
        m_bf = re.match(r"^\s*auto\s+(block_fn_b\d+)\s*=", ln)
        if m_bf: keep = bool(re.search(rf"\b{m_bf.group(1)}\b", joined))
        if keep: kept.append(ln)
        if ln.strip() == "};": keep = False
    return kept


def emit_switch_region(
    cfg: FunctionCFG, bb: BasicBlock, bf: BlockFolder, live_out: dict[int, set[str]],
    allowed: set[int], stops: set[int], visited: set[int], indent: str,
    active_hdrs: frozenset[int], depth: int, loop_hdr: int | None,
    try_clean_fn, next_id_fn, bfs: dict[int, BlockFolder], call_resolver, tail_arities,
) -> tuple[list[str], int | None, bool]:
    blocks = cfg.blocks
    join = cfg.ipdom.get(bb.bid, -1)
    j_set = ({join} | stops) if join >= 0 else set(stops)
    arm_code: dict[int, list[str]] = {}
    arms = [reachable_within(blocks, t, allowed, j_set) for t in dict.fromkeys(bb.switch_targets) if t != join and t not in stops]
    if any(not is_tiny_exit(blocks[u]) for u, n in Counter(u for a in arms for u in a).items() if n > 1):
        # Code that several cases share would be copied into each of them.
        from .region_machine import dispatcher_is_closed, emit_dispatcher
        nodes = reachable_within(blocks, bb.bid, allowed, j_set)
        if (nodes - {bb.bid}) & visited or len(j_set) > 1 or not dispatcher_is_closed(blocks, bfs, bb.bid, nodes, j_set, loop_hdr, None):
            return [], None, False
        visited.update(nodes)
        lines = emit_dispatcher(cfg, bfs, live_out, bb.bid, nodes, j_set, loop_hdr, None, indent, next_id_fn(), call_resolver, tail_arities)
        return lines, join if (join >= 0 and join in allowed and join not in stops) else None, True
    for t_bid in dict.fromkeys(bb.switch_targets):
        if t_bid == join or t_bid in stops:
            arm_code[t_bid] = [f"{indent}        break;"]; continue
        sub_nodes = reachable_within(blocks, t_bid, allowed, j_set)
        if sub_nodes & visited: return [], None, False
        al, aok = try_clean_fn(t_bid, sub_nodes, j_set, indent + "        ", active_hdrs, depth + 1, loop_hdr=loop_hdr, loop_break=None)
        if not aok:
            from .region_machine import dispatcher_is_closed, emit_dispatcher
            if len(j_set) <= 1 and dispatcher_is_closed(blocks, bfs, t_bid, sub_nodes, j_set, loop_hdr, None):
                al = emit_dispatcher(cfg, bfs, live_out, t_bid, sub_nodes, j_set, loop_hdr, None, indent + "        ", next_id_fn(), call_resolver, tail_arities)
            else:
                return [], None, False
        arm_code[t_bid] = al
    idx_e = getattr(bf, "switch_idx_expr", None) or bf._read(bb.switch_idx_reg, 32)
    fl, expr = flush_live_out(bf, live_out[bb.bid], indent, idx_e, bb.bid, "uint32_t")
    out = [f"{indent}{s}" for s in bf.stmts] + fl + [f"{indent}switch (static_cast<uint32_t>({expr})) {{"]
    by_tgt: dict[int, list[int]] = {}
    for ci, tb in enumerate(bb.switch_targets): by_tgt.setdefault(tb, []).append(ci)
    for tb, cis in by_tgt.items():
        out.append(f"{indent}    {' '.join(f'case {ci}U:' for ci in cis)} {{")
        out.extend(arm_code[tb])
        if not arm_code[tb] or not arm_code[tb][-1].lstrip().startswith(("return ", "return;", "break;", "continue;")):
            out.append(f"{indent}        break;")
        out.append(f"{indent}    }}")
    out += [f"{indent}    default: break;", f"{indent}}}"]
    nxt = join if (join >= 0 and join in allowed and join not in stops) else None
    return out, nxt, True


def emit_two_block_loop(
    cfg: FunctionCFG,
    cur: int,
    other: int,
    hbf: BlockFolder,
    bbf: BlockFolder,
    live_out: dict[int, set[str]],
    prev_out: list[str],
    indent: str,
) -> list[str]:
    """Emit clean `for (...)`, `while (cond)`, or `while (true) { if (!c) break; ... }`."""
    blocks = cfg.blocks
    tb = blocks[cur].true_bid
    rc = hbf.fold_cond(blocks[cur].cond_op)
    raw_cond = rc if other == tb else negate_cond(rc)
    hfl, ce = flush_live_out(hbf, live_out[cur], indent + "    ", raw_cond, cur)
    bfl, _ = flush_live_out(bbf, live_out[other], indent + "    ")
    if any(it["op"] in ("inc", "dec", "add", "sub") for it in blocks[other].insns):
        cfg.matched_rules.add("CFG-04_COUNTED_FOR_LOOP")

    # Clean `while (cond)` / `for (init; cond; step)` when header has no side effects.
    if not hbf.stmts and not hfl and not any(t in ce for t in ("/*flag:", "tmp_b", "val_b", "call_b")):
        cfg.matched_rules.add("CFG-11_CLEAN_WHILE_AND_FOR")
        if len(bfl) == 1 and (ms := _ASSIGN_RE.match(bfl[0])):
            lv, step_e = ms.group(1), ms.group(2)
            body_text = "\n".join(bbf.stmts)
            if re.search(rf"\b{lv}\b", ce) and not re.search(rf"\b{lv}\s*=", body_text):
                cfg.matched_rules.add("CFG-04_COUNTED_FOR_LOOP")
                init_part = ""
                if prev_out and (mi := _ASSIGN_RE.match(prev_out[-1])) and mi.group(1) == lv:
                    init_part = f"{lv} = {mi.group(2)}"
                    prev_out.pop()
                hdr = f"{indent}for ({init_part}; {ce}; {lv} = {step_e}) {{"
                return [hdr] + [f"{indent}    {s}" for s in bbf.stmts] + [f"{indent}}}"]
        return [f"{indent}while ({ce}) {{"] + [f"{indent}    {s}" for s in bbf.stmts] + bfl + [f"{indent}}}"]

    return (
        [f"{indent}while (true) {{"]
        + [f"{indent}    {s}" for s in hbf.stmts]
        + hfl
        + [f"{indent}    if (!({ce})) break;"]
        + [f"{indent}    {s}" for s in bbf.stmts]
        + bfl
        + [f"{indent}}}"]
    )


def _match_brace_end(lines: list[str], start_idx: int) -> int:
    # Start after the opening `{` on `start_idx` so lines like `} else {` do not stop immediately.
    first_open = lines[start_idx].find("{")
    if first_open < 0:
        return -1
    depth = 1
    tail = lines[start_idx][first_open + 1 :]
    depth += tail.count("{") - tail.count("}")
    if depth == 0:
        return start_idx
    for i in range(start_idx + 1, len(lines)):
        depth += lines[i].count("{") - lines[i].count("}")
        if depth == 0:
            return i
    return -1


def flatten_else_if_chains(lines: list[str], matched_rules: set[str]) -> list[str]:
    """Flatten `} else {\\n    if (c) { ... }\\n}` into `} else if (c) { ... }`."""
    cur = list(lines)
    changed = True
    while changed:
        changed = False
        out: list[str] = []
        i = 0
        n = len(cur)
        while i < n:
            m_else = re.match(r"^(\s*)\}\s*else\s*\{\s*$", cur[i])
            if m_else and i + 2 < n:
                ind = m_else.group(1)
                m_if = re.match(rf"^{re.escape(ind)}    if\s*\((.+)\)\s*\{{\s*$", cur[i + 1])
                if m_if:
                    end_else = _match_brace_end(cur, i)
                    # Find end of inner if/else-if/else chain starting at i+1.
                    j = i + 1
                    inner_ok = False
                    while j < end_else:
                        ej = _match_brace_end(cur, j)
                        if ej < 0 or ej >= end_else:
                            break
                        if ej + 1 == end_else and cur[end_else].strip() == "}":
                            inner_ok = True
                            break
                        if re.match(rf"^{re.escape(ind)}    \}}\s*else(?:\s+if\s*\(.+\))?\s*\{{\s*$", cur[ej]):
                            j = ej
                            continue
                        break
                    if inner_ok:
                        matched_rules.add("CFG-10_ELSE_IF_CHAIN")
                        out.append(f"{ind}}} else if ({m_if.group(1)}) {{")
                        for k in range(i + 2, end_else):
                            out.append(cur[k][4:] if cur[k].startswith(ind + "    ") else cur[k])
                        i = end_else + 1
                        changed = True
                        continue
            out.append(cur[i])
            i += 1
        cur = out
    return cur


_EQ_LHS_RE = re.compile(
    r"^(?:a\d+|v_[a-z0-9]+|(?:tmp|val)_b\d+_\d+|"
    r"static_cast<uint(?:8|16|32|64)_t>\((?:a\d+|v_[a-z0-9]+)\)|"
    r"read_field<uint(?:8|16|32|64)_t>\((?:a\d+|v_[a-z0-9]+),\s*(?:0x[0-9a-fA-F]+|\d+)\))$"
)
_EQ_COND_RE = re.compile(r"^(.+?)\s*==\s*(0x[0-9a-fA-F]+|\d+)(?:U|ULL)?$")


def fold_equality_chains_to_switch(lines: list[str], matched_rules: set[str]) -> list[str]:
    """Fold `if (x == K1) {...} else if (x == K2) {...} else if (x == K3) {...}` into `switch (x)`."""
    out: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        m_if = re.match(r"^(\s*)if\s*\((.+)\)\s*\{\s*$", lines[i])
        if m_if:
            ind, cond = m_if.group(1), m_if.group(2).strip()
            mc = _EQ_COND_RE.match(cond)
            if mc and _EQ_LHS_RE.match(mc.group(1).strip()):
                lhs = mc.group(1).strip()
                cases: list[tuple[int, str, list[str]]] = []
                default_body: list[str] | None = None
                j = i
                seen_vals: set[int] = set()
                ok = True
                while j < n:
                    ej = _match_brace_end(lines, j)
                    if ej < 0:
                        ok = False
                        break
                    arm = lines[j + 1 : ej]
                    if any(re.search(r"\bbreak\s*;", ln) for ln in arm):
                        ok = False
                        break
                    if j == i:
                        v = int(mc.group(2), 0)
                        seen_vals.add(v)
                        cases.append((v, mc.group(2), arm))
                    else:
                        me = re.match(rf"^{re.escape(ind)}\}}\s*else\s+if\s*\((.+)\)\s*\{{\s*$", lines[j])
                        md = re.match(rf"^{re.escape(ind)}\}}\s*else\s*\{{\s*$", lines[j])
                        if me:
                            mc2 = _EQ_COND_RE.match(me.group(1).strip())
                            if not mc2 or mc2.group(1).strip() != lhs:
                                ok = False
                                break
                            v = int(mc2.group(2), 0)
                            if v in seen_vals:
                                ok = False
                                break
                            seen_vals.add(v)
                            cases.append((v, mc2.group(2), arm))
                        elif md:
                            default_body = arm
                            j = ej
                            break
                        else:
                            ok = False
                            break
                    if lines[ej].strip() == "}":
                        j = ej
                        break
                    j = ej
                if ok and len(cases) >= 3:
                    matched_rules.add("CFG-14_EQUALITY_CHAIN_SWITCH")
                    out.append(f"{ind}switch ({lhs}) {{")
                    for _v, k_lit, arm in cases:
                        out.append(f"{ind}case {k_lit}U: {{")
                        out.extend(arm)
                        if not arm or not arm[-1].lstrip().startswith(("return ", "return;", "continue;")):
                            out.append(f"{ind}    break;")
                        out.append(f"{ind}}}")
                    if default_body is not None:
                        out.append(f"{ind}default: {{")
                        out.extend(default_body)
                        out.append(f"{ind}}}")
                    out.append(f"{ind}}}")
                    i = j + 1
                    continue
        out.append(lines[i])
        i += 1
    return out
