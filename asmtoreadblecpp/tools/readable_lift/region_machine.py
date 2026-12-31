#!/usr/bin/env python3
"""region_machine.py -- labelled blocks with direct jumps, in the order of the original code.

Used only for regions the clean structurer cannot express as if/else/loops. A state machine (`switch (_bb_1)`) was used
here before; the compiler untangles one by copying code, which made functions up to 40 times larger than the original.
Compaction: jump-threading through empty forwarder blocks, dropping unreachable blocks, inlining single-predecessor
successor blocks into their predecessor, no jump to the block that follows anyway.
Zero AI / Zero API.
"""
from __future__ import annotations

import collections
import re

from .cfg_ir import FunctionCFG
from .expr_fold import BlockFolder, negate_cond
from .region_dispatch import emit_ret_or_tail, emit_switch_block, emit_tail, flush_live_out

_JUMP = ("break;", "continue;") + tuple(f"{d};" for d in "0123456789") + ("_end;", "_break;")
_DECL_RE = re.compile(r"\s*(const |uint\d+_t |int |bool |auto |XmmReg |alignas|static |\{)")


def _unwrap_parens(e: str) -> str:
    s = e.strip()
    while s.startswith("(") and s.endswith(")"):
        d, ok = 0, True
        for i, ch in enumerate(s):
            d += 1 if ch == "(" else (-1 if ch == ")" else 0)
            if d == 0 and i < len(s) - 1: ok = False; break
        if ok and d == 0: s = s[1:-1].strip()
        else: break
    return s


def dispatcher_is_closed(
    blocks: list, bfs: dict[int, BlockFolder], entry_bid: int,
    region_nodes: set[int], stop_set: set[int],
    loop_hdr: int | None = None, loop_break: int | None = None,
) -> bool:
    """Verify every successor reachable from `entry_bid` within `region_nodes` stays in the dispatcher."""
    if len(stop_set) > 1 or entry_bid not in region_nodes:
        return False
    ext_ctrl = stop_set | {x for x in (loop_hdr, loop_break) if x is not None and x != entry_bid}
    seen: set[int] = set()
    work = [entry_bid]
    while work:
        u = work.pop()
        if u in seen or u not in region_nodes or u in ext_ctrl:
            continue
        seen.add(u)
        for s in blocks[u].succs:
            if s in region_nodes or s in ext_ctrl:
                if s in region_nodes and s not in ext_ctrl and s not in seen:
                    work.append(s)
            elif 0 <= s < len(blocks) and blocks[s].term_kind in ("ret", "tail") and not bfs[s].unsupported:
                continue
            else:
                return False
    return True


def emit_dispatcher(
    cfg: FunctionCFG, bfs: dict[int, BlockFolder], live_out: dict[int, set[str]],
    entry_bid: int, region_nodes: set[int], stop_set: set[int],
    loop_hdr: int | None, loop_break: int | None, indent: str,
    state_id: int, call_resolver=None, tail_arities: dict[int, int] | None = None,
) -> list[str]:
    """Emit `region_nodes` as labelled blocks. Every jump stays inside this region, so none can skip a declaration outside."""
    blocks = cfg.blocks
    lbl = lambda t: f"L{state_id}_{t}"  # noqa: E731

    def _nxt(u: int) -> int | None:
        b = blocks[u]
        return b.succs[0] if b.term_kind == "fall" and b.succs else b.true_bid

    def _trivial(u: int) -> bool:
        b, f = blocks[u], bfs[u]
        return b.term_kind in ("fall", "jmp") and not f.stmts and _nxt(u) is not None and not flush_live_out(f, live_out[u], "")[0]

    ext_ctrl = stop_set | {x for x in (loop_hdr, loop_break) if x is not None and x != entry_bid}

    def _resolve(t: int) -> int:
        seen: set[int] = set()
        while t in region_nodes and t not in ext_ctrl and t not in seen and _trivial(t):
            seen.add(t); t = _nxt(t)  # type: ignore[assignment]
        return t

    entry_bid = _resolve(entry_bid)
    reach, work = ({entry_bid} if entry_bid in region_nodes else set()), [entry_bid]
    npred: collections.Counter[int] = collections.Counter()
    no_inline: set[int] = set()
    while work:
        u = work.pop()
        if u not in region_nodes or u in ext_ctrl: continue
        succs = list(blocks[u].succs)
        if blocks[u].term_kind == "switch": no_inline.update(_resolve(s) for s in succs)
        for s in succs:
            r = _resolve(s)
            npred[r] += 1
            if r in region_nodes and r not in ext_ctrl and r not in reach:
                reach.add(r); work.append(r)
            elif r not in ext_ctrl and 0 <= r < len(blocks) and blocks[r].term_kind in ("ret", "tail") and not bfs[r].unsupported:
                reach.add(r)
    if len(reach) < len(region_nodes): cfg.matched_rules.add("CFG-12_JUMP_THREADED_DISPATCH")

    def _inlinable(t: int) -> bool:
        return t in reach and t != entry_bid and npred[t] == 1 and t not in no_inline

    ordered = [u for u in sorted(reach) if not _inlinable(u)]

    def _step_fn(tgt: int, in_switch: bool = False) -> str:
        tgt = _resolve(tgt)
        if tgt in reach: return f"goto {lbl(tgt)};"
        if loop_hdr is not None and tgt == loop_hdr: return "continue;"
        # Inside a `switch`, `break` would only leave the switch.
        if loop_break is not None and tgt == loop_break: return f"goto {lbl('break')};" if in_switch else "break;"
        return f"goto {lbl('end')};"

    def act(t: int | None, ind: str) -> list[str]:
        if t is None: return [f"{ind}return 0ULL;"]
        r = _resolve(t)
        return case_body(r, ind) if _inlinable(r) else [f"{ind}{_step_fn(t)}"]

    def case_body(u: int, ind: str) -> list[str]:
        bb, bf = blocks[u], bfs[u]
        if bb.term_kind == "switch":
            return emit_switch_block(bb, bf, live_out[u], ind, lambda t: _step_fn(t, True))
        lines = [f"{ind}{s}" for s in bf.stmts]
        if bb.term_kind in ("ret", "tail"):
            return lines + [emit_ret_or_tail(bf, bb, cfg, ind, call_resolver, tail_arities)]
        if bb.term_kind in ("fall", "jmp"):
            return lines + flush_live_out(bf, live_out[u], ind)[0] + act(_nxt(u), ind)
        if bb.term_kind != "jcc":
            return lines + [f"{ind}return 0ULL;"]
        fl, ce = flush_live_out(bf, live_out[u], ind, bf.fold_cond(bb.cond_op), u)
        ce = _unwrap_parens(ce)
        lines += fl
        if bb.tail_sym:
            t_ar = tail_arities.get(bb.bid) if tail_arities is not None else None
            return lines + [f"{ind}if ({ce}) {{", emit_tail(bf, bb.tail_sym, cfg, ind + "    ", call_resolver, t_ar), f"{ind}}}"] + act(bb.false_bid, ind)
        ta, fa = act(bb.true_bid, ind + "    "), act(bb.false_bid, ind + "    ")
        if len(ta) == 1 and len(fa) == 1 and not _DECL_RE.match(ta[0]) and not _DECL_RE.match(fa[0]):
            if ta[0].strip().endswith(_JUMP): return lines + [f"{ind}if ({ce}) {ta[0].strip()}", f"{ind}{fa[0].strip()}"]
            return lines + [f"{ind}if ({ce}) {{ {ta[0].strip()} }} else {{ {fa[0].strip()} }}"]
        if len(fa) < len(ta):  # shorter arm in braces, longer arm falls out of the `if` un-nested
            ce, ta, fa = negate_cond(ce), fa, ta
        # Wrap single-arm fallthrough in `{ ... }` unless the `if` arm definitely exits control flow.
        ta_exits = bool(ta) and ta[-1].startswith(ind + "    ") and ta[-1][len(ind) + 4:].startswith(("return ", "return;", "break;", "continue;", "goto "))
        if ta_exits:
            return lines + [f"{ind}if ({ce}) {{", *ta, f"{ind}}}", *(ln[4:] for ln in fa)]
        return lines + [f"{ind}if ({ce}) {{", *ta, f"{ind}}} else {{", *fa, f"{ind}}}"]

    ind_c = indent + "    "
    if len(ordered) == 1:
        single = case_body(ordered[0], indent)
        if "goto " not in "\n".join(single):
            cfg.matched_rules.add("CFG-12_JUMP_THREADED_DISPATCH")
            return single
    cfg.matched_rules.add("CFG-08_DAG_STATE_DISPATCH")
    bodies = [case_body(u, ind_c) for u in ordered]
    for k, body in enumerate(bodies):
        nxt = f"goto {lbl(ordered[k + 1] if k + 1 < len(ordered) else 'end')};"
        m = re.match(rf"{ind_c}if \((.+)\) {re.escape(nxt)}$", body[-2]) if len(body) > 1 and body[-1].startswith(ind_c + "goto ") else None
        if m: body[-2:] = [f"{ind_c}if ({negate_cond(m[1])}) {body[-1].strip()}"]
        elif body and body[-1] == ind_c + nxt: body.pop()
    text = "\n".join("\n".join(b) for b in bodies)
    used = set(re.findall(rf"\bgoto (L{state_id}_\w+);", text))
    out = [] if not ordered or ordered[0] == entry_bid else [f"{indent}goto {lbl(entry_bid)};"]
    if out: used.add(lbl(entry_bid))
    for u, body in zip(ordered, bodies):
        out += [f"{indent}{lbl(u) + ': ' if lbl(u) in used else ''}{{", *body, f"{indent}}}"]
    if lbl("break") in used:
        out += [f"{indent}goto {lbl('end')};", f"{indent}{lbl('break')}: break;"]
        used.add(lbl("end"))
    if lbl("end") in used: out.append(f"{indent}{lbl('end')}:;")
    return out
