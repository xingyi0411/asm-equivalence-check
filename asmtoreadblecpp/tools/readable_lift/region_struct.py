#!/usr/bin/env python3
"""region_struct.py -- Goto-free CFG region structurer for readable_lift."""
from __future__ import annotations

from .cfg_ir import FunctionCFG
from .expr_fold import BlockFolder, negate_cond
from .region_dispatch import emit_ret_or_tail, emit_tail, flush_live_out
from .region_machine import dispatcher_is_closed, emit_dispatcher
from .region_loop import (
    emit_switch_region, emit_two_block_loop, filter_used_block_fns,
    find_natural_loops, flatten_else_if_chains, fold_equality_chains_to_switch,
    is_tiny_exit, outline_shared_exits, reachable_within,
)

_LOOP_TMPS = ("tmp_b", "val_b", "call_b", "mul_b", "divq_b", "divr_b", "bt_b", "rc_b", "sd_b", "ss_b", "xch_b", "xm_b", "pm_b", "uca_b", "ucb_b")


def structure_cfg_regions(
    cfg: FunctionCFG, bfs: dict[int, BlockFolder], live_out: dict[int, set[str]], *,
    call_resolver=None, tail_arities: dict[int, int] | None = None,
    is_void: bool = False, out_blocks: list | None = None,
) -> tuple[list[str], bool]:
    blocks, n = cfg.blocks, len(cfg.blocks)
    if n == 0: return ["    return 0ULL;"], True
    loops, all_ids, disp_seq = find_natural_loops(cfg), {b.bid for b in blocks}, [0]
    _next_id = lambda: (disp_seq.__setitem__(0, disp_seq[0] + 1) or disp_seq[0])
    outlined_defs, block_fns = outline_shared_exits(
        cfg, bfs, call_resolver=call_resolver, tail_arities=tail_arities,
        is_void=is_void, out_blocks=out_blocks,
    )

    def _emit_exit_call(gb: int, indent: str) -> str:
        return f"{indent}{block_fns[gb]}(); return;" if is_void else f"{indent}return {block_fns[gb]}();"

    back_set = set(cfg.back_edges)

    def _find_non_exit_join(tb: int, fb: int, allowed: set[int], stops: set[int], visited: set[int], cur: int) -> int | None:
        pool = allowed - stops - visited - {cur}
        def _fwd(st: int) -> set[int]:
            seen, stk = set(), [st]
            while stk:
                u = stk.pop()
                if u in seen or u not in pool: continue
                seen.add(u)
                if is_tiny_exit(blocks[u]) or u in block_fns: continue
                for s in blocks[u].succs:
                    if (u, s) not in back_set and s in pool and s not in seen: stk.append(s)
            return seen
        cand = [u for u in sorted(_fwd(tb) & _fwd(fb)) if not is_tiny_exit(blocks[u]) and u not in block_fns]
        return cand[0] if cand else None

    fail_memo: set[tuple[int, frozenset[int], frozenset[int], frozenset[int], int | None, int | None, int | None]] = set()
    call_budget = [max(512, n * 32)]
    hit_limit = [False]

    def _try_clean(
        entry: int, allowed: set[int], stops: set[int], indent: str,
        active_hdrs: frozenset[int], depth: int = 0,
        loop_hdr: int | None = None, loop_break: int | None = None,
        loop_continue: int | None = None,
    ) -> tuple[list[str], bool]:
        if depth > 32 or call_budget[0] <= 0:
            hit_limit[0] = True
            return [], False
        memo_key = (entry, frozenset(allowed), frozenset(stops), active_hdrs, loop_hdr, loop_break, loop_continue)
        if depth > 0 and memo_key in fail_memo:
            return [], False
        call_budget[0] -= 1
        lim0 = hit_limit[0]
        res, ok = _try_clean_impl(entry, allowed, stops, indent, active_hdrs, depth, loop_hdr, loop_break, loop_continue)
        if not ok and depth > 0 and hit_limit[0] == lim0:
            fail_memo.add(memo_key)
        return res, ok

    def _try_clean_impl(
        entry: int, allowed: set[int], stops: set[int], indent: str,
        active_hdrs: frozenset[int], depth: int = 0,
        loop_hdr: int | None = None, loop_break: int | None = None,
        loop_continue: int | None = None,
    ) -> tuple[list[str], bool]:
        if depth > 32: return [], False
        out, visited, cur = [], set(), entry
        while cur is not None and cur not in stops:
            if loop_continue is not None and cur == loop_continue and (cur != entry or cur in visited):
                out.append(f"{indent}continue;"); return out, True
            if loop_hdr is not None and cur == loop_hdr and cur in visited:
                out.append(f"{indent}continue;"); return out, True
            if loop_break is not None and cur == loop_break:
                out.append(f"{indent}break;"); return out, True
            if cur not in allowed or cur in visited: return [], False
            if cur in loops and cur not in active_hdrs:
                lbody = loops[cur] & allowed
                exits = sorted({s for u in lbody for s in blocks[u].succs if s not in lbody})
                non_exit = [s for s in exits if not is_tiny_exit(blocks[s]) and s not in block_fns]
                ip = cfg.ipdom.get(cur, -1)
                avail = allowed | stops
                follow = exits[0] if len(exits) == 1 else (non_exit[0] if len(non_exit) == 1 and non_exit[0] in avail else (ip if ip >= 0 and ip not in lbody and ip in avail else None))
                cfg.matched_rules.add("CFG-03_WHILE_DO_LOOP")
                if len(lbody) == 1 and blocks[cur].term_kind == "jcc" and blocks[cur].true_bid == cur:
                    bf = bfs[cur]
                    fl, ce = flush_live_out(bf, live_out[cur], indent + "    ", bf.fold_cond(blocks[cur].cond_op), cur)
                    l_stmts = list(bf.stmts)
                    if ce.startswith("cond_b"):
                        fl = [ln.replace(f"const bool {ce} =", f"{ce} =") for ln in fl]
                        out.append(f"{indent}bool {ce} = false;")
                    elif any(t in ce for t in _LOOP_TMPS):
                        lv = f"_lc_b{cur}"; out.append(f"{indent}bool {lv} = false;")
                        l_stmts.append(f"{lv} = {ce};"); ce = lv
                    out += [f"{indent}do {{"] + [f"{indent}    {s}" for s in l_stmts] + fl + [f"{indent}}} while ({ce});"]
                    visited.add(cur); cur = blocks[cur].false_bid; continue
                if len(lbody) == 2 and blocks[cur].term_kind == "jcc":
                    other = next(x for x in lbody if x != cur)
                    tb, fb = blocks[cur].true_bid, blocks[cur].false_bid
                    if blocks[other].succs == [cur] and other in (tb, fb):
                        out.extend(emit_two_block_loop(cfg, cur, other, bfs[cur], bfs[other], live_out, out, indent))
                        visited.update(lbody); cur = fb if tb == other else tb; continue
                if len(non_exit) <= 1:
                    ll, lok = _try_clean(cur, lbody, set(), indent + "    ", active_hdrs | {cur}, depth + 1, cur, follow, cur)
                    if lok:
                        if ll and ll[-1].strip() == "continue;": ll.pop()
                        cfg.matched_rules.add("CFG-06_LOOP_BREAK_CONTINUE")
                        out += [f"{indent}while (true) {{"] + ll + [f"{indent}}}"]
                        visited.update(lbody); cur = follow; continue
                    latches = [u for u, h in cfg.back_edges if h == cur and u in lbody]
                    if len(latches) == 1 and latches[0] != cur:
                        L = latches[0]
                        lb_bb, l_bf = blocks[L], bfs[L]
                        if not l_bf.unsupported and lb_bb.term_kind in ("jmp", "fall") and lb_bb.succs == [cur]:
                            ll2, lok2 = _try_clean(cur, lbody - {L}, set(), indent + "    ", active_hdrs | {cur}, depth + 1, cur, follow, L)
                            if lok2:
                                if ll2 and ll2[-1].strip() == "continue;": ll2.pop()
                                l_fl, _ = flush_live_out(l_bf, live_out[L], indent + "    ")
                                step_lines = [f"{indent}    {s}" for s in l_bf.stmts] + l_fl
                                cfg.matched_rules.update({"CFG-06_LOOP_BREAK_CONTINUE", "CFG-16_ROTATED_LOOP_UNTANGLE"})
                                if len(step_lines) == 1 and step_lines[0].strip().endswith(";") and "{" not in step_lines[0] and not step_lines[0].lstrip().startswith(("const ", "uint", "std::tie")):
                                    out += [f"{indent}for (; ; {step_lines[0].strip()[:-1]}) {{"] + ll2 + [f"{indent}}}"]
                                else:
                                    out += [f"{indent}auto _step_b{L} = [&]() {{"] + step_lines + [f"{indent}}};", f"{indent}for (; ; _step_b{L}()) {{"] + ll2 + [f"{indent}}}"]
                                visited.update(lbody); cur = follow; continue
                        elif not l_bf.unsupported and lb_bb.term_kind == "jcc" and follow is not None and set(lb_bb.succs) == {cur, follow}:
                            ll2, lok2 = _try_clean(cur, lbody - {L}, set(), indent + "    ", active_hdrs | {cur}, depth + 1, cur, follow, L)
                            if lok2:
                                rc = l_bf.fold_cond(lb_bb.cond_op)
                                stay_c = rc if lb_bb.true_bid == cur else negate_cond(rc)
                                l_fl, l_ce = flush_live_out(l_bf, live_out[L], indent + "    ", stay_c, L)
                                if "/*flag:" not in l_ce:
                                    if ll2 and ll2[-1].strip() == "continue;": ll2.pop()
                                    step_lines = [f"{indent}    {s}" for s in l_bf.stmts] + l_fl
                                    cfg.matched_rules.update({"CFG-06_LOOP_BREAK_CONTINUE", "CFG-16_ROTATED_LOOP_UNTANGLE"})
                                    out += [f"{indent}auto _step_b{L} = [&]() -> bool {{"] + step_lines + [f"{indent}    return {l_ce};", f"{indent}}};", f"{indent}for (bool _go_b{L} = true; _go_b{L}; _go_b{L} = _step_b{L}()) {{"] + ll2 + [f"{indent}}}"]
                                    visited.update(lbody); cur = follow; continue
                outer_cont = loop_continue if loop_continue is not None else loop_hdr
                cands: list[int | None] = []
                for cf in (
                    follow,
                    non_exit[0] if len(non_exit) == 1 and non_exit[0] in avail else None,
                    ip if (ip >= 0 and ip not in lbody and ip in avail) else None,
                    *(list(stops) if len(stops) == 1 else []),
                    None,
                ):
                    if cf not in cands:
                        cands.append(cf)
                matched_disp = False
                for f in cands:
                    f_stop = {f} if f is not None else set()
                    cut = f_stop | stops | {x for x in (outer_cont, loop_break) if x is not None}
                    raw = reachable_within(blocks, cur, allowed, cut)
                    for u in list(raw):
                        if u != cur and blocks[u].term_kind in ("ret", "tail") and any(p not in raw for p in blocks[u].preds):
                            raw.discard(u)
                    if (raw - {cur}) & visited:
                        continue
                    if f is not None and not any(f in blocks[u].succs for u in raw):
                        continue
                    if dispatcher_is_closed(blocks, bfs, cur, raw, f_stop, outer_cont, loop_break):
                        cfg.matched_rules.add("CFG-06_LOOP_BREAK_CONTINUE")
                        out.extend(emit_dispatcher(cfg, bfs, live_out, cur, raw, f_stop, outer_cont, loop_break, indent, _next_id(), call_resolver, tail_arities))
                        visited.update(raw)
                        cur = f
                        matched_disp = True
                        break
                if matched_disp:
                    continue
                return [], False

            visited.add(cur)
            bb, bf = blocks[cur], bfs[cur]
            if bb.term_kind == "switch":
                sw_lines, nxt, ok = emit_switch_region(cfg, bb, bf, live_out, allowed, stops, visited, indent, active_hdrs, depth, loop_hdr, _try_clean, _next_id, bfs, call_resolver, tail_arities)
                if not ok: return [], False
                out.extend(sw_lines); cur = nxt; continue
            block_out_start = len(out)
            out.extend(f"{indent}{s}" for s in bf.stmts)
            if bb.term_kind in ("ret", "tail"):
                out.append(emit_ret_or_tail(bf, bb, cfg, indent, call_resolver, tail_arities)); return out, True
            if bb.term_kind in ("fall", "jmp"):
                fl, _ = flush_live_out(bf, live_out[cur], indent); out.extend(fl)
                cur = bb.succs[0] if bb.term_kind == "fall" and bb.succs else bb.true_bid; continue
            if bb.term_kind == "jcc":
                tb, fb = bb.true_bid, bb.false_bid
                fl, ce = flush_live_out(bf, live_out[cur], indent, bf.fold_cond(bb.cond_op), cur); out.extend(fl)
                if bb.tail_sym:
                    cfg.matched_rules.add("CFG-01_GUARD_EARLY_RETURN")
                    t_ar = tail_arities.get(bb.bid) if tail_arities is not None else None
                    out += [f"{indent}if ({ce}) {{", emit_tail(bf, bb.tail_sym, cfg, indent + "    ", call_resolver, t_ar), f"{indent}}}"]
                    cur = fb; continue
                if tb is None or fb is None: return [], False
                if loop_break is not None or loop_hdr is not None or loop_continue is not None:
                    hit = False
                    for cc, gb, nb in ((ce, tb, fb), (negate_cond(ce), fb, tb)):
                        if loop_break is not None and gb == loop_break and nb in allowed:
                            out.append(f"{indent}if ({cc}) break;"); cur = nb; hit = True; break
                        if loop_continue is not None and gb == loop_continue and (gb != entry or gb in visited) and nb in allowed:
                            out.append(f"{indent}if ({cc}) continue;"); cur = nb; hit = True; break
                        if loop_hdr is not None and gb == loop_hdr and gb in visited and nb in allowed:
                            out.append(f"{indent}if ({cc}) continue;"); cur = nb; hit = True; break
                    if hit: continue
                join = cfg.ipdom.get(cur, -1)
                j_set = {join} if (join >= 0 and join in allowed and join not in stops) else set(stops)
                # Prefer clean 1-arm `if (...) { ... }` over early-return duplication at ipdom joins.
                if join >= 0 and join in allowed and join not in stops and len(blocks[join].preds) >= 2:
                    for cc, br, jbr in ((ce, tb, fb), (negate_cond(ce), fb, tb)):
                        if jbr == join:
                            sub_b = reachable_within(blocks, br, allowed, j_set)
                            if not (sub_b & visited):
                                inner, ok = _try_clean(br, sub_b, j_set, indent + "    ", active_hdrs, depth + 1, loop_hdr, loop_break, loop_continue)
                                if ok:
                                    cfg.matched_rules.add("CFG-02_IF_THEN_ELSE")
                                    out += [f"{indent}if ({cc}) {{", *inner, f"{indent}}}"]
                                    cur = join; break
                    if cur == join: continue
                guard_hit = False
                for cc, gb, nb in ((ce, tb, fb), (negate_cond(ce), fb, tb)):
                    if gb in block_fns and nb != gb:
                        cfg.matched_rules.add("CFG-01_GUARD_EARLY_RETURN")
                        out += [f"{indent}if ({cc}) {{", _emit_exit_call(gb, indent + "    "), f"{indent}}}"]
                        cur = nb; guard_hit = True; break
                    if gb not in stops and is_tiny_exit(blocks[gb]) and nb != gb and (gb in allowed or loop_hdr is not None or stops):
                        gbf = bfs[gb]; cfg.matched_rules.add("CFG-01_GUARD_EARLY_RETURN")
                        out += [f"{indent}if ({cc}) {{"] + [f"{indent}    {s}" for s in gbf.stmts] + [emit_ret_or_tail(gbf, blocks[gb], cfg, indent + "    ", call_resolver, tail_arities), f"{indent}}}"]
                        cur = nb; guard_hit = True; break
                if guard_hit: continue
                if join < 0 or (join in allowed and is_tiny_exit(blocks[join])):
                    c_join = _find_non_exit_join(tb, fb, allowed, stops, visited, cur)
                    if c_join is not None:
                        jc_set = {c_join}
                        if tb == c_join or fb == c_join:
                            cc, br = (negate_cond(ce), fb) if tb == c_join else (ce, tb)
                            sub_b = reachable_within(blocks, br, allowed, jc_set)
                            if not (sub_b & visited):
                                inner, ok = _try_clean(br, sub_b, jc_set, indent + "    ", active_hdrs, depth + 1, loop_hdr, loop_break, loop_continue)
                                if ok:
                                    cfg.matched_rules.update({"CFG-02_IF_THEN_ELSE", "CFG-12_JUMP_THREADED_DISPATCH"})
                                    out += [f"{indent}if ({cc}) {{", *inner, f"{indent}}}"]
                                    cur = c_join; continue
                        else:
                            tn, fn = reachable_within(blocks, tb, allowed, jc_set), reachable_within(blocks, fb, allowed, jc_set)
                            # Never duplicate non-trivial blocks across both arms of a non-exit diamond!
                            if not ((tn | fn) & visited) and not {u for u in (tn & fn) if not is_tiny_exit(blocks[u]) and u not in block_fns}:
                                tl, tok = _try_clean(tb, tn, jc_set, indent + "    ", active_hdrs, depth + 1, loop_hdr, loop_break, loop_continue)
                                fl2, fok = _try_clean(fb, fn, jc_set, indent + "    ", active_hdrs, depth + 1, loop_hdr, loop_break, loop_continue) if tok else ([], False)
                                if tok and fok:
                                    cfg.matched_rules.update({"CFG-02_IF_THEN_ELSE", "CFG-12_JUMP_THREADED_DISPATCH"})
                                    out += [f"{indent}if ({ce}) {{", *tl, f"{indent}}} else {{", *fl2, f"{indent}}}"]
                                    cur = c_join; continue
                if fb == join or tb == join:
                    cc, br = (ce, tb) if fb == join else (negate_cond(ce), fb)
                    inner, ok = _try_clean(br, reachable_within(blocks, br, allowed, j_set), j_set, indent + "    ", active_hdrs, depth + 1, loop_hdr, loop_break, loop_continue)
                    if ok:
                        cfg.matched_rules.add("CFG-02_IF_THEN_ELSE")
                        out += [f"{indent}if ({cc}) {{", *inner, f"{indent}}}"]
                        cur = join if join in allowed else None; continue
                else:
                    t_nodes, f_nodes = reachable_within(blocks, tb, allowed, j_set), reachable_within(blocks, fb, allowed, j_set)
                    if not ((t_nodes | f_nodes) & visited) and not {u for u in (t_nodes & f_nodes) if not is_tiny_exit(blocks[u]) and u not in block_fns}:
                        tl, tok = _try_clean(tb, t_nodes, j_set, indent + "    ", active_hdrs, depth + 1, loop_hdr, loop_break, loop_continue)
                        fl2, fok = _try_clean(fb, f_nodes, j_set, indent + "    ", active_hdrs, depth + 1, loop_hdr, loop_break, loop_continue) if tok else ([], False)
                        if tok and fok:
                            cfg.matched_rules.add("CFG-02_IF_THEN_ELSE")
                            out += [f"{indent}if ({ce}) {{", *tl, f"{indent}}} else {{", *fl2, f"{indent}}}"]
                            cur = join if (join >= 0 and join in allowed and join not in stops) else None; continue
                if stops and j_set != stops:
                    ts, fs = reachable_within(blocks, tb, allowed, stops), reachable_within(blocks, fb, allowed, stops)
                    if not ((ts | fs) & visited) and not {u for u in (ts & fs) if not is_tiny_exit(blocks[u]) and u not in block_fns}:
                        tl, tok = _try_clean(tb, ts, stops, indent + "    ", active_hdrs, depth + 1, loop_hdr, loop_break, loop_continue)
                        fl2, fok = _try_clean(fb, fs, stops, indent + "    ", active_hdrs, depth + 1, loop_hdr, loop_break, loop_continue) if tok else ([], False)
                        if tok and fok:
                            cfg.matched_rules.add("CFG-02_IF_THEN_ELSE")
                            out += [f"{indent}if ({ce}) {{", *tl, f"{indent}}} else {{", *fl2, f"{indent}}}"]
                            return out, True
                if join >= 0 and join in allowed and join not in stops:
                    sub = reachable_within(blocks, cur, allowed, j_set)
                    outer_cont = loop_continue if loop_continue is not None else loop_hdr
                    loop_exits = {x for x in (outer_cont, loop_break) if x is not None}
                    if not ((sub - {cur}) & visited) and all(s in (sub | {join} | loop_exits) for u in sub for s in blocks[u].succs) and dispatcher_is_closed(blocks, bfs, cur, sub, {join}, outer_cont, loop_break):
                        del out[block_out_start:]
                        out.extend(emit_dispatcher(cfg, bfs, live_out, cur, sub, {join}, outer_cont, loop_break, indent, _next_id(), call_resolver, tail_arities))
                        visited.update(sub); cur = join; continue
                if depth == 0 and block_out_start > 0:
                    rem = reachable_within(blocks, cur, allowed, stops)
                    if not ((rem - {cur}) & visited) and dispatcher_is_closed(blocks, bfs, cur, rem, stops, None, None):
                        del out[block_out_start:]
                        out.extend(emit_dispatcher(cfg, bfs, live_out, cur, rem, stops, None, None, indent, _next_id(), call_resolver, tail_arities))
                        return out, True
                return [], False
            return [], False
        return out, True

    body, ok = _try_clean(0, all_ids, set(), "    ", frozenset())
    if not ok:
        body = emit_dispatcher(cfg, bfs, live_out, 0, all_ids, set(), None, None, "    ", _next_id(), call_resolver, tail_arities)
    body = flatten_else_if_chains(body, cfg.matched_rules)
    body = fold_equality_chains_to_switch(body, cfg.matched_rules)
    return (filter_used_block_fns(outlined_defs, body) + body), True
