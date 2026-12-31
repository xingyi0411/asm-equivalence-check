#!/usr/bin/env python3
"""dom_tree.py -- Dominator and immediate post-dominator computation for FunctionCFG."""
from __future__ import annotations

from typing import Any


def _immediate(sets: dict[int, set[int]], strict: set[int], default: int) -> int:
    """The strict (post-)dominator nearest to the block: its own set is exactly `strict`."""
    n = len(strict)
    for c in strict:
        if len(sets[c]) == n and sets[c] == strict:
            return c
    # Unreachable blocks have no such chain: take one that (post-)dominates no other candidate, if any.
    covered: set[int] = set()
    for o in sorted(strict, key=lambda x: -len(sets[x])):
        covered |= sets[o] - {o}
        if strict <= covered:
            return default
    return next((c for c in strict if c not in covered), default)


def compute_dominators(blocks: list[Any]) -> dict[int, int]:
    if not blocks:
        return {}
    all_ids = {b.bid for b in blocks}
    dom: dict[int, set[int]] = {blocks[0].bid: {blocks[0].bid}}
    for b in blocks[1:]:
        dom[b.bid] = set(all_ids)
    changed = True
    while changed:
        changed = False
        for b in blocks[1:]:
            if not b.preds:
                continue
            new_d = {b.bid} | set.intersection(*(dom[p] for p in b.preds if p in dom))
            if new_d != dom[b.bid]:
                dom[b.bid] = new_d
                changed = True
    idom: dict[int, int] = {blocks[0].bid: blocks[0].bid}
    for b in blocks[1:]:
        strict = dom[b.bid] - {b.bid}
        idom[b.bid] = _immediate(dom, strict, blocks[0].bid)
    return idom


def is_dom(idom: dict[int, int], a: int, b: int) -> bool:
    cur, seen = b, set()
    while cur not in seen:
        if cur == a:
            return True
        seen.add(cur)
        nxt = idom.get(cur, cur)
        if nxt == cur:
            break
        cur = nxt
    return False


def compute_post_dominators(blocks: list[Any]) -> dict[int, int]:
    """Compute immediate post-dominators using a virtual EXIT node (-1)."""
    if not blocks:
        return {}
    EXIT = -1
    exits = [b.bid for b in blocks if b.term_kind in ("ret", "tail") or not b.succs]
    all_ids = {b.bid for b in blocks} | {EXIT}
    pdom: dict[int, set[int]] = {EXIT: {EXIT}}
    for b in blocks:
        pdom[b.bid] = set(all_ids)
    changed = True
    while changed:
        changed = False
        for b in reversed(blocks):
            succs = list(b.succs) + ([EXIT] if b.bid in exits else [])
            if not succs:
                continue
            new_p = {b.bid} | set.intersection(*(pdom[s] for s in succs if s in pdom))
            if new_p != pdom[b.bid]:
                pdom[b.bid] = new_p
                changed = True
    ipdom: dict[int, int] = {}
    for b in blocks:
        strict = pdom[b.bid] - {b.bid}
        ipdom[b.bid] = _immediate(pdom, strict, EXIT)
    return ipdom
