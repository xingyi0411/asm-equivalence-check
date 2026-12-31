#!/usr/bin/env python3
"""cfg_dom.py -- Win64 frame/home-slot/XMM/rbp elision with epilogue address remapping.
Split from dom_tree.py.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import det_lifter as dl  # noqa: E402
from .dom_tree import compute_dominators, compute_post_dominators, is_dom  # noqa: F401,E402

CALLEE_SAVED_REGS = frozenset({"rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15"})
ALIGN_PUSH_REGS = frozenset({"rax", "rcx"})
IMM_RE, JCC_OPS = dl.IMM_RE, dl.JCC_OPS
_RSP_SLOT_RE = re.compile(r"^(?:(?:qword|xmmword)\s+ptr\s+)?\[rsp(?:\s*\+\s*(0x[0-9a-f]+|\d+))?\]$", re.I)
_RBP_LEA_RE = re.compile(r"^\[rsp(?:\s*\+\s*(0x[0-9a-f]+|\d+))?\]$", re.I)
_XMM_CALLEE_RE = re.compile(r"^xmm(?:[6-9]|1[0-5])$", re.I)


def _p_int(s: str) -> int:
    return int(s, 16) if "0x" in s.lower() else int(s)


def _is_frame_alloc(it: dict) -> int:
    if it["op"] == "sub" and len(it["parts"]) == 2 and it["parts"][0].strip().lower() == "rsp":
        raw = it["parts"][1].strip().lower()
        if IMM_RE.match(raw):
            v = _p_int(raw)
            return v if 0 < v <= 0x10000 else 0
    return 0


def _is_frame_free(it: dict, frame_sz: int) -> bool:
    if frame_sz > 0 and it["op"] == "add" and len(it["parts"]) == 2 and it["parts"][0].strip().lower() == "rsp":
        raw = it["parts"][1].strip().lower()
        return bool(IMM_RE.match(raw) and _p_int(raw) == frame_sz)
    return False


def _is_spill(it: dict) -> tuple[int, str] | None:
    if len(it["parts"]) != 2:
        return None
    op, dst, src = it["op"], it["parts"][0].strip(), it["parts"][1].strip().lower()
    if op == "mov" and src in CALLEE_SAVED_REGS and (m := _RSP_SLOT_RE.match(dst)):
        return _p_int(m.group(1) or "0"), src
    if op in ("movaps", "movdqa", "movups", "movdqu") and _XMM_CALLEE_RE.match(src) and (m := _RSP_SLOT_RE.match(dst)):
        return _p_int(m.group(1) or "0"), src
    return None


def _is_restore(it: dict) -> tuple[int, str] | None:
    if len(it["parts"]) != 2:
        return None
    op, dst, src = it["op"], it["parts"][0].strip().lower(), it["parts"][1].strip()
    if op == "mov" and dst in CALLEE_SAVED_REGS and (m := _RSP_SLOT_RE.match(src)):
        return _p_int(m.group(1) or "0"), dst
    if op in ("movaps", "movdqa", "movups", "movdqu") and _XMM_CALLEE_RE.match(dst) and (m := _RSP_SLOT_RE.match(src)):
        return _p_int(m.group(1) or "0"), dst
    return None


def _is_rbp_setup(it: dict) -> int | None:
    if it["op"] == "mov" and len(it["parts"]) == 2 and it["parts"][0].strip().lower() == "rbp" and it["parts"][1].strip().lower() == "rsp":
        return 0
    if it["op"] == "lea" and len(it["parts"]) == 2 and it["parts"][0].strip().lower() == "rbp":
        if (m := _RBP_LEA_RE.match(it["parts"][1].strip())):
            return _p_int(m.group(1) or "0")
    return None


def _build_addr_remap(insns: list[dict], skip: set[int]) -> dict[int, int]:
    """Map every skipped instruction address to the next non-skipped instruction address."""
    remap: dict[int, int] = {}
    nxt_addr: int | None = None
    for idx in range(len(insns) - 1, -1, -1):
        if idx not in skip:
            nxt_addr = insns[idx]["addr"]
        elif nxt_addr is not None:
            remap[insns[idx]["addr"]] = nxt_addr
    return remap


def strip_win64_frame(
    insns: list[dict],
) -> tuple[list[dict], list[str], int, bool, int | None, int, dict[int, int]]:
    """Return (filtered, saved_regs, frame_sz, elided, rbp_off, entry_stack_arg_base (-1 = unknown), addr_remap)."""
    n = len(insns)
    if n < 2:
        return insns, [], 0, False, None, -1, {}
    p, saved, frame_sz, rbp_off = 0, [], 0, None
    home_spills: dict[int, str] = {}
    pre_frame_spills: dict[int, str] = {}
    pro_idx: list[int] = []

    while p < n:
        it = insns[p]
        if it["op"] == "push" and len(it["parts"]) == 1:
            r = it["parts"][0].strip().lower()
            if r in CALLEE_SAVED_REGS:
                saved.append(r); pro_idx.append(p); p += 1; continue
            if r in ALIGN_PUSH_REGS and frame_sz == 0 and p + 1 < n and _is_frame_alloc(insns[p + 1]) == 0:
                saved.append(r); pro_idx.append(p); p += 1; continue
            break
        sp = _is_spill(it)
        if sp is not None and sp[1] not in pre_frame_spills.values():
            pre_frame_spills[sp[0]] = sp[1]; pro_idx.append(p); p += 1; continue
        break

    if p < n:
        fsz = _is_frame_alloc(insns[p])
        if fsz > 0:
            frame_sz = fsz; pro_idx.append(p); p += 1
        elif insns[p]["op"] == "push" and len(insns[p]["parts"]) == 1 and insns[p]["parts"][0].strip().lower() in ALIGN_PUSH_REGS:
            saved.append(insns[p]["parts"][0].strip().lower()); pro_idx.append(p); p += 1

    q = p
    while q < n:
        it = insns[q]
        if rbp_off is None and (ro := _is_rbp_setup(it)) is not None:
            rbp_off = ro; pro_idx.append(q); q += 1; continue
        sp = _is_spill(it)
        if sp is not None and sp[1] not in home_spills.values() and sp[1] not in pre_frame_spills.values():
            home_spills[sp[0]] = sp[1]; pro_idx.append(q); q += 1; continue
        break
    p = q

    if rbp_off is not None:
        for it in insns[p:]:
            if it["op"] not in ("cmp", "test", "push") and it["parts"] and it["parts"][0].strip().lower() in ("rbp", "ebp", "bp", "bpl"):
                pro_idx = [idx for idx in pro_idx if _is_rbp_setup(insns[idx]) is None]
                rbp_off = None
                break

    if not pro_idx:
        # Without a frame, stack arguments start at the entry rsp, unless something moves rsp.
        moves = any(it["op"] in ("push", "pop") or (it["parts"] and it["parts"][0].strip().lower() == "rsp") for it in insns)
        return insns, [], 0, False, None, -1 if moves else 0, {}

    pro_addrs = {insns[k]["addr"] for k in pro_idx}
    for it in insns[p:]:
        if (it["op"] in JCC_OPS or it["op"] == "jmp") and it["parts"] and IMM_RE.match(it["parts"][0]):
            if not it["target"] and int(it["parts"][0], 16) in pro_addrs:
                return insns, [], 0, False, None, -1, {}

    all_spills = {off + frame_sz: reg for off, reg in pre_frame_spills.items()}
    all_spills.update(home_spills)
    skip = set(pro_idx)
    matched_epilogue = False
    need = list(saved)
    for i in range(p, n):
        it = insns[i]
        is_reg_tail = (it["op"] == "jmp" and not it["target"] and len(it["parts"]) == 1 and it["parts"][0].strip().lower() in dl.REG_MAP)
        if not (it["op"] == "ret" or (it["op"] == "jmp" and bool(it["target"])) or is_reg_tail):
            continue
        j, pops, pk = i - 1, [], 0
        while j >= p and pk < len(need):
            if insns[j]["op"] == "pop" and len(insns[j]["parts"]) == 1:
                pr = insns[j]["parts"][0].strip().lower()
                if pr == need[pk] or (need[pk] in ALIGN_PUSH_REGS and pr in ALIGN_PUSH_REGS):
                    pops.append(j); pk += 1; j -= 1; continue
            if pk == len(need) - 1 and need[pk] in ALIGN_PUSH_REGS and _is_frame_free(insns[j], 8):
                skip.add(j); pk += 1; j -= 1; continue
            break
        if pk == len(need):
            matched_epilogue = True
            skip.update(pops)
            if frame_sz > 0 and j >= p and _is_frame_free(insns[j], frame_sz):
                skip.add(j); j -= 1
            if not pops and len(saved) == 1 and saved[0] in ALIGN_PUSH_REGS and j >= p and _is_frame_free(insns[j], 8):
                skip.add(j); j -= 1
            while j >= p:
                ld = _is_restore(insns[j])
                if ld is not None and all_spills.get(ld[0]) == ld[1]:
                    skip.add(j); j -= 1; continue
                break

    if all_spills:
        for i in range(p, n):
            if i in skip:
                continue
            ld = _is_restore(insns[i])
            if ld is not None and all_spills.get(ld[0]) == ld[1]:
                k = i + 1
                while k < n and (k in skip or _is_restore(insns[k]) is not None):
                    k += 1
                if k < n and (insns[k]["op"] == "ret" or (insns[k]["op"] == "jmp" and (bool(insns[k]["target"]) or (len(insns[k]["parts"]) == 1 and insns[k]["parts"][0].strip().lower() in dl.REG_MAP)))):
                    skip.add(i)
        for idx, it in enumerate(insns[p:], start=p):
            if idx in skip:
                continue
            for pt in it["parts"]:
                if (m := _RSP_SLOT_RE.match(pt.strip())) and _p_int(m.group(1) or "0") in all_spills:
                    skip -= {k for k in pro_idx if _is_spill(insns[k]) is not None}
                    skip -= {k for k in range(p, n) if _is_restore(insns[k]) is not None}
                    all_spills.clear()
                    break

    filtered = [it for idx, it in enumerate(insns) if idx not in skip]
    entry_arg_base = frame_sz + 8 * len(saved)
    remap = _build_addr_remap(insns, skip)
    return filtered, saved, frame_sz, bool(skip) and (matched_epilogue or bool(pro_idx)), rbp_off, entry_arg_base, remap
