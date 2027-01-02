"""Local Z3 window equivalence prover for `asm_line_equiv` (no `asm_equiv.py` calls).

Uses only `equiv.base` / `equiv.prover.Prover.step` instruction semantics read-only
for straight-line window Z3 checks. Proven window pairs are cached back into
`asm_line_equiv.db` for instant reuse next time.
"""
from __future__ import annotations

import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "asmtoreadblecpp" / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from .normalize import canonicalize_idioms, canonicalize_shape, sha1_bag, sha1_lines

_INSN_RE = re.compile(r"^([a-z][a-z0-9.]*)(?:\s+(.*?))?(?:\s*;\s*(.*))?$", re.I)
_CTRL_OPS = {"call", "jmp", "ud2", "syscall", "sysret", "int", "int3", "cpuid", "rdtsc", "rdtscp"}
_FLAG_READ_OPS = ("set", "cmov", "j")
_FLAG_READ_EXACT = {"adc", "sbb", "rcl", "rcr"}
_FLAG_WRITE_EXACT = {
    "add", "sub", "adc", "sbb", "cmp", "test", "and", "or", "xor",
    "inc", "dec", "neg", "shl", "sal", "shr", "sar", "rol", "ror", "rcl", "rcr",
    "imul", "mul", "idiv", "div", "bt", "bts", "btr", "btc", "bsf", "bsr",
    "tzcnt", "lzcnt", "popcnt", "ucomiss", "ucomisd", "comiss", "comisd",
}
_CALLEE_SAVED = ("r_rbx", "r_rbp", "r_rdi", "r_rsi", "r_r12", "r_r13", "r_r14", "r_r15", "r_rsp")


def _parse_window_insns(lines: list[str]):
    """Parse straight-line listing lines into `equiv.base.Insn` objects; return None if unsupported."""
    from equiv.base import Insn

    out = []
    for raw in lines:
        s = raw.strip()
        m = _INSN_RE.match(s)
        if not m:
            return None
        op = m.group(1).lower()
        ops = (m.group(2) or "").strip()
        sym = (m.group(3) or "").strip()
        if op in _CTRL_OPS or op.startswith(("j", "rep", "loop", "lock")):
            return None
        if op in ("ret", "retn"):
            # Caller checks ends_at_ret separately; stop cleanly.
            return out
        parts = tuple(p.strip().lower() for p in re.split(r",(?![^\[]*\])", ops)) if ops else ()
        out.append(Insn(op, parts, sym, -1))
    return out


def flags_live_after(tail_lines: list[str]) -> bool:
    """True if any instruction after the window may read flags before overwriting them."""
    for raw in tail_lines:
        m = _INSN_RE.match(raw.strip())
        if not m:
            return True
        op = m.group(1).lower()
        if op in ("ret", "retn"):
            return False
        if op.startswith(_FLAG_READ_OPS) or op in _FLAG_READ_EXACT or op in ("call", "pushf", "pushfq"):
            return True
        if op in _FLAG_WRITE_EXACT:
            return False
    return True


def win64_ends_at_ret(lines: list[str]) -> bool:
    if not lines:
        return False
    m = _INSN_RE.match(lines[-1].strip())
    return bool(m and m.group(1).lower() in ("ret", "retn"))


_flags_live_after = flags_live_after
_win64_ends_at_ret = win64_ends_at_ret


def prove_window_pair(
    orig_lines: list[str],
    cand_lines: list[str],
    orig_tail: list[str] | None = None,
    cand_tail: list[str] | None = None,
    orig_prefix: list[str] | None = None,
    cand_prefix: list[str] | None = None,
    timeout_ms: int = 400,
) -> tuple[bool, str]:
    """Check if two straight-line x86-64 windows are semantically equivalent using Z3.

    Optional `orig_prefix`/`cand_prefix` provide a preceding straight-line guard ending in
    `jcc` whose fall-through condition is asserted identically on the initial symbolic state
    (sound path-sensitive equivalence, e.g. known-bits from a dominating range check).
    Returns (True, "unsat") when proven equivalent, else (False, reason).
    """
    import z3
    from equiv.base import BASE, FLAGS, GPRS, Sig, State, XMMS
    from equiv.prover import Prover

    if not orig_lines or not cand_lines:
        return False, "empty"
    if _win64_ends_at_ret(orig_lines) != _win64_ends_at_ret(cand_lines):
        return False, "ret_mismatch"
    ends_ret = _win64_ends_at_ret(orig_lines)
    orig_insns = _parse_window_insns(orig_lines)
    cand_insns = _parse_window_insns(cand_lines)
    if orig_insns is None or cand_insns is None:
        return False, "non_straightline"

    class _WindowState(State):
        """State subclass whose uninitialized stack reads share identical symbolic bytes across both sides."""
        def byte(self, off: int):
            if off not in self.stack:
                self.stack[off] = z3.BitVec(f"init_stk_{off}", 8)
            return self.stack[off]

    prover = Prover([], [], Sig(8, (), 0, ()), {}, {}, time.time() + max(timeout_ms / 1000.0, 0.5))
    init_regs = {r: z3.BitVec(f"init_{r}", 64) for r in GPRS}
    init_regs["r_rsp"] = z3.BitVecVal(BASE, 64)
    init_regs.update({x: z3.BitVec(f"init_{x}", 128) for x in XMMS})
    init_mem = z3.Array("init_mem", z3.BitVecSort(64), z3.BitVecSort(8))
    init_flags = {k: z3.Bool(f"init_f_{k}") for k in FLAGS}

    preconds = []
    if orig_prefix and cand_prefix:
        pc_cond = _fallthrough_guard(prover, _WindowState, orig_prefix, init_regs, init_mem, init_flags)
        pc_cand = _fallthrough_guard(prover, _WindowState, cand_prefix, init_regs, init_mem, init_flags)
        if pc_cond is not None and pc_cand is not None and pc_cond.eq(pc_cand):
            preconds.append(pc_cond)

    st_a = _WindowState(dict(init_regs), init_mem, {}, {}, dict(init_flags))
    st_b = _WindowState(dict(init_regs), init_mem, {}, {}, dict(init_flags))
    st_a.side, st_b.side = 0, 1
    try:
        for insn in orig_insns:
            prover.step(st_a, insn)
        for insn in cand_insns:
            prover.step(st_b, insn)
    except Exception as exc:
        return False, f"step_err:{type(exc).__name__}"

    diffs = []
    if ends_ret:
        check_regs = ("r_rax", *_CALLEE_SAVED, *XMMS)
        check_flags = False
    else:
        check_regs = tuple(r for r in (*GPRS, *XMMS) if r != "r_tmp")
        check_flags = _flags_live_after(orig_tail or []) or _flags_live_after(cand_tail or [])

    for r in check_regs:
        va, vb = st_a.regs.get(r), st_b.regs.get(r)
        if va is None or vb is None or va.eq(vb):
            continue
        diffs.append(va != vb)
    if check_flags:
        for k in FLAGS:
            fa, fb = st_a.flags.get(k), st_b.flags.get(k)
            if fa is None or fb is None or fa.eq(fb):
                continue
            diffs.append(fa != fb)
    if not st_a.mem.eq(st_b.mem):
        diffs.append(st_a.mem != st_b.mem)
    # Compare ALL touched stack bytes (locals & stack slots stored in State.stack, NOT State.mem!).
    for off in sorted(set(st_a.stack) | set(st_b.stack)):
        init_b = z3.BitVec(f"init_stk_{off}", 8)
        ba = st_a.stack.get(off, init_b)
        bb = st_b.stack.get(off, init_b)
        if not ba.eq(bb):
            diffs.append(ba != bb)

    if not diffs:
        return True, "trivial_equal"
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    for pc in preconds:
        solver.add(pc)
    solver.add(z3.Or(*diffs))
    res = solver.check()
    if res == z3.unsat:
        return True, "smt_unsat_guarded" if preconds else "smt_unsat"
    if res == z3.sat:
        return False, "smt_sat"
    return False, "smt_unknown"


def _fallthrough_guard(prover, state_cls, prefix_lines: list[str], init_regs, init_mem, init_flags):
    """If `prefix_lines` ends with a conditional jump whose condition is modeled, return its NOT (fall-through)."""
    import z3
    from equiv.base import Insn

    if len(prefix_lines) < 2:
        return None
    j_m = _INSN_RE.match(prefix_lines[-1].strip())
    if not j_m or not j_m.group(1).lower().startswith("j") or j_m.group(1).lower() == "jmp":
        return None
    jop = j_m.group(1).lower()
    # Walk backwards over the short straight-line block setting flags (up to 6 instructions).
    body = prefix_lines[-7:-1]
    st = state_cls(dict(init_regs), init_mem, {}, {}, dict(init_flags))
    parsed = []
    for raw in body:
        m = _INSN_RE.match(raw.strip())
        if not m:
            return None
        op = m.group(1).lower()
        if op in _CTRL_OPS or op.startswith(("j", "rep", "loop", "lock")) or op in ("ret", "retn"):
            parsed.clear()
            continue
        ops = (m.group(2) or "").strip()
        sym = (m.group(3) or "").strip()
        parts = tuple(p.strip().lower() for p in re.split(r",(?![^\[]*\])", ops)) if ops else ()
        parsed.append(Insn(op, parts, sym, -1))
    if not parsed:
        return None
    try:
        for insn in parsed:
            prover.step(st, insn)
    except Exception:
        return None
    f = st.flags
    cond_map = {
        "je": f["zf"], "jz": f["zf"], "jne": z3.Not(f["zf"]), "jnz": z3.Not(f["zf"]),
        "jb": f["cf"], "jc": f["cf"], "jnae": f["cf"],
        "jae": z3.Not(f["cf"]), "jnc": z3.Not(f["cf"]), "jnb": z3.Not(f["cf"]),
        "jbe": z3.Or(f["cf"], f["zf"]), "jna": z3.Or(f["cf"], f["zf"]),
        "ja": z3.And(z3.Not(f["cf"]), z3.Not(f["zf"])), "jnbe": z3.And(z3.Not(f["cf"]), z3.Not(f["zf"])),
    }
    taken = cond_map.get(jop)
    return z3.Not(taken) if taken is not None else None


def cache_proven_window(
    conn: sqlite3.Connection,
    orig_norm: list[str],
    orig_shape: list[str],
    cand_norm: list[str],
    cand_shape: list[str],
    ctx_radius: int,
    ends_ret: bool = False,
    flags_live: bool = True,
    source_key: str = "smt_window_proven",
) -> None:
    """Persist an independently Z3-proven window pair into `asm_line_equiv.db` + FTS5 + memory cache."""
    from .db import store_proven_window
    store_proven_window(
        conn, orig_norm, orig_shape, cand_norm, cand_shape,
        ctx_radius=ctx_radius, ends_ret=ends_ret, flags_live=flags_live,
        source_key=source_key,
    )


# Full-function `asm_equiv.prover_for` fallback intentionally removed per user directive
# (all verification runs strictly through `asm_line_equiv` + `match_check`).
