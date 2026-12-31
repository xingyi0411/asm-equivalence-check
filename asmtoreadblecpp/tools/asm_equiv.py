#!/usr/bin/env python3
"""asm_equiv.py -- Prove that the original and the recompiled machine code of a function do the same, without running anything. Zero AI.

  python asmtoreadblecpp/tools/asm_equiv.py --repos xxHash,enet        # after match_check.py; looks at what is not identical
  python asmtoreadblecpp/tools/asm_equiv.py --mutants xxHash,enet      # planted mistakes in proven pairs must be noticed
  python asmtoreadblecpp/tools/asm_equiv.py --self-test

Both listings are walked side by side with symbols instead of values. The walk stops at every call, loop start and return:
  call     same function, same arguments, same memory          loop     what is equal on both sides must stay equal in every round
  return   same result, same memory
Registers, stack places and the order of independent instructions may differ. Z3 decides whether two expressions are equal.
A function counts only when every path is proven; anything unknown to the tool gives "unproven", never "equivalent".
The lifted code is compiled with several optimizer settings (match_check.VARIANTS). The proof is about the C++, so one proven build is
enough; the verdict names the build when it is not the one with the settings of the original.
The proof is modular: a call to another lifted function is taken as equal, and that function has its own verdict.
"""
from __future__ import annotations

import argparse
import ctypes
import functools
import hashlib
import json
import multiprocessing
import os
import queue
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from collections.abc import Callable
from pathlib import Path

import z3

import asm_semantics as sem
import det_lifter as dl
import equiv_smt as smt
from match_check import OUT, VARIANTS, data_name
from readable_lift.call_arity import KNOWN_EXT_ARITY
from readable_lift.coff_data import extract_symbol_relocs, read_only_symbols
from repo_diff import CMP, ROOT, gentle

BASE = 0x7ABC12340000                       # rsp at the entry; no other number of a program is near it
ARGS = ("r_rcx", "r_rdx", "r_r8", "r_r9")
VOLATILE = ("r_rax", "r_rcx", "r_rdx", "r_r8", "r_r9", "r_r10", "r_r11")
GPRS = VOLATILE + ("r_rbx", "r_rsi", "r_rdi", "r_rbp", "r_r12", "r_r13", "r_r14", "r_r15")
XMMS = tuple(f"xmm{i}" for i in range(16))
SIZES = {"byte": 1, "word": 2, "dword": 4, "qword": 8, "xmmword": 16}
MEM = re.compile(r"(?:(\w+) ptr )?(?:(\w\w):)?\[([^\]]*)\]$")
FLAGS = ("cf", "zf", "sf", "of", "pf")
STALE = {**dict.fromkeys(("shl", "sal", "shr", "sar", "rol", "ror", "shld", "shrd", "adc", "sbb"), ("cf", "of", "pf")), "imul": ("zf", "sf", "pf"), "mul": ("zf", "sf", "pf"),
         **dict.fromkeys(("tzcnt", "lzcnt", "popcnt", "bsf", "bsr"), ("cf", "of", "sf", "pf")), **dict.fromkeys(("bt", "bts", "btr", "btc"), ("of", "sf", "pf")), "div": FLAGS, "idiv": FLAGS}
INT_ARGS = {"memset": {2}, "memchr": {2}, "write": {1, 3}, "_write": {1, 3}, "read": {1, 3}, "_read": {1, 3}, "close": {1}, "_close": {1}, "fseek": {2, 3}, "fputc": {1}, "strerror": {1}}   # arguments of imports that are only 32 bits wide
# Number of register arguments of more C library functions, only to see what a function reads.
LIBRARY = {"_errno": 0, "strerror": 1, "write": 3, "_write": 3, "read": 3, "_read": 3, "close": 1, "_close": 1, "_lseeki64": 3, "lseek": 3, "_strdup": 1, "abort": 0, "clock": 0}
FIRST_ARG = frozenset({"memcpy", "memmove", "memset"})   # these return their first argument
PATIENCE = int(os.environ.get("ASM_EQUIV_PATIENCE", "1"))     # factor for the time of one question
SOLVER_MS = 400 * PATIENCE
JOBS = int(os.environ.get("ASM_EQUIV_JOBS", "6"))     # processes at the same time, all with low priority
SHARE = False           # whether all attempts together get the time of one function, instead of each
PATH_MS = 150 * PATIENCE         # for the question whether a branch can be taken
KEEP = 150            # parts of the largest value that is remembered at a meeting point
AHEAD = 9             # rounds that one side may run a loop while the other is already behind it
# A memory operand is loaded into this pretend register, so that the register model of equiv_smt handles it.
dl.REG_MAP.update({"tmp64": ("r_tmp", 64), "tmp32": ("r_tmp", 32), "tmp16": ("r_tmp", 16), "tmp8": ("r_tmp", 8)})


MACHINE = sem.Machine()


def low_part(v: z3.BitVecRef, w: int) -> z3.BitVecRef:
    return z3.simplify(z3.Extract(w - 1, 0, v))


class Unproven(Exception):
    pass


class Impossible(Exception):
    """No input takes the two sides to this pair of places."""


class SharedEarly(Exception):
    """A loop gives a local buffer away: start again with the locals shared from the entry. Holds the distance of the frames."""


@dataclass(frozen=True)
class Insn:
    op: str
    parts: tuple[str, ...]
    sym: str
    to: int = -1        # index of the jump target


@dataclass(frozen=True)
class Sig:
    """What the lifter found out about a function: bytes of the result (0 = none, 1 = bool) and of each parameter."""
    ret: int
    params: tuple[int, ...]


@dataclass
class State:
    regs: dict[str, z3.BitVecRef]
    mem: z3.ArrayRef
    stack: dict[int, z3.BitVecRef]                                  # offset from BASE -> byte
    units: dict[int, int] = field(default_factory=dict)             # offset -> size of what was written there last
    flags: dict[str, z3.BoolRef] = field(default_factory=dict)
    pushed: frozenset[int] = frozenset()                            # offsets of saved registers
    # Set once the address of a local was given to another function: (round, how much higher this frame lies than the original one).
    # From then on every byte of the locals that is not in `stack` has the same value on both sides.
    shared: tuple[int, int] | None = None
    gone: frozenset[int] = frozenset()                              # offsets of stack bytes that had a value before a meeting point; it was lost, not left over
    # A shared local held the address of a local. What is read from the locals from then on may be such an address (names with `*`).
    linked: bool = False

    def copy(self) -> "State":
        return State(dict(self.regs), self.mem, dict(self.stack), dict(self.units), dict(self.flags), self.pushed, self.shared, self.gone, self.linked)

    def byte(self, off: int) -> z3.BitVecRef:
        if off not in self.stack:
            self.stack[off] = (lost(8) if off in self.gone else junk(8)) if self.shared is None or off >= 0 else z3.BitVec(f"local{'*' if self.linked else ''} {self.shared[0]} {off - self.shared[1]}", 8)
        return self.stack[off]


_count = [0]


def fresh(name: str, bits: int) -> z3.BitVecRef:
    _count[0] += 1
    return z3.BitVec(f"{name}!{_count[0]}", bits)


def junk(bits: int = 64) -> z3.BitVecRef:
    """A left-over value: different on both sides, so nothing that depends on it can be proven equal."""
    return fresh("junk", bits)


def lost(bits: int = 64) -> z3.BitVecRef:
    """A real value about which nothing is known any more. Like junk it is equal to nothing, but it may not be skipped as left over."""
    return fresh("junk lost", bits)


def left_over(e: z3.ExprRef) -> bool:
    """Whether the original gave no value to this: only bits of old registers or of stack that was never written."""
    names = [n for n in leaf_names(e) if n]
    return bool(names) and all(n.startswith("junk!") for n in names) and all(x.decl().kind() in (z3.Z3_OP_UNINTERPRETED, z3.Z3_OP_EXTRACT, z3.Z3_OP_CONCAT) for x in parts_of(e))


def _direct(name: str, result: type, *more: type) -> Callable:
    """A function of the Z3 library without the wrapper objects of z3.py: walking through expressions took most of the time."""
    return ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p, *more)(ctypes.cast(getattr(z3.z3core, name).__defaults__[0].f, ctypes.c_void_p).value)


def _wrap(at: int) -> z3.ExprRef:
    a = z3.z3types.Ast.__new__(z3.z3types.Ast)
    a.value = at
    return z3.z3._to_expr_ref(a, z3.main_ctx())


_CTX_AT = z3.main_ctx().ref().value
_kind_of, _count_of = _direct("Z3_get_ast_kind", ctypes.c_int), _direct("Z3_get_app_num_args", ctypes.c_uint)
_arg_of = _direct("Z3_get_app_arg", ctypes.c_void_p, ctypes.c_uint)
_decl_of, _decl_kind = _direct("Z3_get_app_decl", ctypes.c_void_p), _direct("Z3_get_decl_kind", ctypes.c_int)


def _walk(e: z3.ExprRef, most: int) -> list[int]:
    """The addresses of all different parts of an expression, outer ones first, at most `most` + 1."""
    seen, out, work = set(), [], [e.as_ast().value]
    while work and len(out) <= most:
        x = work.pop()
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
        if _kind_of(_CTX_AT, x) == 1:
            work += [_arg_of(_CTX_AT, x, i) for i in range(_count_of(_CTX_AT, x))]
    return out


def parts_of(e: z3.ExprRef, most: int = 1 << 30) -> list[z3.ExprRef]:
    """All different parts of an expression, at most `most` + 1."""
    return [_wrap(x) for x in _walk(e, most)]


def size_of(e: z3.ExprRef, most: int) -> int:
    """How many different parts it has; `most` + 1 when there are more."""
    return len(_walk(e, most))


def choices_in(e: z3.ExprRef, most: int) -> list[z3.ExprRef]:
    """All `c ? x : y` in it, outer ones first."""
    return [_wrap(x) for x in _walk(e, most) if _kind_of(_CTX_AT, x) == 1 and _decl_kind(_CTX_AT, _decl_of(_CTX_AT, x)) == z3.Z3_OP_ITE]


LEAVES: dict[int, tuple[z3.ExprRef, list[z3.ExprRef], tuple[str, ...]]] = {}     # address of an expression -> (it, kept alive, its leaves, their names)


def _leaves(e: z3.ExprRef) -> tuple[z3.ExprRef, list[z3.ExprRef], tuple[str, ...]]:
    at = e.as_ast().value
    if at in LEAVES:
        return LEAVES[at]
    seen, out, work = set(), [], [at]
    while work:
        x = work.pop()
        if x in seen:
            continue
        seen.add(x)
        n = _count_of(_CTX_AT, x) if _kind_of(_CTX_AT, x) <= 1 else 0       # numbers and operations; the rest has no operands
        if n:
            work += [_arg_of(_CTX_AT, x, i) for i in range(n)]
        else:
            out.append(x)
    found = [_wrap(x) for x in out]
    if len(LEAVES) > 200000:
        LEAVES.clear()
    LEAVES[at] = (e, found, tuple("" if z3.is_bv_value(x) else x.decl().name() for x in found if z3.is_app(x)))
    return LEAVES[at]


def leaves(e: z3.ExprRef) -> list[z3.ExprRef]:
    return _leaves(e)[1]


def leaf_names(e: z3.ExprRef) -> tuple[str, ...]:
    """The names of all unknowns in it; "" for a number."""
    return _leaves(e)[2]


def maybe_local(e: z3.ExprRef) -> bool:
    """Whether the value may be the address of a local that was read from a local."""
    return any("*" in n.partition(" ")[0].partition("!")[0] for n in leaf_names(e))


def has_old(e: z3.ExprRef) -> bool:
    """Whether left-over data is in it. A lost value is not: it is one fixed number, only nothing is known about it."""
    return any(n.startswith("junk!") for n in leaf_names(e))


def is_relation(s: z3.BoolRef) -> bool:
    return z3.is_eq(s) and z3.is_const(s.arg(0)) and s.arg(0).decl().name().startswith("place ")


def has_junk(e: z3.ExprRef) -> bool:
    return any(n.startswith("junk") for n in leaf_names(e))


def constant_at(addr: z3.BitVecRef, n: int) -> z3.BitVecRef | None:
    """__real@... and __xmm@... are read-only and their name is their value."""
    root, off = split_address(addr)
    if root is None or not z3.is_const(root):
        return None
    m = re.fullmatch(r"sym __(?:real|xmm)@([0-9a-f]+)", str(root).strip("|"))
    if not m or off < 0 or 2 * (off + n) > len(m[1]):
        return None
    return z3.BitVecVal(int(m[1], 16) >> (8 * off) & ((1 << (8 * n)) - 1), 8 * n)


def glue(bs: list[z3.ExprRef]) -> z3.ExprRef:
    """Bytes, lowest first, as one value. Neighbouring parts of the same value become that value again."""
    parts: list[list] = []          # [value, from bit, to bit] or [byte, None, None]
    for b in bs:
        if z3.is_app_of(b, z3.Z3_OP_EXTRACT):
            hi, lo = b.params()
            if parts and parts[-1][1] is not None and parts[-1][0].eq(b.arg(0)) and parts[-1][2] + 1 == lo:
                parts[-1][2] = hi
            else:
                parts.append([b.arg(0), lo, hi])
        else:
            parts.append([b, None, None])
    out = [v if lo is None or (lo == 0 and hi == v.size() - 1) else z3.Extract(hi, lo, v) for v, lo, hi in parts]
    return z3.Concat(*reversed(out)) if len(out) > 1 else out[0]


def product(xs: list[z3.ExprRef]) -> z3.ExprRef:
    r = xs[0]
    for x in xs[1:]:
        r = r * x
    return r


def rebuild(e: z3.ExprRef, kids: list[z3.ExprRef]) -> z3.ExprRef:
    """The same operation with other operands, also for sums and the like with more than two."""
    if e.decl().kind() == z3.Z3_OP_AND:
        return z3.And(*kids)
    if e.decl().kind() == z3.Z3_OP_OR:
        return z3.Or(*kids)
    if e.decl().kind() == z3.Z3_OP_CONCAT:
        return z3.Concat(*kids)
    r = kids[0]
    for k in kids[1:]:
        r = e.decl()(r, k)
    return r


def without(mem: z3.ExprRef, addr: z3.BitVecRef) -> z3.ExprRef:
    """The memory without an earlier write to exactly this address, which is about to be written again: no read can see it any more,
    whatever the addresses written in between are."""
    top, passed = mem.as_ast().value, []
    want, at = addr.as_ast().value, top
    while len(passed) < 600 and _kind_of(_CTX_AT, at) == 1 and _count_of(_CTX_AT, at) == 3:
        if _arg_of(_CTX_AT, at, 1) == want:
            m = _wrap(at)
            if not z3.is_store(m):
                return mem
            r = m.arg(0)
            for x in reversed(passed):
                w = _wrap(x)
                if not z3.is_store(w):
                    return mem
                r = z3.Store(r, w.arg(1), w.arg(2))
            return r
        passed.append(at)
        at = _arg_of(_CTX_AT, at, 0)
    return mem


def split_address(e: z3.ExprRef) -> tuple[z3.ExprRef | None, int]:
    """Address as (variable part, distance)."""
    if z3.is_bv_value(e):
        return None, e.as_long()
    if z3.is_app_of(e, z3.Z3_OP_BADD) and z3.is_bv_value(e.arg(0)):
        rest = [e.arg(i) for i in range(1, e.num_args())]
        return z3.simplify(sum(rest[1:], rest[0])), e.arg(0).as_signed_long()
    return e, 0


def on_stack(e: z3.ExprRef) -> bool:
    return any(z3.is_bv_value(x) and x.size() == 64 and abs(x.as_long() - BASE) < 1 << 24 for x in leaves(e))


def parse(path: Path) -> list[Insn]:
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        text, _, sym = ln.partition(": ")[2].partition("   ; ")
        op, _, rest = text.strip().partition(" ")
        if op in ("cs", "data16"):
            op, rest = "nop", ""
        if op in ("rep", "lock", "repe", "repne"):
            raise Unproven(f"instruction {op}")
        parts = tuple(p.strip().lower() for p in re.split(r",(?![^\[]*\])", rest)) if rest else ()
        m = re.fullmatch(r"l(\d+)", parts[0]) if parts and (op.startswith("j") or op == "call") else None
        out.append(Insn(op, parts, sym.strip(), int(m[1]) if m else -1))
    if tables := {x for c in out if c.sym.startswith(".table") for x in c.sym[7:].split(",")}:
        for i, c in enumerate(out):     # a jump through a table may lead to every place that a table of this function names
            if c.op == "jmp" and c.to < 0 and not c.sym and c.parts[0] in dl.REG_MAP and any(k.op == "add" and k.parts[0] == c.parts[0] for k in out[max(0, i - 6):i]):
                out[i] = Insn(c.op, c.parts, ".table " + ",".join(sorted(tables, key=int)), -1)
    return out


def unshift(e: z3.BitVecRef) -> z3.BitVecRef:
    """A sum with every `x << k` as `x * 2^k`, so that 9 * (x << 3) and 72 * x become the same address."""
    kind, w = e.decl().kind(), e.size()
    if kind in (z3.Z3_OP_BADD, z3.Z3_OP_BMUL):
        new = [unshift(c) for c in e.children()]
        if all(n.eq(c) for n, c in zip(new, e.children())):
            return e
        return functools.reduce((lambda x, y: x + y) if kind == z3.Z3_OP_BADD else (lambda x, y: x * y), new)
    if kind == z3.Z3_OP_CONCAT and z3.is_bv_value(z := e.arg(e.num_args() - 1)) and z.as_long() == 0 and z.size() < 8:
        k = z.size()
        x = z3.simplify(z3.Extract(w - 1, k, e))
        if x.decl().kind() == z3.Z3_OP_EXTRACT and x.params()[1] == 0 and x.arg(0).size() == w:
            return x.arg(0) * (1 << k)
        return z3.simplify(z3.ZeroExt(k, x)) * (1 << k)
    return e


def loop_heads(code: list[Insn], passed: frozenset[str] | None = None) -> set[int]:
    """Targets of the edges that close a cycle. With `passed`, only cycles without a call: both sides meet at a call anyway.
    A call to one of the functions in `passed` is no such meeting."""
    cuts = {i for i, c in enumerate(code) if passed is not None and c.op == "call" and c.sym.removeprefix("__imp_") not in passed}
    follow = lambda i: () if i in cuts else successors(code, i)  # noqa: E731
    heads: set[int] = set()
    color: dict[int, int] = {}
    for start in (0, *(i + 1 for i in sorted(cuts) if i + 1 < len(code))):
        if start in color:
            continue
        stack = [(start, iter(follow(start)))]
        color[start] = 1
        while stack:
            at, it = stack[-1]
            for s in it:
                if color.get(s) == 1:
                    heads.add(s)
                elif s not in color:
                    color[s] = 1
                    stack.append((s, iter(follow(s))))
                    break
            else:
                color[at] = 2
                stack.pop()
    return heads


def successors(code: list[Insn], i: int) -> list[int]:
    if i >= len(code):
        return []
    c = code[i]
    if c.op in ("ret", "ud2", "int3"):
        return []
    if c.op == "jmp":
        return [c.to] if c.to >= 0 else [int(x) for x in c.sym[7:].split(",")] if c.sym.startswith(".table") else []
    return [x for x in ((c.to, i + 1) if c.op.startswith("j") else (i + 1,)) if 0 <= x < len(code)]


class Prover:
    def __init__(self, orig: list[Insn], lifted: list[Insn], own: Sig, sigs: dict[str, Sig], names: dict[str, str], deadline: float, reads: dict[str, frozenset[str]] | None = None, fixed: dict[str, bytes] | None = None) -> None:
        self.fixed = fixed or {}            # read-only data: symbol -> contents
        self.kept: dict[int, z3.ExprRef] = {}
        self.notes: list[str] | None = None  # a list: write down what cannot be proven and go on as if it were equal
        self.pure = PURE                    # functions that neither read nor write memory
        self.peel, self.peeled = False, []
        self.untouched: set[int] = set()    # values that a round of the loop did not change
        self.guesses: dict[int, z3.ExprRef] = {}
        self.reads = reads or {}            # function -> argument registers that its original code reads
        self.code = (orig, lifted)
        self.heads = (loop_heads(orig), loop_heads(lifted))
        self.own, self.sigs, self.names, self.deadline = own, sigs, names, deadline
        self.uf: dict[tuple, z3.FuncDeclRef] = {}
        self.named: dict[str, tuple[z3.ExprRef, z3.ExprRef]] = {}
        self.factors: dict[int, tuple[z3.ExprRef, list[z3.ExprRef], int]] = {}
        self.answers: dict[tuple, tuple] = {}
        self.used: dict[int, tuple[z3.ExprRef, frozenset[str]]] = {}
        self.guessing = False
        self.seen: dict[int, dict[tuple, z3.BitVecRef]] = {}    # places of the two states that meet just now
        self.prints: dict[int, tuple] = {}
        self.flats: dict[int, tuple[z3.ExprRef, z3.ExprRef]] = {}
        self.simple: dict[int, tuple[z3.ExprRef, z3.ExprRef]] = {}
        self.settled: dict[tuple, tuple] = {}
        self.write_lists: dict[int, tuple[z3.ExprRef, tuple[int, ...]]] = {}
        self.comparing: set[tuple[int, int]] = set()        # pairs of memories that are being compared just now
        self.roots: dict[tuple, list[z3.ExprRef]] = {}      # variable parts of addresses, by fingerprint
        self.shown = False                          # whether the last comparison found numbers that show a real difference
        self.gave_up, self.unknown = False, 0        # whether the last question and how many questions had no answer in time

    # ------------------------------------------------------------ questions to Z3

    def problem(self, text: str) -> None:
        if self.shown:              # with numbers for which both sides differ, all of them values that can be there
            text += " (REAL)"
            self.shown = False
        if self.notes is None:
            raise Unproven(text)
        if text not in self.notes:
            self.notes.append(text)

    def unsat(self, *facts: z3.BoolRef, ms: int = SOLVER_MS) -> bool:
        if time.time() > self.deadline:
            raise Unproven("time limit")
        s = z3.SolverFor("QF_AUFBV")
        s.set("timeout", ms)
        s.add(*facts)
        try:
            r = s.check()
        except z3.Z3Exception:
            r = z3.unknown
        self.gave_up = r == z3.unknown
        self.unknown += self.gave_up
        return r == z3.unsat

    def impossible(self, pc: list[z3.BoolRef]) -> bool:
        """Whether no input leads here, also with what is known about products: one that overflows has no factor 0."""
        if not pc:
            return False
        if self.unsat(*pc):
            return True
        real = [self.real(c) for c in pc]
        if any(not c.eq(r) for c, r in zip(pc, real)) and self.unsat(*real):
            return True
        one = self.same_reads(pc)
        return any(not c.eq(r) for c, r in zip(pc, one)) and self.unsat(*map(self.flat, one))

    def same_reads(self, pc: list[z3.BoolRef]) -> list[z3.BoolRef]:
        """The conditions with one read for all that read the same memory at addresses proven equal, such as a table index computed in two ways."""
        first: dict[tuple, list[tuple[z3.ExprRef, z3.ExprRef]]] = {}
        swap, done = [], set()
        entries: dict[int, int | None] = {}
        all_roots: dict[tuple, list[tuple[z3.ExprRef, z3.ExprRef]]] = {}
        for c in pc:
            for x in parts_of(c, 4000):
                if x.get_id() in done or not z3.is_select(x):
                    continue
                done.add(x.get_id())
                if z3.is_store(x.arg(0)):       # a read behind writes, which may be in another order on the other side
                    if None in (f := self.fingerprint(x)):
                        continue
                    known = first.setdefault(("behind writes", f), [])
                    near = all_roots.setdefault(("behind writes", x.arg(1).get_id(), self.written(x.arg(0))), [])
                    # The same writes first: equal only under the conditions, which may decide what was written.
                    twin = next((s for _r, s in near[:7] if self.same(s, x, pc)), None)
                    if twin is None:
                        twin = next((s for _r, s in known if self.same(s, x, [])), None)
                    if twin is None:
                        near.append((x, x))
                    if twin is None:
                        known.append((x, x))
                    else:
                        swap += [(x, twin), (twin, twin)]     # the twin stays as it is, also where a read inside it is replaced elsewhere
                    continue
                if not z3.is_const(x.arg(0)):
                    continue
                root, off = split_address(z3.simplify(x.arg(1)))
                if root is None or z3.is_const(root) or None in (f := self.fingerprint(root)):
                    continue
                if (byte := self.fixed_entry(root, off, pc, entries)) is not None:
                    swap.append((x, byte))
                    continue
                known = first.setdefault((x.arg(0).get_id(), off, f), [])
                twin = next((s for r, s in known if r.eq(root) or self.same(r, root, [])), None)
                near = all_roots.setdefault((x.arg(0).get_id(), off), [])
                if twin is None and len(near) <= 6:         # equal only under the conditions
                    given = [self.flat(q) for q in pc]
                    twin = next((s for r, s in near if self.unsat(*given, self.flat(r) != self.flat(root), ms=PATH_MS)), None)
                if twin is None:
                    near.append((root, x))
                    known.append((root, x))
                elif not twin.eq(x):
                    swap.append((x, twin))
        self.shown = False
        return [z3.simplify(z3.substitute(c, *swap)) for c in pc] if swap else pc

    def fixed_entry(self, root: z3.BitVecRef, off: int, pc: list[z3.BoolRef], entries: dict[int, int | None]) -> z3.BitVecRef | None:
        """The byte of a read-only table where the conditions leave only one index."""
        k = root.get_id()
        syms = [x for x in leaves(root) if z3.is_const(x) and x.decl().name().removeprefix("sym ") in (self.fixed or ())]
        if len(syms) != 1:
            return None
        if k not in entries:
            entries[k] = None
            index, near = self.flat(z3.simplify(root - syms[0])), [self.flat(c) for c in self.relevant(pc, [root])] if self.variables(root) else []
            near = near or [self.flat(c) for c in pc]
            s = z3.SolverFor("QF_AUFBV")
            s.set("timeout", PATH_MS)
            s.add(*near)
            if s.check() == z3.sat:
                only = s.model().eval(index, model_completion=True)
                if z3.is_bv_value(only) and self.unsat(*near, index != only, ms=PATH_MS):
                    entries[k] = only.as_signed_long()
        data = self.fixed[syms[0].decl().name().removeprefix("sym ")]
        at = entries[k]
        return z3.BitVecVal(data[at + off], 8) if at is not None and 0 <= at + off < len(data) else None

    def same(self, a: z3.ExprRef, b: z3.ExprRef, pc: list[z3.BoolRef]) -> bool:
        a, b = z3.simplify(a), z3.simplify(b)
        self.shown = False
        if a.eq(b):
            return True
        if z3.is_bv_value(a) and z3.is_bv_value(b):
            self.shown = not self.guessing
            return False
        key = (self.guessing, a.get_id(), b.get_id(), *(c.get_id() for c in pc))
        if key not in self.answers:
            self.answers[key] = (self.decide(a, b, pc), a, b, list(pc))     # keeps the expressions alive, so their numbers stay theirs
        return self.answers[key][0]

    def decide(self, a: z3.ExprRef, b: z3.ExprRef, pc: list[z3.BoolRef]) -> bool:
        if z3.is_array(a):
            pair = a.get_id(), b.get_id()
            if pair in self.comparing:
                return False
            self.comparing.add(pair)
            try:
                return self.same_memory(a, b, pc)
            finally:
                self.comparing.discard(pair)
        if has_junk(a) != has_junk(b) and (has_old(a) or has_old(b) or not self.relevant(pc, [a, b])):
            return False            # a lost value can still be fixed by the conditions, such as the end of a loop
        if self.alike(a, b, pc, 6):
            return True
        near = self.relevant(pc, [a, b])
        if near and not self.guessing:
            u, v = self.settle(a, near), self.settle(b, near)
            if not (u.eq(a) and v.eq(b)):
                if u.eq(v) or self.alike(u, v, pc, 6):
                    return True
                a, b = u, v
        if not self.guessing and not (joined := self.join_reads(a, b, pc)).eq(b):
            b = joined
            if a.eq(b) or self.alike(a, b, pc, 6):
                return True
        x, y = self.plain(a), self.plain(b)
        if x.eq(y):
            return True
        if self.differ(a, b, near):
            self.shown = not self.guessing and all(re.match(r"(a\d+|mem|mem!m!\d+|sym .*|result!\d+)$", x.decl().name()) for e in (a, b, *near) for x in leaves(e) if z3.is_const(x) and x.decl().kind() == z3.Z3_OP_UNINTERPRETED)
            return False
        pn = [self.plain(c) for c in near]
        easy, whole = [*map(self.flat, pn), self.flat(x) != self.flat(y)], [*pn, x != y]
        if self.unsat(*easy, ms=PATH_MS):
            return True
        if self.guessing:
            return False            # only a register pair that might be equal: not worth more time
        if (not self.gave_up or not all(c.eq(d) for c, d in zip(easy, whole))) and not (not self.gave_up and all(c.eq(d) for c, d in zip(easy, whole))) and self.unsat(*whole):
            return True
        ra, rb, rc = self.real(a), self.real(b), [self.real(c) for c in near]
        if not self.gave_up and all(v.eq(w) and self.plain(v).eq(v) for v, w in ((ra, a), (rb, b), *zip(rc, near))):
            return False        # a real difference
        if all(v.eq(w) for v, w in zip((*rc, ra, rb), (*pn, x, y))) and all(c.eq(d) for c, d in zip(easy, whole)) is False:
            return False            # the same question as before
        if self.unsat(*rc, ra != rb):
            return True
        if self.gave_up and (log := os.environ.get("ASM_EQUIV_LOG")):
            with Path(log).open("a", encoding="utf-8") as f:
                f.write(json.dumps([a.sexpr()[:1500], b.sexpr()[:1500]]) + "\n")
        return False

    def join_reads(self, a: z3.ExprRef, b: z3.ExprRef, pc: list[z3.BoolRef]) -> z3.ExprRef:
        """`b` with the reads of `a` wherever both read one address behind equal memories that are written in two forms.
        Z3 then need not look into what was written, such as products."""
        behind = lambda e: [x for x in parts_of(e, 1500) if z3.is_select(x) and z3.is_store(x.arg(0))]  # noqa: E731
        if not (theirs := behind(b)):
            return b
        mine: dict[tuple, z3.ExprRef] = {}
        for x in behind(a):
            mine.setdefault((x.arg(1).get_id(), self.written(x.arg(0))), x)
        swap = []
        for y in theirs:
            x = mine.get((y.arg(1).get_id(), self.written(y.arg(0))))
            if x is not None and not x.eq(y) and self.same(x.arg(0), y.arg(0), pc):
                swap += [(y, x), (x, x)]
        self.shown = False
        return z3.simplify(z3.substitute(b, *swap)) if swap else b

    def settle(self, e: z3.ExprRef, near: list[z3.BoolRef]) -> z3.ExprRef:
        """The expression without the choices that the conditions decide: `c ? x : y` is x where c must hold. Outer choices first."""
        key = (e.get_id(), *sorted(c.get_id() for c in near))
        if key in self.settled:
            return self.settled[key][1]
        r, facts, open_ = e, [self.flat(c) for c in near], set()
        for _ in range(12):
            choice = next((x for x in choices_in(r, 1500) if x.get_id() not in open_), None)
            if choice is None:
                break
            c = self.flat(choice.arg(0))
            if self.unsat(*facts, z3.Not(c), ms=PATH_MS):
                r = z3.simplify(z3.substitute(r, (choice, choice.arg(1))))
            elif self.unsat(*facts, c, ms=PATH_MS):
                r = z3.simplify(z3.substitute(r, (choice, choice.arg(2))))
            else:
                open_.add(choice.get_id())
        if r is not e and self.fixed:           # the index of a constant table may be a number now
            r = self.read_tables(r)
        self.settled[key] = (e, r, near)        # all stay alive, so their numbers are not given to other expressions
        return r

    def read_tables(self, e: z3.ExprRef) -> z3.ExprRef:
        """The expression with the contents of read-only data wherever its address is known by now."""
        pairs = []
        for x in parts_of(e, 1500):
            if z3.is_select(x) and x.arg(0).eq(READ_ONLY) and (v := self.fixed_at(z3.simplify(x.arg(1)), 1)) is not None:
                pairs.append((x, v))
        return z3.simplify(z3.substitute(e, *pairs)) if pairs else e

    def differ(self, a: z3.ExprRef, b: z3.ExprRef, pc: list[z3.BoolRef]) -> bool:
        """Whether some numbers that fulfil the conditions give two different values. Then no proof can exist."""
        a, b, pc = self.real(a), self.real(b), [self.real(c) for c in pc]
        names = {x.get_id(): x for e in (a, b, *pc) for x in leaves(e) if z3.is_const(x) and x.decl().kind() == z3.Z3_OP_UNINTERPRETED}
        rnd = random.Random(7)
        for k in range(4):
            i = z3.BitVec("i", 64)
            at = []
            for x in names.values():
                if z3.is_array(x):
                    at.append((x, z3.Lambda([i], z3.Extract(63, 56, (i + 77 * k) * 0x9E3779B97F4A7C15))))
                elif z3.is_bool(x):
                    at.append((x, z3.BoolVal(rnd.random() < 0.5)))
                else:
                    w = x.size()
                    at.append((x, z3.BitVecVal(rnd.getrandbits(w) if k < 2 else rnd.getrandbits(min(w, 5)) if k == 2 else rnd.getrandbits(w) >> (w // 2), w)))
            u, v = (z3.simplify(z3.substitute(e, *at)) for e in (a, b))
            if not (z3.is_bv_value(u) and z3.is_bv_value(v)) or u.eq(v):
                continue
            if all(z3.is_true(z3.simplify(z3.substitute(c, *at))) for c in pc):
                return True
        return False

    def relevant(self, pc: list[z3.BoolRef], about: list[z3.ExprRef]) -> list[z3.BoolRef]:
        """The conditions that share a variable with the question, directly or through other conditions. Leaving one out is safe:
        the question only gets harder to prove."""
        names = {n for e in about for n in self.variables(e)}
        rest, out = list(pc), []
        while hit := [c for c in rest if self.variables(c) & names]:
            out += hit
            rest = [c for c in rest if not any(c is h for h in hit)]
            names |= {n for c in hit for n in self.variables(c)}
        return out

    def variables(self, e: z3.ExprRef) -> frozenset[str]:
        k = e.get_id()
        if k not in self.used:
            self.used[k] = (e, frozenset(str(x) for x in leaves(e) if z3.is_const(x) and x.decl().kind() == z3.Z3_OP_UNINTERPRETED and not z3.is_array(x)))
        return self.used[k][1]

    def flat(self, e: z3.ExprRef) -> z3.ExprRef:
        """The expression with every byte that is read from memory as an unknown of its own; the same read is the same unknown.
        What is impossible for any bytes is impossible, and Z3 then has only arithmetic to do."""
        done, todo = self.flats, [e]
        while todo:
            x = todo[-1]
            k = x.get_id()
            if k in done:
                todo.pop()
                continue
            if z3.is_select(x):
                done[k] = (x, z3.BitVec(f"read {k}", x.size()) if z3.is_bv(x) else x)
                todo.pop()
                continue
            kids = x.children() if z3.is_app(x) else []
            left = [c for c in kids if c.get_id() not in done]
            if left:
                todo += left
                continue
            todo.pop()
            new = [done[c.get_id()][1] for c in kids]
            done[k] = (x, x if all(n.eq(c) for n, c in zip(new, kids)) else x.decl()(*new) if x.decl().arity() == len(new) else rebuild(x, new))
        return done[e.get_id()][1]

    def plain(self, e: z3.ExprRef) -> z3.ExprRef:
        """The expression with every large multiplication as an unknown function of its factors in a fixed order.
        What is equal for any such function is equal; Z3 then has no products to split into bits."""
        done, todo = self.simple, [e]
        while todo:
            x = todo[-1]
            k = x.get_id()
            if k in done:
                todo.pop()
                continue
            kids = x.children() if z3.is_app(x) else []
            left = [c for c in kids if c.get_id() not in done]
            if left:
                todo += left
                continue
            todo.pop()
            new = [done[c.get_id()][1] for c in kids]
            r = x if all(n.eq(c) for n, c in zip(new, kids)) else x.decl()(*new) if x.decl().arity() == len(new) or not new else rebuild(x, new)
            if z3.is_app_of(r, z3.Z3_OP_EXTRACT) and z3.is_app_of(x.arg(0), z3.Z3_OP_BMUL) and r.params()[1] == 0:
                w = r.params()[0] + 1       # the low part of a product needs only the low parts of the factors
                r = self.plain(z3.simplify(product([z3.Extract(w - 1, 0, c) for c in x.arg(0).children()])))
            elif z3.is_app_of(r, z3.Z3_OP_EXTRACT) and x.arg(0).decl().kind() in (z3.Z3_OP_BADD, z3.Z3_OP_BMUL) and r.params()[0] + 1 < x.arg(0).size():
                hi, lo = r.params()         # bits of a sum or product depend only on the bits below them: both sides get the same width
                r = z3.simplify(z3.Extract(hi, lo, self.plain(z3.simplify(z3.Extract(hi, 0, x.arg(0))))))
            elif z3.is_app_of(r, z3.Z3_OP_BMUL):
                r = self.times(r)
            done[k] = (x, r)                # x stays alive, so its number is not given to another expression
        return done[e.get_id()][1]

    def times(self, e: z3.ExprRef) -> z3.ExprRef:
        number, rest = 1, []
        w = e.size()
        for c in e.children():
            if z3.is_bv_value(c):
                number = number * c.as_long() % (1 << w)
            else:
                rest.append(c)
        small = min(bin(number).count("1"), bin((1 << w) - number).count("1")) <= 2
        if len(rest) == 1 and small:
            return e
        rest.sort(key=lambda c: c.hash())
        r = rest[0]
        for c in rest[1:]:
            r = self.fn(f"times{w}", z3.BitVecSort(w), r, c)
        return r if number == 1 else r * number if small else self.fn(f"times{w}", z3.BitVecSort(w), r, z3.BitVecVal(number, w))

    @staticmethod
    def writes(mem: z3.ExprRef) -> tuple[z3.ExprRef, list[tuple[z3.ExprRef, z3.ExprRef]]] | None:
        """(memory before, [(address, byte)], newest first), or None when the memory is not a plain chain of stores."""
        out = []
        while z3.is_app_of(mem, z3.Z3_OP_STORE):
            out.append((mem.arg(1), mem.arg(2)))
            mem = mem.arg(0)
        return (mem, out) if mem.num_args() == 0 else None

    def same_memory(self, a: z3.ExprRef, b: z3.ExprRef, pc: list[z3.BoolRef]) -> bool:
        """Two memories that began as the same one can only differ where one side wrote."""
        wa, wb = self.writes(a), self.writes(b)
        if wa is None or wb is None or not wa[0].eq(wb[0]):
            i = z3.BitVec("index", 64)
            return self.unsat(*pc, z3.Select(a, i) != z3.Select(b, i))
        places: dict[str, tuple[z3.ExprRef, set[int]]] = {}
        for addr, _v in wa[1] + wb[1]:
            root, off = split_address(addr)
            places.setdefault(str(root.sexpr()) if root is not None else "", (root, set()))[1].add(off)
        for root, offs in places.values():
            todo = sorted(offs)
            while todo:                 # neighbouring bytes together: they mostly came from one value
                n = next(k for k in (16, 8, 4, 2, 1) if todo[:k] == list(range(todo[0], todo[0] + k)))
                at = [z3.BitVecVal(o, 64) if root is None else z3.simplify(root + o) for o in todo[:n]]
                u, v = ([self.look(m, x) for x in at] for m in (a, b))
                if not self.same_bytes(u, v, pc):
                    return False
                todo = todo[n:]
        return True

    def same_bytes(self, u: list[z3.ExprRef], v: list[z3.ExprRef], pc: list[z3.BoolRef]) -> bool:
        if all(x.eq(y) for x, y in zip(u, v)):
            return True
        if len(u) > 1:
            x, y = z3.simplify(glue(u)), z3.simplify(glue(v))
            if has_junk(x) == has_junk(y) and self.same(x, y, pc):
                return True
            h = len(u) // 2
            return self.same_bytes(u[:h], v[:h], pc) and self.same_bytes(u[h:], v[h:], pc)
        return self.same(u[0], v[0], pc)

    @staticmethod
    def look(mem: z3.ExprRef, addr: z3.ExprRef) -> z3.ExprRef:
        """The byte at an address. Stores that are certainly elsewhere are skipped."""
        while z3.is_app_of(mem, z3.Z3_OP_STORE):
            d = z3.simplify(mem.arg(1) - addr)
            if not z3.is_bv_value(d):
                break
            if d.as_long() == 0:
                return mem.arg(2)
            mem = mem.arg(0)
        while z3.is_const(mem) and (f := FILLED.get(mem.decl().name())):       # memory after a memset
            d = z3.simplify(addr - f[1])
            if not z3.is_bv_value(d):
                break
            if d.as_long() < f[2]:
                return f[3]
            return Prover.look(f[0], addr)
        return z3.Select(mem, addr)

    def alike(self, a: z3.ExprRef, b: z3.ExprRef, pc: list[z3.BoolRef], depth: int) -> bool:
        """The same operation on equal operands. Cheaper than asking about the whole expression, above all for loads and for
        operations that Z3 does not know: there equal results need equal operands, so each operand is a question of its own."""
        if a.eq(b):
            return True
        if a.sort() != b.sort() or not depth:
            return False
        if a.num_args() == 0 or a.num_args() != b.num_args() or a.decl() != b.decl():
            return False
        if a.decl().kind() == z3.Z3_OP_SELECT:
            m, n = a.arg(0), b.arg(0)
            if m.eq(n):
                return self.same(a.arg(1), b.arg(1), pc)
            pair = m.get_id(), n.get_id()
            if not z3.is_store(m) or not z3.is_store(n) or pair in self.comparing or self.guessing:
                return False        # a comparison of these two memories may not rest on itself
            return self.same(a.arg(1), b.arg(1), pc) and self.same(m, n, pc)
        if a.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            return all(self.same(x, y, pc) for x, y in zip(a.children(), b.children()))
        return a.num_args() <= 16 and all(self.alike(x, y, pc, depth - 1) for x, y in zip(a.children(), b.children()))

    # ------------------------------------------------------------ one instruction

    def fn(self, name: str, out: z3.SortRef, *args: z3.ExprRef) -> z3.ExprRef:
        """An operation that Z3 need not understand: the same operation on equal inputs gives equal results."""
        key = (name, out, *(a.sort() for a in args))
        if key not in self.uf:
            self.uf[key] = z3.Function(f"{name}/{len(self.uf)}", *(a.sort() for a in args), out)
        return self.uf[key](*args)

    def address(self, st: State, text: str, sym: str) -> z3.BitVecRef:
        s = text.lower()
        total = z3.BitVecVal(0, 64)
        if s.startswith("rip"):
            if not sym:
                raise Unproven("address without a name")
            total = z3.BitVec(f"sym {self.names.get(sym, sym)}", 64)
            s = s[3:].strip() or "+ 0x0"
        for sign, tok in re.findall(r"([+-]?)\s*([\w*]+)", s):
            a, _, b = tok.partition("*")
            scale, reg = (int(a, 0), b) if b and a.isdigit() else (int(b, 0) if b else 1, a)
            if reg in dl.REG_MAP:
                v = st.regs[dl.REG_MAP[reg][0]]
                if dl.REG_MAP[reg][1] == 32:
                    v = z3.ZeroExt(32, z3.Extract(31, 0, v))
            elif re.fullmatch(r"0x[0-9a-f]+|\d+", reg):
                v = z3.BitVecVal(int(reg, 0), 64)
            else:
                raise Unproven(f"address {text}")
            total = total - v * scale if sign == "-" else total + v * scale
        return self.known_address(z3.simplify(unshift(z3.simplify(total))))

    def known_address(self, e: z3.BitVecRef) -> z3.BitVecRef:
        """The address in the form in which it was seen first, on either side: 16 * (5 * x) and 80 * x become the same expression."""
        root, off = split_address(e)
        if root is None or root.num_args() == 0 or on_stack(root) or None in (f := self.fingerprint(root)):
            return e
        known = self.roots.setdefault(f, [])
        for r in known:
            if r.eq(root):
                return e
            if self.unsat(self.flat(self.plain(r)) != self.flat(self.plain(root)), ms=PATH_MS):
                return z3.simplify(r + off)
        known.append(root)
        return e

    @staticmethod
    def write(mem: z3.ExprRef, addr: z3.BitVecRef, byte: z3.BitVecRef) -> z3.ExprRef:
        """The memory after a write. Neighbouring writes are kept in the order of their addresses and an overwritten one is dropped,
        so that both sides look the same when only the order of their writes differs."""
        above = []
        while z3.is_app_of(mem, z3.Z3_OP_STORE):
            d = z3.simplify(mem.arg(1) - addr)
            if not z3.is_bv_value(d) or d.as_signed_long() < 0:
                break
            if d.as_long():
                above.append((mem.arg(1), mem.arg(2)))
            mem = mem.arg(0)
            if not d.as_long():
                break
        mem = z3.Store(without(mem, addr), addr, byte)
        for at, b in reversed(above):
            mem = z3.Store(mem, at, b)
        return mem

    def load(self, st: State, addr: z3.BitVecRef, n: int) -> z3.BitVecRef:
        if z3.is_bv_value(addr) and on_stack(addr):
            off = addr.as_long() - BASE
            bs = [st.byte(off + i) for i in range(n)]
        elif on_stack(addr):
            raise Unproven("indexed stack access")
        elif st.linked and maybe_local(addr):
            raise Unproven("access through an address read from a local")
        elif (known := constant_at(addr, n)) is not None:
            return known
        elif self.fixed and (known := self.fixed_at(addr, n)) is not None:
            return known
        elif n == 4 and (t := [x for x in leaves(addr) if x.decl().name().startswith("sym .table")]):
            return self.fn("entry of " + t[0].decl().name().removeprefix("sym "), z3.BitVecSort(32), z3.simplify(addr - t[0]))
        else:
            # Read-only data does not change, so what was written before does not matter there, whatever the index is.
            mem = READ_ONLY if self.fixed and self.in_fixed(addr) else st.mem
            bs = [self.look(mem, z3.simplify(addr + i)) for i in range(n)]
        return z3.simplify(glue(bs))

    def in_fixed(self, addr: z3.BitVecRef) -> bool:
        """Whether the address is read-only data plus an index: C allows no other object to be reached from there."""
        parts = addr.children() if z3.is_app_of(addr, z3.Z3_OP_BADD) else [addr]
        return sum(z3.is_const(x) and x.decl().name().removeprefix("sym ") in self.fixed for x in parts) == 1 and not any(x.decl().name().startswith("sym ") and x.decl().name().removeprefix("sym ") not in self.fixed for x in parts if z3.is_const(x) and not z3.is_bv_value(x))

    def fixed_at(self, addr: z3.BitVecRef, n: int) -> z3.BitVecRef | None:
        root, off = split_address(addr)
        if root is None or not z3.is_const(root):
            return None
        v = self.fixed.get(root.decl().name().removeprefix("sym "))
        return z3.BitVecVal(int.from_bytes(v[off:off + n], "little"), 8 * n) if v is not None and 0 <= off <= len(v) - n else None

    def store(self, st: State, addr: z3.BitVecRef, v: z3.BitVecRef, n: int) -> None:
        v = z3.simplify(v)          # the bytes stay parts of one value, so that a load finds the value again
        bs = [z3.Extract(8 * i + 7, 8 * i, v) if n > 1 and not z3.is_bv_value(v) else z3.simplify(z3.Extract(8 * i + 7, 8 * i, v)) for i in range(n)]
        if z3.is_bv_value(addr) and on_stack(addr):
            off = addr.as_long() - BASE
            for o, k in list(st.units.items()):
                if o < off + n and off < o + k:
                    del st.units[o]
            st.units[off] = n
            st.stack.update({off + i: b for i, b in enumerate(bs)})
            return
        if on_stack(addr):
            raise Unproven("indexed stack access")
        if on_stack(z3.simplify(v)):
            raise Unproven("stack address stored")
        if st.linked and maybe_local(addr):      # storing such a value is fine: it is the same local on both sides
            raise Unproven("access through an address read from a local")
        for i, b in enumerate(bs):
            st.mem = self.write(st.mem, z3.simplify(addr + i), b)

    def step(self, st: State, c: Insn) -> None:
        op, parts = c.op, list(c.parts)
        if op == "nop" or op.startswith("prefetch"):
            return
        if op == "push":
            v = self.value(st, parts[0], c, 8)
            st.regs["r_rsp"] = z3.simplify(st.regs["r_rsp"] - 8)
            self.store(st, st.regs["r_rsp"], v, 8)
            st.pushed |= {st.regs["r_rsp"].as_long() - BASE}
            return
        if op == "pop":
            st.regs[dl.REG_MAP[parts[0]][0]] = self.load(st, st.regs["r_rsp"], 8)
            st.regs["r_rsp"] = z3.simplify(st.regs["r_rsp"] + 8)
            return
        if op == "lea":
            r, w = dl.REG_MAP[parts[0]]
            v = self.address(st, MEM.match(parts[1])[3], c.sym)
            st.regs[r] = v if w == 64 else z3.simplify(z3.ZeroExt(32, z3.Extract(31, 0, v)))
            return
        if any("xmm" in p for p in parts):
            self.vector(st, c)
            return
        if high := [p for p in dict.fromkeys(parts) if p in dl.HI_BYTE_REGS]:
            # ah, bh, ch, dh: the work is done in r10b and r11b, which cannot appear next to them.
            spare = dict(zip(high, ("r11", "r10")))
            saved = {r: st.regs["r_" + r] for r in spare.values()}
            for p, r in spare.items():
                st.regs["r_" + r] = z3.simplify(z3.ZeroExt(56, z3.Extract(15, 8, st.regs[dl.HI_BYTE_REGS[p]])))
            self.step(st, Insn(op, tuple(spare[p] + "b" if p in spare else p for p in parts), c.sym, c.to))
            if parts[0] in spare and op not in ("cmp", "test"):
                k = dl.HI_BYTE_REGS[parts[0]]
                v = st.regs[k]
                st.regs[k] = z3.simplify(z3.Concat(z3.Extract(63, 16, v), z3.Extract(7, 0, st.regs["r_" + spare[parts[0]]]), z3.Extract(7, 0, v)))
            for r, v in saved.items():
                st.regs["r_" + r] = v
            return
        where = None
        for i, p in enumerate(parts):
            m = MEM.match(p)
            if m:
                if m[2] or not m[1] or op.startswith(("bt", "cmpxchg", "xadd")):
                    raise Unproven(f"instruction {op} {p}")
                n = SIZES[m[1]]
                addr = self.address(st, m[3], c.sym)
                if not (i == 0 and op == "mov") and not (i == 0 and op.startswith("set")):
                    v = self.load(st, addr, n)
                    st.regs["r_tmp"] = z3.ZeroExt(64 - 8 * n, v) if n < 8 else v
                else:
                    st.regs["r_tmp"] = z3.BitVecVal(0, 64)
                parts[i] = f"tmp{8 * n}"
                if i == 0 and op not in ("cmp", "test", "mul", "div", "idiv") and not (op == "imul" and len(parts) == 1):
                    where = (addr, n)
        if op in ("div", "idiv"):
            self.divide(st, op, parts[0])
        elif op in ("mul", "imul") and self.multiply(st, op, parts):
            pass
        elif op == "xor" and self.xor_number(st, parts):
            pass
        else:
            s = smt.SymState(st.regs, st.mem, st.flags, z3.BoolVal(True))
            try:
                smt._asm_step_insn(s, {"op": op, "parts": parts, "target": ""})
            except (ValueError, KeyError) as e:
                raise Unproven(f"instruction {op}") from e
            for r in {dl.REG_MAP[p][0] for p in parts if p in dl.REG_MAP} | {"r_rax", "r_rdx"}:
                st.regs[r] = z3.simplify(st.regs[r])
            if op in ("mul", "imul"):       # 8 and 16 bits: the overflow is not modelled
                st.flags = {k: junk(1) == 1 for k in FLAGS}
        for k in STALE.get(op, ()):
            st.flags[k] = z3.Extract(0, 0, junk(1)) == 1
        if where:
            self.store(st, where[0], z3.Extract(8 * where[1] - 1, 0, st.regs["r_tmp"]), where[1])

    def value(self, st: State, p: str, c: Insn, n: int) -> z3.BitVecRef:
        if m := MEM.match(p):
            if m[2]:
                raise Unproven("thread storage")
            return self.load(st, self.address(st, m[3], c.sym), n)
        if p in dl.REG_MAP:
            return st.regs[dl.REG_MAP[p][0]]
        return z3.BitVecVal(int(p, 0), 8 * n)

    def xor_number(self, st: State, parts: list[str]) -> bool:
        """x ^ large number, with a name for the number: Z3 would cut the value into single bits."""
        r, w = dl.REG_MAP[parts[0]]
        if w < 32 or parts[1] in dl.REG_MAP:
            return False
        n = int(parts[1], 0) % (1 << w)
        if len(re.findall(r"0+|1+", f"{n:b}")) < 5:
            return False
        k = z3.BitVec(f"number {n:#x}/{w}", w)
        self.named[str(k)] = (k, z3.BitVecVal(n, w))
        v = z3.simplify((st.regs[r] if w == 64 else z3.Extract(31, 0, st.regs[r])) ^ k)
        st.regs[r] = v if w == 64 else z3.simplify(z3.ZeroExt(32, v))
        st.flags = dict(st.flags) | {"zf": v == 0, "sf": z3.Extract(w - 1, w - 1, v) == 1, "cf": z3.BoolVal(False), "of": z3.BoolVal(False), "pf": z3.Extract(0, 0, junk(1)) == 1}
        return True

    def multiply(self, st: State, op: str, parts: list[str]) -> bool:
        """32- and 64-bit products. False for the others."""
        r, w = dl.REG_MAP[parts[0]]
        if w < 32:
            return False

        def get(q: str) -> z3.BitVecRef:
            if q not in dl.REG_MAP:
                return z3.BitVecVal(int(q, 0), w)
            v = z3.simplify(st.regs[dl.REG_MAP[q][0]])
            return v if w == 64 else low_part(v, 32)
        put = lambda reg, v: st.regs.__setitem__(reg, z3.simplify(v if w == 64 else z3.ZeroExt(32, v)))  # noqa: E731
        a, b = (low_part(st.regs["r_rax"], w), get(parts[0])) if len(parts) == 1 else (get(parts[-2]), get(parts[-1]))
        x, y = sorted((a, b), key=lambda q: q.hash())
        low, high = self.product_of(a, b), self.fn(f"{op} high{w}", z3.BitVecSort(w), x, y)
        put("r_rax" if len(parts) == 1 else r, low)
        if len(parts) == 1:
            put("r_rdx", high)
        # The product does not fit: the upper half is more than 0 (mul) or than copies of the sign (imul). The other flags have no value.
        big = z3.simplify(high != (z3.BitVecVal(0, w) if op == "mul" else low >> (w - 1)))
        st.flags = {k: junk(1) == 1 for k in FLAGS} | {"cf": big, "of": big}
        return True

    def product_of(self, a: z3.BitVecRef, b: z3.BitVecRef) -> z3.BitVecRef:
        """a * b. The factors of products of products are put in one order, and all numbers are multiplied into one."""
        w = a.size()
        number, rest = 1, []
        for e in (a, b):
            if z3.is_bv_value(e):
                number = number * e.as_long() % (1 << w)
            elif e.get_id() in self.factors:
                _keep, xs, n = self.factors[e.get_id()]
                rest += xs
                number = number * n % (1 << w)
            else:
                rest.append(e)
        if not rest or not number:
            return z3.BitVecVal(number if not rest else 0, w)
        rest.sort(key=lambda q: q.hash())
        r = rest[0]
        for x in rest[1:]:
            r = self.fn(f"times{w}", z3.BitVecSort(w), r, x)
        small = min(bin(number).count("1"), bin((1 << w) - number).count("1")) <= 2
        if number != 1:
            r = z3.simplify(r * number) if small else self.fn(f"times{w}", z3.BitVecSort(w), r, z3.BitVecVal(number, w))
        self.factors[r.get_id()] = (r, rest, number)
        return r

    def real(self, e: z3.ExprRef) -> z3.ExprRef:
        """The expression with real multiplications again."""
        pairs = []
        for (name, _out, *_sorts), f in self.uf.items():
            if m := re.fullmatch(r"(times|mul high|imul high)(\d+)", name):
                w = int(m[2])
                x, y = z3.Var(0, z3.BitVecSort(w)), z3.Var(1, z3.BitVecSort(w))
                wide = z3.SignExt if m[1][0] == "i" else z3.ZeroExt
                pairs.append((f, x * y if m[1] == "times" else z3.Extract(2 * w - 1, w, wide(w, x) * wide(w, y))))
        e = z3.substitute_funs(e, *pairs) if pairs else e
        return z3.substitute(e, *self.named.values()) if self.named else e

    def divide(self, st: State, op: str, src: str) -> None:
        r, w = dl.REG_MAP[src]
        if w < 32:
            raise Unproven(f"{w}-bit {op}")
        cut = lambda v: v if w == 64 else z3.Extract(31, 0, v)  # noqa: E731
        lo, hi, d = z3.simplify(cut(st.regs["r_rax"])), z3.simplify(cut(st.regs["r_rdx"])), z3.simplify(cut(st.regs[r]))
        for name, reg in (("quotient", "r_rax"), ("remainder", "r_rdx")):
            v = self.fn(f"{op} {name}", z3.BitVecSort(w), hi, lo, d)
            st.regs[reg] = v if w == 64 else z3.ZeroExt(32, v)

    def vector(self, st: State, c: Insn) -> None:
        op, parts = c.op, c.parts
        sizes = {"movss": 4, "movd": 4, "movsd": 8, "movq": 8, "movlps": 8, "movhps": 8, "movlpd": 8, "movhpd": 8}

        def read(p: str, n: int) -> z3.BitVecRef:
            if p in XMMS:
                return st.regs[p]
            if p in dl.REG_MAP:
                return z3.ZeroExt(64, st.regs[dl.REG_MAP[p][0]])
            if m := MEM.match(p):
                n = SIZES.get(m[1] or "", n)
                v = self.load(st, self.address(st, m[3], c.sym), n)
                return z3.ZeroExt(128 - 8 * n, v) if n < 16 else v
            return z3.BitVecVal(int(p, 0), 128)
        dst = parts[0]
        whole = op in ("movups", "movaps", "movupd", "movapd", "movdqu", "movdqa")
        if m := MEM.match(dst):
            if not whole and op not in ("movss", "movd", "movsd", "movq", "movlps", "movlpd"):
                raise Unproven(f"instruction {op}")
            n = 16 if whole else sizes[op]
            self.store(st, self.address(st, m[3], c.sym), z3.Extract(8 * n - 1, 0, st.regs[parts[1]]), n)
            return
        src = read(parts[1], sizes.get(op, 16)) if len(parts) > 1 else None
        if whole:
            v = src
        elif op in ("movd", "movq") and dst in dl.REG_MAP:
            w = 32 if op == "movd" and dl.REG_MAP[dst][1] == 32 else 64
            st.regs[dl.REG_MAP[dst][0]] = z3.simplify(z3.ZeroExt(64 - w, z3.Extract(w - 1, 0, src)) if w < 64 else z3.Extract(63, 0, src))
            return
        elif op in ("movd", "movq") or (op in ("movss", "movsd") and parts[1] not in XMMS):
            w = 8 * sizes[op] if not (op == "movd" and dl.REG_MAP.get(parts[1], ("", 0))[1] == 64) else 64
            v = z3.ZeroExt(128 - w, z3.Extract(w - 1, 0, src))
        elif op in ("movss", "movsd"):
            w = 8 * sizes[op]
            v = z3.Concat(z3.Extract(127, w, st.regs[dst]), z3.Extract(w - 1, 0, src))
        elif op in ("xorps", "xorpd", "pxor"):
            v = st.regs[dst] ^ src
        elif op in ("orps", "orpd", "por"):
            v = st.regs[dst] | src
        elif op in ("andps", "andpd", "pand"):
            v = st.regs[dst] & src
        elif op in ("paddq", "psubq", "paddd", "psubd"):
            w = 64 if op.endswith("q") else 32
            f = (lambda a, b: a + b) if op.startswith("padd") else (lambda a, b: a - b)
            v = z3.Concat(*(f(z3.Extract(i + w - 1, i, st.regs[dst]), z3.Extract(i + w - 1, i, src)) for i in range(128 - w, -1, -w)))
        elif op.startswith(("ucomis", "comis")):
            w = 32 if op.endswith("s") else 64
            for k in ("cf", "zf", "pf"):
                st.flags[k] = self.fn(f"ucomis{w} {k}", z3.BoolSort(), low_part(st.regs[dst], w), low_part(src, w))
            st.flags["of"] = st.flags["sf"] = z3.BoolVal(False)
            return
        elif m := re.fullmatch(r"(add|sub|mul|div|min|max|sqrt|cmp(?:eq|lt|le|unord|neq|nlt|nle|ord))([sp])([sd])", op):
            # Decimals stay unknown functions, one for each number, so that addss and addps mean the same operation.
            w = 32 if m[3] == "s" else 64
            n = w if m[2] == "s" else 128
            new = []
            for k in range(0, n, w):
                xs = [z3.simplify(z3.Extract(k + w - 1, k, q)) for q in ((src,) if m[1] == "sqrt" else (st.regs[dst], src))]
                if m[1] in ("add", "mul"):          # which NaN comes out of two is not looked at
                    xs.sort(key=lambda q: q.hash())
                new.append(self.fn(f"{m[1]} f{w}", z3.BitVecSort(w), *xs))
            v = sem.join(new) if n == 128 else z3.Concat(z3.Extract(127, w, st.regs[dst]), new[0])
        elif m := re.fullmatch(r"cvt(?:si2s([sd])|s([sd])2s([sd]))", op):
            to = 32 if (m[1] or m[3]) == "s" else 64
            mm = MEM.match(parts[1])
            w = (32 if m[2] == "s" else 64) if m[2] else 8 * SIZES[mm[1]] if mm else dl.REG_MAP[parts[1]][1]
            v = z3.Concat(z3.Extract(127, to, st.regs[dst]), self.fn(f"{'f' if m[2] else 'i'}{w} to f{to}", z3.BitVecSort(to), low_part(src, w)))
        elif m := re.fullmatch(r"cvt(t?)s([sd])2si", op):
            r, w = dl.REG_MAP[dst]
            f = 32 if m[2] == "s" else 64
            v = self.fn(f"f{f} to i{w} {m[1]}", z3.BitVecSort(w), low_part(src, f))
            st.regs[r] = v if w == 64 else z3.ZeroExt(32, v)
            return
        else:
            s = sem.State(smt.SymState(st.regs, st.mem, st.flags, z3.BoolVal(True)), {"src": src} | ({dst: st.regs[dst]} if dst in XMMS else {}))
            exact = re.match(r"p(?!abs|clmul|h)|shufp|unpck|movhlps|movlhps|movmsk|andn", op)
            try:
                if not exact:
                    raise ValueError(op)
                MACHINE.sse(s, op, [dst, parts[1] if src is not None and re.fullmatch(r"0x[0-9a-f]+", parts[1]) else "src", *parts[2:]], "")
                if dst in dl.REG_MAP:
                    return
                v = s.xmm[dst]
            except (ValueError, KeyError):
                args = [z3.simplify(x) for x in (st.regs[dst] if dst in XMMS else z3.BitVecVal(0, 128), src, *(z3.BitVecVal(int(q, 0), 128) for q in parts[2:]))]
                if op in ("cvtdq2ps", "cvtdq2pd", "sqrtps", "cvtps2pd", "cvtpd2ps", "pabsd"):
                    args = args[1:]    # does not read the old value of its target
                if dst in dl.REG_MAP:
                    v = self.fn(op, z3.BitVecSort(64), *args)
                    st.regs[dl.REG_MAP[dst][0]] = v if dl.REG_MAP[dst][1] == 64 else z3.ZeroExt(32, z3.Extract(31, 0, v))
                    return
                v = self.fn(op, z3.BitVecSort(128), *args)
        st.regs[dst] = z3.simplify(v)

    # ------------------------------------------------------------ a stretch without loops and calls

    def run(self, side: int, at: int, st: State, pc: list[z3.BoolRef]) -> list[tuple[list[z3.BoolRef], str, int, State]]:
        """Every way from `at` to the next call, loop start or end: (conditions, kind, place, state)."""
        code, out, work = self.code[side], [], [(at, st.copy(), pc, True)]
        while work:
            i, s, conds, first = work.pop()
            while True:
                if i < 0 or i >= len(code):
                    out.append((conds, "ret" if i == RETURNED else "stop", i, s)); break
                c = code[i]
                if i in self.heads[side] and not first:
                    out.append((conds, "loop", i, s)); break
                first = False
                if c.op == "ret":
                    out.append((conds, "ret", i, s)); break
                if c.op in ("ud2", "int3"):
                    out.append((conds, "stop", i, s)); break
                if c.op == "jmp" and c.sym.startswith(".table"):
                    ways = [(to, s.copy(), more, False) for to, more in self.table_ways(s, c, conds)]
                    if len(out) + len(work) + len(ways) > 160:
                        raise Unproven("too many paths")
                    work += ways
                    break
                if c.op == "call" or (c.op == "jmp" and c.to < 0):
                    if c.op == "jmp" and c.parts[0] in dl.REG_MAP and not z3.is_bv_value(s.regs["r_rsp"]):
                        raise Unproven("jump table")
                    out.append((conds, "call", i, s)); break
                if c.op == "jmp":
                    i = c.to
                    continue
                if c.op.startswith("j"):
                    try:
                        cond = z3.simplify(smt._eval_cc_flags(c.op[1:], s.flags))
                    except (ValueError, KeyError) as e:
                        raise Unproven(f"instruction {c.op}") from e
                    ways = []
                    if c.to < 0 and c.parts[0] != "extern":
                        raise Unproven(f"instruction {c.op}")
                    for to, f in self.possible([(c.to, cond), (i + 1, z3.simplify(z3.Not(cond)))], conds):
                        more = conds if z3.is_true(f) else [*conds, f]
                        if to < 0:          # jumps to another function: a call at the end
                            out.append((more, "call", i, s.copy()))
                        else:
                            ways.append((to, s.copy(), more, False))
                    if len(out) + len(work) > 160:
                        raise Unproven("too many paths")
                    work += ways
                    break
                if c.op.startswith("cmov") and len(c.parts) == 2 and c.parts[1] in dl.REG_MAP and c.parts[0] in dl.REG_MAP \
                        and any(on_stack(z3.simplify(s.regs[dl.REG_MAP[q][0]])) for q in c.parts):
                    # A pointer that is either to a local or to something else: two ways, so that each has a plain address.
                    try:
                        cond = z3.simplify(smt._eval_cc_flags(c.op[4:], s.flags))
                    except (ValueError, KeyError) as e:
                        raise Unproven(f"instruction {c.op}") from e
                    ways = []
                    for taken, f in self.possible([(1, cond), (0, z3.simplify(z3.Not(cond)))], conds):
                        t = s.copy()
                        if taken:
                            self.step(t, Insn("mov", c.parts, c.sym))
                        ways.append((i + 1, t, conds if z3.is_true(f) else [*conds, f], False))
                    if len(out) + len(work) + len(ways) > 160:
                        raise Unproven("too many paths")
                    work += ways
                    break
                if c.op in ("div", "idiv"):
                    conds = self.no_zero(side, s, c, conds)
                self.step(s, c)
                i += 1
        return out

    def no_zero(self, side: int, s: State, c: Insn, conds: list[z3.BoolRef]) -> list[z3.BoolRef]:
        """The original stops with an error when it divides by 0, so behind it the divisor is not 0. The lifted code may not do so where the original does not."""
        p = c.parts[0]
        if p in dl.REG_MAP:
            d = z3.simplify(low_part(s.regs[dl.REG_MAP[p][0]], dl.REG_MAP[p][1]))
        else:
            m = MEM.match(p)
            d = z3.simplify(self.load(s, self.address(s, m[3], c.sym), SIZES[m[1]]))
        f = z3.simplify(d != 0)
        if z3.is_true(f) or any(f.eq(q) for q in conds):
            return conds
        if side and not self.unsat(*self.relevant(conds, [f]), z3.Not(f)):
            self.problem("division by 0")
        return [*conds, f]

    def possible(self, ways: list[tuple[int, z3.BoolRef]], conds: list[z3.BoolRef]) -> list[tuple[int, z3.BoolRef]]:
        """The branches that can be taken. A branch without an answer in time is followed, which is safe."""
        (to1, f), (to2, g) = ways
        if z3.is_true(f) or z3.is_false(f):
            return [ways[0] if z3.is_true(f) else ways[1]]
        if any(c.eq(f) for c in conds):
            return [(to1, z3.BoolVal(True))]
        if any(c.eq(g) for c in conds):
            return [(to2, z3.BoolVal(True))]
        near = [*self.relevant(conds, [f]), f, g]
        flat = [self.flat(c) for c in near]
        if self.unsat(*flat[:-1], ms=PATH_MS):
            return [(to2, g)]
        if self.unsat(*flat[:-2], flat[-1], ms=PATH_MS):
            return [(to1, f)]
        small = [x for c in near[:-1] for x in parts_of(c, 80)]
        if len(small) < 80 and any(z3.is_select(x) and z3.is_store(x.arg(0)) for x in small):      # what was written before may decide it
            if self.unsat(*near[:-1], ms=PATH_MS // 2):
                return [(to2, g)]
            if self.unsat(*near[:-2], g, ms=PATH_MS // 2):
                return [(to1, f)]
        return ways

    def table_ways(self, s: State, c: Insn, conds: list[z3.BoolRef]) -> list[tuple[int, list[z3.BoolRef]]]:
        """Where `jmp reg` through a table leads: the register must be entry + table, as `load` made it."""
        v = z3.simplify(s.regs[dl.REG_MAP[c.parts[0]][0]])
        entry = [x for x in parts_of(v) if z3.is_app(x) and x.decl().name().startswith("entry of .table")]
        if len(entry) != 1:
            raise Unproven("jump table")
        name = entry[0].decl().name().removeprefix("entry of ").split("/")[0]
        if not self.unsat(z3.SignExt(32, entry[0]) + z3.BitVec(f"sym {name}", 64) != v):
            raise Unproven("jump table")
        at, to = entry[0].arg(0), [int(x) for x in name.removeprefix(".table ").split(",")]
        ways = []
        for t in dict.fromkeys(to):
            f = z3.simplify(z3.Or(*(at == 4 * k for k, x in enumerate(to) if x == t)))
            if z3.is_true(f) or not (z3.is_false(f) or self.unsat(*self.relevant(conds, [f]), f, ms=PATH_MS)):
                ways.append((t, [*conds, f]))
        if not self.unsat(*self.relevant(conds, [at]), *(at != 4 * k for k in range(len(to)))):
            raise Unproven("jump table without a limit")
        return ways

    # ------------------------------------------------------------ calls and returns

    def check_call(self, i: int, a: State, j: int, b: State, pc: list[z3.BoolRef]) -> tuple[State, State, int, int]:
        x, y = self.code[0][i], self.code[1][j]
        self.exact = False      # whether both sides go on with their own memory, which was not compared

        def target(c: Insn, st: State) -> tuple[str, z3.BitVecRef | None]:
            p = c.parts[0]
            if p == "extern" or (c.sym and "[rip" in p and c.sym.startswith("__imp_")):
                return c.sym.removeprefix("__imp_"), None
            if c.op == "jmp" and p in dl.REG_MAP and any(k.op == "movsxd" for k in self.code[0]):
                raise Unproven("jump table")
            return "", z3.simplify(self.value(st, p, c, 8))
        (n1, t1), (n2, t2) = target(x, a), target(y, b)
        if n1 != n2 or (t1 is None) != (t2 is None):
            if self.impossible(pc):
                raise Impossible
            raise Unproven(f"calls {n1 or 'a pointer'} / {n2 or 'a pointer'}")
        if t1 is not None and not self.same(t1, t2, pc):
            self.problem("different call target")
        sig = self.sigs.get(n1)
        if sig is None and n1:
            k = KNOWN_EXT_ARITY.get(dl._sanitize_ident(n1), LIBRARY.get(n1))
            if k is not None:
                sig = Sig(0 if n1 in GIVES_NOTHING else 4 if n1 in GIVES_INT else 8, tuple(4 if q in INT_ARGS.get(n1, ()) else 8 for q in range(1, k + 1)))
        # The arguments behind the fourth are on the stack, one place higher when the return address is already there.
        if n1 not in ("__chkstk",):
            count = len(sig.params) if sig else 12
            locals_given: list[tuple[int, int]] = []
            passed: set[int] = set()
            if n1 == "memset":
                self.same_range(a, b)
            for q in range(count):
                if q < 4 and n1 in self.reads and ARGS[q] not in self.reads[n1]:
                    continue        # left over in the original, and whatever the lifted code passes has no effect
                if q < 4:
                    u, v = a.regs[ARGS[q]], b.regs[ARGS[q]]
                else:
                    ou, ov = (z3.simplify(s.regs["r_rsp"]).as_long() - BASE + 8 * q + (8 if c.op[0] == "j" else 0) for s, c in ((a, x), (b, y)))
                    if sig is None and ou not in a.units:
                        break
                    if x.op[0] != "j" and (ou >= 0 or ou in a.pushed):
                        continue        # a saved register or what lies above the frame: the original passes nothing here
                    passed |= set(range(ou, ou + 8))
                    u, v = self.load(a, z3.BitVecVal(BASE + ou, 64), 8), self.load(b, z3.BitVecVal(BASE + ov, 64), 8)
                if sig and sig.params[q] == 4:
                    u, v = z3.Extract(31, 0, u), z3.Extract(31, 0, v)
                if n1 in PURE and n1[-1] == "s":        # htons and ntohs take 16 bits
                    u, v = self.low(z3.simplify(u), 16), self.low(z3.simplify(v), 16)
                u = z3.simplify(u)
                if left_over(u):
                    continue          # the original gave no value to it, so it is no argument
                if u.size() == 64 and left_over(z3.simplify(z3.Extract(63, 32, u))):
                    u, v = z3.simplify(z3.Extract(31, 0, u)), z3.Extract(31, 0, v)
                v = z3.simplify(v)
                if on_stack(u) or on_stack(v):
                    if not (z3.is_bv_value(u) and z3.is_bv_value(v) and on_stack(u) and on_stack(v) and u.size() == 64):
                        self.problem("computed stack address passed to a call")
                        continue
                    locals_given.append((u.as_long() - BASE, v.as_long() - BASE))
                    continue
                if not self.same(u, v, pc):
                    self.problem(f"argument {q + 1} of {n1 or 'a pointer call'}")
            if n1 == "memset" and (filled := self.fill(a, b)):
                a, b = filled
                self.exact = True
                return a, b, RETURNED if x.op[0] == "j" else i + 1, RETURNED if y.op[0] == "j" else j + 1
            pure = self.exact = n1 in self.pure
            if not pure and not self.same(a.mem, b.mem, pc):
                self.problem(f"memory at the call of {n1 or 'a pointer'}")
            a, b = a.copy(), b.copy()
            first = [z3.simplify(s.regs["r_rcx"]) for s in (a, b)]
            if not pure and (locals_given or a.shared):
                self.share_locals(a, b, locals_given, passed, x.op[0] == "j" or y.op[0] == "j", pc)
            if not pure:
                a.mem = b.mem = z3.Array(f"mem!{fresh('m', 1)}", z3.BitVecSort(64), z3.BitVecSort(8))
            ret = sig.ret if sig else 8
            r = fresh("result", 64)
            for st in (a, b):
                for reg in VOLATILE:
                    st.regs[reg] = junk()
                for reg in XMMS[:6]:
                    st.regs[reg] = junk(128)
                rsp = z3.simplify(st.regs["r_rsp"]).as_long() - BASE
                for o in [o for o in st.units if o < rsp]:
                    del st.units[o]
                if ret == 8:
                    st.regs["r_rax"] = r
                elif ret == 4:
                    st.regs["r_rax"] = z3.Concat(junk(32), z3.Extract(31, 0, r))
            if ret == 1:   # the original returns 0 or 1 in eax, the lifted code only in al
                a.regs["r_rax"] = z3.Concat(junk(32), z3.BitVecVal(0, 24), z3.Extract(7, 0, r))
                b.regs["r_rax"] = z3.Concat(junk(56), z3.Extract(7, 0, r))
            if n1 in FIRST_ARG:
                a.regs["r_rax"], b.regs["r_rax"] = first
        return a, b, RETURNED if x.op[0] == "j" else i + 1, RETURNED if y.op[0] == "j" else j + 1

    def set_with(self, st: State) -> tuple[z3.BitVecRef, int, z3.BitVecRef] | None:
        """(address, length, byte) of a memset with a fixed length outside the stack."""
        p, v, n = (z3.simplify(st.regs[r]) for r in ARGS[:3])
        v = z3.simplify(z3.Extract(7, 0, v))
        return (p, n.as_long(), v) if z3.is_bv_value(n) and 0 < n.as_long() < 1 << 30 and not on_stack(p) and not has_junk(v) else None

    def same_range(self, a: State, b: State) -> None:
        """Where one side sets a few bytes more than the other, these are written one by one, so that both set the same range."""
        s, t = self.set_with(a), self.set_with(b)
        if not s or not t or not s[2].eq(t[2]):
            return
        d = z3.simplify(t[0] - s[0])
        if not z3.is_bv_value(d):
            return
        d = d.as_signed_long()
        lo, hi = max(0, d), min(s[1], d + t[1])
        if hi - lo < 16 or (d == 0 and s[1] == t[1]) or max(s[1], t[1]) - (hi - lo) > 64:
            return
        for st, (p, n, v), at in ((a, s, 0), (b, t, d)):
            for o in (*range(at, lo), *range(hi, at + n)):
                st.mem = z3.Store(st.mem, z3.simplify(s[0] + o), v)
            st.regs["r_rcx"], st.regs["r_r8"] = z3.simplify(s[0] + lo), z3.BitVecVal(hi - lo, 64)
            st.regs["r_tmp set"] = p

    def fill(self, a: State, b: State) -> tuple[State, State] | None:
        """Both sides after the same memset. What was written before stays as a write behind it, except in the range, so that a write before
        the memset on one side and behind it on the other are the same."""
        s, t = self.set_with(a), self.set_with(b)
        if not s or not t or s[1] != t[1] or not s[0].eq(t[0]) or not s[2].eq(t[2]):
            return None
        p, n, v = s
        wa, wb = self.writes(a.mem), self.writes(b.mem)
        if wa is None or wb is None or not wa[0].eq(wb[0]):
            return None
        base = z3.Array(f"mem!{fresh('m', 1)}", z3.BitVecSort(64), z3.BitVecSort(8))
        FILLED[base.decl().name()] = (wa[0], p, n, v)
        out = []
        for st, w in ((a, wa), (b, wb)):
            st, m = st.copy(), base
            for addr, x in w[1]:
                d = z3.simplify(addr - p)
                if z3.is_bv_value(d):
                    if d.as_long() >= n:
                        m = z3.Store(m, addr, x)
                else:
                    m = z3.Store(m, addr, z3.simplify(z3.If(z3.ULT(d, n), v, x)))
            st.mem = m
            first = st.regs.pop("r_tmp set", p)
            for reg in VOLATILE:
                st.regs[reg] = junk()
            for reg in XMMS[:6]:
                st.regs[reg] = junk(128)
            st.regs["r_rax"] = first
            rsp = z3.simplify(st.regs["r_rsp"]).as_long() - BASE
            for o in [o for o in st.units if o < rsp]:
                del st.units[o]
            out.append(st)
        return out[0], out[1]

    def share_locals(self, a: State, b: State, given: list[tuple[int, int]], passed: set[int], tail: bool, pc: list[z3.BoolRef]) -> None:
        """The called function may read and write the locals: they must be equal now, and get new but equal contents."""
        deltas = {v - u for u, v in given} | ({b.shared[1]} if b.shared else set())
        if len(deltas) != 1 or tail or any(u >= 0 for u, _v in given):
            raise Unproven("local buffers with another layout")
        d = deltas.pop()
        if b.shared is None:
            b.shared = a.shared = (0, 0)     # only so that a missing byte is not left-over data on one side
            b.shared = (0, d)
            first = True
        else:
            first = False
        linked = a.linked or b.linked
        saved_a, saved_b = ({o + i for o in s.pushed for i in range(8)} for s in (a, b))
        rsp = z3.simplify(a.regs["r_rsp"]).as_long() - BASE
        for o in sorted(set(a.stack) | ({x - d for x in b.stack} if not first else set())):
            if o >= 0 or o < rsp + 0x20 or o in passed or o in saved_a or o + d in saved_b:
                continue
            u = a.byte(o)
            if left_over(u):
                continue
            if self.same_local(a, b, o, d):
                linked = True
            elif o + d not in b.stack and first or not self.same(u, b.byte(o + d), pc):
                raise Unproven("contents of a local buffer")
        # A place of the lifted code that lies, seen from the shared local, where the original has the area below its frame, its saved registers
        # or its return address belongs to no local of the original. The called function cannot write there through a pointer to a local.
        own = {o for o in b.stack if o < 0 and (o - d < rsp + 0x20 or 0 <= o - d < 8 or o - d in saved_a) and not o - z3.simplify(b.regs["r_rsp"]).as_long() + BASE < 0x20}
        saved_b |= {o + q for o, n in b.units.items() if all(o + r in own for r in range(n)) for q in range(n)}
        _count[0] += 1
        for s, delta, saved in ((a, 0, saved_a), (b, d, saved_b)):
            s.stack = {o: x for o, x in s.stack.items() if o >= 0 or o in saved}
            s.units = {o: n for o, n in s.units.items() if o >= 0 or o in s.pushed or o in saved}
            s.shared = (_count[0], delta)
            s.linked = linked

    @staticmethod
    def same_local(a: State, b: State, o: int, d: int) -> bool:
        """Whether the 8 bytes around `o` are the address of the same local on both sides."""
        s = o - o % 8
        u, v = ([st.stack.get(x + i) for i in range(8)] for st, x in ((a, s), (b, s + d)))
        if any(x is None or not z3.is_bv_value(z3.simplify(x)) for x in u + v):
            return False
        u, v = (z3.simplify(glue(x)) for x in (u, v))
        return on_stack(u) and u.as_long() < BASE and v.as_long() == u.as_long() + d

    def check_return(self, a: State, b: State, pc: list[z3.BoolRef]) -> None:
        try:
            self.unless_impossible(pc, lambda: self.compare_return(a, b, pc))
        except Impossible:
            pass

    def unless_impossible(self, pc: list[z3.BoolRef], compare: Callable):
        """What `compare` gives. Differences on a way that no input takes are none: then `Impossible` is raised."""
        if self.two_reads(pc) and self.impossible(pc):
            raise Impossible
        notes, self.notes = self.notes, []
        try:
            out, stop = compare(), None
        except Unproven as e:
            if time.time() > self.deadline or isinstance(e, SharedEarly):
                raise
            out, stop = None, e
        finally:
            found, self.notes = self.notes, notes
        if (found or stop) and self.impossible(pc):
            raise Impossible
        for text in found:
            self.problem(text)
        if stop:
            raise stop
        return out

    def two_reads(self, pc: list[z3.BoolRef]) -> bool:
        """Whether the conditions read one address behind different writes: often the same test, decided differently on the two sides."""
        seen: dict[tuple, int] = {}
        for c in pc:
            for x in parts_of(c, 4000):
                if z3.is_select(x) and z3.is_store(x.arg(0)) and seen.setdefault((x.arg(1).get_id(), self.written(x.arg(0))), x.arg(0).get_id()) != x.arg(0).get_id():
                    return True
        return False

    def written(self, mem: z3.ExprRef) -> tuple[int, ...]:
        """The addresses that were written, latest first, and the memory before: equal for the same writes with values in two forms."""
        key = mem.get_id()
        if key not in self.write_lists:
            out, m = [], mem
            while z3.is_store(m):
                out.append(m.arg(1).get_id())
                m = m.arg(0)
            self.write_lists[key] = (mem, (*out, m.get_id()))
        return self.write_lists[key][1]

    def compare_return(self, a: State, b: State, pc: list[z3.BoolRef]) -> None:
        if any(not z3.is_bv_value(r) or r.as_long() != BASE for r in (z3.simplify(s.regs["r_rsp"]) for s in (a, b))):
            self.problem("stack pointer at the return")
        if self.own.ret:
            u, v = a.regs["r_rax"], b.regs["r_rax"]
            if self.own.ret == 1:
                u, v = z3.Extract(31, 0, u), z3.ZeroExt(24, z3.Extract(7, 0, v))
            elif self.own.ret == 4 or left_over(z3.simplify(z3.Extract(63, 32, u))):   # a left-over upper half is no part of the result
                u, v = z3.Extract(31, 0, u), z3.Extract(31, 0, v)
            # Only the bits that the original gives a value to: a bool may be set in al alone, with old bits above it.
            for w in (8, 16):
                if self.own.ret != 1 and u.size() > w and left_over(z3.simplify(z3.Extract(31, w, u))) and not left_over(self.low(z3.simplify(u), w)):
                    u, v = z3.simplify(z3.Extract(w - 1, 0, u)), z3.Extract(w - 1, 0, v)
            # Where the original leaves only old bits in eax it returns nothing.
            if on_stack(z3.simplify(u)) or not (left_over(self.low(z3.simplify(u), min(32, u.size()))) or self.same(u, v, pc)):
                self.problem("result")
        if not self.same(a.mem, b.mem, pc):
            self.problem("memory at the return")

    # ------------------------------------------------------------ what is equal at a meeting point

    def fingerprint(self, e: z3.ExprRef) -> tuple:
        """The value for three sets of random numbers. Values that differ in all of them are hardly equal."""
        k = e.get_id()
        if k not in self.prints:
            r = self.real(e)
            got = []
            for n in range(3):
                at = []
                for x in leaves(r):
                    if z3.is_const(x) and x.decl().kind() == z3.Z3_OP_UNINTERPRETED:
                        rnd = random.Random(f"{x.decl().name()} {n}")
                        if z3.is_array(x):
                            i = z3.BitVec("i", 64)
                            at.append((x, z3.Lambda([i], z3.Extract(63, 56, (i + rnd.getrandbits(60)) * 0x9E3779B97F4A7C15))))
                        elif z3.is_bv(x):
                            at.append((x, z3.BitVecVal(rnd.getrandbits(x.size()), x.size())))
                v = z3.simplify(z3.substitute(r, *at)) if at else r
                got.append(v.as_long() if z3.is_bv_value(v) else None)
            self.prints[k] = (e, tuple(got))
        return self.prints[k][1]

    def may_equal(self, u: z3.ExprRef, v: z3.ExprRef) -> bool:
        return any(x is None or y is None or x == y for x, y in zip(self.fingerprint(u), self.fingerprint(v)))

    def places(self, st: State) -> dict[tuple, z3.BitVecRef]:
        if id(st) in self.seen:
            return self.seen[id(st)]
        out: dict[tuple, z3.BitVecRef] = {("r", r): z3.simplify(st.regs[r]) for r in GPRS}
        out |= {("x", r): z3.simplify(st.regs[r]) for r in XMMS}
        for o, n in st.units.items():
            if n in (4, 8, 16):
                out["s", o, n] = z3.simplify(glue([st.stack[o + i] for i in range(n)]))
        return out

    def facts(self, a: State, b: State, pc: list[z3.BoolRef], old: set | None) -> set:
        """Equalities between places of both sides, and places with a constant. With `old`, only which of those still hold."""
        pa, pb = self.places(a), self.places(b)
        if old is None:
            out = self.first_facts(pa, pb, pc)
            joined = {f[2]: f[1] for f in out if f[0] == "eq" and f[3] in (64, 128) and pa[f[1]].size() == f[3]}
            for k, ps in (("ka", pa), ("kb", pb)):
                for p, v in ps.items():
                    if k == "kb" and p in joined and ("ka", joined[p]) in {(f[0], f[1]) for f in out if f[0] == "ka"}:
                        v = pa[joined[p]]       # equal here, so one way to write it is enough
                    if size_of(v, KEEP) <= KEEP or v.get_id() in self.untouched:       # what the loop leaves alone stays, however large it is
                        self.kept[v.get_id()] = v
                        out.add((k, p, v.get_id(), v.size()))
            return out
        if old is not None:
            out = set()
            for f in old:
                k, p, q, w = f
                u = pa.get(p) if k not in ("cb", "ka", "kb") else None
                v = pb.get(q) if k not in ("ca", "ka", "kb") else None
                if k in ("ka", "kb"):
                    x = (pa if k == "ka" else pb).get(p)
                    ok = x is not None and x.size() == w and (x.eq(self.kept[q]) or (left_over(x) and left_over(self.kept[q])) or self.same(x, self.kept[q], pc))
                elif k == "ca":
                    ok = u is not None and self.same(self.low(u, w), z3.BitVecVal(q, w), pc)
                elif k == "cb":
                    ok = v is not None and self.same(self.low(v, w), z3.BitVecVal(p, w), pc)
                elif k in ("ja", "jb"):
                    x = u if k == "ja" else v
                    ok = x is not None and left_over(z3.simplify(z3.Extract(63, 32, x)))
                elif k in ("za", "zb"):
                    x = u if k == "za" else v
                    ok = x is not None and self.same(z3.Extract(63, 32, x), z3.BitVecVal(0, 32), pc)
                else:
                    ok = u is not None and v is not None and self.same(self.low(u, w), self.low(v, w), pc)
                if ok:
                    out.add(f)
                elif w == 32 and k in ("eq", "ca", "cb"):       # a flag may be set in the lowest byte alone
                    u, v = (z3.BitVecVal(z, 32) if isinstance(z, int) else self.low(x, 32) if x is not None else None for z, x in ((p, u), (q, v)))
                    if u is not None and v is not None and self.low_byte(u, v, pc):
                        out.add((k, p & 255 if k == "cb" else p, q & 255 if k == "ca" else q, 8))
            return out
        raise AssertionError

    def low_byte(self, u: z3.BitVecRef, v: z3.BitVecRef, pc: list[z3.BoolRef]) -> bool:
        u, v = z3.simplify(self.low(u, 8)), z3.simplify(self.low(v, 8))
        return not has_junk(u) and not has_junk(v) and self.same(u, v, pc)

    def first_facts(self, pa: dict[tuple, z3.BitVecRef], pb: dict[tuple, z3.BitVecRef], pc: list[z3.BoolRef]) -> set:
        out = set()
        by: dict[tuple[int, int], list[tuple]] = {}
        alive = []      # Z3 gives the number of a deleted expression to a new one, so all compared ones must stay
        for k, ps in (("ca", pa), ("cb", pb)):
            for p, v in ps.items():
                if on_stack(v) and not z3.is_bv_value(v):
                    raise Unproven("computed stack address kept in a register")
                if has_junk(v) and v.num_args() == 0:
                    continue
                for w in {64: (64, 32), 32: (32,), 128: (128,)}[v.size()]:
                    lv = z3.simplify(self.low(v, w))
                    alive.append(lv)
                    if z3.is_bv_value(lv):
                        out.add((k, p, lv.as_long(), w) if k == "ca" else (k, lv.as_long(), p, w))
                    if k == "ca":
                        by.setdefault((lv.get_id(), w), []).append(p)
                    else:
                        out |= {("eq", q, p, w) for q in by.get((lv.get_id(), w), ())}
                if v.size() == 64 and not left_over(v) and left_over(z3.simplify(z3.Extract(63, 32, v))):
                    out.add(("ja", p, None, 64) if k == "ca" else ("jb", None, p, 64))
                if v.size() == 64 and self.same(z3.Extract(63, 32, v), z3.BitVecVal(0, 32), pc):
                    out.add(("za", p, None, 64) if k == "ca" else ("zb", None, p, 64))
        # Values that are equal but written differently: try those that have no partner yet. A constant is no partner:
        # at the next arrival it may be another value, and then only the equality is left.
        half = [[(p, v) for p, v in ps.items() if p[0] == "r" and has_junk(self.low(v, 32)) and not has_junk(z3.simplify(self.low(v, 8)))] for ps in (pa, pb)]
        for p, u in half[0] or [(p, v) for p, v in pa.items() if p[0] == "r" and half[1] and not has_junk(self.low(v, 32))]:
            for q, v in half[1] or [(q, v) for q, v in pb.items() if q[0] == "r" and not has_junk(self.low(v, 32))]:
                if self.low_byte(u, v, pc):
                    out.add(("eq", p, q, 8))
        ma, mb = {(f[1], f[3]) for f in out if f[0] == "eq"}, {(f[2], f[3]) for f in out if f[0] == "eq"}
        for p, u in pa.items():
            for q, v in pb.items():
                for w in {64: (64, 32), 32: (32,), 128: (128,)}[u.size()]:
                    if w <= v.size() and v.size() != 128 and (p, w) not in ma and (q, w) not in mb:
                        lu, lv = self.low(u, w), self.low(v, w)
                        if has_junk(lu) or has_junk(lv):        # a lost value in it: only the conditions can make both equal
                            if p != q or has_old(lu) or has_old(lv) or lu.num_args() + lv.num_args() == 0 or size_of(lu, 60) + size_of(lv, 60) > 100:
                                continue
                        if p != q and not self.may_equal(lu, lv):
                            continue
                        self.guessing = p != q
                        try:
                            if self.same(lu, lv, pc):
                                out.add(("eq", p, q, w))
                        finally:
                            self.guessing = False
        return out

    @staticmethod
    def low(v: z3.BitVecRef, w: int) -> z3.BitVecRef:
        return v if v.size() == w else z3.simplify(z3.Extract(w - 1, 0, v)) if v.size() > w else z3.ZeroExt(w - v.size(), v)

    def restart(self, a: State, b: State, facts: set, bad: frozenset[int], before: State | None = None) -> tuple[State, State]:
        """Both sides with new symbols that keep only the facts."""
        junk = lost                 # a value without a fact is not known any more, which is not the same as left over
        gone = {o for o in bad if not left_over(a.byte(o)) or (before is not None and not left_over(before.byte(o)))}
        a, b = a.copy(), b.copy()
        parent: dict[tuple, tuple] = {}

        def root(x: tuple) -> tuple:
            while parent.setdefault(x, x) != x:
                x = parent[x]
            return x
        const: dict[tuple, int] = {}
        zero: set[tuple] = set()
        old_half = {(k[1], p if k == "ja" else q) for k, p, q, _w in facts if k in ("ja", "jb")}
        for k, p, q, w in facts:
            if k == "eq":
                parent[root(("a", p, w))] = root(("b", q, w))
        for k, p, q, w in facts:
            if k == "ca":
                const["a", p, w] = q
            elif k == "cb":
                const["b", q, w] = p
            elif k in ("za", "zb"):
                zero.add(("a", p) if k == "za" else ("b", q))
        syms: dict[tuple, z3.BitVecRef] = {}
        risky = {root((side, p, w)) for side, st in (("a", a), ("b", b)) if a.linked for p, v in self.places(st).items() if maybe_local(v)
                 for w in (32, 64, 128) if (side, p, w) in parent}
        kept: dict[tuple, z3.BitVecRef] = {}
        for k, p, q, w in facts:
            if k in ("ka", "kb"):
                kept[k[1], p] = self.kept[q]
                for size in (w, 32) if w == 64 else (w,):
                    if (k[1], p, size) in parent and not has_junk(self.kept[q]):
                        syms.setdefault(root((k[1], p, size)), self.low(self.kept[q], size))

        def value(side: str, p: tuple, size: int) -> z3.BitVecRef:
            def part(w: int) -> z3.BitVecRef | None:
                if (side, p, w) in const:
                    return z3.BitVecVal(const[side, p, w], w)
                if (side, p, w) in parent:
                    r = root((side, p, w))
                    if r not in syms:
                        syms[r] = fresh("same*" if r in risky else "same", w)
                    return syms[r]
                return None
            def byte() -> z3.BitVecRef | None:
                """Only the lowest byte is known: from the place itself or from one that is equal to it in that byte."""
                if (side, p, 8) in const:
                    return z3.BitVecVal(const[side, p, 8], 8)
                if (side, p, 8) not in parent:
                    return None
                r = root((side, p, 8))
                if r not in syms:
                    group = [x for x in list(parent) if x[2] == 8 and root(x) == r]
                    known = next((const[s, x, w] for s, x, _w in group for w in (8, 32) if (s, x, w) in const), None)
                    if known is not None:
                        return z3.BitVecVal(known & 255, 8)
                    whole = next((syms[root((s, x, 32))] for s, x, _w in group if (s, x, 32) in parent and root((s, x, 32)) in syms), None)
                    more = next((kept[s, x] for s, x, _w in group if (s, x) in kept), None)
                    syms[r] = self.low(whole, 8) if whole is not None else self.low(more, 8) if more is not None and not has_junk(self.low(more, 8)) else fresh("same", 8)
                return syms[r]
            full = part(size)
            if size == 32 and full is None and (b8 := byte()) is not None:
                return z3.simplify(z3.Concat(junk(24), b8))
            if size != 64:
                return full if full is not None else junk(size)
            lo = part(32)
            if lo is None and full is None and (b8 := byte()) is not None:
                lo = z3.Concat(junk(24), b8)
            hi = z3.BitVecVal(0, 32) if (side, p) in zero else None
            if full is not None and lo is None and hi is None:
                return full
            if lo is None:
                lo = z3.Extract(31, 0, full) if full is not None else junk(32)
            if hi is None:
                hi = z3.Extract(63, 32, full) if full is not None else fresh("junk", 32) if (side, p) in old_half else junk(32)
            return z3.simplify(z3.Concat(hi, lo))
        for side, st in (("a", a), ("b", b)):
            for p, v in self.places(st).items():
                nv = kept[side, p] if (side, p) in kept else value(side, p, v.size())
                if p[0] in "rx":
                    st.regs[p[1]] = nv
                else:
                    st.stack.update({p[1] + i: z3.simplify(z3.Extract(8 * i + 7, 8 * i, nv)) for i in range(p[2])})
            keep = {o + i for o, n in st.units.items() for i in range(n) if n in (4, 8, 16)}
            st.gone |= {o for o, x in st.stack.items() if o not in keep and not left_over(x)}
            for o in [o for o in st.stack if o not in keep]:
                del st.stack[o]
            st.units = {o: n for o, n in st.units.items() if n in (4, 8, 16)}
            st.flags = {k: junk(1) == 1 for k in FLAGS}
        a.mem = b.mem = z3.Array(f"mem!{fresh('m', 1)}", z3.BitVecSort(64), z3.BitVecSort(8))
        if a.shared:
            _count[0] += 1
            a.shared, b.shared = (_count[0], 0), (_count[0], b.shared[1])
            # Bytes that may differ are left-over data, on both sides.
            for o in bad:
                for s, x in ((a, o), (b, o + b.shared[1])):
                    if x not in s.stack:
                        s.stack[x] = lost(8) if o in gone else fresh("junk", 8)
        return a, b

    def different_locals(self, a: State, b: State, pc: list[z3.BoolRef]) -> frozenset[int]:
        """Offsets of shared locals that are not known to be equal on both sides."""
        if (a.shared is None) != (b.shared is None):
            raise Unproven("local buffers with another layout")
        if a.shared is None:
            return frozenset()
        d = b.shared[1]
        links = {o for o in a.stack if o < 0 and o + d in b.stack and self.same_local(a, b, o, d)}
        if links or a.linked or b.linked:
            a.linked = b.linked = True
        return frozenset(o for o in set(a.stack) | {x - d for x in b.stack} if o < 0 and o not in links and not self.same(a.byte(o), b.byte(o + d), pc))

    def entry(self) -> tuple[State, State]:
        mem = z3.Array("mem", z3.BitVecSort(64), z3.BitVecSort(8))
        out = []
        params = [z3.BitVec(f"a{i + 1}", 64) for i in range(len(self.own.params))]
        for _side in range(2):
            st = State({r: junk() for r in GPRS} | {x: junk(128) for x in XMMS}, mem, {}, {}, {k: junk(1) == 1 for k in FLAGS})
            st.regs["r_rsp"] = z3.BitVecVal(BASE, 64)
            for i, (p, n) in enumerate(zip(params, self.own.params)):
                v = p if n == 8 else z3.Concat(junk(32), z3.Extract(31, 0, p))
                if i < 4:
                    st.regs[ARGS[i]] = v
                else:
                    self.store(st, z3.BitVecVal(BASE + 8 + 8 * i, 64), v, 8)
            out.append(st)
        return out[0], out[1]

    def prove(self) -> None:
        """Up to four attempts when there are loops. The first stops only at loops without a call, the next at every loop start.
        Then both again: going round every loop once first and also looking for sums and multiples. The first one that works counts."""
        budget, notes = self.deadline - time.time(), self.notes
        whole = self.heads
        few = tuple(loop_heads(c, self.pure | PURE | {"memset"}) for c in self.code)
        if not (whole[0] and whole[1]):
            return self.attempt()
        own: list[str] = []
        stop: Unproven | None = None
        ways = [(h, peel) for peel in (False, True) for h in ((few, whole) if few != whole else (whole,))]
        budget /= len(ways) if SHARE else 1
        for k, (self.heads, self.peel) in enumerate(ways):
            self.deadline, self.seen = time.time() + budget, {}
            if notes is not None:
                self.notes = []
            try:
                self.attempt()
                if not self.notes:
                    self.notes = notes
                    return None
            except Unproven as e:
                stop = stop or e
            except (z3.Z3Exception, KeyError, RecursionError, ctypes.ArgumentError):
                if k == 0 and len(ways) == 1:
                    raise
            own += [x for x in self.notes or [] if k == 0]
        self.notes = notes
        if notes is not None:
            notes += [x for x in own if x not in notes]
        if stop is not None:
            raise stop
        if not own:
            raise Unproven("no attempt came to the end")
        return None

    def attempt(self) -> None:
        self.peeled: list[tuple] = []
        self.rounds: dict[int, tuple[State, tuple, dict[str, z3.BitVecRef]]] = {}      # states that go round a loop once, by their number
        self.firsts: dict[tuple, dict[str, z3.BitVecRef]] = {}      # values at the first arrival at a loop
        try:
            self.walk(None)
        except SharedEarly as e:
            try:
                self.walk(e.args[0])
            except SharedEarly:
                raise Unproven("local buffers with another layout") from None

    def walk(self, distance: int | None) -> None:
        a, b = self.entry()
        self.shapes: dict[tuple, list[frozenset]] = {}
        if distance is not None:
            # Bytes that were never written are taken as equal: the original gives no meaning to them.
            a.shared, b.shared = (0, 0), (0, distance)
        known: dict[tuple, tuple[set, State, State, frozenset[int]]] = {}
        # A place both sides reach: (index, index, state, state, conditions). The states of loop starts come from `known`.
        work: list[tuple[int, int, State, State, list[z3.BoolRef]]] = [(0, 0, a, b, [])]
        while work:
            i, j, a, b, pc0 = work.pop()
            self.came_from = self.rounds[id(a)][1:] if id(a) in self.rounds else (None, {})
            for pc1, kind, i2, s1 in self.run(0, i, a, pc0):
                pairs = [(pc, kind, i2, s1, kind2, j2, s2, 0) for pc, kind2, j2, s2 in self.run(1, j, b, pc1)]
                while pairs:
                    pc, kind, i2, s1, kind2, j2, s2, ahead = pairs.pop()
                    if kind != kind2:
                        if self.impossible(pc):
                            continue
                        if ahead == AHEAD or "loop" not in (kind, kind2) or len(pairs) > 160:
                            raise Unproven(f"{kind} against {kind2}")
                        # One side is at the start of a loop and the other is behind it: let the loop side go on for a few rounds.
                        if kind == "loop":
                            pairs += [(pc2, k3, i3, s3, kind2, j2, s2, ahead + 1) for pc2, k3, i3, s3 in self.run(0, i2, s1, pc)]
                        else:
                            pairs += [(pc2, kind, i2, s1, k3, j3, s3, ahead + 1) for pc2, k3, j3, s3 in self.run(1, j2, s2, pc)]
                        continue
                    if kind == "ret":
                        self.check_return(s1, s2, pc)
                    elif kind == "call":
                        try:
                            t1, t2, i3, j3 = self.unless_impossible(pc, lambda i2=i2, s1=s1, j2=j2, s2=s2, pc=pc: self.check_call(i2, s1, j2, s2, pc))
                        except Impossible:
                            continue
                        if len(work) > 200:
                            raise Unproven("too many paths")
                        if self.exact:
                            work.append((i3, j3, t1, t2, pc))   # the memory was not compared, so go on with what it is
                        else:
                            self.meet(("c", i3, j3), i3, j3, t1, t2, pc, known, work)
                    elif kind == "loop":
                        if not self.same(s1.mem, s2.mem, pc):
                            if self.impossible(pc):
                                continue
                            self.problem("memory at a loop")
                        self.meet(("l", i2, j2), i2, j2, s1, s2, pc, known, work)

    def meet(self, key: tuple, i: int, j: int, a: State, b: State, pc: list[z3.BoolRef], known: dict, work: list) -> None:
        for st, code in ((a, 0), (b, 1)):
            if not z3.is_bv_value(z3.simplify(st.regs["r_rsp"])):
                raise Unproven("stack pointer")
        if self.peel and self.came_from[0] == key:
            self.firsts[key] = self.came_from[1]        # this arrival went round once: compare with where that round began
        elif self.peel and not any(k[:3] == key for k in known) and self.peeled.count(key) < 4 and not (key in self.peeled and self.moved(key, a, b)):
            # Every way into the loop goes round once. A second way in is no second round, and would show no place that moves.
            self.peeled.append(key)
            self.firsts.setdefault(key, self.place_values(a, b))
            self.rounds[id(a)] = (a, key, self.place_values(a, b))
            work.append((i, j, a, b, pc))
            return
        # Where a register or a slot holds the address of a local on one way and something else on another, the ways stay apart (at most four).
        shape = frozenset((k, p, v.as_long()) for k, st in enumerate((a, b)) for p, v in self.places(st).items() if v.size() == 64 and z3.is_bv_value(v) and on_stack(v))
        shapes = self.shapes.setdefault(key, [])
        if shape not in shapes and len(shapes) < 4:
            shapes.append(shape)
        key = (*key, shapes.index(shape) if shape in shapes else 0)
        old = known.get(key)
        self.seen = {}
        self.seen = {id(a): self.places(a), id(b): self.places(b)}
        bad = self.different_locals(a, b, pc)
        if old is None:
            was = self.firsts.get(key[:3], {}) if self.peel else {}
            self.untouched = {v.get_id() for n, v in self.place_values(a, b).items() if n in was and was[n].eq(v) and not has_junk(v)}
            f = self.facts(a, b, pc, None)
            # (condition, the same about places instead of values)
            pairs = self.place_pairs(a, b)
            conds = [(c, self.about_places(c, pairs)) for c in pc if size_of(c, KEEP) <= KEEP][-40:] + [(None, r) for r in [*self.relations(a, b, pc), *self.steps(key[:3], a, b, pairs)]]
        else:
            if (a.shared is None) != (old[1].shared is None) or (b.shared and b.shared[1] != old[2].shared[1]):
                raise SharedEarly(b.shared[1]) if b.shared and not old[2].shared else Unproven("local buffers with another layout")
            f = self.facts(a, b, pc, old[0])
            bad |= old[3]
            # The symbols in the conditions stand for the same values at every arrival, so what holds at all of them stays known.
            # Others may still hold for the new values of the places, such as "the counter is not 0".
            conds, now = [], self.place_values(a, b)
            for c, shape in old[4]:
                c = c if c is not None and any(c.eq(d) for d in pc) else None
                if shape is not None:
                    q = self.at_places(shape, now) if all(x.decl().name() in now for x in leaves(shape) if x.decl().name().startswith("place ")) else z3.BoolVal(False)
                    guess = shape.get_id() in self.guesses
                    if (guess or is_relation(shape)) and not z3.is_true(q) and (guess or not self.relevant(pc, [q])) and not self.may_equal(self.at_places(shape.arg(0), now), self.at_places(shape.arg(1), now)):
                        shape = None
                    elif not (z3.is_true(q) or any(q.eq(d) for d in pc) or (not z3.is_false(q) and not has_old(q) and self.unsat(*self.relevant(pc, [q]), z3.Not(q), ms=PATH_MS))):
                        shape = None
                conds.append((c, shape))
            # Bytes with a value here that were taken as never written at the arrivals before.
            real = [st.gone | {o for o, x in st.stack.items() if not left_over(x)} - {o + q for o, n in was.units.items() for q in range(n)} for st, was in ((a, old[1]), (b, old[2]))]
            if f == old[0] and bad == old[3] and real[0] <= old[1].gone and real[1] <= old[2].gone and all((c is None) == (d is None) and (s is None) == (r is None) for (c, s), (d, r) in zip(conds, old[4])):
                return
        # Places that this arrival does not have are gone on both ways.
        na, nb = self.restart(a, b, f, bad, old[1] if old else None)
        if old is not None:
            for new, was, had in ((na, old[1], real[0]), (nb, old[2], real[1])):
                new.gone |= was.gone | had | {o + q for o, n in new.units.items() if was.units.get(o) != n for q in range(n)}
                for o in [o for o in new.units if was.units.get(o) != new.units[o]]:
                    for q in range(new.units.pop(o)):
                        new.stack.pop(o + q, None)
        self.seen = {}
        self.write_relations(na, nb, [s for _c, s in conds if s is not None and (is_relation(s) or s.get_id() in self.guesses)])
        known[key] = (f, na, nb, bad, conds)
        self.seen = {}
        now = self.place_values(na, nb)
        work.append((i, j, na, nb, [q for c, s in conds for q in ([c] if c is not None else []) + ([self.at_places(s, now)] if s is not None else [])]))

    def moved(self, key: tuple, a: State, b: State) -> bool:
        """Whether a place differs by a fixed number from the first arrival."""
        was = self.firsts.get(key, {})
        return any(n in was and was[n].size() == v.size() and not on_stack(v) and z3.is_bv_value(d := z3.simplify(v - was[n])) and d.as_long() for n, v in self.place_values(a, b).items())

    @staticmethod
    def at_places(shape: z3.BoolRef, now: dict[str, z3.BitVecRef]) -> z3.BoolRef:
        return z3.simplify(z3.substitute(shape, *((z3.BitVec(n, v.size()), v) for n, v in now.items())))

    def place_values(self, a: State, b: State) -> dict[str, z3.BitVecRef]:
        return {f"place {side} {p}": v for side, st in (("a", a), ("b", b)) for p, v in self.places(st).items() if p[0] != "x"}

    def about_places(self, c: z3.BoolRef, pairs: list[tuple[z3.ExprRef, z3.ExprRef]]) -> z3.BoolRef | None:
        """The condition with places instead of their values. None when it is about something else too."""
        inside = {x.get_id() for x in parts_of(c)}
        pairs = [q for q in pairs if q[0].get_id() in inside]
        got = z3.substitute(c, *pairs) if pairs else c
        return got if pairs and all(z3.is_bv_value(x) or x.decl().name().startswith("place ") for x in leaves(got) if z3.is_bv(x) or z3.is_array(x)) else None

    def relations(self, a: State, b: State, pc: list[z3.BoolRef]) -> list[z3.BoolRef]:
        """How places follow from other places, as `place == expression of places`: the smaller of two, 8 times a counter, one byte replaced.
        Where several places hold a value now, each of them is tried, because later they may differ."""
        holders: dict[int, tuple[z3.BitVecRef, list[tuple[str, z3.BitVecRef]]]] = {}
        values = {n: z3.simplify(v) for n, v in self.place_values(a, b).items()}

        def holds(u: z3.BitVecRef, n: str, x: z3.BitVecRef) -> None:
            if not z3.is_bv_value(u) and not has_old(u):
                holders.setdefault(u.get_id(), (u, []))[1].append((n, x))
        for n, v in values.items():
            if on_stack(v):
                continue
            x = z3.BitVec(n, v.size())
            holds(v, n, x)
            if v.size() == 64:
                holds(self.low(v, 32), n, z3.Extract(31, 0, x))
            if v.decl().kind() == z3.Z3_OP_CONCAT:      # Z3 takes values apart, in bytes from memory or in halves
                end = v.size()
                for c in v.children():
                    end -= c.size()
                    holds(c, n, z3.Extract(end + c.size() - 1, end, x))
        out, seen = [], set()
        for n, v in values.items():
            if not v.num_args() or (n[6], v.get_id()) in seen or on_stack(v) or not 2 <= size_of(v, 400) <= 400:
                continue
            seen.add((n[6], v.get_id()))
            inside = {x.get_id() for x in parts_of(v)}
            # Places of the same side first: there the relation follows from the code of that side alone.
            use = {k: (u, [(m, x) for m, x in sorted(xs, key=lambda q: q[0][6] != n[6]) if m != n]) for k, (u, xs) in holders.items() if k in inside and k != v.get_id()}
            use = {k: q for k, q in use.items() if q[1]}
            # One place for a value and for its halves, or the guess is about two places that may part later.
            others = dict.fromkeys(m for _u, xs in use.values() for m, _x in xs[1:4])
            for chosen in (None, *list(others)[:6]):
                body = self.about_places(v, [(u, next((x for m, x in xs if m == chosen), xs[0][1])) for u, xs in use.values()])
                if body is not None and size_of(body, 40) <= 40 and not any(body.eq(o.arg(1)) for o in out):
                    out.append(z3.BitVec(n, v.size()) == body)
        return out[:36] + self.distances(values, holders) + (self.zero_marks(values, pc) + self.sums(values) if self.peel else [])

    def distances(self, values: dict[str, z3.BitVecRef], holders: dict[int, tuple[z3.BitVecRef, list[tuple[str, z3.BitVecRef]]]]) -> list[z3.BoolRef]:
        """`place == other place + rest` where the rest is a number or follows from places. Z3 merges sums, so the value of the
        other place is no part of the sum any more, and `relations` does not see it."""
        out: list[z3.BoolRef] = []
        pairs = [(u, xs[0][1]) for u, xs in holders.values()]
        wide = [(n, v) for n, v in values.items() if v.size() == 64 and v.num_args() and not on_stack(v) and not has_old(v) and size_of(v, 400) <= 400]
        for n, v in wide:
            if not z3.is_app_of(v, z3.Z3_OP_BADD):
                continue
            found = 0
            for m, u in sorted(wide, key=lambda q: q[0][6] != n[6]):
                if m == n or u.eq(v) or found == 2:
                    continue
                d = z3.simplify(v - u)
                if size_of(d, 400) >= size_of(v, 400):
                    continue
                rest = d if z3.is_bv_value(d) else self.about_places(d, pairs)
                if rest is not None and size_of(rest, 40) <= 40:
                    g = z3.BitVec(n, 64) == z3.BitVec(m, 64) + rest
                    self.guesses[g.get_id()] = g
                    out.append(g)
                    found += 1
        return out[:12]

    def zero_marks(self, values: dict[str, z3.BitVecRef], pc: list[z3.BoolRef]) -> list[z3.BoolRef]:
        """Guesses for a place with one of two numbers in it: it says whether another place of the same side is 0. Checked at every arrival."""
        out: list[z3.BoolRef] = []
        for n, v in values.items():
            bits = [x for x in (v.children() if z3.is_app_of(v, z3.Z3_OP_CONCAT) else [v]) if not z3.is_bv_value(x)]
            if len(bits) != 1 or not z3.is_app_of(bits[0], z3.Z3_OP_ITE) or not all(z3.is_bv_value(x) for x in bits[0].children()[1:]) or has_junk(v):
                continue
            c = bits[0].arg(0)
            yes, no = (z3.simplify(z3.substitute(v, (bits[0], x))) for x in bits[0].children()[1:])
            for m, y in values.items():
                if m == n or m[6] != n[6] or y.size() not in (32, 64) or not y.num_args() or on_stack(y) or has_junk(y):
                    continue
                for p, q in ((yes, no), (no, yes)):
                    if self.unsat(*map(self.flat, self.relevant(pc, [v, y])), self.flat(c) != self.flat((y == 0) if p is yes else (y != 0)), ms=PATH_MS):
                        g = z3.BitVec(n, v.size()) == z3.If(z3.BitVec(m, y.size()) == 0, p, q)
                        self.guesses[g.get_id()] = g
                        out.append(g)
                        break
        return out[:12]

    def steps(self, key: tuple, a: State, b: State, pairs: list[tuple[z3.ExprRef, z3.ExprRef]]) -> list[z3.BoolRef]:
        """Guesses for places that change by a fixed amount in every round: all of them follow from one, `x == x0 + k * (y - y0)`.
        A counter that goes up on one side may be a pointer or go down on the other. All are checked at every arrival."""
        was, moving = self.firsts.get(key, {}), []
        for n, v in self.place_values(a, b).items():
            if n not in was or was[n].size() != v.size() or v.size() not in (32, 64) or on_stack(v):
                continue
            for w in (64, 32) if v.size() == 64 else (32,):
                old, new = self.low(was[n], w), self.low(z3.simplify(v), w)
                d = z3.simplify(new - old)
                if z3.is_bv_value(d) and d.as_long():
                    x = z3.BitVec(n, v.size())
                    start = old if z3.is_bv_value(old) else self.about_places(old, pairs)
                    moving.append((n, w, d.as_signed_long(), x if w == v.size() else z3.Extract(w - 1, 0, x), old if start is None else start))
                    break
        out: list[z3.BoolRef] = []
        for w in (64, 32):
            here = [(n, d, x if x.size() == w else z3.Extract(31, 0, x), s if s.size() == w else z3.Extract(31, 0, s)) for n, v, d, x, s in moving if v >= w]
            bases = sorted((q for q in here if q[0][6] == "a"), key=lambda q: (abs(q[1]), not z3.is_bv_value(q[3])))[:2]
            for base in bases:
                for n, d, x, s in here:
                    if n == base[0] or d % base[1] or (w == 32 and any(m[0] == n and m[1] == 64 for m in moving) and any(m[0] == base[0] and m[1] == 64 for m in moving)):
                        continue
                    g = x == s + z3.BitVecVal(d // base[1], w) * (base[2] - base[3])
                    self.guesses[g.get_id()] = g
                    out.append(g)
        return out[:40] + self.limits(moving)

    def limits(self, moving: list[tuple[str, int, int, z3.BitVecRef, z3.BitVecRef]]) -> list[z3.BoolRef]:
        """Guesses for a place that moves by a fixed step: its lowest bits stay those of the start (steps of 16 keep four bits), and it
        does not pass the number it is compared with. Without them two counters with other steps could part. Checked at every arrival."""
        out: list[z3.BoolRef] = []
        for n, w, d, x, start in moving:
            if w != x.size():
                continue
            low = min(6, (d & -d).bit_length() - 1)
            out += [z3.Extract(k - 1, 0, x) == z3.Extract(k - 1, 0, start) for k in range(1, low + 1)]
            code, step = self.code[n[6] == "b"], z3.BitVecVal(abs(d), w)
            if d < 0:                   # counts down to 0
                out += [z3.And(z3.ULE(x, start), z3.UGE(x, least)) for least in (step, step - 1) if d < -1 or least is step]
            elif not z3.is_bv_value(start) or start.as_signed_long() < 0:      # counts up to 0 from below
                out.append(z3.And(z3.UGE(x, start), z3.ULE(x, z3.BitVecVal(-d, w))))
            if d > 0 and (here := re.fullmatch(r"place \w \('r', '(\w+)'\)", n)):       # the register that it is compared with
                for c in code:
                    regs = [dl.REG_MAP[q][0] for q in c.parts if q in dl.REG_MAP and dl.REG_MAP[q][1] == w] if c.op == "cmp" else []
                    if len(regs) == 2 and here[1] in regs and regs[0] != regs[1]:
                        end = z3.BitVec(f"{n[:8]}('r', '{regs[regs[0] == here[1]]}')", w)
                        out.append(z3.And(z3.ULE(start, x), z3.ULE(x, end - step), z3.UGE(end, step)))
            if not z3.is_bv_value(start):
                continue
            first = start.as_signed_long()
            ends = {int(c.parts[1], 0) for c in code if c.op == "cmp" and re.fullmatch(r"-?0x[0-9a-f]+", c.parts[1])} | {0}
            for end in sorted((e for e in ends if (e - first) * d > 0 and (e - first) % d == 0), key=lambda e: abs(e - first))[:4]:
                a, b = sorted((first, end - d))
                out.append(z3.And(x >= z3.BitVecVal(a, w), x <= z3.BitVecVal(b, w)))
        return out[:60]

    def sums(self, values: dict[str, z3.BitVecRef]) -> list[z3.BoolRef]:
        """Guesses for places without an equal one on the other side: a multiple, a sum of two or a fixed distance. All are checked at every arrival."""
        got: list[tuple[str, int, tuple, bool]] = []
        for n, v in values.items():
            if on_stack(v) or has_old(v) or v.size() not in (32, 64) or size_of(v, 3000) > 3000:
                continue
            for w in (64, 32) if v.size() == 64 else (32,):
                u = self.low(v, w)
                prints = self.fingerprint(u)
                if None not in prints:
                    got.append((n, w, prints, z3.is_bv_value(u)))
        side = lambda n: n[6]  # noqa: E731      "place a ..."
        out: list[z3.BoolRef] = []
        put = lambda n, w: (lambda x: x if x.size() == w else z3.Extract(w - 1, 0, x))(z3.BitVec(n, values[n].size()))  # noqa: E731
        whole = {q[0] for q in got if q[1] == 64 and not q[3] and any(o[1] == 64 and o[2] == q[2] and side(o[0]) != side(q[0]) for o in got)}
        for n, w, x, fixed in got:
            full = values[n].size() == w
            if not full and n in whole:
                continue        # its 64 bits have an equal one
            others = [q for q in got if q[1] == w and side(q[0]) != side(n)]
            if any(q[2] == x for q in others) and not fixed:
                continue
            mask, found = (1 << w) - 1, []
            for m, _w, y, still in others:
                for k in (2, 4, 8, 16):
                    if any(y) and all((k * q) & mask == r for q, r in zip(y, x)):
                        found.append(put(m, w) * k)
                far = {(r - q) & mask for q, r in zip(y, x)}
                if len(far) == 1 and still == fixed and 0 not in far:
                    found.append(put(m, w) + z3.BitVecVal(far.pop(), w))
            if not fixed:
                by = {q[2]: q[0] for q in others}
                for m, _w, y, still in others:
                    rest = tuple((r - q) & mask for q, r in zip(y, x))
                    if not still and rest in by and by[rest] >= m:
                        found.append(put(m, w) + put(by[rest], w))
            for body in found[:6]:
                s = (z3.BitVec(n, w) == body) if full else (z3.Extract(w - 1, 0, z3.BitVec(n, 64)) == body)
                self.guesses[s.get_id()] = s
                out.append(s)
        return out[:60]

    def write_relations(self, a: State, b: State, shapes: list[z3.BoolRef]) -> None:
        """A place whose value is lost is written as what is known about it. This holds because the relation holds at every arrival."""
        for s in shapes:
            low = not z3.is_const(s.arg(0))         # only the lower 32 bits are known
            name = (s.arg(0).arg(0) if low else s.arg(0)).decl().name()
            side, p = next(((st, p) for k, st in (("a", a), ("b", b)) for p in self.places(st) if f"place {k} {p}" == name), (None, None))
            if side is None:
                continue
            now = self.place_values(a, b)
            was = now[name]
            if not has_junk(self.low(was, 32) if low else was) or not all(x.decl().name() in now for x in leaves(s.arg(1)) if not z3.is_bv_value(x)):
                continue
            v = self.at_places(s.arg(1), now)
            v = z3.simplify(z3.Concat(z3.Extract(63, 32, was), v)) if low else v
            if p[0] == "r":
                side.regs[p[1]] = v
            else:
                side.stack.update({p[1] + i: z3.simplify(z3.Extract(8 * i + 7, 8 * i, v)) for i in range(p[2])})

    def place_pairs(self, a: State, b: State) -> list[tuple[z3.ExprRef, z3.ExprRef]]:
        pairs, seen = [], set()
        for n, v in self.place_values(a, b).items():
            for w in (64, 32):
                x = z3.BitVec(n, v.size())
                if v.size() >= w and not on_stack(v) and not has_old(v if v.size() == w else z3.Extract(w - 1, 0, v)):
                    u = self.low(v, w)
                    if not z3.is_bv_value(u) and u.get_id() not in seen:
                        seen.add(u.get_id())
                        pairs.append((u, x if v.size() == w else z3.Extract(w - 1, 0, x)))
        return pairs


GIVES_NOTHING = frozenset(("free", "exit", "abort", "qsort"))
GIVES_INT = frozenset(("snprintf", "sprintf", "printf", "fprintf", "vsnprintf", "memcmp", "strcmp", "strncmp", "fclose", "fseek", "fflush", "ferror", "feof", "fputc", "fgetc", "puts", "toupper", "tolower", "abs", "atoi"))
PURE = frozenset(("htons", "htonl", "ntohs", "ntohl"))
FILLED: dict[str, tuple[z3.ArrayRef, z3.BitVecRef, int, z3.BitVecRef]] = {}      # memory after a memset -> (memory before, address, length, byte)
READ_ONLY = z3.Array("read-only", z3.BitVecSort(64), z3.BitVecSort(8))
RETURNED = -7       # the place "after" a tail call


def signatures(repo: str) -> dict[tuple[str, str], Sig]:
    """(unit, function) -> what its declaration in the lifted code says."""
    size = lambda t: 0 if t == "void" else 1 if t == "bool" else 4 if re.fullmatch(r"(?:uint32_t|int32_t|int|unsigned)", t) else 8  # noqa: E731
    text, out, unit = (CMP / repo / "readable_cpp" / f"{repo}_decls.hpp").read_text(encoding="utf-8"), {}, ""
    for ln in text.splitlines():
        if m := re.match(r"namespace \S+::tu_(\w+) \{", ln):
            unit = m[1]
        elif m := re.match(r"([\w:]+\s*\*?)\s+(\w+)\((.*)\);$", ln):
            ps = [re.sub(r"\s*(?:/\*)?a\d+(?:\*/)?$", "", p.strip()).strip() for p in m[3].split(",") if p.strip()]
            if ps[-1:] == ["..."]:      # any number of values: as many as a call passes, at most 12
                ps = ps[:-1] + ["uint64_t"] * (13 - len(ps))
            out[unit, m[2]] = Sig(size(m[1].strip()), tuple(size(p) for p in ps))
    return out


@functools.lru_cache(maxsize=None)
def constants(repo: str, unit: str, build: int) -> dict[str, bytes]:
    """Read-only data of both sides by symbol. Only names that do not mean two different things."""
    a, b = ROOT / "out" / "oss_bench" / f"{unit}.obj", OUT / repo / f"all{build or ''}.obj"
    plain = lambda s: re.sub(r"^\?(\w+)@.*$", r"\1", s)  # noqa: E731
    out: dict[str, bytes] = {}
    twice: set[str] = set()
    for f in (a, b):
        known = read_only_symbols(f)
        for s, v in dl._coff_load_data_symbols(f).items():
            if s in known:
                n = plain(s)
                if n in out and out[n][:min(len(v), len(out[n]))] != v[:min(len(v), len(out[n]))]:
                    twice.add(n)
                out[n] = v if len(v) > len(out.get(n, b"")) else out[n]
    return {n: v for n, v in out.items() if n not in twice}


@functools.lru_cache(maxsize=None)
def all_reads(repo: str) -> dict[tuple[str, str], frozenset[str]]:
    """(unit, function) -> argument registers whose value at the entry can be read by the original code, also by what it calls."""
    code = {(m[1], m[2]): parse(f) for u in {u for u, _n in signatures(repo)} for f in (OUT / repo).glob(f"{u}__*.original.txt")
            if (m := re.match(rf"({re.escape(u)})__(.+)\.original\.txt$", f.name))}
    return reads_of(code)


@functools.lru_cache(maxsize=None)
def pure_functions(repo: str) -> frozenset[str]:
    """Functions whose original code neither uses memory nor calls anything. Only names with one meaning."""
    good, bad = set(), set()
    for f in (OUT / repo).glob("*__*.original.txt"):
        name = f.name.removesuffix(".original.txt").partition("__")[2]
        try:
            code = parse(f)
        except Unproven:
            code = []
        fine = bool(code) and not any(c.op == "call" or (c.op[0] == "j" and c.to < 0) or (c.op != "lea" and any("[" in p for p in c.parts)) for c in code)
        (good if fine else bad).add(name)
    return frozenset(good - bad) | PURE


def reads_of(code: dict[tuple[str, str], list[Insn]]) -> dict[tuple[str, str], frozenset[str]]:
    owners: dict[str, list[tuple[str, str]]] = {}
    for u, n in code:
        owners.setdefault(n, []).append((u, n))
    reads: dict[tuple[str, str], frozenset[str]] = dict.fromkeys(code, frozenset())

    tables = {u: {s: {n for _off, n in v} for s, v in extract_symbol_relocs(ROOT / "out" / "oss_bench" / f"{u}.obj", True).items()} for u, _n in code}

    def through_table(unit: str, insns: list[Insn], i: int) -> set[str] | None:
        """Functions that `call [table + ...]` can reach: the table is read-only and its address was loaded just before."""
        if insns[i].op != "call" or insns[i].sym or not MEM.match(insns[i].parts[0]):
            return None
        for c in reversed(insns[max(0, i - 8):i]):
            if c.op[0] == "j" or c.op in ("call", "ret"):
                return None
            if c.op == "lea" and c.sym in tables[unit] and regs_of(c.parts[0]) <= regs_of(insns[i].parts[0]):
                return tables[unit][c.sym]
        return None

    def low(r: str) -> str:
        return r + "/low"

    def both(unit: str, insns: list[Insn], i: int) -> tuple[set[str], set[str]]:
        """`used`, where a whole register is its low byte and the rest."""
        return tuple(x | {low(r) for r in x if not r.endswith("/low")} for x in used(unit, insns[i], through_table(unit, insns, i)))

    def used(unit: str, c: Insn, targets: set[str] | None = None) -> tuple[set[str], set[str]]:
        """(registers read, registers written) of one instruction."""
        if targets and all((unit, n) in reads for n in targets):
            return set().union(*(reads[unit, n] for n in targets)) | regs_of(c.parts[0]), set(VOLATILE)
        if c.sym.startswith(".table"):
            return regs_of(" ".join(c.parts)) if c.op == "jmp" else set(), regs_of(c.parts[0]) if c.op == "lea" else set()
        if c.op == "call" or (c.op[0] == "j" and c.to < 0):
            name = c.sym.removeprefix("__imp_") if c.parts and (c.parts[0] == "extern" or c.sym) else ""
            if name == "__chkstk":
                return set(), set()                         # keeps every register
            known = [k for k in ((unit, name), *owners.get(name, ())) if k in reads][:1]
            arity = LIBRARY.get(name, KNOWN_EXT_ARITY.get(dl._sanitize_ident(name))) if name else None
            r = set(reads[known[0]]) if known else set(ARGS[:arity] if arity is not None else ARGS)
            if c.op == "jmp" and not name and c.parts[0] in dl.REG_MAP:
                return regs_of(c.parts[0]), set()           # its arguments are added where the target is known to be a table or not
            return r | regs_of(" ".join(c.parts)), set(VOLATILE) if c.op in ("call", "jmp") else set()
        texts = list(c.parts)
        if c.op in ("xor", "sub") and len(texts) == 2 and texts[0] == texts[1]:
            return set(), regs_of(texts[0])
        if c.op.startswith("set") and texts[0] in dl.REG_MAP:
            return set(), {low(x) for x in regs_of(texts[0])}
        r, w = set(), set()
        for i, q in enumerate(texts):
            if q in dl.REG_MAP and dl.REG_MAP[q][1] == 8:
                (w if not i and c.op == "mov" else r).update(low(x) for x in regs_of(q))
            elif i or MEM.match(q) or c.op not in ("mov", "movzx", "movsx", "movsxd", "lea", "movabs", "pop"):
                r |= regs_of(q)
            elif q in dl.REG_MAP and dl.REG_MAP[q][1] >= 32:
                w |= regs_of(q)
            else:
                r |= regs_of(q)
        if c.op in ("cdq", "cqo"):
            w.add("r_rdx")
        elif c.op.startswith(("rep", "movsb", "movsw", "movsq", "stos", "cmpxchg", "xchg", "div", "idiv", "mul")) or (c.op == "imul" and len(texts) == 1):
            r |= {"r_rcx", "r_rdx"} - w
        return r, w
    facts = {}
    unset: dict[tuple[str, str], set[str]] = {}
    changed = True
    while changed:
        changed = False
        for k, insns in code.items():
            live: list[set[str]] = [set() for _ in insns]
            facts[k] = [both(k[0], insns, i) for i in range(len(insns))]
            again = True
            while again:
                again = False
                for i in range(len(insns) - 1, -1, -1):
                    after = set().union(*(live[s] for s in successors(insns, i)))
                    # A pointer may lead anywhere, and so may a table that the listing could not show.
                    if insns[i].op == "jmp" and insns[i].to < 0 and not insns[i].sym:
                        table = i > 0 and insns[i - 1].op == "add" and insns[i - 1].parts[0] == insns[i].parts[0]
                        after = set().union(*live) if table else {*ARGS, *map(low, ARGS)}
                    n = (after - facts[k][i][1]) | facts[k][i][0]
                    if n != live[i]:
                        live[i], again = n, True
            got = frozenset(r for r in ARGS if live[0] & {r, low(r)}) if insns else frozenset(ARGS)
            got -= unset.get(k, set())
            if got != reads[k]:
                reads[k], changed = got, True
        if not changed:
            # A register that some caller leaves as an earlier call left it is no parameter: the source would pass an undefined value.
            # It looked like one because a call through a pointer may read every argument register.
            for k, insns in code.items():
                old: list[set[str] | None] = [None] * len(insns)
                todo = [(0, set())] if insns else []
                while todo:
                    i, s = todo.pop()
                    if old[i] is not None and s <= old[i]:
                        continue
                    old[i] = s = s | (old[i] or set())
                    r, w = facts[k][i]
                    if insns[i].op == "call" and insns[i].sym != "__chkstk":
                        s = set(ARGS)
                    else:
                        s = s - {x.removesuffix("/low") for x in w}
                    todo += [(n, s) for n in successors(insns, i)]
                for i, c in enumerate(insns):
                    if old[i] and (c.op == "call" or (c.op[0] == "j" and c.to < 0)) and c.parts and c.parts[0] == "extern":
                        callee = next((q for q in ((k[0], c.sym), *owners.get(c.sym, ())) if q in reads), None)
                        if callee and (more := (old[i] & reads[callee]) - unset.get(callee, set())):
                            unset.setdefault(callee, set()).update(more)
                            changed = True
    return reads


def regs_of(text: str) -> set[str]:
    return {r for w in re.findall(r"[a-z]\w*", text) if (r := dl.REG_MAP[w][0] if w in dl.REG_MAP else dl.HI_BYTE_REGS.get(w, "")) in GPRS}


def argument_reads(repo: str, unit: str) -> dict[str, frozenset[str]]:
    reads = all_reads(repo)
    return {n: r for (_u, n), r in reads.items()} | {n: r for (u, n), r in reads.items() if u == unit}


def mutate(code: list[Insn], pick: int) -> tuple[list[Insn], str]:
    """One planted mistake: another constant, another condition or a missing store."""
    flip = {"je": "jne", "jne": "je", "jb": "jbe", "ja": "jae", "jae": "ja", "jbe": "jb", "jl": "jle", "jg": "jge", "jle": "jl", "jge": "jg", "js": "jns", "jns": "js",
            "add": "sub", "sub": "add", "shr": "sar", "sar": "shr", "or": "and", "and": "or", "cmove": "cmovne", "cmovne": "cmove", "cmovb": "cmovbe", "cmovae": "cmova", "movzx": "movsx", "sete": "setne", "setne": "sete"}
    spots = []
    for i, c in enumerate(code):
        if "rsp" in " ".join(c.parts):
            continue
        if c.op in flip:
            spots.append((i, Insn(flip[c.op], c.parts, c.sym, c.to)))
        for k, q in enumerate(c.parts):
            if c.op != "nop" and (m := re.search(r"0x[0-9a-f]+(?=\]?$)", q)):
                spots.append((i, Insn(c.op, (*c.parts[:k], q[:m.start()] + hex(int(m[0], 16) ^ 1) + q[m.end():], *c.parts[k + 1:]), c.sym, c.to)))
        if c.op.startswith("mov") and c.parts[0].endswith("]"):
            spots.append((i, Insn("nop", (), "")))
    if not spots:
        return code, ""
    i, new = spots[pick % len(spots)]
    return [*code[:i], new, *code[i + 1:]], f"{i}: {code[i].op} {', '.join(code[i].parts)} -> {new.op} {', '.join(new.parts)}"


def prove_pair(job: tuple[str, str, int] | tuple[str, str, int, int]) -> tuple[str, str]:
    """`pick`: plant that mistake, in the build named behind it. Otherwise all builds are tried; the reason of the first one is reported."""
    repo, name, seconds, *pick = job
    first, only = "", pick.pop() if len(pick) == 2 else 0
    for build in (only,) if pick else range(len(VARIANTS) + 1):
        if build and not (listing_file(repo, name, build).is_file() and listing_file(repo, name, build).stat().st_size > 2):
            continue
        v = prove_build(repo, name, seconds, build, *pick)
        if v.startswith("equivalent"):
            return name, v + (f" (build {build})" if build else "")
        first = first or v
    return name, first


def listing_file(repo: str, name: str, build: int) -> Path:
    return OUT / repo / f"{name.replace('::', '__')}.lifted{build or ''}.txt"


def prove_build(repo: str, name: str, seconds: int, build: int, *pick: int) -> str:
    unit, fn = name.split("::")
    gentle()
    try:
        orig, lifted = parse(OUT / repo / f"{name.replace('::', '__')}.original.txt"), parse(listing_file(repo, name, build))
        planted = ""
        if pick:
            lifted, planted = mutate(lifted, pick[0])
            if not planted:
                return "nothing to change"
        sigs = signatures(repo)
        by_name = {n: s for (u, n), s in sigs.items()} | {n: s for (u, n), s in sigs.items() if u == unit}
        names, bad = data_names(repo, unit, orig, lifted, build)
        if bad:
            return f"unproven: data {bad}"
        reads = argument_reads(repo, unit)      # before the clock starts
        prover = Prover(orig, lifted, sigs[unit, fn], by_name, names, time.time() + seconds, reads, constants(repo, unit, build))
        prover.pure = pure_functions(repo)
        try:
            prover.prove()
        except Unproven as e:
            raise Unproven(f"{e}{' (Z3 gave up)' if prover.gave_up else ''}") from None
        return "equivalent" + (f" although {planted}" if planted else "")
    except Unproven as e:
        return f"unproven: {e}"
    except (z3.Z3Exception, RecursionError, ctypes.ArgumentError, KeyError, AttributeError, TypeError, ValueError, IndexError) as e:
        return f"unproven: internal {type(e).__name__} {str(e)[:60]}"


def survey_one(job: tuple[str, str, int]) -> tuple[str, str, list[str]]:
    """All problems of one function, in the build with the original settings or in the one named last in `job`."""
    repo, name, seconds, build = (*job, 0)[:4]
    unit, fn = name.split("::")
    gentle()
    notes: list[str] = []
    try:
        orig, lifted = parse(OUT / repo / f"{name.replace('::', '__')}.original.txt"), parse(listing_file(repo, name, build))
        sigs = signatures(repo)
        by_name = {n: s for (u, n), s in sigs.items()} | {n: s for (u, n), s in sigs.items() if u == unit}
        names, bad = data_names(repo, unit, orig, lifted, build)
        if bad:
            notes.append(f"data {bad}")
        reads = argument_reads(repo, unit)      # before the clock starts
        prover = Prover(orig, lifted, sigs[unit, fn], by_name, names, time.time() + seconds, reads, constants(repo, unit, build))
        prover.pure = pure_functions(repo)
        prover.notes = notes
        prover.prove()
    except Unproven as e:
        notes.append(f"STOP {e}")
    except (z3.Z3Exception, RecursionError, ctypes.ArgumentError, KeyError, AttributeError, TypeError, ValueError, IndexError) as e:
        notes.append(f"STOP internal {type(e).__name__} {str(e)[:60]}")
    return repo, name, notes


def survey_builds(job: tuple[str, str, int]) -> tuple[str, str, list[str], int]:
    """`survey_one` for every build until one is proven: each is the same C++, compiled with other settings. The problems are those of the first."""
    repo, name, seconds = job
    first, seen = survey_one(job)[2], {listing_file(repo, name, 0).read_bytes()}
    for build in range(1, len(VARIANTS) + 1) if first else ():
        f = listing_file(repo, name, build)
        if not f.is_file() or f.stat().st_size < 3 or f.read_bytes() in seen:
            continue
        seen.add(f.read_bytes())
        if not survey_one((repo, name, seconds, build))[2]:
            return repo, name, [], build
    return repo, name, first, 0


def survey(repos: list[str], seconds: int, longest: int, left: bool = False, part: str = "") -> int:
    """One queue for all repos. Writes survey.json: {repo: {function: [size, problems, build]}}; no problems means equivalent in that build."""
    jobs, out = [], {r: {} for r in repos}
    before = json.loads((OUT / "survey.json").read_text()) if left else {}
    for r in repos:
        for n, k in json.loads((OUT / r / "result.json").read_text()).items():
            if k in ("identical", "same_code"):
                continue
            size = fingerprint(r, n, signatures(r))[1]
            out[r][n] = [size, ["STOP too long"]]
            if left and before.get(r, {}).get(n, [0, [""]])[1] == []:
                out[r][n][1:] = before[r][n][1:]        # proven in the last survey of the same listings
            elif size <= longest:
                jobs.append((size, r, n))
    todo = sorted(jobs, reverse=True)
    if part:        # K/N: every Nth function, for N machines; the parts are put together with --join
        k, n = map(int, part.split("/"))
        todo = todo[k - 1::n]
        out = {r: {} for r in repos}
        for s, r, name in todo:
            out[r][name] = [s, ["STOP not run"]]
    with ProcessPoolExecutor(JOBS) as ex:
        for r, n, notes, build in ex.map(survey_builds, [(r, n, seconds) for _s, r, n in todo]):
            out[r][n][1:] = [notes, build]
    if part:
        (OUT / f"part{part.split('/')[0]}.json").write_text(json.dumps(out), encoding="utf-8")
        print(f"part {part}: {len(todo)} functions, {sum(not v[1] for x in out.values() for v in x.values())} equivalent")
        return 0
    others = json.loads((OUT / "survey.json").read_text()) if (OUT / "survey.json").is_file() else {}
    (OUT / "survey.json").write_text(json.dumps(others | out, indent=1), encoding="utf-8")
    group = Counter()
    for r in repos:
        print(r, "equivalent:", sum(not v[1] for v in out[r].values()), "of", len(out[r]), "not identical;", sum(not v[1] and v[2:] not in ([], [0]) for v in out[r].values()), "of them only with other settings")
        for _size, notes, *_build in out[r].values():
            group.update({re.sub(r"0x[0-9a-f]+|\d+", "N", re.sub(r" (?:of|the call of) .*", " of a call", x)) for x in notes})
    for k, c in group.most_common(40):
        print(f"{c:4} {k}")
    return 0


def data_names(repo: str, unit: str, orig: list[Insn], lifted: list[Insn], build: int = 0) -> tuple[dict[str, str], str]:
    """Lifted global -> original symbol, only where both hold the same bytes."""
    real = dl._coff_load_data_symbols(ROOT / "out" / "oss_bench" / f"{unit}.obj")
    mine = {re.sub(r"^\?(\w+)@.*$", r"\1", k): v for k, v in dl._coff_load_data_symbols(OUT / repo / f"all{build or ''}.obj").items()}
    # The address of a function: the lifted code gives out a small function that only passes its arguments on to it.
    out: dict[str, str] = {f"{unit}__{n}": n for u, n in signatures(repo) if u == unit}
    for s in {c.sym for c in orig if c.sym and not c.sym.startswith(".table") and any("[rip" in p for p in c.parts)}:
        g = data_name(unit, s)
        if g in {c.sym for c in lifted}:
            if s.startswith("."):
                return out, s
            if s in real:
                n = min(len(real[s].rstrip(b"\0")), len(mine.get(g, b"")))
                if g not in mine or real[s][:n] != mine[g][:n] or len(real[s].rstrip(b"\0")) > len(mine[g]):
                    return out, s
            out[g] = s
    return out, ""


def fingerprint(repo: str, name: str, sigs: dict[tuple[str, str], Sig], build: int = 0) -> tuple[str, int]:
    """What a proof depends on: both listings and the declarations of all functions named in them. And the longer length."""
    texts = [f.read_text(encoding="utf-8") if f.is_file() else "" for f in (OUT / repo / f"{name.replace('::', '__')}.original.txt", listing_file(repo, name, build))]
    words = set(re.findall(r"\w+", " ".join(texts))) | {name.split("::")[1]}
    used = sorted(f"{u} {n} {s}" for (u, n), s in sigs.items() if n in words)
    return hashlib.sha256("\n".join([*texts, *used]).encode()).hexdigest()[:24], max(x.count("\n") for x in texts)


def check(repo: str, seconds: int = 8, longest: int = 400, again: bool = False) -> dict[str, object]:
    """Proofs of unchanged pairs stay valid; `again` proves everything from the start."""
    result = json.loads((OUT / repo / "result.json").read_text())
    count = Counter("identical" if k in ("identical", "same_code") else "other" for k in result.values())
    store = OUT / repo / "proofs.json"
    proofs = json.loads(store.read_text()) if store.is_file() and not again else {}
    jobs, verdicts, sigs = [], {}, signatures(repo)
    for n, k in result.items():
        if k in ("identical", "same_code"):
            continue
        mark, size = fingerprint(repo, n, sigs)
        old, build = proofs.get(n) or ("", 0)
        if old and old == (fingerprint(repo, n, sigs, build)[0] if build else mark):
            verdicts[n] = "equivalent" + (f" (build {build})" if build else "")
        elif size > longest:
            verdicts[n] = "unproven: too long"
        else:
            jobs.append((size, repo, n, seconds))
    with ProcessPoolExecutor(JOBS) as ex:
        verdicts.update(ex.map(prove_pair, [j[1:] for j in sorted(jobs, reverse=True)]))
    done = {n: int(v[:-1].rpartition(" ")[2]) if v.endswith(")") else 0 for n, v in verdicts.items() if v.startswith("equivalent")}
    store.write_text(json.dumps({n: (fingerprint(repo, n, sigs, k)[0], k) for n, k in done.items()}, indent=1), encoding="utf-8")
    (OUT / repo / "equivalent.json").write_text(json.dumps(verdicts, indent=1), encoding="utf-8")
    eq = len(done)
    return {"functions": len(result), "identical": count["identical"], "equivalent": eq, "match": count["identical"] + eq, "same_settings": count["identical"] + sum(not k for k in done.values()), "unproven": len(verdicts) - eq,
            "why": dict(Counter(re.sub(r"^unproven: |\d+", "", v) for v in verdicts.values() if not v.startswith("equivalent")).most_common(14))}


def _slow_build(repo: str, name: str, seconds: int, build: int, out: object) -> None:
    global SHARE
    SHARE = True
    out.put((build, survey_one((repo, name, seconds, build))[2]))


def slow(k: int, minutes: float) -> int:
    """Function number k of slow.json with a lot of time: every build in a process of its own, all of them killed after `minutes`.
    A build that never comes back, for whatever reason, costs no more than that. Writes partK.json at once and again when there is an answer."""
    todo = json.loads((OUT / "slow.json").read_text())
    repo, name = todo[k - 1][:2]
    size = max(len(parse(p)) for p in (OUT / repo / f"{name.replace('::', '__')}.original.txt", listing_file(repo, name, 0)))
    write = lambda notes, build: (OUT / f"part{k}.json").write_text(json.dumps({repo: {name: [size, notes, build]}}))  # noqa: E731
    write(["STOP killed after the time"], 0)
    texts: dict[bytes, int] = {}
    for b in range(len(VARIANTS) + 1):
        f = listing_file(repo, name, b)
        if f.is_file() and f.stat().st_size > 2:
            texts.setdefault(f.read_bytes(), b)
    end, answers, got = time.time() + 60 * minutes, multiprocessing.Queue(), {}
    runs = [multiprocessing.Process(target=_slow_build, args=(repo, name, int(60 * minutes) - 20, b, answers), daemon=True) for b in texts.values()]
    for p in runs:
        p.start()
    while time.time() < end and len(got) < len(runs):
        try:
            b, notes = answers.get(timeout=2)
        except queue.Empty:
            if not any(p.is_alive() for p in runs) and answers.empty():
                break           # crashed without an answer
            continue
        got[b] = notes
        print(f"build {b}: {'; '.join(notes) or 'PROVEN'}", flush=True)
        if not notes:
            write([], b)
            break
    if late := sum(p.is_alive() for p in runs) if time.time() >= end else 0:
        print(f"time is over, {late} builds killed", flush=True)
    for p in runs:
        p.kill()
    if got and all(got.values()):
        write(got.get(0) or next(iter(got.values())), 0)
    print(f"{repo} {name} {size}: {(OUT / f'part{k}.json').read_text()[:300]}")
    return 0


def _planted(job: tuple, out: object) -> None:
    global SHARE
    SHARE = True
    out.put((job[3], prove_pair(job)[1]))


def slow_planted(k: int, minutes: float) -> int:
    """Six planted mistakes in function number k of planted.json, with as much time as its proof may have had. A mistake is only
    noticed when a difference is named: running out of time is listed on its own."""
    repo, name, build = json.loads((OUT / "planted.json").read_text())[k - 1]
    waiting, runs, got = [1, 5, 8, 17, 29, 43], {}, {}
    answers = multiprocessing.Queue()
    while waiting or runs:
        while waiting and len(runs) < JOBS:
            pick = waiting.pop(0)
            p = multiprocessing.Process(target=_planted, args=((repo, name, int(60 * minutes) - 20, pick, build), answers), daemon=True)
            p.start()
            runs[pick] = p, time.time() + 60 * minutes
        try:
            pick, text = answers.get(timeout=2)
            got[pick] = text
        except queue.Empty:
            pass
        for pick, (p, end) in list(runs.items()):
            if pick in got or time.time() > end or not p.is_alive() and answers.empty():
                p.kill()
                del runs[pick]
    late = [p for p in (1, 5, 8, 17, 29, 43) if p not in got or "time limit" in got[p]]
    alive = [v for v in got.values() if v.startswith("equivalent")]
    for p, v in sorted(got.items()):
        print(f"  {p}: {v[:300]}")
    print(f"PLANTED {name}: {sum(v != 'nothing to change' for v in got.values())} answered, {len(alive)} not noticed, {len(late)} ran out of time {late}")
    return 0


def merge(folder: Path) -> int:
    """Put what a slow run has proven into survey.json. Everything else there stays."""
    d, new, seen = json.loads((OUT / "survey.json").read_text()), [], 0
    for f in sorted(folder.rglob("part*.json")):
        for r, fs in json.loads(f.read_text()).items():
            for n, v in fs.items():
                seen += 1
                if not v[1] and d[r][n][1]:
                    d[r][n] = v
                    new.append(f"{r} {n.split('::')[1]} ({v[0]}, build {v[2]})")
                elif d[r][n][1] and "killed" not in v[1][0]:
                    d[r][n] = v         # more time: a better reason
    (OUT / "survey.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"MERGE: {seen} functions came back, {len(new)} newly proven: {', '.join(new)}")
    return 0


def join(folder: Path) -> int:
    """Put the parts of a split survey together. Every function that is not identical must be in exactly one part, or be too long."""
    d: dict[str, dict[str, list]] = {}
    files = sorted(folder.rglob("part*.json"))
    for f in files:
        for r, fs in json.loads(f.read_text()).items():
            for n, v in fs.items():
                assert n not in d.setdefault(r, {}), f"{n} is in two parts"
                d[r][n] = v
    total = [0, 0, 0]
    for r in sorted(p.parent.name for p in OUT.glob("*/result.json")):
        if r not in d:
            continue
        res = json.loads((OUT / r / "result.json").read_text())
        same = sum(k in ("identical", "same_code") for k in res.values())
        for n, k in res.items():
            if k not in ("identical", "same_code"):
                d[r].setdefault(n, [0, ["STOP too long"]])
        eq = sum(not v[1] for v in d[r].values())
        total = [total[0] + same, total[1] + eq, total[2] + len(res)]
        other = sum(not v[1] and v[2:] not in ([], [0]) for v in d[r].values())
        print(f"{r}: {same} identical + {eq} proven ({other} only with other settings) = {same + eq} of {len(res)}")
    print(f"TOTAL from {len(files)} parts: {total[0]} identical + {total[1]} proven = {total[0] + total[1]} of {total[2]}")
    (OUT / "survey_joined.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    return 0


def sample(count: int, offset: int, seconds: int, longest: int, only: str = "") -> int:
    """`count` functions that are not proven yet, evenly over all sizes and repos, and what became of them. Updates survey.json.
    `only`: these functions (names with commas between) instead, or the `count` smallest open ones for "smallest"."""
    d = json.loads((OUT / "survey.json").read_text())
    open_ = sorted((v[0], r, n) for r in d for n, v in d[r].items() if v[1] and v[0] <= longest)
    step = max(1, len(open_) // count)
    pick = open_[offset % step::step][:count]
    if only == "smallest":
        pick = [x for x in open_ if x[0]][offset:offset + count]
    elif only:
        same = {(r, n) for r in d for n, k in json.loads((OUT / r / "result.json").read_text()).items() if k in ("identical", "same_code")}
        pick = sorted((v[0], r, n) for r in d for n, v in d[r].items() if n.split("::")[1] in only.split(","))
        for _s, r, n in [x for x in pick if x[1:] in same]:
            print(f"IDENTICAL {r} {n.split('::')[1]}")
            del d[r][n]
        pick = [x for x in pick if x[1:] not in same]
    start = time.time()
    with ProcessPoolExecutor(JOBS) as ex:
        got = list(ex.map(survey_builds, [(r, n, seconds) for _s, r, n in reversed(pick)]))
    for r, n, notes, build in sorted(got, key=lambda x: d[x[0]][x[1]][0]):
        print(f"{'NEW ' if not notes else '    '}{d[r][n][0]:4} {r} {n.split('::')[1]}: {'; '.join(notes)[:110] or 'equivalent'}   (was: {'; '.join(d[r][n][1])[:60]})")
        d[r][n][1:] = [notes, build]
    (OUT / "survey.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"SAMPLE: {sum(not x[2] for x in got)} of {len(got)} now equivalent, {len(open_)} were open, {time.time() - start:.0f} s")
    return 0


def mutants(repos: str, count: int = 0) -> int:
    """Plant three mistakes in every proven pair. A few are harmless by nature, so the survivors are printed for a look.
    `repos` may also be the file of one part of a survey."""
    part = repos.endswith(".json")
    found = json.loads((OUT / (repos if part else "survey.json")).read_text())
    jobs = [(r, n, 4, k, *(v[2:] or [0])) for r in (found if part else repos.split(",")) for n, v in found[r].items() if not v[1] for k in (1, 8, 29)]
    if count:
        jobs = jobs[::max(1, len(jobs) // count)][:count]
    with ProcessPoolExecutor(JOBS) as ex:
        got = list(ex.map(prove_pair, jobs))
    alive = [f"{n}: {v}" for n, v in got if v.startswith("equivalent")]
    print("\n".join(alive))
    print(f"MUTANTS: {sum(v != 'nothing to change' for _n, v in got)} planted, {len(alive)} not noticed")
    return 0


def self_test() -> int:
    """Equal pairs must be proven, and pairs with one planted mistake must not."""
    ret64, two = Sig(8, (8,)), Sig(8, (8, 8))
    cases = [
        ("order", two, "mov rax, rcx|add rax, rdx|ret", "lea rax, [rdx + rcx]|ret", True),
        ("order wrong", two, "mov rax, rcx|sub rax, rdx|ret", "mov rax, rdx|sub rax, rcx|ret", False),
        ("branch", two, "cmp rcx, rdx|jb L4|mov rax, rdx|ret|mov rax, rcx|ret", "cmp rcx, rdx|mov rax, rdx|cmovb rax, rcx|ret", True),
        ("branch wrong", two, "cmp rcx, rdx|jb L4|mov rax, rdx|ret|mov rax, rcx|ret", "cmp rcx, rdx|mov rax, rdx|cmovl rax, rcx|ret", False),
        ("loop", two, "xor eax, eax|test rdx, rdx|je L7|add rax, qword ptr [rcx]|add rcx, 0x8|dec rdx|jne L3|ret",
         "xor r8d, r8d|test rdx, rdx|je L7|mov r9, qword ptr [rcx]|add r8, r9|add rcx, 0x8|sub rdx, 0x1|jne L3|mov rax, r8|ret".replace("je L7", "je L8"), True),
        ("loop wrong", two, "xor eax, eax|test rdx, rdx|je L7|add rax, qword ptr [rcx]|add rcx, 0x8|dec rdx|jne L3|ret",
         "xor eax, eax|test rdx, rdx|je L7|add rax, qword ptr [rcx]|add rcx, 0x4|dec rdx|jne L3|ret", False),
        ("stores", two, "mov qword ptr [rcx], rdx|mov qword ptr [rcx + 0x8], 0x0|xor eax, eax|ret", "xor eax, eax|mov qword ptr [rcx + 0x8], rax|mov qword ptr [rcx], rdx|ret", True),
        ("stores wrong", two, "mov qword ptr [rcx], rdx|mov qword ptr [rcx + 0x8], 0x0|xor eax, eax|ret", "xor eax, eax|mov qword ptr [rcx + 0x4], rax|mov qword ptr [rcx], rdx|ret", False),
        ("call", ret64, "push rbx|sub rsp, 0x20|mov rbx, rcx|call extern   ; f|add rax, rbx|add rsp, 0x20|pop rbx|ret",
         "push rsi|sub rsp, 0x20|mov rsi, rcx|call extern   ; f|add rsi, rax|mov rax, rsi|add rsp, 0x20|pop rsi|ret", True),
        ("call wrong", ret64, "push rbx|sub rsp, 0x20|mov rbx, rcx|call extern   ; f|add rax, rbx|add rsp, 0x20|pop rbx|ret",
         "push rsi|sub rsp, 0x20|mov rsi, rcx|call extern   ; f|mov rax, rcx|add rsp, 0x20|pop rsi|ret", False),
        ("call argument", ret64, "sub rsp, 0x28|inc rcx|call extern   ; f|add rsp, 0x28|ret", "sub rsp, 0x28|call extern   ; f|add rsp, 0x28|ret", False),
        ("tail call", ret64, "jmp extern   ; f", "sub rsp, 0x28|call extern   ; f|nop|add rsp, 0x28|ret", True),
        ("local buffer", ret64, "sub rsp, 0x38|mov qword ptr [rsp + 0x28], rcx|lea rcx, [rsp + 0x28]|call extern   ; f|mov rax, qword ptr [rsp + 0x30]|add rsp, 0x38|ret",
         "sub rsp, 0x48|mov qword ptr [rsp + 0x30], rcx|lea rcx, [rsp + 0x30]|call extern   ; f|mov rax, qword ptr [rsp + 0x38]|add rsp, 0x48|ret", True),
        ("local buffer wrong place", ret64, "sub rsp, 0x38|mov qword ptr [rsp + 0x28], rcx|lea rcx, [rsp + 0x28]|call extern   ; f|mov rax, qword ptr [rsp + 0x30]|add rsp, 0x38|ret",
         "sub rsp, 0x48|mov qword ptr [rsp + 0x30], rcx|lea rcx, [rsp + 0x30]|call extern   ; f|mov rax, qword ptr [rsp + 0x30]|add rsp, 0x48|ret", False),
        ("local buffer wrong contents", ret64, "sub rsp, 0x38|mov qword ptr [rsp + 0x28], rcx|lea rcx, [rsp + 0x28]|call extern   ; f|mov rax, qword ptr [rsp + 0x30]|add rsp, 0x38|ret",
         "sub rsp, 0x48|mov qword ptr [rsp + 0x38], rcx|lea rcx, [rsp + 0x30]|call extern   ; f|mov rax, qword ptr [rsp + 0x38]|add rsp, 0x48|ret", False),
        ("local buffer in a loop", two, "push rbx|sub rsp, 0x30|mov rbx, rdx|mov qword ptr [rsp + 0x28], 0x0|lea rcx, [rsp + 0x28]|call extern   ; f|dec rbx|jne L4|mov rax, qword ptr [rsp + 0x28]|add rsp, 0x30|pop rbx|ret",
         "push rsi|sub rsp, 0x40|mov rsi, rdx|mov qword ptr [rsp + 0x30], 0x0|lea rcx, [rsp + 0x30]|call extern   ; f|dec rsi|jne L4|mov rax, qword ptr [rsp + 0x30]|add rsp, 0x40|pop rsi|ret", True),
        ("memcpy result", Sig(8, (8, 8, 8)), "jmp extern   ; memcpy", "push rsi|sub rsp, 0x20|mov rsi, rcx|call extern   ; memcpy|mov rax, rsi|add rsp, 0x20|pop rsi|ret", True),
        ("bool", Sig(1, (8,)), "xor eax, eax|test rcx, rcx|sete al|ret", "test rcx, rcx|sete al|ret", True),
        ("shuffle", Sig(0, (8, 8)), "movups xmm0, xmmword ptr [rcx]|pshufd xmm0, xmm0, 0x4e|movups xmmword ptr [rdx], xmm0|ret",
         "mov rax, qword ptr [rcx]|mov r8, qword ptr [rcx + 0x8]|mov qword ptr [rdx], r8|mov qword ptr [rdx + 0x8], rax|ret", True),
        ("shuffle wrong", Sig(0, (8, 8)), "movups xmm0, xmmword ptr [rcx]|pshufd xmm0, xmm0, 0x4e|movups xmmword ptr [rdx], xmm0|ret",
         "movups xmm0, xmmword ptr [rcx]|movups xmmword ptr [rdx], xmm0|ret", False),
        ("no value in time", two, "xor eax, eax|test rdx, rdx|je L9|mov r8, rcx|add r8, 0x10|mov qword ptr [r8], rax|inc rax|dec rdx|jne L5|ret",
         "xor eax, eax|test rdx, rdx|je L7|mov qword ptr [rcx + 0x10], rax|inc rax|dec rdx|jne L3|ret", True),
        ("other place in a loop", two, "xor eax, eax|test rdx, rdx|je L9|mov r8, rcx|add r8, 0x10|mov qword ptr [r8], rax|inc rax|dec rdx|jne L5|ret",
         "xor eax, eax|test rdx, rdx|je L7|mov qword ptr [rcx + 0x18], rax|inc rax|dec rdx|jne L3|ret", False),
        # r9 is a real argument of the pointer call that differs after the loop. It must not pass as left over.
        ("lost is not left over", two, "push rbx|sub rsp, 0x20|mov rbx, rdx|mov r9, rcx|add r9, 0x1|dec rbx|jne L4|mov r8d, 0x0|xor edx, edx|call rcx|xor eax, eax|add rsp, 0x20|pop rbx|ret",
         "push rbx|sub rsp, 0x20|mov rbx, rdx|mov r9, rcx|add r9, 0x2|dec rbx|jne L4|mov r8d, 0x0|xor edx, edx|call rcx|xor eax, eax|add rsp, 0x20|pop rbx|ret", False),
        ("left over argument", ret64, "sub rsp, 0x28|call rcx|add rsp, 0x28|ret", "sub rsp, 0x28|xor edx, edx|xor r8d, r8d|xor r9d, r9d|call rcx|add rsp, 0x28|ret", True),
        ("upper half of the result", Sig(8, (8, 8)), "mov rax, rcx|add rax, 0x1|dec rdx|jne L1|ret", "mov eax, ecx|add eax, 0x1|dec rdx|jne L1|ret", False),
        ("one round more in front", two, "xor eax, eax|test rdx, rdx|je L7|add rax, qword ptr [rcx]|add rcx, 0x8|dec rdx|jne L3|ret",
         "xor eax, eax|jmp L5|add rax, qword ptr [rcx]|add rcx, 0x8|dec rdx|test rdx, rdx|jne L2|ret", True),
        ("jump to another function", two, "test rcx, rcx|jne extern   ; f|xor eax, eax|ret", "sub rsp, 0x28|test rcx, rcx|je L6|call extern   ; f|add rsp, 0x28|ret|xor eax, eax|add rsp, 0x28|ret", True),
        ("jump to another function wrong", two, "test rcx, rcx|jne extern   ; f|xor eax, eax|ret", "sub rsp, 0x28|test rcx, rcx|jne L6|call extern   ; f|add rsp, 0x28|ret|xor eax, eax|add rsp, 0x28|ret", False),
        ("jump table", Sig(4, (4,)), "cmp ecx, 0x2|ja L12|mov eax, ecx|lea rdx, [rip]   ; .table 8,10,8|movsxd rax, dword ptr [rdx + 4*rax]|add rax, rdx|jmp rax|int3|mov eax, 0x7|ret|mov eax, 0x9|ret|xor eax, eax|ret",
         "cmp ecx, 0x2|ja L6|mov eax, 0x7|mov edx, 0x9|cmp ecx, 0x1|jmp L8|xor eax, eax|ret|cmove eax, edx|ret", True),
        ("jump table wrong", Sig(4, (4,)), "cmp ecx, 0x2|ja L12|mov eax, ecx|lea rdx, [rip]   ; .table 8,8,10|movsxd rax, dword ptr [rdx + 4*rax]|add rax, rdx|jmp rax|int3|mov eax, 0x7|ret|mov eax, 0x9|ret|xor eax, eax|ret",
         "cmp ecx, 0x2|ja L6|mov eax, 0x7|mov edx, 0x9|cmp ecx, 0x1|jmp L8|xor eax, eax|ret|cmove eax, edx|ret", False),
        ("jump table without a limit", Sig(4, (4,)), "mov eax, ecx|lea rdx, [rip]   ; .table 6,8|movsxd rax, dword ptr [rdx + 4*rax]|add rax, rdx|jmp rax|int3|mov eax, 0x7|ret|mov eax, 0x7|ret", "mov eax, 0x7|ret", False),
        ("read-only data", Sig(8, ()), "mov rax, qword ptr [rip]   ; k_five|ret", "mov eax, 0x5|ret", True),
        ("read-only data wrong", Sig(8, ()), "mov rax, qword ptr [rip]   ; k_five|ret", "mov eax, 0x6|ret", False),
        ("local with the address of a local", ret64, "sub rsp, 0x48|lea rax, [rsp + 0x38]|mov qword ptr [rsp + 0x38], rcx|mov qword ptr [rsp + 0x28], rax|lea rcx, [rsp + 0x28]|call extern   ; f|mov rax, qword ptr [rsp + 0x38]|add rsp, 0x48|ret",
         "sub rsp, 0x68|lea rax, [rsp + 0x58]|mov qword ptr [rsp + 0x58], rcx|mov qword ptr [rsp + 0x48], rax|lea rcx, [rsp + 0x48]|call extern   ; f|mov rax, qword ptr [rsp + 0x58]|add rsp, 0x68|ret", True),
        ("local with the address of another local", ret64, "sub rsp, 0x48|lea rax, [rsp + 0x38]|mov qword ptr [rsp + 0x38], rcx|mov qword ptr [rsp + 0x28], rax|lea rcx, [rsp + 0x28]|call extern   ; f|mov rax, qword ptr [rsp + 0x38]|add rsp, 0x48|ret",
         "sub rsp, 0x68|lea rax, [rsp + 0x50]|mov qword ptr [rsp + 0x58], rcx|mov qword ptr [rsp + 0x48], rax|lea rcx, [rsp + 0x48]|call extern   ; f|mov rax, qword ptr [rsp + 0x58]|add rsp, 0x68|ret", False),
        ("write through an address read from a local", ret64, "sub rsp, 0x48|lea rax, [rsp + 0x38]|mov qword ptr [rsp + 0x38], rcx|mov qword ptr [rsp + 0x28], rax|lea rcx, [rsp + 0x28]|call extern   ; f|mov rdx, qword ptr [rsp + 0x28]|mov rax, qword ptr [rsp + 0x38]|mov qword ptr [rdx], 0x5|add rsp, 0x48|ret",
         "sub rsp, 0x68|lea rax, [rsp + 0x58]|mov qword ptr [rsp + 0x58], rcx|mov qword ptr [rsp + 0x48], rax|lea rcx, [rsp + 0x48]|call extern   ; f|mov rdx, qword ptr [rsp + 0x48]|mov qword ptr [rdx], 0x5|mov rax, qword ptr [rsp + 0x58]|add rsp, 0x68|ret", False),
        ("chosen local over a call", two, "push rbx|sub rsp, 0x30|lea rax, [rsp + 0x28]|mov rbx, rcx|test rcx, rcx|cmove rbx, rax|call extern   ; f|mov dword ptr [rbx], 0x5|xor eax, eax|add rsp, 0x30|pop rbx|ret",
         "push rbx|sub rsp, 0x50|lea rax, [rsp + 0x48]|mov rbx, rcx|test rcx, rcx|cmove rbx, rax|call extern   ; f|mov dword ptr [rbx], 0x5|xor eax, eax|add rsp, 0x50|pop rbx|ret", True),
        ("chosen local over a call wrong", two, "push rbx|sub rsp, 0x30|lea rax, [rsp + 0x28]|mov rbx, rcx|test rcx, rcx|cmove rbx, rax|call extern   ; f|mov dword ptr [rbx], 0x5|xor eax, eax|add rsp, 0x30|pop rbx|ret",
         "push rbx|sub rsp, 0x50|lea rax, [rsp + 0x48]|mov rbx, rcx|test rcx, rcx|cmove rbx, rax|call extern   ; f|mov dword ptr [rbx], 0x6|xor eax, eax|add rsp, 0x50|pop rbx|ret", False),
        ("smaller one before or after a call", two, "push rbx|push rdi|sub rsp, 0x28|mov rdi, rdx|mov rbx, rcx|cmp rcx, rdx|cmova rbx, rdx|call extern   ; f|mov rax, rbx|add rsp, 0x28|pop rdi|pop rbx|ret", "push rbx|push rdi|sub rsp, 0x28|mov rdi, rdx|mov rbx, rcx|call extern   ; f|mov rax, rbx|cmp rbx, rdi|cmova rax, rdi|add rsp, 0x28|pop rdi|pop rbx|ret", True),
        ("smaller one wrong", two, "push rbx|push rdi|sub rsp, 0x28|mov rdi, rdx|mov rbx, rcx|cmp rcx, rdx|cmova rbx, rdx|call extern   ; f|mov rax, rbx|add rsp, 0x28|pop rdi|pop rbx|ret", "push rbx|push rdi|sub rsp, 0x28|mov rdi, rdx|mov rbx, rcx|call extern   ; f|mov rax, rbx|cmp rbx, rdi|cmovb rax, rdi|add rsp, 0x28|pop rdi|pop rbx|ret", False),
        ("low byte before or after a call", two, "push rbx|sub rsp, 0x20|mov rbx, rdx|mov bl, 0x1|call extern   ; f|mov rax, rbx|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|mov rbx, rdx|call extern   ; f|and rbx, 0xffffffffffffff00|inc rbx|mov rax, rbx|add rsp, 0x20|pop rbx|ret", True),
        ("low byte wrong", two, "push rbx|sub rsp, 0x20|mov rbx, rdx|mov bl, 0x1|call extern   ; f|mov rax, rbx|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|mov rbx, rdx|call extern   ; f|and rbx, 0xffffffffffffff00|mov rax, rbx|add rsp, 0x20|pop rbx|ret", False),
        ("counter in other units", two, "push rbx|push rdi|push rsi|sub rsp, 0x20|mov rsi, rdx|xor ebx, ebx|xor edi, edi|mov rcx, rdi|call extern   ; f|inc rbx|add rdi, 0x8|cmp rbx, rsi|jb L7|xor eax, eax|add rsp, 0x20|pop rsi|pop rdi|pop rbx|ret", "push rbx|push rsi|sub rsp, 0x28|mov rsi, rdx|xor ebx, ebx|lea rcx, [8*rbx]|call extern   ; f|inc rbx|cmp rbx, rsi|jb L5|xor eax, eax|add rsp, 0x28|pop rsi|pop rbx|ret", True),
        ("counter in other units wrong", two, "push rbx|push rdi|push rsi|sub rsp, 0x20|mov rsi, rdx|xor ebx, ebx|xor edi, edi|mov rcx, rdi|call extern   ; f|inc rbx|add rdi, 0x4|cmp rbx, rsi|jb L7|xor eax, eax|add rsp, 0x20|pop rsi|pop rdi|pop rbx|ret", "push rbx|push rsi|sub rsp, 0x28|mov rsi, rdx|xor ebx, ebx|lea rcx, [8*rbx]|call extern   ; f|inc rbx|cmp rbx, rsi|jb L5|xor eax, eax|add rsp, 0x28|pop rsi|pop rbx|ret", False),
        ("sum in a loop", two, "lea rax, [rcx + rdx]|mov r8d, 0x100|sub r8d, eax|lea r9d, [r8 + rcx]|mov dword ptr [rcx], r9d|add rcx, 0x4|cmp rcx, rdx|jb L3|xor eax, eax|ret", "lea rax, [rcx + rdx]|mov r8d, 0x100|sub r8d, eax|add r8d, ecx|mov dword ptr [rcx], r8d|add rcx, 0x4|add r8d, 0x4|cmp rcx, rdx|jb L4|xor eax, eax|ret", True),
        ("sum in a loop wrong", two, "lea rax, [rcx + rdx]|mov r8d, 0x100|sub r8d, eax|lea r9d, [r8 + rcx]|mov dword ptr [rcx], r9d|add rcx, 0x4|cmp rcx, rdx|jb L3|xor eax, eax|ret", "lea rax, [rcx + rdx]|mov r8d, 0x100|sub r8d, eax|add r8d, ecx|mov dword ptr [rcx], r8d|add rcx, 0x4|add r8d, 0x5|cmp rcx, rdx|jb L4|xor eax, eax|ret", False),
        ("no value after a division by 0", two, "mov r8, rdx|mov rax, rcx|xor edx, edx|div r8|ret", "mov r8, rdx|xor eax, eax|test r8, r8|je L7|mov rax, rcx|xor edx, edx|div r8|ret", True),
        ("new division by 0", two, "mov r8, rdx|xor eax, eax|test r8, r8|je L7|mov rax, rcx|xor edx, edx|div r8|ret", "mov r8, rdx|mov rax, rcx|xor edx, edx|div r8|ret", False),
        ("write before a pure function", two, "push rbx|sub rsp, 0x20|mov rbx, rcx|mov ecx, edx|mov dword ptr [rbx], 0x1|call extern   ; htons|add rsp, 0x20|pop rbx|ret",
         "push rbx|sub rsp, 0x20|mov rbx, rcx|mov ecx, edx|call extern   ; htons|mov dword ptr [rbx], 0x1|add rsp, 0x20|pop rbx|ret", True),
        ("other write around a pure function", two, "push rbx|sub rsp, 0x20|mov rbx, rcx|mov ecx, edx|mov dword ptr [rbx], 0x1|call extern   ; htons|add rsp, 0x20|pop rbx|ret",
         "push rbx|sub rsp, 0x20|mov rbx, rcx|mov ecx, edx|call extern   ; htons|mov dword ptr [rbx], 0x2|add rsp, 0x20|pop rbx|ret", False),
        ("bool in al", Sig(4, (8,)), "test rcx, rcx|sete al|ret", "xor eax, eax|test rcx, rcx|sete al|ret", True),
        ("nothing returned after free", Sig(8, (8,)), "push rbx|sub rsp, 0x20|call extern   ; free|test rax, rax|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|call extern   ; free|xor eax, eax|add rsp, 0x20|pop rbx|ret", True),
        ("result of malloc", Sig(8, (8,)), "push rbx|sub rsp, 0x20|call extern   ; malloc|test rax, rax|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|call extern   ; malloc|xor eax, eax|add rsp, 0x20|pop rbx|ret", False),
        ("frame size wrong", ret64, "sub rsp, 0x28|call extern   ; f|add rsp, 0x28|ret", "sub rsp, 0x29|call extern   ; f|add rsp, 0x28|ret", False),
        ("memset in two pieces", ret64, "push rbx|sub rsp, 0x20|mov rbx, rcx|add rcx, 0x8|xor edx, edx|mov r8d, 0x58|call extern   ; memset|mov rax, rbx|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|mov rbx, rcx|mov dword ptr [rcx + 0x8], 0x0|add rcx, 0xc|xor edx, edx|mov r8d, 0x54|call extern   ; memset|mov rax, rbx|add rsp, 0x20|pop rbx|ret", True),
        ("write before or after memset", ret64, "push rbx|sub rsp, 0x20|mov rbx, rcx|mov qword ptr [rcx], 0x7|add rcx, 0x8|xor edx, edx|mov r8d, 0x58|call extern   ; memset|mov rax, qword ptr [rbx + 0x10]|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|mov rbx, rcx|add rcx, 0x8|xor edx, edx|mov r8d, 0x58|call extern   ; memset|mov qword ptr [rbx], 0x7|xor eax, eax|add rsp, 0x20|pop rbx|ret", True),
        ("memset over a write", ret64, "push rbx|sub rsp, 0x20|mov rbx, rcx|mov qword ptr [rcx + 0x8], 0x7|add rcx, 0x8|xor edx, edx|mov r8d, 0x58|call extern   ; memset|mov rax, rbx|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|mov rbx, rcx|add rcx, 0x8|xor edx, edx|mov r8d, 0x58|call extern   ; memset|mov qword ptr [rbx + 0x8], 0x7|mov rax, rbx|add rsp, 0x20|pop rbx|ret", False),
        ("memset too short", ret64, "push rbx|sub rsp, 0x20|mov rbx, rcx|add rcx, 0x8|xor edx, edx|mov r8d, 0x58|call extern   ; memset|mov rax, rbx|add rsp, 0x20|pop rbx|ret", "push rbx|sub rsp, 0x20|mov rbx, rcx|add rcx, 0xc|xor edx, edx|mov r8d, 0x54|call extern   ; memset|mov rax, rbx|add rsp, 0x20|pop rbx|ret", False),
        ("shifted index", two, "mov eax, edx|lea rax, [rax + 8*rax]|mov qword ptr [rcx + 8*rax + 0x20], 0x0|mov eax, 0x1|ret", "mov eax, edx|shl rax, 0x3|lea rdx, [rax + 8*rax]|mov qword ptr [rcx + rdx + 0x20], 0x0|mov eax, 0x1|ret", True),
        ("shifted index wrong", two, "mov eax, edx|lea rax, [rax + 8*rax]|mov qword ptr [rcx + 8*rax + 0x20], 0x0|mov eax, 0x1|ret", "mov eax, edx|shl rax, 0x4|lea rdx, [rax + 8*rax]|mov qword ptr [rcx + rdx + 0x20], 0x0|mov eax, 0x1|ret", False),
        ("table index in two ways", two, "mov eax, edx|lea rax, [rax + 4*rax]|cmp dword ptr [rcx + 4*rax], 0x0|je L6|mov eax, 0x1|ret|xor eax, eax|ret", "mov eax, edx|shl rax, 0x2|mov r8, rax|add r8, rax|add r8, rax|add r8, rax|add r8, rax|cmp dword ptr [rcx + r8], 0x0|jne L11|xor eax, eax|ret|mov eax, 0x1|ret", True),
        ("another table entry", two, "mov eax, edx|lea rax, [rax + 4*rax]|cmp dword ptr [rcx + 4*rax], 0x0|je L6|mov eax, 0x1|ret|xor eax, eax|ret", "mov eax, edx|shl rax, 0x2|mov r8, rax|add r8, rax|add r8, rax|add r8, rax|add r8, rax|cmp dword ptr [rcx + r8 + 0x4], 0x0|jne L11|xor eax, eax|ret|mov eax, 0x1|ret", False),
        ("counter as pointer", ret64, "mov eax, 0x30|mov word ptr [rcx + 4*rax - 0x4], 0x0|mov word ptr [rcx + 4*rax], 0x0|add rax, 0x2|cmp rax, 0x14e|jne L1|ret", "lea rax, [rcx + 0xbc]|mov edx, 0x11e|mov word ptr [rax], 0x0|mov word ptr [rax + 0x4], 0x0|add rax, 0x8|add rdx, -0x2|jne L2|mov eax, 0x14e|ret", True),
        ("counter as pointer, one round less", ret64, "mov eax, 0x30|mov word ptr [rcx + 4*rax - 0x4], 0x0|mov word ptr [rcx + 4*rax], 0x0|add rax, 0x2|cmp rax, 0x14e|jne L1|ret", "lea rax, [rcx + 0xbc]|mov edx, 0x11c|mov word ptr [rax], 0x0|mov word ptr [rax + 0x4], 0x0|add rax, 0x8|add rdx, -0x2|jne L2|mov eax, 0x14e|ret", False),
        ("counter as pointer, other place", ret64, "mov eax, 0x30|mov word ptr [rcx + 4*rax - 0x4], 0x0|mov word ptr [rcx + 4*rax], 0x0|add rax, 0x2|cmp rax, 0x14e|jne L1|ret", "lea rax, [rcx + 0xc0]|mov edx, 0x11e|mov word ptr [rax], 0x0|mov word ptr [rax + 0x4], 0x0|add rax, 0x8|add rdx, -0x2|jne L2|mov eax, 0x14e|ret", False),
        ("tests in another order behind writes", two, "mov dword ptr [rcx], 0x1|mov dword ptr [rcx + 0x4], 0x2|movzx eax, byte ptr [rdx]|cmp eax, 0x7|je L8|cmp eax, 0x9|je L10|xor eax, eax|ret|mov eax, 0x1|ret|mov eax, 0x2|ret",
         "mov dword ptr [rcx + 0x4], 0x2|mov dword ptr [rcx], 0x1|movzx eax, byte ptr [rdx]|cmp eax, 0x9|je L8|cmp eax, 0x7|je L10|xor eax, eax|ret|mov eax, 0x2|ret|mov eax, 0x1|ret", True),
        ("tests in another order, one write missing", two, "mov dword ptr [rcx], 0x1|mov dword ptr [rcx + 0x4], 0x2|movzx eax, byte ptr [rdx]|cmp eax, 0x7|je L8|cmp eax, 0x9|je L10|xor eax, eax|ret|mov eax, 0x1|ret|mov eax, 0x2|ret",
         "movzx eax, byte ptr [rdx]|mov dword ptr [rcx + 0x4], 0x2|mov dword ptr [rcx], 0x1|cmp eax, 0x9|je L8|cmp eax, 0x7|je L10|xor eax, eax|ret|mov eax, 0x2|ret|mov eax, 0x1|ret", False),
        ("kept in a place that no local of the original has", two, "push rbx|sub rsp, 0x30|mov rbx, rcx|lea rcx, [rsp + 0x20]|call extern   ; g|mov rax, rbx|add rsp, 0x30|pop rbx|ret",
         "sub rsp, 0x58|mov qword ptr [rsp + 0x20], rcx|lea rcx, [rsp + 0x40]|call extern   ; g|mov rax, qword ptr [rsp + 0x20]|add rsp, 0x58|ret", True),
        ("kept in a place that the called function may write", two, "push rbx|sub rsp, 0x30|mov rbx, rcx|lea rcx, [rsp + 0x20]|call extern   ; g|mov rax, rbx|add rsp, 0x30|pop rbx|ret",
         "sub rsp, 0x58|mov qword ptr [rsp + 0x48], rcx|lea rcx, [rsp + 0x40]|call extern   ; g|mov rax, qword ptr [rsp + 0x48]|add rsp, 0x58|ret", False),
        ("not above, the other way round", two, "xor eax, eax|cmp rcx, rdx|setbe al|ret", "xor eax, eax|cmp rdx, rcx|setae al|ret", True),
        ("not above against below", two, "xor eax, eax|cmp rcx, rdx|setbe al|ret", "xor eax, eax|cmp rdx, rcx|seta al|ret", False),
        ("flag in the lowest byte only", two, "push rbx|sub rsp, 0x20|test rcx, rcx|je L6|mov bl, 0x1|jmp L7|xor ebx, ebx|call extern   ; f|movzx eax, bl|add rsp, 0x20|pop rbx|ret", "push rsi|sub rsp, 0x20|test rcx, rcx|je L6|mov sil, 0x1|jmp L7|xor esi, esi|call extern   ; f|movzx eax, sil|add rsp, 0x20|pop rsi|ret", True),
        ("flag in the lowest byte, read as a whole", two, "push rbx|sub rsp, 0x20|test rcx, rcx|je L6|mov bl, 0x1|jmp L7|xor ebx, ebx|call extern   ; f|movzx eax, bl|add rsp, 0x20|pop rbx|ret", "push rsi|sub rsp, 0x20|test rcx, rcx|je L6|mov sil, 0x1|jmp L7|xor esi, esi|call extern   ; f|mov eax, esi|add rsp, 0x20|pop rsi|ret", False),
        ("write that is written again later", Sig(8, (8, 8, 8)), "mov dword ptr [rcx], 0x5|mov dword ptr [rdx], 0x6|mov dword ptr [rcx], 0x7|mov eax, dword ptr [r8]|ret",
         "mov dword ptr [rdx], 0x6|mov dword ptr [rcx], 0x7|mov eax, dword ptr [r8]|ret", True),
        ("write that is written again later, another order", Sig(8, (8, 8, 8)), "mov dword ptr [rcx], 0x5|mov dword ptr [rdx], 0x6|mov dword ptr [rcx], 0x7|mov eax, dword ptr [r8]|ret",
         "mov dword ptr [rcx], 0x7|mov dword ptr [rdx], 0x6|mov eax, dword ptr [r8]|ret", False),
        ("bool in al wrong", Sig(4, (8,)), "test rcx, rcx|sete al|ret", "xor eax, eax|test rcx, rcx|setne al|ret", False),
        ("whole result needed", Sig(4, (8,)), "xor eax, eax|test rcx, rcx|sete al|ret", "test rcx, rcx|sete al|ret", False),
        ("write before another function", two, "push rbx|sub rsp, 0x20|mov rbx, rcx|mov ecx, edx|mov dword ptr [rbx], 0x1|call extern   ; f|add rsp, 0x20|pop rbx|ret",
         "push rbx|sub rsp, 0x20|mov rbx, rcx|mov ecx, edx|call extern   ; f|mov dword ptr [rbx], 0x1|add rsp, 0x20|pop rbx|ret", False),
        ("chosen local", two, "sub rsp, 0x38|lea rax, [rsp + 0x28]|test rcx, rcx|cmove rcx, rax|mov dword ptr [rcx], 0x5|mov eax, 0x1|add rsp, 0x38|ret",
         "sub rsp, 0x18|test rcx, rcx|je L4|mov dword ptr [rcx], 0x5|mov eax, 0x1|add rsp, 0x18|ret", True),
        ("chosen local wrong", two, "sub rsp, 0x38|lea rax, [rsp + 0x28]|test rcx, rcx|cmove rcx, rax|mov dword ptr [rcx], 0x5|mov eax, 0x1|add rsp, 0x38|ret",
         "sub rsp, 0x18|test rcx, rcx|je L4|mov dword ptr [rcx], 0x6|mov eax, 0x1|add rsp, 0x18|ret", False),
        ("constant on one way", two, "push rbx|sub rsp, 0x20|xor ebx, ebx|test rdx, rdx|je L7|mov rbx, rdx|call extern   ; f|mov rax, rbx|add rsp, 0x20|pop rbx|ret".replace("je L7", "je L6"),
         "push rsi|sub rsp, 0x20|mov rsi, rdx|call extern   ; f|mov rax, rsi|add rsp, 0x20|pop rsi|ret", True),
        ("overflow of a product", two, "mov rax, rcx|mul rdx|seto cl|test cl, cl|jne L6|ret|xor eax, eax|ret", "mov rax, rcx|mul rdx|jno L4|xor eax, eax|ret", True),
        ("overflow with a factor 0 cannot be", two, "mov rax, rcx|mul rdx|seto r9b|test rcx, rcx|je L11|test r9b, r9b|je L11|sub rsp, 0x28|call extern   ; f|add rsp, 0x28|ret|xor eax, eax|ret",
         "mov rax, rcx|mul rdx|jno L7|sub rsp, 0x28|call extern   ; f|add rsp, 0x28|ret|xor eax, eax|ret", True),
        ("overflow with a factor 0 wrong", two, "mov rax, rcx|mul rdx|seto r9b|test rcx, rcx|je L11|test r9b, r9b|je L11|sub rsp, 0x28|call extern   ; f|add rsp, 0x28|ret|xor eax, eax|ret",
         "mov rax, rcx|mul rdx|jo L7|sub rsp, 0x28|call extern   ; f|add rsp, 0x28|ret|xor eax, eax|ret", False),
        ("overflow of a product wrong", two, "mov rax, rcx|mul rdx|seto cl|test cl, cl|jne L6|ret|xor eax, eax|ret", "mov rax, rcx|mul rdx|jo L4|xor eax, eax|ret", False),
        ("signed overflow", two, "imul rcx, rdx|seto al|movzx eax, al|ret", "mov rax, rdx|imul rcx|seto al|movzx eax, al|ret", True),
        ("signed is not unsigned overflow", two, "imul rcx, rdx|seto al|movzx eax, al|ret", "mov rax, rdx|mul rcx|seto al|movzx eax, al|ret", False),
        ("old flags after a 16-bit product", two, "cmp rcx, rdx|imul cx, dx|setb al|movzx eax, al|ret", "cmp rcx, rdx|setb al|movzx eax, al|ret", False),
        ("flags of before the product", two, "cmp rcx, rdx|imul rcx, rdx|sete al|movzx eax, al|ret", "cmp rcx, rdx|sete al|movzx eax, al|ret", False),
        ("xor number", Sig(8, (8, 8)), "xor ecx, 0x9e3779b1|mov eax, ecx|imul eax, edx|ret", "mov eax, 0x9e3779b1|xor eax, ecx|imul eax, edx|ret", True),
        ("xor other number", Sig(8, (8, 8)), "xor ecx, 0x9e3779b1|mov eax, ecx|imul eax, edx|ret", "xor ecx, 0x9e3779b3|mov eax, ecx|imul eax, edx|ret", False),
        ("high byte", Sig(4, (4,)), "mov eax, ecx|movzx eax, ah|ret", "mov eax, ecx|shr eax, 0x8|movzx eax, al|ret", True),
        ("high byte wrong", Sig(4, (4,)), "mov eax, ecx|movzx eax, ah|ret", "movzx eax, cl|ret", False),
        ("product in memory", Sig(0, (8, 8, 8)), "imul rdx, rcx|imul rdx, r8|mov qword ptr [rcx], rdx|ret", "mov rax, r8|imul rax, rdx|imul rax, rcx|mov qword ptr [rcx], rax|ret", True),
        ("product wrong", Sig(0, (8, 8, 8)), "imul rdx, rcx|imul rdx, r8|mov qword ptr [rcx], rdx|ret", "mov rax, r8|imul rax, rdx|imul rax, r8|mov qword ptr [rcx], rax|ret", False),
        ("sum of decimals", Sig(0, (8,)), "movss xmm0, dword ptr [rcx]|addss xmm0, dword ptr [rcx + 0x4]|movss dword ptr [rcx], xmm0|ret",
         "movss xmm1, dword ptr [rcx + 0x4]|addss xmm1, dword ptr [rcx]|movss dword ptr [rcx], xmm1|ret", True),
        ("difference of decimals", Sig(0, (8,)), "movss xmm0, dword ptr [rcx]|subss xmm0, dword ptr [rcx + 0x4]|movss dword ptr [rcx], xmm0|ret",
         "movss xmm1, dword ptr [rcx + 0x4]|subss xmm1, dword ptr [rcx]|movss dword ptr [rcx], xmm1|ret", False),
        ("narrow", Sig(4, (4,)), "mov eax, ecx|shr eax, 0x3|ret", "mov ecx, ecx|shr rcx, 0x3|mov rax, rcx|ret", True),
        ("narrow wrong", Sig(8, (4,)), "mov eax, ecx|shr eax, 0x3|ret", "shr rcx, 0x3|mov rax, rcx|ret", False),
    ]
    errors = []
    tmp = OUT / "self_test"
    tmp.mkdir(parents=True, exist_ok=True)
    for name, sig, x, y, want in cases:
        pair = []
        for s, t in (("a", x), ("b", y)):
            f = tmp / f"{s}.txt"
            f.write_text("\n".join(f"{i}: {ln}" for i, ln in enumerate(t.split("|"))) + "\n", encoding="utf-8")
            pair.append(parse(f))
        try:
            Prover(pair[0], pair[1], sig, {"f": Sig(8, (8,))}, {}, time.time() + 20, None, {"k_five": (5).to_bytes(8, "little")}).prove()
            got, why = True, ""
        except Unproven as e:
            got, why = False, str(e)
        if got != want:
            errors.append(f"{name}: {'equivalent' if got else 'unproven ' + why}")
    reads = {
        "plain": ("mov eax, ecx|add rax, r8|ret", "rcx r8"),
        "large_frame": ("mov eax, 0x4050|call extern   ; __chkstk|sub rsp, rax|mov rax, rdx|add rsp, 0x4050|ret", "rdx"),
        "left_over": ("sub rsp, 0x28|call extern   ; plain|add rax, r9|add rsp, 0x28|ret", "rcx r8"),
        "one_path": ("test rcx, rcx|je L3|mov edx, 0x1|mov rax, rdx|ret", "rcx rdx"),
        "part": ("mov dl, 0x1|movzx eax, dl|mov r8d, 0x2|xor r9d, r9d|add eax, r8d|add eax, r9d|ret", ""),
        "part_wrong": ("mov dl, 0x1|mov eax, edx|sete r8b|add rax, r8|movzx r9d, r9b|add rax, r9|ret", "rdx r8 r9"),
        "byte": ("test ecx, ecx|sete r8b|setne r9b|or r9b, r8b|movzx eax, r9b|ret", "rcx"),
        "pointer": ("jmp rax", "rcx rdx r8 r9"),
        "unknown": ("jmp extern   ; g", "rcx rdx r8 r9"),
    }
    code = {}
    for name, (x, _want) in reads.items():
        (tmp / "a.txt").write_text("\n".join(f"{i}: {ln}" for i, ln in enumerate(x.split("|"))) + "\n", encoding="utf-8")
        code["u", name] = parse(tmp / "a.txt")
    for (_u, name), got in reads_of(code).items():
        if got != {f"r_{r}" for r in reads[name][1].split()}:
            errors.append(f"arguments read by {name}: {sorted(got)}")
    print("\n".join(errors) or "ASM_EQUIV_SELF_TEST: PASS")
    return bool(errors)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    sys.setrecursionlimit(20000)
    if sys.argv[1:2] == ["--mutants"]:
        gentle()
        raise SystemExit(mutants(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos", default="")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--seconds", type=int, default=8, help="time for one function")
    ap.add_argument("--longest", type=int, default=400, help="instructions of the longer listing")
    ap.add_argument("--survey", action="store_true", help="all problems of all functions, in one run")
    ap.add_argument("--left", action="store_true", help="like --survey, but only what the last survey could not prove (same listings)")
    ap.add_argument("--sample", type=int, default=0, metavar="N", help="try N functions that are not proven yet")
    ap.add_argument("--only", default="", metavar="NAMES", help="these functions, or `smallest` with --sample N for the N smallest open ones")
    ap.add_argument("--offset", type=int, default=0, help="another sample")
    ap.add_argument("--part", default="", metavar="K/N", help="only part K of N of a survey, written to partK.json")
    ap.add_argument("--join", default="", metavar="FOLDER", help="put the parts together and count")
    ap.add_argument("--slow", type=int, default=0, metavar="K", help="only function K of slow.json, killed after --minutes")
    ap.add_argument("--planted", type=int, default=0, metavar="K", help="six planted mistakes in function K of planted.json")
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--merge", default="", metavar="FOLDER", help="put what --slow has proven into survey.json")
    ap.add_argument("--again", action="store_true", help="also prove what was proven before")
    args = ap.parse_args()
    if args.self_test:
        raise SystemExit(self_test())
    if args.slow:
        raise SystemExit(slow(args.slow, args.minutes))
    if args.planted:
        raise SystemExit(slow_planted(args.planted, args.minutes))
    if args.merge:
        raise SystemExit(merge(Path(args.merge)))
    if args.join:
        raise SystemExit(join(Path(args.join)))
    if args.sample or args.only:
        raise SystemExit(sample(args.sample or 5, args.offset, args.seconds, args.longest, args.only))
    if args.survey or args.left:
        raise SystemExit(survey(args.repos.split(","), args.seconds, args.longest, args.left, args.part))
    for name in filter(None, args.repos.split(",")):
        print(name, json.dumps(check(name, args.seconds, args.longest, args.again)), flush=True)
