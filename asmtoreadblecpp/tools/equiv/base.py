"""Numbers, the state of one side, small helpers for expressions, and reading a listing. Everything here is also a name of asm_equiv."""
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
LIBRARY = {"_errno": 0, "strerror": 1, "write": 3, "_write": 3, "read": 3, "_read": 3, "close": 1, "_close": 1, "_lseeki64": 3, "lseek": 3, "_strdup": 1, "abort": 0, "clock": 0,
           "wcstombs": 3, "mbstowcs": 3, "open": 3, "_open": 3, "_wopen": 3}
READS_ONLY = frozenset({"memcmp", "memchr", "strlen", "strnlen", "strcmp", "strncmp", "strchr", "strrchr", "strstr", "wcslen"})      # these write nothing, and read only what their arguments point to
FIRST_ARG = frozenset({"memcpy", "memmove", "memset"})   # these return their first argument
PATIENCE = int(os.environ.get("ASM_EQUIV_PATIENCE", "1"))     # factor for the time of one question
SOLVER_MS = 400 * PATIENCE
JOBS = int(os.environ.get("ASM_EQUIV_JOBS", "6"))     # processes at the same time, all with low priority
WAY: int | None = None      # the attempt to use for planted mistakes
SHARE = False           # whether all attempts together get the time of one function, instead of each
PATH_MS = 150 * PATIENCE         # for the question whether a branch can be taken
KEEP = 150            # parts of the largest value that is remembered at a meeting point
AHEAD = 9             # rounds that one side may run a loop while the other is already behind it
WAYS_IN = 8         # ways into one loop that go round once before the values are compared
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


GIVES_NOTHING = frozenset(("free", "exit", "abort", "qsort"))
GIVES_INT = frozenset(("snprintf", "sprintf", "printf", "fprintf", "vsnprintf", "memcmp", "strcmp", "strncmp", "fclose", "fseek", "fflush", "ferror", "feof", "fputc", "fgetc", "puts", "toupper", "tolower", "abs", "atoi"))
PURE = frozenset(("htons", "htonl", "ntohs", "ntohl"))
FILLED: dict[str, tuple[z3.ArrayRef, z3.BitVecRef, int, z3.BitVecRef]] = {}      # memory after a memset -> (memory before, address, length, byte)
READ_ONLY = z3.Array("read-only", z3.BitVecSort(64), z3.BitVecSort(8))
RETURNED = -7       # the place "after" a tail call

__all__ = [n for n in list(globals()) if not n.startswith("__") and n not in ("annotations", "SHARE", "WAY")]
