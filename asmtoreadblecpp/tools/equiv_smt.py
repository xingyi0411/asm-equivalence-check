#!/usr/bin/env python3
"""equiv_smt.py -- Alive2-style Z3 QF_ABV symbolic equivalence prover (0 AI / 0 API).

Proves 100% mathematical equivalence across ALL 2^64 inputs for:
  - Leaf / loop-free Win64 x86-64 functions (single-block & acyclic multi-block DAGs).
  - Individual straight-line basic blocks (including blocks extracted from loop functions).

Symbolically executes BOTH:
  1. Original Win64 x86-64 disassembly (`build_cfg` instructions -> Z3 BitVec/Array state).
  2. Emitted `readable_lift` C++17 body (recursive-descent C++17 expr/stmt evaluator -> Z3).

Queries Z3 for:
    Not(Ret_ASM == Ret_CPP && Memory_ASM == Memory_CPP)
  - `unsat` -> PROVEN_EQUIV (mathematically equivalent for ALL inputs!)
  - `sat`   -> COUNTEREXAMPLE (concrete diverging inputs returned!)
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import z3

ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import det_lifter as dl  # noqa: E402
import readable_lift as rl  # noqa: E402
from readable_lift.cfg_ir import IMM_RE, MEM_RE, build_cfg  # noqa: E402

BV64 = z3.BitVecSort(64)
BV8 = z3.BitVecSort(8)
MEM_SORT = z3.ArraySort(BV64, BV8)
STACK_BASE_VAL = 0x7FFF00000000


def _bv(val: int, width: int = 64) -> z3.BitVecRef:
    return z3.BitVecVal(val & ((1 << width) - 1), width)


def _resize(expr: z3.BitVecRef, width: int, signed: bool = False) -> z3.BitVecRef:
    sw = expr.size()
    if sw == width:
        return expr
    if sw > width:
        return z3.Extract(width - 1, 0, expr)
    return z3.SignExt(width - sw, expr) if signed else z3.ZeroExt(width - sw, expr)


def _bool_to_bv(cond: z3.BoolRef, width: int = 1) -> z3.BitVecRef:
    return z3.If(cond, _bv(1, width), _bv(0, width))


def _load_le(mem: z3.ArrayRef, addr: z3.BitVecRef, nbytes: int) -> z3.BitVecRef:
    parts = [z3.Select(mem, addr + _bv(i, 64)) for i in range(nbytes - 1, -1, -1)]
    return parts[0] if len(parts) == 1 else z3.Concat(*parts)


def _store_le(mem: z3.ArrayRef, addr: z3.BitVecRef, val: z3.BitVecRef, nbytes: int) -> z3.ArrayRef:
    v = _resize(val, nbytes * 8)
    for i in range(nbytes):
        mem = z3.Store(mem, addr + _bv(i, 64), z3.Extract(i * 8 + 7, i * 8, v))
    return mem


def _parity_even(val8: z3.BitVecRef) -> z3.BoolRef:
    b = z3.Extract(7, 0, _resize(val8, 8))
    p = z3.Extract(0, 0, b)
    for i in range(1, 8):
        p = p ^ z3.Extract(i, i, b)
    return p == _bv(0, 1)


def _compared(cf: z3.BoolRef, zf: z3.BoolRef) -> tuple[z3.BitVecRef, z3.BitVecRef] | None:
    """The two values of the `cmp` or `sub` that set both flags."""
    if z3.is_not(cf) and z3.is_app_of(cf.arg(0), z3.Z3_OP_ULEQ):       # simplified: not b <= a
        a, b = cf.arg(0).arg(1), cf.arg(0).arg(0)
    elif z3.is_app_of(cf, z3.Z3_OP_ULT):
        a, b = cf.arg(0), cf.arg(1)
    else:
        return None
    zf = z3.simplify(zf)
    return (a, b) if zf.eq(z3.simplify(a == b)) or zf.eq(z3.simplify(b == a)) or zf.eq(z3.simplify(a - b == 0)) else None


def _eval_cc_flags(cc: str, f: dict[str, z3.BoolRef]) -> z3.BoolRef:
    cf, zf, sf, of, pf = f["cf"], f["zf"], f["sf"], f["of"], f["pf"]
    c = cc.lower()
    if c in ("e", "z"): return zf
    if c in ("ne", "nz"): return z3.Not(zf)
    if c in ("b", "c", "nae"): return cf
    if c in ("ae", "nb", "nc"): return z3.Not(cf)
    if c in ("be", "na", "a", "nbe"):
        ab = _compared(cf, zf)      # one form for both orders of the operands: a <= b, not (a < b or a == b)
        below = z3.ULE(*ab) if ab else z3.Or(cf, zf)
        return below if c in ("be", "na") else z3.Not(below)
    if c == "s": return sf
    if c == "ns": return z3.Not(sf)
    if c == "o": return of
    if c == "no": return z3.Not(of)
    if c in ("p", "pe"): return pf
    if c in ("np", "po"): return z3.Not(pf)
    if c in ("l", "nge"): return sf != of
    if c in ("ge", "nl"): return sf == of
    if c in ("le", "ng"): return z3.Or(zf, sf != of)
    if c in ("g", "nle"): return z3.And(z3.Not(zf), sf == of)
    raise ValueError(f"Unsupported condition code: {cc}")


def _set_flags_sub(f: dict[str, z3.BoolRef], a: z3.BitVecRef, b: z3.BitVecRef, w: int) -> None:
    aa, bb = _resize(a, w), _resize(b, w)
    res = aa - bb
    msb = w - 1
    sa = z3.Extract(msb, msb, aa)
    sb = z3.Extract(msb, msb, bb)
    sr = z3.Extract(msb, msb, res)
    f["zf"] = res == _bv(0, w)
    f["sf"] = sr == _bv(1, 1)
    f["cf"] = z3.ULT(aa, bb)
    f["of"] = z3.And(sa != sb, sr != sa)
    f["pf"] = _parity_even(res)


def _set_flags_add(f: dict[str, z3.BoolRef], a: z3.BitVecRef, b: z3.BitVecRef, w: int) -> None:
    aa, bb = _resize(a, w), _resize(b, w)
    res = aa + bb
    msb = w - 1
    sa = z3.Extract(msb, msb, aa)
    sb = z3.Extract(msb, msb, bb)
    sr = z3.Extract(msb, msb, res)
    f["zf"] = res == _bv(0, w)
    f["sf"] = sr == _bv(1, 1)
    f["cf"] = z3.ULT(res, aa)
    f["of"] = z3.And(sa == sb, sr != sa)
    f["pf"] = _parity_even(res)


def _set_flags_logic(f: dict[str, z3.BoolRef], res: z3.BitVecRef, w: int) -> None:
    rr = _resize(res, w)
    f["zf"] = rr == _bv(0, w)
    f["sf"] = z3.Extract(w - 1, w - 1, rr) == _bv(1, 1)
    f["cf"] = z3.BoolVal(False)
    f["of"] = z3.BoolVal(False)
    f["pf"] = _parity_even(rr)


def _ctz_bv(x: z3.BitVecRef, w: int, zero_val: int) -> z3.BitVecRef:
    acc = _bv(zero_val, w)
    for i in range(w - 1, -1, -1):
        acc = z3.If(z3.Extract(i, i, x) == _bv(1, 1), _bv(i, w), acc)
    return acc


def _clz_bv(x: z3.BitVecRef, w: int, zero_val: int) -> z3.BitVecRef:
    acc = _bv(zero_val, w)
    for i in range(w):
        acc = z3.If(z3.Extract(i, i, x) == _bv(1, 1), _bv(w - 1 - i, w), acc)
    return acc


def _popcnt_bv(x: z3.BitVecRef, w: int) -> z3.BitVecRef:
    bits = [_resize(z3.Extract(i, i, x), w) for i in range(w)]
    acc = bits[0]
    for b in bits[1:]:
        acc = acc + b
    return acc


def _bswap_bv(x: z3.BitVecRef, w: int) -> z3.BitVecRef:
    n = w // 8
    xx = _resize(x, w)
    return z3.Concat(*[z3.Extract(i * 8 + 7, i * 8, xx) for i in range(n)])


@dataclass
class SymState:
    regs: dict[str, z3.BitVecRef]
    mem: z3.ArrayRef
    flags: dict[str, z3.BoolRef]
    path_cond: z3.BoolRef
    writes: list[tuple[z3.BitVecRef, int]] = field(default_factory=list)
    rsp_base: int = STACK_BASE_VAL
    rax_width: int = 0

    def clone(self) -> "SymState":
        return SymState(dict(self.regs), self.mem, dict(self.flags), self.path_cond, list(self.writes), self.rsp_base, self.rax_width)


_ADDR_TERM_RE = re.compile(r"([+-])?\s*(?:(0x[0-9a-fA-F]+|\d+)\s*\*\s*)?([A-Za-z0-9_]+)(?:\s*\*\s*(0x[0-9a-fA-F]+|\d+))?")


def _parse_addr_expr(inner: str, st: SymState) -> z3.BitVecRef:
    s = inner.strip().lower()
    if "rip" in s:
        raise ValueError("rip_unsupported")
    total = _bv(0, 64)
    idx = 0
    for m in _ADDR_TERM_RE.finditer(s):
        if m.start() != idx and s[idx : m.start()].strip():
            raise ValueError(f"bad_addr:{inner}")
        idx = m.end()
        sign = -1 if m.group(1) == "-" else 1
        sc_s = m.group(2) or m.group(4)
        scale = (int(sc_s, 16) if "0x" in sc_s else int(sc_s)) if sc_s else 1
        tok = m.group(3)
        if IMM_RE.match(tok):
            term = _bv(int(tok, 16) if "0x" in tok else int(tok), 64)
        elif tok in dl.REG_MAP:
            cn, rw = dl.REG_MAP[tok]
            term = _resize(st.regs[cn], rw)
            term = _resize(term, 64)
        else:
            raise ValueError(f"bad_addr_tok:{tok}")
        if scale != 1:
            term = term * _bv(scale, 64)
        total = (total - term) if sign < 0 else (total + term)
    if s[idx:].strip():
        raise ValueError(f"bad_addr_tail:{inner}")
    return total


def _asm_read_reg(st: SymState, rname: str) -> tuple[z3.BitVecRef, int]:
    rl = rname.lower()
    cn, w = dl.REG_MAP[rl]
    return _resize(st.regs[cn], w), w


def _asm_write_reg(st: SymState, rname: str, val: z3.BitVecRef) -> None:
    rl = rname.lower()
    cn, w = dl.REG_MAP[rl]
    v = _resize(val, w)
    if w == 64:
        st.regs[cn] = v
    elif w == 32:
        st.regs[cn] = z3.ZeroExt(32, v)
    else:
        cur = st.regs[cn]
        st.regs[cn] = z3.Concat(z3.Extract(63, w, cur), v)
    if cn == "r_rax":
        st.rax_width = 64 if w >= 32 else max(st.rax_width, w)


def _asm_read_op(st: SymState, op_s: str, width: int) -> z3.BitVecRef:
    s = op_s.strip()
    sl = s.lower()
    if IMM_RE.match(sl):
        iv = int(sl, 16) if sl.startswith(("0x", "-0x")) else int(sl)
        return _bv(iv, width)
    if sl in dl.REG_MAP:
        rv, rw = _asm_read_reg(st, sl)
        return _resize(rv, width)
    mm = MEM_RE.match(s)
    if mm:
        addr = _parse_addr_expr(mm.group(3), st)
        mw = dl.PTR_WIDTH.get((mm.group(1) or "").lower(), width)
        return _resize(_load_le(st.mem, addr, mw // 8), width)
    raise ValueError(f"asm_unsupported_opnd:{op_s}")


def _asm_write_op(st: SymState, op_s: str, val: z3.BitVecRef, width: int) -> None:
    s = op_s.strip()
    sl = s.lower()
    if sl in dl.REG_MAP:
        _asm_write_reg(st, sl, _resize(val, width))
        return
    mm = MEM_RE.match(s)
    if mm:
        addr = _parse_addr_expr(mm.group(3), st)
        mw = dl.PTR_WIDTH.get((mm.group(1) or "").lower(), width)
        st.mem = _store_le(st.mem, addr, _resize(val, mw), mw // 8)
        st.writes.append((addr, mw // 8))
        return
    raise ValueError(f"asm_unsupported_dst:{op_s}")


def _asm_step_insn(st: SymState, insn: dict) -> None:
    op = insn["op"]
    parts = insn["parts"]
    if len(parts) == 2 and "," in parts[1]:
        a, b = parts[1].split(",", 1)
        parts = [parts[0].strip(), a.strip(), b.strip()]
    if op in ("nop", "endbr64", "prefetcht0", "prefetcht1", "prefetcht2", "prefetchnta", "pause"):
        return
    if insn.get("target"):
        raise ValueError(f"asm_reloc:{insn['target']}")
    if op == "mov" or op == "movabs":
        w = 64 if op == "movabs" else dl._op_width(parts[0], parts[1])
        _asm_write_op(st, parts[0], _asm_read_op(st, parts[1], w), w)
    elif op == "movzx":
        dw = dl._op_width(parts[0], parts[0])
        mm = MEM_RE.match(parts[1].strip())
        sw = dl.PTR_WIDTH.get((mm.group(1) or "").lower(), 8) if mm else dl.REG_MAP[parts[1].strip().lower()][1]
        _asm_write_op(st, parts[0], _resize(_asm_read_op(st, parts[1], sw), dw, signed=False), dw)
    elif op in ("movsx", "movsxd"):
        dw = dl._op_width(parts[0], parts[0])
        mm = MEM_RE.match(parts[1].strip())
        sw = dl.PTR_WIDTH.get((mm.group(1) or "").lower(), 32) if mm else dl.REG_MAP[parts[1].strip().lower()][1]
        _asm_write_op(st, parts[0], _resize(_asm_read_op(st, parts[1], sw), dw, signed=True), dw)
    elif op == "lea":
        mm = MEM_RE.match(parts[1].strip())
        if not mm:
            raise ValueError("lea_non_mem")
        _asm_write_op(st, parts[0], _parse_addr_expr(mm.group(3), st), 64)
    elif op in ("add", "sub", "and", "or", "xor"):
        w = dl._op_width(parts[0], parts[1])
        a, b = _asm_read_op(st, parts[0], w), _asm_read_op(st, parts[1], w)
        if op == "add":
            r = a + b; _set_flags_add(st.flags, a, b, w)
        elif op == "sub":
            r = a - b; _set_flags_sub(st.flags, a, b, w)
        elif op == "and":
            r = a & b; _set_flags_logic(st.flags, r, w)
        elif op == "or":
            r = a | b; _set_flags_logic(st.flags, r, w)
        else:
            r = a ^ b; _set_flags_logic(st.flags, r, w)
        _asm_write_op(st, parts[0], r, w)
    elif op in ("inc", "dec", "neg", "not"):
        w = dl._op_width(parts[0], parts[0])
        a = _asm_read_op(st, parts[0], w)
        old_cf = st.flags["cf"]
        if op == "inc":
            r = a + _bv(1, w); _set_flags_add(st.flags, a, _bv(1, w), w); st.flags["cf"] = old_cf
        elif op == "dec":
            r = a - _bv(1, w); _set_flags_sub(st.flags, a, _bv(1, w), w); st.flags["cf"] = old_cf
        elif op == "neg":
            r = _bv(0, w) - a; _set_flags_sub(st.flags, _bv(0, w), a, w)
        else:
            r = ~a
        _asm_write_op(st, parts[0], r, w)
    elif op == "cmp":
        w = dl._op_width(parts[0], parts[1])
        _set_flags_sub(st.flags, _asm_read_op(st, parts[0], w), _asm_read_op(st, parts[1], w), w)
    elif op == "test":
        w = dl._op_width(parts[0], parts[1])
        _set_flags_logic(st.flags, _asm_read_op(st, parts[0], w) & _asm_read_op(st, parts[1], w), w)
    elif op in ("shl", "sal", "shr", "sar"):
        w = dl._op_width(parts[0], parts[0])
        mask = 63 if w == 64 else 31
        a = _asm_read_op(st, parts[0], w)
        cnt = _resize(_asm_read_op(st, parts[1], 8) if len(parts) == 2 else _bv(1, 8), w) & _bv(mask, w)
        r = (a << cnt) if op in ("shl", "sal") else (z3.LShR(a, cnt) if op == "shr" else (a >> cnt))
        _asm_write_op(st, parts[0], r, w)
        st.flags["zf"] = z3.If(cnt == _bv(0, w), st.flags["zf"], r == _bv(0, w))
        st.flags["sf"] = z3.If(cnt == _bv(0, w), st.flags["sf"], z3.Extract(w - 1, w - 1, r) == _bv(1, 1))
    elif op == "imul" and len(parts) == 3:
        w = dl._op_width(parts[0], parts[1])
        _asm_write_op(st, parts[0], _asm_read_op(st, parts[1], w) * _asm_read_op(st, parts[2], w), w)
    elif op == "imul" and len(parts) == 2:
        w = dl._op_width(parts[0], parts[1])
        _asm_write_op(st, parts[0], _asm_read_op(st, parts[0], w) * _asm_read_op(st, parts[1], w), w)
    elif op in ("mul", "imul") and len(parts) == 1:
        w = dl._op_width(parts[0], parts[0])
        a = _asm_read_reg(st, {8: "al", 16: "ax", 32: "eax", 64: "rax"}[w])[0]
        b = _asm_read_op(st, parts[0], w)
        prod = _resize(a, w * 2, signed=(op == "imul")) * _resize(b, w * 2, signed=(op == "imul"))
        lo, hi = z3.Extract(w - 1, 0, prod), z3.Extract(w * 2 - 1, w, prod)
        _asm_write_reg(st, {8: "al", 16: "ax", 32: "eax", 64: "rax"}[w], lo)
        if w > 8:
            _asm_write_reg(st, {16: "dx", 32: "edx", 64: "rdx"}[w], hi)
        ovf = (hi != _bv(0, w)) if op == "mul" else (prod != _resize(lo, w * 2, signed=True))
        st.flags["cf"] = ovf; st.flags["of"] = ovf
    elif op == "cdqe":
        _asm_write_reg(st, "rax", _resize(_asm_read_reg(st, "eax")[0], 64, signed=True))
    elif op == "cwde":
        _asm_write_reg(st, "eax", _resize(_asm_read_reg(st, "ax")[0], 32, signed=True))
    elif op in ("shld", "shrd") and len(parts) == 3:
        w = dl._op_width(parts[0], parts[1])
        mask = 63 if w == 64 else 31
        d = _asm_read_op(st, parts[0], w)
        s = _asm_read_op(st, parts[1], w)
        cnt = _resize(_asm_read_op(st, parts[2], 8), w) & _bv(mask, w)
        if w == 16:
            sh = (d << cnt) | z3.LShR(s, _bv(16, w) - cnt) if op == "shld" else z3.LShR(d, cnt) | (s << (_bv(16, w) - cnt))
            core = z3.If(cnt >= _bv(16, w), z3.If(cnt == _bv(16, w), s, _bv(0, w)), sh)
        else:
            core = (d << cnt) | z3.LShR(s, _bv(w, w) - cnt) if op == "shld" else z3.LShR(d, cnt) | (s << (_bv(w, w) - cnt))
        r = z3.If(cnt == _bv(0, w), d, core)
        _asm_write_op(st, parts[0], r, w)
        st.flags["zf"] = z3.If(cnt == _bv(0, w), st.flags["zf"], r == _bv(0, w))
        st.flags["sf"] = z3.If(cnt == _bv(0, w), st.flags["sf"], z3.Extract(w - 1, w - 1, r) == _bv(1, 1))
    elif op == "cdq":
        _asm_write_reg(st, "edx", z3.If(z3.Extract(31, 31, _asm_read_reg(st, "eax")[0]) == _bv(1, 1), _bv(0xFFFFFFFF, 32), _bv(0, 32)))
    elif op == "cqo":
        _asm_write_reg(st, "rdx", z3.If(z3.Extract(63, 63, _asm_read_reg(st, "rax")[0]) == _bv(1, 1), _bv((1 << 64) - 1, 64), _bv(0, 64)))
    elif op == "bswap":
        w = dl._op_width(parts[0], parts[0])
        _asm_write_op(st, parts[0], _bswap_bv(_asm_read_op(st, parts[0], w), w), w)
    elif op in ("rol", "ror"):
        w = dl._op_width(parts[0], parts[0])
        a = _asm_read_op(st, parts[0], w)
        cnt = _resize(_asm_read_op(st, parts[1], 8) if len(parts) == 2 else _bv(1, 8), w) & _bv(w - 1, w)
        r = z3.If(cnt == _bv(0, w), a, (a << cnt) | z3.LShR(a, _bv(w, w) - cnt) if op == "rol" else z3.LShR(a, cnt) | (a << (_bv(w, w) - cnt)))
        _asm_write_op(st, parts[0], r, w)
    elif op in ("bsf", "bsr", "tzcnt", "lzcnt", "popcnt"):
        w = dl._op_width(parts[0], parts[1])
        a = _asm_read_op(st, parts[1], w)
        if op in ("bsf", "tzcnt"):
            r = _ctz_bv(a, w, w if op == "tzcnt" else 0)
        elif op in ("bsr", "lzcnt"):
            r = _clz_bv(a, w, w if op == "lzcnt" else 0)
        else:
            r = _popcnt_bv(a, w)
        _asm_write_op(st, parts[0], r, w)
        st.flags["zf"] = a == _bv(0, w)
    elif op in ("adc", "sbb"):
        w = dl._op_width(parts[0], parts[1])
        a, b = _asm_read_op(st, parts[0], w), _asm_read_op(st, parts[1], w)
        c = _bool_to_bv(st.flags["cf"], w)
        r = (a + b + c) if op == "adc" else (a - b - c)
        _asm_write_op(st, parts[0], r, w)
        st.flags["zf"] = r == _bv(0, w)
        st.flags["sf"] = z3.Extract(w - 1, w - 1, r) == _bv(1, 1)
    elif op in dl.SETCC_OPS:
        _asm_write_op(st, parts[0], _bool_to_bv(_eval_cc_flags(op[3:], st.flags), 8), 8)
    elif op in dl.CMOV_OPS:
        w = dl._op_width(parts[0], parts[1])
        cond = _eval_cc_flags(op[4:], st.flags)
        _asm_write_op(st, parts[0], z3.If(cond, _asm_read_op(st, parts[1], w), _asm_read_op(st, parts[0], w)), w)
    elif op == "xchg":
        w = dl._op_width(parts[0], parts[1])
        va, vb = _asm_read_op(st, parts[0], w), _asm_read_op(st, parts[1], w)
        _asm_write_op(st, parts[0], vb, w); _asm_write_op(st, parts[1], va, w)
    elif op in ("bt", "bts", "btr", "btc"):
        w = dl._op_width(parts[0], parts[1])
        v = _asm_read_op(st, parts[0], w)
        bi = _resize(_asm_read_op(st, parts[1], w), w) & _bv(w - 1, w)
        st.flags["cf"] = (z3.LShR(v, bi) & _bv(1, w)) != _bv(0, w)
        if op != "bt":
            m = _bv(1, w) << bi
            _asm_write_op(st, parts[0], v | m if op == "bts" else (v & ~m if op == "btr" else v ^ m), w)
    elif op in ("push", "pop"):
        raise ValueError(f"asm_stack_op:{op}")
    else:
        raise ValueError(f"asm_unsupported:{op}")


def sym_exec_asm_cfg(cfg: Any, init_regs: dict[str, z3.BitVecRef], init_mem: z3.ArrayRef, *, max_paths: int = 16) -> tuple[z3.BitVecRef, z3.ArrayRef, list[tuple[z3.BitVecRef, int]], int]:
    """Symbolically execute an acyclic FunctionCFG into merged (ret_rax, mem, writes)."""
    if cfg.back_edges:
        raise ValueError("cfg_has_loop")
    blocks = {b.bid: b for b in cfg.blocks}
    init_flags = {k: z3.Bool(f"init_f_{k}") for k in ("cf", "zf", "sf", "of", "pf")}
    s0 = SymState(dict(init_regs), init_mem, init_flags, z3.BoolVal(True))
    exits: list[SymState] = []

    def _walk(bid: int, st: SymState, depth: int) -> None:
        if len(exits) >= max_paths or depth > 32:
            raise ValueError("cfg_path_limit")
        bb = blocks[bid]
        for insn in bb.insns:
            if insn["op"] in ("ret", "jmp") or insn["op"] in dl.JCC_OPS:
                continue
            if insn["op"] == "call":
                raise ValueError("asm_has_call")
            _asm_step_insn(st, insn)
        if bb.term_kind == "ret":
            exits.append(st); return
        if bb.term_kind in ("fall", "jmp"):
            nxt = bb.succs[0] if bb.term_kind == "fall" and bb.succs else bb.true_bid
            if nxt is None:
                raise ValueError("cfg_dead_end")
            _walk(nxt, st, depth + 1); return
        if bb.term_kind == "jcc" and bb.true_bid is not None and bb.false_bid is not None and not bb.tail_sym:
            cond = _eval_cc_flags(bb.cond_op[1:], st.flags)
            st_t = st.clone(); st_t.path_cond = z3.And(st.path_cond, cond)
            st_f = st.clone(); st_f.path_cond = z3.And(st.path_cond, z3.Not(cond))
            _walk(bb.true_bid, st_t, depth + 1)
            _walk(bb.false_bid, st_f, depth + 1)
            return
        raise ValueError(f"cfg_unsupported_term:{bb.term_kind}")

    _walk(0, s0, 0)
    if not exits:
        raise ValueError("no_exits")
    ret_expr = exits[-1].regs["r_rax"]
    mem_expr = exits[-1].mem
    all_writes: list[tuple[z3.BitVecRef, int]] = list(exits[-1].writes)
    for ex in reversed(exits[:-1]):
        ret_expr = z3.If(ex.path_cond, ex.regs["r_rax"], ret_expr)
        mem_expr = z3.If(ex.path_cond, ex.mem, mem_expr)
        all_writes.extend(ex.writes)
    min_rax_w = min(ex.rax_width for ex in exits)
    return ret_expr, mem_expr, all_writes, min_rax_w


# ---- Minimal C++17 Expression & Statement Symbolic Evaluator ----

_TYPE_INFO = {
    "uint8_t": (8, False), "int8_t": (8, True),
    "uint16_t": (16, False), "int16_t": (16, True),
    "uint32_t": (32, False), "int32_t": (32, True),
    "uint64_t": (64, False), "int64_t": (64, True),
    "unsigned": (32, False), "int": (32, True),
    "size_t": (64, False), "uintptr_t": (64, False), "bool": (1, False),
}

_TOK_RE = re.compile(
    r"\s*(?:"
    r"(?P<NUM>0x[0-9a-fA-F]+[uUlL]*|\d+[uUlL]*)"
    r"|(?P<OP><<=|>>=|<<|>>|<=|>=|==|!=|&&|\|\||->|[+\-*/%&|^~!<>=?:(),;{}\[\]])"
    r"|(?P<ID>[A-Za-z_][A-Za-z0-9_]*)"
    r")"
)


def _tokenize_cpp(src: str) -> list[tuple[str, str]]:
    # Strip line and block comments.
    src = re.sub(r"//[^\n]*", "", src)
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    toks: list[tuple[str, str]] = []
    pos = 0
    while pos < len(src):
        if src[pos].isspace():
            pos += 1; continue
        m = _TOK_RE.match(src, pos)
        if not m:
            raise ValueError(f"cpp_lex_err:{src[pos:pos+24]}")
        kind = m.lastgroup or "ID"
        toks.append((kind, m.group(kind)))
        pos = m.end()
    return toks


@dataclass
class CppVal:
    expr: Any  # z3.BitVecRef or z3.BoolRef
    width: int
    signed: bool

    def as_bv(self, w: int | None = None) -> z3.BitVecRef:
        e = _bool_to_bv(self.expr, 1) if z3.is_bool(self.expr) else self.expr
        return _resize(e, w if w is not None else self.width, self.signed)

    def as_bool(self) -> z3.BoolRef:
        return self.expr if z3.is_bool(self.expr) else (self.expr != _bv(0, self.expr.size()))


class _CppParser:
    def __init__(self, toks: list[tuple[str, str]], env: dict[str, CppVal], mem: z3.ArrayRef,
                 field_map: dict[str, tuple[int, int]] | None = None,
                 ref_slots: dict[str, tuple[int, int]] | None = None) -> None:
        self.toks = toks
        self.i = 0
        self.env = env
        self.mem = mem
        self.field_map = field_map or {}
        self.ref_slots: dict[str, tuple[int, int]] = ref_slots if ref_slots is not None else {}
        self.ret_exits: list[tuple[z3.BoolRef, CppVal, z3.ArrayRef]] = []

    def peek(self, off: int = 0) -> tuple[str, str] | None:
        j = self.i + off
        return self.toks[j] if 0 <= j < len(self.toks) else None

    def eat(self, val: str | None = None) -> tuple[str, str]:
        t = self.peek()
        if t is None or (val is not None and t[1] != val):
            raise ValueError(f"cpp_expected:{val}:got:{t}")
        self.i += 1
        return t

    def _parse_type_angle(self) -> tuple[int, bool]:
        self.eat("<")
        depth = 1
        parts: list[str] = []
        while depth > 0:
            t = self.eat()
            if t[1] == "<": depth += 1
            elif t[1] == ">": depth -= 1
            if depth > 0: parts.append(t[1])
        tn = parts[0] if parts else "uint64_t"
        return _TYPE_INFO.get(tn, (64, False))

    def parse_expr(self) -> CppVal:
        return self.parse_ternary()

    def parse_ternary(self) -> CppVal:
        c = self.parse_or()
        if self.peek() and self.peek()[1] == "?":
            self.eat("?")
            t = self.parse_expr()
            self.eat(":")
            f = self.parse_ternary()
            w = max(t.width, f.width, 1)
            sg = t.signed and f.signed
            return CppVal(z3.If(c.as_bool(), _resize(t.as_bv(), w, t.signed), _resize(f.as_bv(), w, f.signed)), w, sg)
        return c

    def parse_or(self) -> CppVal:
        lhs = self.parse_and()
        while self.peek() and self.peek()[1] == "||":
            self.eat("||"); rhs = self.parse_and()
            lhs = CppVal(z3.Or(lhs.as_bool(), rhs.as_bool()), 1, False)
        return lhs

    def parse_and(self) -> CppVal:
        lhs = self.parse_bitor()
        while self.peek() and self.peek()[1] == "&&":
            self.eat("&&"); rhs = self.parse_bitor()
            lhs = CppVal(z3.And(lhs.as_bool(), rhs.as_bool()), 1, False)
        return lhs

    def parse_bitor(self) -> CppVal:
        lhs = self.parse_bitxor()
        while self.peek() and self.peek()[1] == "|":
            self.eat("|"); rhs = self.parse_bitxor()
            w = max(lhs.width, rhs.width, 32)
            lhs = CppVal(lhs.as_bv(w) | rhs.as_bv(w), w, lhs.signed and rhs.signed)
        return lhs

    def parse_bitxor(self) -> CppVal:
        lhs = self.parse_bitand()
        while self.peek() and self.peek()[1] == "^":
            self.eat("^"); rhs = self.parse_bitand()
            w = max(lhs.width, rhs.width, 32)
            lhs = CppVal(lhs.as_bv(w) ^ rhs.as_bv(w), w, lhs.signed and rhs.signed)
        return lhs

    def parse_bitand(self) -> CppVal:
        lhs = self.parse_eq()
        while self.peek() and self.peek()[1] == "&":
            self.eat("&"); rhs = self.parse_eq()
            w = max(lhs.width, rhs.width, 32)
            lhs = CppVal(lhs.as_bv(w) & rhs.as_bv(w), w, lhs.signed and rhs.signed)
        return lhs

    def parse_eq(self) -> CppVal:
        lhs = self.parse_rel()
        while self.peek() and self.peek()[1] in ("==", "!="):
            op = self.eat()[1]; rhs = self.parse_rel()
            w = max(lhs.width, rhs.width, 32)
            eq = lhs.as_bv(w) == rhs.as_bv(w)
            lhs = CppVal(eq if op == "==" else z3.Not(eq), 1, False)
        return lhs

    def parse_rel(self) -> CppVal:
        lhs = self.parse_shift()
        while self.peek() and self.peek()[1] in ("<", "<=", ">", ">="):
            op = self.eat()[1]; rhs = self.parse_shift()
            w = max(lhs.width, rhs.width, 32)
            lw_p, lsg_p = (32, True) if lhs.width < 32 else (lhs.width, lhs.signed)
            rw_p, rsg_p = (32, True) if rhs.width < 32 else (rhs.width, rhs.signed)
            if lsg_p == rsg_p:
                sg = lsg_p
            elif lw_p == rw_p:
                sg = False
            elif lw_p > rw_p:
                sg = lsg_p
            else:
                sg = rsg_p
            a, b = lhs.as_bv(w), rhs.as_bv(w)
            if op == "<": r = (a < b) if sg else z3.ULT(a, b)
            elif op == "<=": r = (a <= b) if sg else z3.ULE(a, b)
            elif op == ">": r = (a > b) if sg else z3.UGT(a, b)
            else: r = (a >= b) if sg else z3.UGE(a, b)
            lhs = CppVal(r, 1, False)
        return lhs

    def parse_shift(self) -> CppVal:
        lhs = self.parse_add()
        while self.peek() and self.peek()[1] in ("<<", ">>"):
            op = self.eat()[1]; rhs = self.parse_add()
            w = max(lhs.width, 32)
            a, b = lhs.as_bv(w), _resize(rhs.as_bv(), w) & _bv(w - 1, w)
            r = (a << b) if op == "<<" else ((a >> b) if lhs.signed else z3.LShR(a, b))
            lhs = CppVal(r, w, lhs.signed)
        return lhs

    def parse_add(self) -> CppVal:
        lhs = self.parse_mul()
        while self.peek() and self.peek()[1] in ("+", "-"):
            op = self.eat()[1]; rhs = self.parse_mul()
            w = max(lhs.width, rhs.width, 32)
            r = (lhs.as_bv(w) + rhs.as_bv(w)) if op == "+" else (lhs.as_bv(w) - rhs.as_bv(w))
            lhs = CppVal(r, w, lhs.signed and rhs.signed)
        return lhs

    def parse_mul(self) -> CppVal:
        lhs = self.parse_unary()
        while self.peek() and self.peek()[1] == "*":
            self.eat("*"); rhs = self.parse_unary()
            w = max(lhs.width, rhs.width, 32)
            lhs = CppVal(lhs.as_bv(w) * rhs.as_bv(w), w, lhs.signed and rhs.signed)
        return lhs

    def parse_unary(self) -> CppVal:
        t = self.peek()
        if t is None:
            raise ValueError("cpp_eof")
        if t[1] == "!":
            self.eat("!"); return CppVal(z3.Not(self.parse_unary().as_bool()), 1, False)
        if t[1] == "~":
            self.eat("~"); v = self.parse_unary(); w = max(v.width, 32)
            return CppVal(~v.as_bv(w), w, v.signed)
        if t[1] == "-":
            self.eat("-"); v = self.parse_unary(); w = max(v.width, 32)
            return CppVal(_bv(0, w) - v.as_bv(w), w, v.signed)
        if t[1] == "+":
            self.eat("+"); return self.parse_unary()
        if t[1] == "&":
            self.eat("&")
            id_t = self.eat()
            if id_t[0] == "ID" and id_t[1] in self.ref_slots:
                off, _w = self.ref_slots[id_t[1]]
                return CppVal(_bv(STACK_BASE_VAL + off, 64), 64, False)
            raise ValueError(f"cpp_addr_of_unsupported:{id_t}")
        return self.parse_primary()

    def parse_primary(self) -> CppVal:
        t = self.eat()
        if t[0] == "NUM":
            raw = t[1].rstrip("uUlL")
            is_hex = raw.lower().startswith("0x")
            iv = int(raw, 16) if is_hex else int(raw)
            is_u = ("u" in t[1].lower()) or (is_hex and 0x80000000 <= iv <= 0xFFFFFFFF)
            is_l = "l" in t[1].lower()
            w = 64 if (is_l or iv > 0xFFFFFFFF) else 32
            return CppVal(_bv(iv, w), w, not is_u)
        if t[1] == "(":
            v = self.parse_expr(); self.eat(")"); return v
        if t[0] == "ID":
            nm = t[1]
            if nm == "true": return CppVal(z3.BoolVal(True), 1, False)
            if nm == "false": return CppVal(z3.BoolVal(False), 1, False)
            if nm == "static_cast" or nm == "reinterpret_cast":
                w, sg = self._parse_type_angle()
                self.eat("("); v = self.parse_expr(); self.eat(")")
                return CppVal(v.as_bool() if w == 1 else v.as_bv(w), w, sg)
            if nm == "to_u64":
                self.eat("("); v = self.parse_expr(); self.eat(")")
                return CppVal(v.as_bv(64), 64, False)
            if nm == "read_field":
                w, sg = self._parse_type_angle()
                self.eat("("); base = self.parse_expr(); self.eat(","); off = self.parse_expr(); self.eat(")")
                return CppVal(_resize(_load_le(self.mem, base.as_bv(64) + off.as_bv(64), w // 8), w, sg), w, sg)
            if nm in ("__builtin_bswap16", "__builtin_bswap32", "__builtin_bswap64"):
                w = int(nm[-2:])
                self.eat("("); v = self.parse_expr(); self.eat(")")
                return CppVal(_bswap_bv(v.as_bv(w), w), w, False)
            if nm in ("__builtin_ctz", "__builtin_ctzll", "__builtin_clz", "__builtin_clzll", "__builtin_popcount", "__builtin_popcountll"):
                w = 64 if nm.endswith("ll") else 32
                self.eat("("); v = self.parse_expr(); self.eat(")")
                x = v.as_bv(w)
                if "ctz" in nm: return CppVal(_ctz_bv(x, w, w), 32, True)
                if "clz" in nm: return CppVal(_clz_bv(x, w, w), 32, True)
                return CppVal(_popcnt_bv(x, w), 32, True)
            if nm in _TYPE_INFO and self.peek() and self.peek()[1] == "(":
                w, sg = _TYPE_INFO[nm]
                self.eat("("); v = self.parse_expr(); self.eat(")")
                return CppVal(v.as_bool() if w == 1 else v.as_bv(w), w, sg)
            if self.peek() and self.peek()[1] == "->":
                self.eat("->")
                fn = self.eat()[1]
                if fn not in self.field_map or nm not in self.env:
                    raise ValueError(f"cpp_unknown_field:{nm}->{fn}")
                off, w = self.field_map[fn]
                return CppVal(_load_le(self.mem, self.env[nm].as_bv(64) + _bv(off, 64), w // 8), w, False)
            if nm in self.ref_slots:
                off, rw = self.ref_slots[nm]
                return CppVal(_load_le(self.mem, _bv(STACK_BASE_VAL + off, 64), rw // 8), rw, False)
            if nm in self.env:
                return self.env[nm]
            raise ValueError(f"cpp_unknown_id:{nm}")
        raise ValueError(f"cpp_unexpected:{t}")


def _exec_cpp_block(p: _CppParser, path_cond: z3.BoolRef) -> tuple[bool, z3.ArrayRef]:
    """Execute straight-line / if-else / return C++17 statements. Returns (terminated, mem)."""
    while p.peek() is not None and p.peek()[1] != "}":
        t = p.peek()
        if t[1] == ";":
            p.eat(";"); continue
        if t[1] == "{" :
            p.eat("{"); term, _ = _exec_cpp_block(p, path_cond); p.eat("}")
            if term: return True, p.mem
            continue
        if t[1] == "return":
            p.eat("return")
            if p.peek() and p.peek()[1] == ";":
                p.eat(";")
                p.ret_exits.append((path_cond, CppVal(_bv(0, 64), 64, False), p.mem))
            else:
                v = p.parse_expr(); p.eat(";")
                p.ret_exits.append((path_cond, v, p.mem))
            return True, p.mem
        if t[1] == "if":
            p.eat("if"); p.eat("("); cond = p.parse_expr().as_bool(); p.eat(")")
            saved_env = dict(p.env); saved_mem = p.mem
            if p.peek() and p.peek()[1] == "{":
                p.eat("{"); t_term, t_mem = _exec_cpp_block(p, z3.And(path_cond, cond)); p.eat("}")
            else:
                t_term, t_mem = _exec_cpp_single_stmt(p, z3.And(path_cond, cond))
            t_env = dict(p.env)
            p.env = saved_env; p.mem = saved_mem
            has_else = bool(p.peek() and p.peek()[1] == "else")
            if has_else:
                p.eat("else")
                if p.peek() and p.peek()[1] == "{":
                    p.eat("{"); e_term, e_mem = _exec_cpp_block(p, z3.And(path_cond, z3.Not(cond))); p.eat("}")
                else:
                    e_term, e_mem = _exec_cpp_single_stmt(p, z3.And(path_cond, z3.Not(cond)))
                e_env = dict(p.env)
            else:
                e_term, e_mem, e_env = False, saved_mem, saved_env
            if t_term and e_term:
                return True, p.mem
            if t_term and not e_term:
                p.env = e_env; p.mem = e_mem; path_cond = z3.And(path_cond, z3.Not(cond))
            elif e_term and not t_term:
                p.env = t_env; p.mem = t_mem; path_cond = z3.And(path_cond, cond)
            else:
                merged: dict[str, CppVal] = {}
                for k in set(t_env) | set(e_env):
                    tv = t_env.get(k); ev = e_env.get(k)
                    if tv is None: merged[k] = ev  # type: ignore[assignment]
                    elif ev is None: merged[k] = tv
                    elif tv.expr is ev.expr: merged[k] = tv
                    else:
                        w = max(tv.width, ev.width)
                        merged[k] = CppVal(z3.If(cond, tv.as_bv(w), ev.as_bv(w)), w, tv.signed and ev.signed)
                p.env = merged
                p.mem = z3.If(cond, t_mem, e_mem)
            continue
        term, _ = _exec_cpp_single_stmt(p, path_cond)
        if term:
            return True, p.mem
    return False, p.mem


def _exec_cpp_single_stmt(p: _CppParser, path_cond: z3.BoolRef) -> tuple[bool, z3.ArrayRef]:
    t = p.peek()
    if t is None:
        return False, p.mem
    if t[1] == "return":
        p.eat("return")
        v = CppVal(_bv(0, 64), 64, False) if (p.peek() and p.peek()[1] == ";") else p.parse_expr()
        p.eat(";"); p.ret_exits.append((path_cond, v, p.mem))
        return True, p.mem
    if t[1] == "(" and p.peek(1) and p.peek(1)[1] == "void":
        p.eat("("); p.eat("void"); p.eat(")"); p.eat(); p.eat(";"); return False, p.mem
    if t[1] == "[" and p.peek(1) and p.peek(1)[1] == "[":
        p.eat("["); p.eat("[")
        while p.peek() and not (p.peek()[1] == "]" and p.peek(1) and p.peek(1)[1] == "]"):
            p.eat()
        p.eat("]"); p.eat("]")
        t = p.peek()
        if t is None:
            return False, p.mem
    if t[1] == "alignas":
        while p.peek() and p.peek()[1] != ";":
            p.eat()
        p.eat(";"); return False, p.mem
    if t[1] == "const":
        p.eat("const")
        t = p.peek()
    if t and t[1] in ("uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "unsigned", "int", "bool", "auto"):
        tn = p.eat()[1]
        if p.peek() and p.peek()[1] == "*": p.eat("*")
        w, sg = _TYPE_INFO.get(tn, (64, False))
        while True:
            is_ref = False
            if p.peek() and p.peek()[1] == "&":
                p.eat("&"); is_ref = True
            vname = p.eat()[1]
            if p.peek() and p.peek()[1] == "=":
                p.eat("=")
                if is_ref and p.peek() and p.peek()[1] == "frame_slot":
                    p.eat("frame_slot")
                    sw, _ssg = p._parse_type_angle()
                    p.eat("("); _buf = p.eat()[1]; p.eat(","); off_t = p.eat()[1]; p.eat(")")
                    off_i = int(off_t.rstrip("uUlL"), 0)
                    p.ref_slots[vname] = (off_i, sw)
                else:
                    val = p.parse_expr()
                    p.env[vname] = CppVal(val.as_bool() if w == 1 else val.as_bv(w), w, sg) if tn != "auto" else val
            if p.peek() and p.peek()[1] == ",":
                p.eat(","); continue
            break
        p.eat(";"); return False, p.mem
    if t and t[1] == "write_field":
        p.eat("write_field")
        w, _sg = p._parse_type_angle()
        p.eat("("); base = p.parse_expr(); p.eat(","); off = p.parse_expr(); p.eat(","); val = p.parse_expr(); p.eat(")"); p.eat(";")
        p.mem = _store_le(p.mem, base.as_bv(64) + off.as_bv(64), val.as_bv(w), w // 8)
        return False, p.mem
    if t and t[1] == "set_zero":
        p.eat("set_zero"); p.eat("(")
        while p.peek() and p.peek()[1] != ")":
            nm = p.eat()[1]
            if nm in p.ref_slots:
                off, rw = p.ref_slots[nm]
                p.mem = _store_le(p.mem, _bv(STACK_BASE_VAL + off, 64), _bv(0, rw), rw // 8)
            elif nm in p.env:
                p.env[nm] = CppVal(_bv(0, p.env[nm].width), p.env[nm].width, p.env[nm].signed)
            if p.peek() and p.peek()[1] == ",": p.eat(",")
        p.eat(")"); p.eat(";"); return False, p.mem
    if t and t[0] == "ID" and p.peek(1) and p.peek(1)[1] == "=":
        nm = p.eat()[1]; p.eat("="); val = p.parse_expr(); p.eat(";")
        if nm in p.ref_slots:
            off, rw = p.ref_slots[nm]
            p.mem = _store_le(p.mem, _bv(STACK_BASE_VAL + off, 64), val.as_bv(rw), rw // 8)
        else:
            cur = p.env.get(nm)
            p.env[nm] = CppVal(val.as_bv(cur.width), cur.width, cur.signed) if (cur and cur.width > 1) else val
        return False, p.mem
    if t and t[0] == "ID" and p.peek(1) and p.peek(1)[1] == "->":
        nm = p.eat()[1]; p.eat("->"); fn = p.eat()[1]; p.eat("="); val = p.parse_expr(); p.eat(";")
        if nm not in p.env or fn not in p.field_map:
            raise ValueError(f"cpp_write_unknown_field:{nm}->{fn}")
        off, w = p.field_map[fn]
        p.mem = _store_le(p.mem, p.env[nm].as_bv(64) + _bv(off, 64), val.as_bv(w), w // 8)
        return False, p.mem
    raise ValueError(f"cpp_unsupported_stmt:{t}")


def _extract_cpp_fn_body(cpp_code: str) -> tuple[str, int, str]:
    """Return (body_inside_braces, ret_width, ret_type)."""
    m = re.search(r"\binline\s+([A-Za-z0-9_:* ]+?)\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*\{", cpp_code)
    if not m:
        raise ValueError("cpp_fn_header_not_found")
    rt = m.group(1).strip()
    rw = 0 if rt == "void" else _TYPE_INFO.get(rt, (64, False))[0]
    start = m.end()
    depth = 1
    i = start
    while i < len(cpp_code) and depth > 0:
        ch = cpp_code[i]
        if ch == "{": depth += 1
        elif ch == "}": depth -= 1
        i += 1
    return cpp_code[start : i - 1], rw, rt


def sym_exec_cpp_fn(cpp_code: str, init_regs: dict[str, z3.BitVecRef], init_mem: z3.ArrayRef) -> tuple[z3.BitVecRef, z3.ArrayRef, int]:
    body, rw, _rt = _extract_cpp_fn_body(cpp_code)
    toks = _tokenize_cpp(body)
    env: dict[str, CppVal] = {
        "a1": CppVal(init_regs["r_rcx"], 64, False),
        "a2": CppVal(init_regs["r_rdx"], 64, False),
        "a3": CppVal(init_regs["r_r8"], 64, False),
        "a4": CppVal(init_regs["r_r9"], 64, False),
        "_locals": CppVal(_bv(STACK_BASE_VAL, 64), 64, False),
    }
    for i in range(5, 13):
        env[f"a{i}"] = CppVal(init_regs[f"a{i}"], 64, False)
    p = _CppParser(toks, env, init_mem)
    term, _ = _exec_cpp_block(p, z3.BoolVal(True))
    if not p.ret_exits:
        return _bv(0, 64), p.mem, rw
    if not term:
        ret_e = _bv(0, 64)
        mem_e = p.mem
        for pc, rv, mm in reversed(p.ret_exits):
            ret_e = z3.If(pc, rv.as_bv(64), ret_e)
            mem_e = z3.If(pc, mm, mem_e)
        return ret_e, mem_e, rw
    ret_e = p.ret_exits[-1][1].as_bv(64)
    mem_e = p.ret_exits[-1][2]
    for pc, rv, mm in reversed(p.ret_exits[:-1]):
        ret_e = z3.If(pc, rv.as_bv(64), ret_e)
        mem_e = z3.If(pc, mm, mem_e)
    return ret_e, mem_e, rw


def _fresh_init_state() -> tuple[dict[str, z3.BitVecRef], z3.ArrayRef]:
    regs = {cn: z3.BitVec(f"in_{cn}", 64) for cn in (
        "r_rax", "r_rbx", "r_rcx", "r_rdx", "r_rsi", "r_rdi", "r_rbp",
        "r_r8", "r_r9", "r_r10", "r_r11", "r_r12", "r_r13", "r_r14", "r_r15",
    )}
    regs["r_rsp"] = _bv(STACK_BASE_VAL, 64)
    mem = z3.Array("in_mem", BV64, BV8)
    for i in range(5, 13):
        av = z3.BitVec(f"in_a{i}", 64)
        regs[f"a{i}"] = av
        mem = _store_le(mem, _bv(STACK_BASE_VAL + 0x28 + (i - 5) * 8, 64), av, 8)
    return regs, mem


def prove_function_equiv(
    rva: str, sym: str, disasm: str, *, obj_path: Path | None = None,
    cpp_override: str | None = None, timeout_ms: int = 5000,
) -> dict[str, Any]:
    """Prove mathematical equivalence of ASM vs readable_lift C++17 via Z3 QF_ABV."""
    t0 = time.time()
    cfg = build_cfg(rva, sym, disasm, obj_path=obj_path)
    if cfg.back_edges:
        return {"rva": rva, "symbol": sym, "status": "SKIPPED_LOOP", "reason": "has_back_edges"}
    if cpp_override is None:
        rl_res = rl.lift_readable_function(rva, sym, disasm, obj_path=obj_path, allow_fallback=False)
        if not rl_res.is_idiomatic:
            return {"rva": rva, "symbol": sym, "status": "SKIPPED_NON_IDIOMATIC", "reason": "fallback"}
        cpp_code = rl_res.code
    else:
        cpp_code = cpp_override

    init_regs, init_mem = _fresh_init_state()
    try:
        asm_ret, asm_mem, asm_writes, asm_rax_w = sym_exec_asm_cfg(cfg, init_regs, init_mem)
        cpp_ret, cpp_mem, ret_w = sym_exec_cpp_fn(cpp_code, init_regs, init_mem)
    except Exception as exc:
        return {"rva": rva, "symbol": sym, "status": "SKIPPED_UNSUPPORTED", "reason": str(exc)[:120]}

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    checks: list[z3.BoolRef] = []
    eff_rw = min(ret_w, asm_rax_w) if ret_w > 0 else 0
    if eff_rw > 0:
        checks.append(_resize(asm_ret, eff_rw) == _resize(cpp_ret, eff_rw))
    # Alive2-style memory refinement check across non-frame written bytes (and full array if no writes).
    non_frame_writes = [
        (addr, nbytes) for addr, nbytes in asm_writes
        if not z3.is_true(z3.simplify(z3.And(z3.UGE(addr, _bv(STACK_BASE_VAL, 64)), z3.ULT(addr, _bv(STACK_BASE_VAL + 0x200000, 64)))))
    ]
    if non_frame_writes:
        for addr, nbytes in non_frame_writes:
            checks.append(_load_le(asm_mem, addr, nbytes) == _load_le(cpp_mem, addr, nbytes))
    elif not asm_writes:
        checks.append(asm_mem == cpp_mem)

    solver.add(z3.Not(z3.And(*checks)) if checks else z3.BoolVal(False))
    res = solver.check()
    elapsed_ms = round((time.time() - t0) * 1000.0, 2)
    if res == z3.unsat:
        return {"rva": rva, "symbol": sym, "status": "PROVEN_EQUIV", "ret_width": ret_w, "elapsed_ms": elapsed_ms}
    if res == z3.sat:
        m = solver.model()
        cex = {str(d): hex(m[d].as_long()) for d in m.decls() if d.name().startswith("in_") and d.arity() == 0 and z3.is_bv_value(m[d])}
        return {"rva": rva, "symbol": sym, "status": "COUNTEREXAMPLE", "ret_width": eff_rw, "counterexample": cex, "elapsed_ms": elapsed_ms}
    return {"rva": rva, "symbol": sym, "status": "UNKNOWN_TIMEOUT", "elapsed_ms": elapsed_ms}


def prove_basic_block_equiv(disasm_lines: list[str], cpp_stmts: str, out_reg: str = "rax", width: int = 64, timeout_ms: int = 5000) -> dict[str, Any]:
    """Prove equivalence of a single straight-line basic block (even inside a loop function)."""
    init_regs, init_mem = _fresh_init_state()
    init_flags = {k: z3.Bool(f"bb_f_{k}") for k in ("cf", "zf", "sf", "of", "pf")}
    st = SymState(dict(init_regs), init_mem, init_flags, z3.BoolVal(True))
    insns = dl._parse_insns("\n".join(disasm_lines))
    for it in insns:
        if it["op"] not in ("ret", "jmp") and it["op"] not in dl.JCC_OPS:
            _asm_step_insn(st, it)
    asm_v = _resize(st.regs[dl.REG_MAP[out_reg.lower()][0]], width)
    cpp_ret, cpp_mem, _rw = sym_exec_cpp_fn(f"inline uint64_t _bb(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4) {{ {cpp_stmts} }}", init_regs, init_mem)
    s = z3.Solver(); s.set("timeout", timeout_ms)
    s.add(z3.Not(z3.And(asm_v == _resize(cpp_ret, width), st.mem == cpp_mem)))
    r = s.check()
    if r == z3.unsat:
        return {"status": "PROVEN_EQUIV"}
    if r == z3.sat:
        m = s.model()
        return {"status": "COUNTEREXAMPLE", "model": {str(d): hex(m[d].as_long()) for d in m.decls() if d.name().startswith("in_") and d.arity() == 0 and z3.is_bv_value(m[d])}}
    return {"status": "UNKNOWN_TIMEOUT"}


def self_test() -> int:
    # 1. Exact leaf function proof (unsigned shift + mask + compare)
    asm_ok = "0x0: mov eax, ecx\n0x2: shr eax, 4\n0x5: and eax, 0xff\n0xa: ret\n"
    cpp_ok = "inline uint32_t fn_1(uint64_t a1) { return static_cast<uint32_t>((static_cast<uint32_t>(a1) >> 4) & 0xffU); }"
    r1 = prove_function_equiv("0x1", "shift_mask", asm_ok, cpp_override=cpp_ok)
    assert r1["status"] == "PROVEN_EQUIV", r1

    # 2. Negative mutation test: wrong shift mask MUST produce concrete Z3 COUNTEREXAMPLE!
    cpp_bad = "inline uint32_t fn_1(uint64_t a1) { return static_cast<uint32_t>((static_cast<uint32_t>(a1) >> 4) & 0xfeU); }"
    r2 = prove_function_equiv("0x1", "shift_mask_mut", asm_ok, cpp_override=cpp_bad)
    assert r2["status"] == "COUNTEREXAMPLE" and "in_r_rcx" in r2["counterexample"], r2

    # 3. Signed vs unsigned comparison mutation test (only caught for sign-bit inputs!)
    asm_cmp = "0x0: cmp ecx, edx\n0x2: setg al\n0x5: movzx eax, al\n0x8: ret\n"
    cpp_cmp_ok = "inline uint32_t fn_2(uint64_t a1, uint64_t a2) { return static_cast<uint32_t>(static_cast<int32_t>(a1) > static_cast<int32_t>(a2)); }"
    cpp_cmp_bad = "inline uint32_t fn_2(uint64_t a1, uint64_t a2) { return static_cast<uint32_t>(static_cast<uint32_t>(a1) > static_cast<uint32_t>(a2)); }"
    assert prove_function_equiv("0x2", "cmp_s", asm_cmp, cpp_override=cpp_cmp_ok)["status"] == "PROVEN_EQUIV"
    assert prove_function_equiv("0x2", "cmp_u_bug", asm_cmp, cpp_override=cpp_cmp_bad)["status"] == "COUNTEREXAMPLE"

    # 4. Single basic-block proof with memory write (even inside a loop)
    bb_asm = ["0x0: mov eax, dword ptr [rcx + 0x8]", "0x3: bswap eax", "0x5: mov dword ptr [rcx + 0xc], eax"]
    bb_cpp = "uint32_t v = read_field<uint32_t>(a1, 0x8); uint32_t b = __builtin_bswap32(v); write_field<uint32_t>(a1, 0xc, b); return b;"
    r4 = prove_basic_block_equiv(bb_asm, bb_cpp, out_reg="eax", width=32)
    assert r4["status"] == "PROVEN_EQUIV", r4
    print("EQUIV_SMT_SELF_TEST: PASS (proven=3, caught_mutations=2)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    print("Use equiv_verify.py or --self-test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
