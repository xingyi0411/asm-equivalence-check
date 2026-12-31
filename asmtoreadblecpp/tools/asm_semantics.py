"""What a short piece of machine code computes, as Z3 formulas: integers, divisions, bit scans, jumps, decimals and SSE vectors.

Used to prove two pieces of machine code equal:   proved(code_a, code_b, ret)   with code from `listing(obj)`.

Rules that keep a proof honest:
  - registers and flags that an instruction leaves undefined get a new unknown value;
  - bsf and bsr keep the old value of the register for 0, as all x86-64 processors do and as LLVM relies on
    (checked on this processor by the self-test); the upper half after a 32-bit one is unknown then;
  - a NaN result is some NaN that depends on the instruction and its operands, never a known bit pattern;
  - divisions that would stop the program are collected in `traps`: equality is only claimed for inputs where the first
    code does not stop, and the second one must not stop there either.

  python asmtoreadblecpp/tools/asm_semantics.py --self-test
"""
from __future__ import annotations

import re
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import z3

import det_lifter as dl
import equiv_smt as smt

ROOT = Path(__file__).resolve().parents[2]
SORT = {32: z3.Float32(), 64: z3.Float64()}
NEAREST = z3.RNE()
STALE = {"shl": "cf of pf", "sal": "cf of pf", "shr": "cf of pf", "sar": "cf of pf", "rol": "cf of pf", "ror": "cf of pf", "shld": "cf of pf", "shrd": "cf of pf", "adc": "cf of pf", "sbb": "cf of pf",
         "imul": "cf of zf sf pf", "mul": "cf of zf sf pf", "tzcnt": "cf of sf pf", "lzcnt": "cf of sf pf"}
ARITH = {"add": z3.fpAdd, "sub": z3.fpSub, "mul": z3.fpMul, "div": z3.fpDiv}
ROUNDING = {"floor": z3.RTN(), "ceil": z3.RTP(), "trunc": z3.RTZ()}
PREDICATES = ("eq", "lt", "le", "unord", "neq", "nlt", "nle", "ord")
MEMORY = re.compile(r"^(?:(\w+) ptr )?(?:\w+:)?\[(.+)\]$")
MEMORY_BITS = {"byte": 8, "word": 16, "dword": 32, "qword": 64, "xmmword": 128}


@dataclass(frozen=True)
class Line:
    addr: int
    text: str
    sym: str = ""


@dataclass
class State:
    base: smt.SymState
    xmm: dict[str, z3.BitVecRef]
    path: list[z3.BoolRef] = field(default_factory=list)
    traps: list[z3.BoolRef] = field(default_factory=list)

    def copy(self) -> State:
        return State(self.base.clone(), dict(self.xmm), list(self.path), list(self.traps))


def listing(obj: Path) -> dict[str, list[Line]]:
    """Every function with addresses and the symbols of its constants."""
    text = subprocess.run(["llvm-objdump", "-d", "-r", "--no-show-raw-insn", "--x86-asm-syntax=intel", str(obj)], capture_output=True, text=True, check=True).stdout
    out: dict[str, list[Line]] = {}
    cur: list[Line] = []
    for ln in text.splitlines():
        if h := re.match(r"[0-9a-f]+ <(.+)>:$", ln):
            cur = out.setdefault(h[1], [])
        elif r := re.match(r"\s*[0-9a-f]+:\s+IMAGE_REL\w+\s+(\S+)", ln):
            cur[-1] = Line(cur[-1].addr, cur[-1].text, r[1])
        elif m := re.match(r"\s*([0-9a-f]+):\s+(.*)", ln):
            cur.append(Line(int(m[1], 16), re.sub(r"\s+", " ", re.sub(r"\s*(?:#|<).*$", "", m[2])).strip().lower()))
    return out


def fresh(width: int) -> z3.BitVecRef:
    return z3.FreshConst(z3.BitVecSort(width), "undefined")


def bits(op: str, value: z3.FPRef, args: list[z3.BitVecRef]) -> z3.BitVecRef:
    """The bits of a result. Which NaN comes out depends on the operation and its operands."""
    w = value.sort().ebits() + value.sort().sbits()
    e = value.sort().ebits()
    nan = z3.Function(f"nan {op} {w}", *(a.sort() for a in args), z3.BitVecSort(w))(*args)
    quiet = z3.BitVecVal(((1 << (e + 1)) - 1) << (w - e - 2), w)
    return z3.If(z3.fpIsNaN(value), nan | quiet, z3.fpToIEEEBV(value))


def fp(v: z3.BitVecRef) -> z3.FPRef:
    return z3.fpBVToFP(v, SORT[v.size()])


def lanes(v: z3.BitVecRef, w: int) -> list[z3.BitVecRef]:
    return [z3.Extract(i + w - 1, i, v) for i in range(0, v.size(), w)]


def join(parts: list[z3.BitVecRef]) -> z3.BitVecRef:
    return z3.Concat(*reversed(parts)) if len(parts) > 1 else parts[0]


def constant(sym: str) -> z3.BitVecRef:
    """__real@40200000 and __xmm@... carry the value in the name."""
    if m := re.match(r"__(?:real|xmm)@([0-9a-f]+)$", sym):
        return z3.BitVecVal(int(m[1], 16), 4 * len(m[1]))
    raise ValueError(f"unknown constant {sym}")


class Machine:
    def __init__(self, args: str = "") -> None:
        """args: one letter per argument, f = float, d = double, i = integer, v = vector (given by address)."""
        regs, mem = smt._fresh_init_state()
        self.start = State(smt.SymState(regs, mem, {k: z3.Bool(f"flag {k}") for k in ("cf", "zf", "sf", "of", "pf")}, z3.BoolVal(True)), {f"xmm{i}": z3.BitVec(f"xmm{i}", 128) for i in range(16)})
        self.args = args

    def run(self, code: list[Line]) -> list[State]:
        """All ways through the code (no loops)."""
        at = {c.addr: i for i, c in enumerate(code)}
        done: list[State] = []
        todo: list[tuple[int, State, int]] = [(0, self.start.copy(), 0)]
        while todo:
            i, st, steps = todo.pop()
            while True:
                if i >= len(code) or steps > 300 or len(done) + len(todo) > 24:
                    raise ValueError("a loop or too many ways")
                c, steps = code[i], steps + 1
                op, _, rest = c.text.partition(" ")
                if op == "ret":
                    done.append(st)
                    break
                if op == "jmp" or op in dl.JCC_OPS:
                    to = at.get(int(rest, 16)) if re.fullmatch(r"0x[0-9a-f]+", rest) and not c.sym else None
                    if to is None:
                        raise ValueError("jump out of the function")
                    if op == "jmp":
                        i = to
                        continue
                    cond = z3.simplify(smt._eval_cc_flags(op[1:], st.base.flags))
                    if not z3.is_false(cond) and not z3.is_true(cond):
                        other = st.copy()
                        other.path.append(cond)
                        todo.append((to, other, steps))
                        st.path.append(z3.Not(cond))
                    elif z3.is_true(cond):
                        i = to
                        continue
                    i += 1
                    continue
                self.step(st, c)
                i += 1
        return done

    # ---- operands
    def read(self, st: State, q: str, width: int, sym: str) -> z3.BitVecRef:
        if q in st.xmm:
            return z3.Extract(width - 1, 0, st.xmm[q])
        if m := MEMORY.match(q):
            if sym:
                v = constant(sym)
                if v.size() < width:
                    raise ValueError("a constant that is too short")
                return z3.Extract(width - 1, 0, v)
            return smt._load_le(st.base.mem, smt._parse_addr_expr(m[2], st.base), width // 8)
        return smt._asm_read_op(st.base, q, width)

    def low(self, st: State, dst: str, v: z3.BitVecRef) -> None:
        """Write the low part of an xmm register and keep the rest."""
        st.xmm[dst] = v if v.size() == 128 else z3.Concat(z3.Extract(127, v.size(), st.xmm[dst]), v)

    # ---- one instruction
    def step(self, st: State, c: Line) -> None:
        op, _, rest = c.text.partition(" ")
        parts = [q.strip() for q in re.split(r",(?![^\[]*\])", rest)] if rest else []
        if op in ("nop", "int3"):
            return
        if op == "call" and c.sym.rstrip("f") in ROUNDING:
            w = 32 if c.sym.endswith("f") and c.sym != "f" else 64
            v = z3.Extract(w - 1, 0, st.xmm["xmm0"])
            r = bits(c.sym, z3.fpRoundToIntegral(ROUNDING[c.sym.rstrip("f")], fp(v)), [v])
            for i in range(6):
                st.xmm[f"xmm{i}"] = fresh(128)
            for q in ("rax", "rcx", "rdx", "r8", "r9", "r10", "r11"):
                st.base.regs["r_" + q] = fresh(64)
            self.low(st, "xmm0", r)
            return
        if op == "call" or "lock" in op:
            raise ValueError(op)
        if op in ("push", "pop") and parts[0] in dl.REG_MAP:
            sp = st.base.regs["r_rsp"]
            if op == "push":
                st.base.regs["r_rsp"] = sp - 8
                st.base.mem = smt._store_le(st.base.mem, sp - 8, smt._asm_read_op(st.base, parts[0], 64), 8)
            else:
                smt._asm_write_op(st.base, parts[0], smt._load_le(st.base.mem, sp, 8), 64)
                st.base.regs["r_rsp"] = sp + 8
            return
        if high := [q for q in dict.fromkeys(parts) if q in dl.HI_BYTE_REGS]:
            self.high_bytes(st, c, high)
            return
        if any("xmm" in q for q in parts) or op.startswith("cvt"):
            self.sse(st, op, parts, c.sym)
            return
        if op in ("div", "idiv"):
            self.divide(st, op, parts[0])
            return
        if op in ("bsf", "bsr"):
            w = dl.REG_MAP[parts[0]][1]
            v = self.read(st, parts[1], w, c.sym)
            r = smt._ctz_bv(v, w, 0) if op == "bsf" else z3.BitVecVal(w - 1, w) - smt._clz_bv(v, w, 0)
            reg = dl.REG_MAP[parts[0]][0]
            old = st.base.regs[reg]
            smt._asm_write_op(st.base, parts[0], r, w)
            kept = old if w != 32 else z3.Concat(fresh(32), z3.Extract(31, 0, old))
            st.base.regs[reg] = z3.If(v == 0, kept, st.base.regs[reg])
            st.base.flags = {k: z3.FreshBool(k) for k in st.base.flags} | {"zf": v == 0}
            return
        if op in ("cbw", "cwde", "cwd"):
            src = z3.Extract(7 if op == "cbw" else 15, 0, st.base.regs["r_rax"])
            if op == "cwd":
                smt._asm_write_op(st.base, "dx", src >> 15, 16)
            else:
                smt._asm_write_op(st.base, "ax" if op == "cbw" else "eax", z3.SignExt(src.size(), src), 2 * src.size())
            return
        if c.sym:
            raise ValueError("a symbol in an integer instruction")
        insn = {"op": op, "parts": [parts[0], ", ".join(parts[1:])] if len(parts) > 1 else parts, "target": "", "cmt": "", "addr": c.addr}
        smt._asm_step_insn(st.base, insn)
        for k in STALE.get(op, "").split():
            st.base.flags[k] = z3.FreshBool(k)

    def high_bytes(self, st: State, c: Line, high: list[str]) -> None:
        """ah, bh, ch and dh: do the work in r10b and r11b, which cannot appear next to them."""
        regs, spare = st.base.regs, dict(zip(high, ("r11", "r10")))
        saved = {r: regs["r_" + r] for r in spare.values()}
        text = c.text
        for q, r in spare.items():
            regs["r_" + r] = z3.ZeroExt(56, z3.Extract(15, 8, regs[dl.HI_BYTE_REGS[q]]))
            text = re.sub(rf"\b{q}\b", r + "b", text)
        self.step(st, Line(c.addr, text, c.sym))
        first = c.text.partition(" ")[2].split(",")[0].strip()
        if first in spare and c.text.split(" ")[0] not in ("cmp", "test"):
            v = regs[dl.HI_BYTE_REGS[first]]
            regs[dl.HI_BYTE_REGS[first]] = z3.Concat(z3.Extract(63, 16, v), z3.Extract(7, 0, regs["r_" + spare[first]]), z3.Extract(7, 0, v))
        for r, v in saved.items():
            regs["r_" + r] = v

    def divide(self, st: State, op: str, q: str) -> None:
        m = MEMORY.match(q)
        w = MEMORY_BITS[m[1]] if m else dl.REG_MAP[q][1]
        d, rax, rdx = self.read(st, q, w, ""), st.base.regs["r_rax"], st.base.regs["r_rdx"]
        n = z3.Extract(15, 0, rax) if w == 8 else z3.Concat(z3.Extract(w - 1, 0, rdx), z3.Extract(w - 1, 0, rax))
        low = z3.Extract(w - 1, 0, n)
        # Compilers extend the dividend first; then a division of width W is enough, which is much easier to prove.
        if z3.is_true(z3.simplify(n == (z3.ZeroExt(w, low) if op == "div" else z3.SignExt(w, low)))):
            quo, rem = (z3.UDiv(low, d), z3.URem(low, d)) if op == "div" else (low / d, z3.SRem(low, d))
            fault = d == 0 if op == "div" else z3.Or(d == 0, z3.And(d == -1, low == z3.BitVecVal(1 << (w - 1), w)))
        else:
            wide = z3.ZeroExt(w, d) if op == "div" else z3.SignExt(w, d)
            q2, r2 = (z3.UDiv(n, wide), z3.URem(n, wide)) if op == "div" else (n / wide, z3.SRem(n, wide))
            quo, rem = z3.Extract(w - 1, 0, q2), z3.Extract(w - 1, 0, r2)
            fault = z3.Or(d == 0, q2 != (z3.ZeroExt(w, quo) if op == "div" else z3.SignExt(w, quo)))
        st.traps.append(z3.And(*st.path, fault) if st.path else fault)
        if w == 8:
            smt._asm_write_op(st.base, "ax", z3.Concat(rem, quo), 16)
        else:
            a, b = {16: ("ax", "dx"), 32: ("eax", "edx"), 64: ("rax", "rdx")}[w]
            smt._asm_write_op(st.base, a, quo, w)
            smt._asm_write_op(st.base, b, rem, w)
        st.base.flags = {k: z3.FreshBool(k) for k in st.base.flags}

    def sse(self, st: State, op: str, p: list[str], sym: str) -> None:
        dst, x = p[0], st.xmm
        get = lambda q, w: self.read(st, q, w, sym)  # noqa: E731
        # moves
        if op in ("movaps", "movups", "movapd", "movupd", "movdqa", "movdqu"):
            if dst not in x:
                self.spill(st, dst, x[p[1]])
                return
            x[dst] = get(p[1], 128)
            return
        if op in ("movss", "movsd", "movd", "movq"):
            w = 32 if op in ("movss", "movd") else 64
            if dst in x:
                v = get(p[1], w)
                if op in ("movss", "movsd") and p[1] in x:
                    self.low(st, dst, v)
                else:
                    x[dst] = z3.ZeroExt(128 - w, v)
            elif dst in dl.REG_MAP:
                smt._asm_write_op(st.base, dst, get(p[1], w), w)
            else:
                self.spill(st, dst, get(p[1], w))
            return
        if op in ("movmskps", "movmskpd"):
            signs = [z3.Extract(v.size() - 1, v.size() - 1, v) for v in lanes(x[p[1]], 32 if op[-1] == "s" else 64)]
            smt._asm_write_op(st.base, dst, z3.ZeroExt(32 - len(signs), join(signs)), 32)
            return
        if op == "pmovmskb":
            smt._asm_write_op(st.base, dst, z3.ZeroExt(16, join([z3.Extract(7, 7, v) for v in lanes(x[p[1]], 8)])), 32)
            return
        # bit operations on the whole register
        if m := re.fullmatch(r"(?:(and|andn|or|xor)p[sd]|p(and|andn|or|xor))", op):
            a, b, k = x[dst], get(p[1], 128), m[1] or m[2]
            x[dst] = z3.BitVecVal(0, 128) if k == "xor" and p[0] == p[1] else a & b if k == "and" else ~a & b if k == "andn" else a | b if k == "or" else a ^ b
            return
        # comparisons that set the flags
        if op in ("ucomiss", "comiss", "ucomisd", "comisd"):
            w = 32 if op[-1] == "s" else 64
            a, b = fp(get(dst, w)), fp(get(p[1], w))
            no = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
            st.base.flags = {"zf": z3.Or(no, z3.fpEQ(a, b)), "pf": no, "cf": z3.Or(no, z3.fpLT(a, b)), "of": z3.BoolVal(False), "sf": z3.BoolVal(False)}
            return
        # conversions
        if m := re.fullmatch(r"cvtsi2s([sd])", op):
            src = p[1]
            mm = MEMORY.match(src)
            v = get(src, MEMORY_BITS[mm[1]] if mm else dl.REG_MAP[src][1])
            self.low(st, dst, z3.fpToIEEEBV(z3.fpSignedToFP(NEAREST, v, SORT[32 if m[1] == "s" else 64])))
            return
        if m := re.fullmatch(r"cvt(t?)s([sd])2si", op):
            w, v = dl.REG_MAP[dst][1], fp(get(p[1], 32 if m[2] == "s" else 64))
            r = z3.fpRoundToIntegral(z3.RTZ() if m[1] else NEAREST, v)
            top = z3.fpToFP(NEAREST, z3.RealVal(2 ** (w - 1)), v.sort())
            fits = z3.And(z3.Not(z3.fpIsNaN(v)), z3.fpLT(r, top), z3.fpGEQ(r, z3.fpNeg(top)))
            smt._asm_write_op(st.base, dst, z3.If(fits, z3.fpToSBV(z3.RTZ(), r, z3.BitVecSort(w)), z3.BitVecVal(1 << (w - 1), w)), w)
            return
        if op in ("cvtss2sd", "cvtsd2ss"):
            v = get(p[1], 32 if op == "cvtss2sd" else 64)
            self.low(st, dst, bits(op, z3.fpFPToFP(NEAREST, fp(v), SORT[64 if op == "cvtss2sd" else 32]), [v]))
            return
        if op == "cvtdq2ps":
            x[dst] = join([z3.fpToIEEEBV(z3.fpSignedToFP(NEAREST, v, SORT[32])) for v in lanes(get(p[1], 128), 32)])
            return
        # arithmetic: ss and sd use the lowest number, ps and pd all of them
        if m := re.fullmatch(r"(add|sub|mul|div|min|max|sqrt)([sp])([sd])", op):
            w = 32 if m[3] == "s" else 64
            n = w if m[2] == "s" else 128
            a, b = lanes(get(dst, n), w), lanes(get(p[1], n), w)
            self.low(st, dst, join([self.calc(m[1], u, v) for u, v in zip(a, b)]))
            return
        if m := re.fullmatch(rf"cmp({'|'.join(PREDICATES)})?([sp])([sd])", op):
            w = 32 if m[3] == "s" else 64
            n, name = w if m[2] == "s" else 128, m[1] or PREDICATES[int(p[2], 0) & 7]
            self.low(st, dst, join([z3.If(self.compare(name, fp(u), fp(v)), z3.BitVecVal(-1, w), z3.BitVecVal(0, w)) for u, v in zip(lanes(get(dst, n), w), lanes(get(p[1], n), w))]))
            return
        # order of the numbers
        if op == "pshufd":
            v, k = lanes(get(p[1], 128), 32), int(p[2], 0)
            x[dst] = join([v[k >> (2 * i) & 3] for i in range(4)])
            return
        if op in ("shufps", "shufpd"):
            w, k = (32, int(p[2], 0)) if op == "shufps" else (64, int(p[2], 0))
            a, b = lanes(x[dst], w), lanes(get(p[1], 128), w)
            x[dst] = join([a[k & 3], a[k >> 2 & 3], b[k >> 4 & 3], b[k >> 6 & 3]] if w == 32 else [a[k & 1], b[k >> 1 & 1]])
            return
        if m := re.fullmatch(r"(?:unpck([lh])p([sd])|punpck([lh])(bw|wd|dq|qdq))", op):
            w = {"s": 32, "d": 64, "bw": 8, "wd": 16, "dq": 32, "qdq": 64}[m[2] or m[4]]
            a, b = lanes(x[dst], w), lanes(get(p[1], 128), w)
            half = len(a) // 2
            at = range(half) if (m[1] or m[3]) == "l" else range(half, 2 * half)
            x[dst] = join([v for i in at for v in (a[i], b[i])])
            return
        if op in ("movhlps", "movlhps"):
            a, b = lanes(x[dst], 64), lanes(x[p[1]], 64)
            x[dst] = join([b[1], a[1]] if op == "movhlps" else [a[0], b[0]])
            return
        # integers in vectors
        if m := re.fullmatch(r"p(add|sub|cmpeq|cmpgt|mull|minu|maxu|mins|maxs|avg)([bwdq])", op):
            w = {"b": 8, "w": 16, "d": 32, "q": 64}[m[2]]
            x[dst] = join([self.whole(m[1], u, v) for u, v in zip(lanes(x[dst], w), lanes(get(p[1], 128), w))])
            return
        if (m := re.fullmatch(r"p(sll|srl|sra)([wdq])", op)) and not p[1].startswith("0x"):
            w = {"w": 16, "d": 32, "q": 64}[m[2]]
            n = z3.Extract(63, 0, get(p[1], 128))
            by, far = z3.Extract(w - 1, 0, n), z3.UGE(n, w)
            shifted = {"sll": lambda v: z3.If(far, z3.BitVecVal(0, w), v << by), "srl": lambda v: z3.If(far, z3.BitVecVal(0, w), z3.LShR(v, by)), "sra": lambda v: z3.If(far, v >> (w - 1), v >> by)}[m[1]]
            x[dst] = join([shifted(v) for v in lanes(x[dst], w)])
            return
        if op == "pmuludq":
            x[dst] = join([z3.ZeroExt(32, z3.Extract(31, 0, a)) * z3.ZeroExt(32, z3.Extract(31, 0, b)) for a, b in zip(lanes(x[dst], 64), lanes(get(p[1], 128), 64))])
            return
        if op in ("pmulhw", "pmulhuw"):
            ext = z3.SignExt if op == "pmulhw" else z3.ZeroExt
            x[dst] = join([z3.Extract(31, 16, ext(16, a) * ext(16, b)) for a, b in zip(lanes(x[dst], 16), lanes(get(p[1], 128), 16))])
            return
        if op == "psadbw":
            d = [z3.ZeroExt(56, z3.If(z3.UGT(a, b), a - b, b - a)) for a, b in zip(lanes(x[dst], 8), lanes(get(p[1], 128), 8))]
            x[dst] = join([sum(d[1:8], d[0]), sum(d[9:16], d[8])])
            return
        if op in ("pshuflw", "pshufhw"):
            v, k, at = lanes(get(p[1], 128), 16), int(p[2], 0), 0 if op == "pshuflw" else 4
            moved = [v[at + (k >> (2 * i) & 3)] for i in range(4)]
            x[dst] = join(moved + v[4:] if at == 0 else v[:4] + moved)
            return
        if m := re.fullmatch(r"pack([su])s(wb|dw)", op):
            w = 16 if m[2] == "wb" else 32
            low, top = (0, (1 << (w // 2)) - 1) if m[1] == "u" else (-(1 << (w // 2 - 1)), (1 << (w // 2 - 1)) - 1)
            x[dst] = join([z3.Extract(w // 2 - 1, 0, z3.If(v < low, z3.BitVecVal(low, w), z3.If(v > top, z3.BitVecVal(top, w), v))) for v in lanes(x[dst], w) + lanes(get(p[1], 128), w)])
            return
        if op == "cvtps2pd":
            x[dst] = join([bits(op, z3.fpFPToFP(NEAREST, fp(v), SORT[64]), [v]) for v in lanes(get(p[1], 64), 32)])
            return
        if op == "cvtpd2ps":
            x[dst] = z3.Concat(z3.BitVecVal(0, 64), join([bits(op, z3.fpFPToFP(NEAREST, fp(v), SORT[32]), [v]) for v in lanes(get(p[1], 128), 64)]))
            return
        if (m := re.fullmatch(r"p(sll|srl|sra)([wdq]|dq)", op)) and p[1].startswith("0x"):
            k, w = int(p[1], 0), {"w": 16, "d": 32, "q": 64, "dq": 128}[m[2]]
            k = 8 * k if w == 128 else k
            shift = lambda v: (v >> min(k, w - 1)) if m[1] == "sra" else z3.BitVecVal(0, w) if k >= w else (v << k) if m[1] == "sll" else z3.LShR(v, k)  # noqa: E731
            x[dst] = join([shift(v) for v in lanes(x[dst], w)])
            return
        raise ValueError(f"asm_unsupported:{op}")

    @staticmethod
    def spill(st: State, dst: str, v: z3.BitVecRef) -> None:
        """Only stores to the own stack: a change of other memory would have to be compared too."""
        m = MEMORY.match(dst)
        if not m or not re.match(r"rsp\b", m[2]):
            raise ValueError("a store")
        st.base.mem = smt._store_le(st.base.mem, smt._parse_addr_expr(m[2], st.base), v, v.size() // 8)

    @staticmethod
    def whole(op: str, a: z3.BitVecRef, b: z3.BitVecRef) -> z3.BitVecRef:
        w = a.size()
        yes, no = z3.BitVecVal(-1, w), z3.BitVecVal(0, w)
        if op == "avg":
            return z3.Extract(w, 1, z3.ZeroExt(1, a) + z3.ZeroExt(1, b) + 1)
        return {"add": lambda: a + b, "sub": lambda: a - b, "mull": lambda: a * b, "cmpeq": lambda: z3.If(a == b, yes, no), "cmpgt": lambda: z3.If(a > b, yes, no), "minu": lambda: z3.If(z3.ULT(a, b), a, b),
                "maxu": lambda: z3.If(z3.UGT(a, b), a, b), "mins": lambda: z3.If(a < b, a, b), "maxs": lambda: z3.If(a > b, a, b)}[op]()

    @staticmethod
    def calc(op: str, a: z3.BitVecRef, b: z3.BitVecRef) -> z3.BitVecRef:
        if op == "min":                     # the second operand when one is NaN or both are zero
            return z3.If(z3.fpLT(fp(a), fp(b)), a, b)
        if op == "max":
            return z3.If(z3.fpGT(fp(a), fp(b)), a, b)
        if op == "sqrt":
            return bits(op, z3.fpSqrt(NEAREST, fp(b)), [b])
        return bits(op, ARITH[op](NEAREST, fp(a), fp(b)), [a, b])

    @staticmethod
    def compare(name: str, a: z3.FPRef, b: z3.FPRef) -> z3.BoolRef:
        no = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
        r = {"eq": z3.fpEQ(a, b), "lt": z3.fpLT(a, b), "le": z3.fpLEQ(a, b), "unord": no}
        return r[name] if name in r else z3.Not(r[{"neq": "eq", "nlt": "lt", "nle": "le", "ord": "unord"}[name]])


def result(states: list[State], ret: str) -> list[z3.BitVecRef]:
    """The numbers that the function gives back, for an LLVM type like i32, float or <4 x float>."""
    if m := re.fullmatch(r"i(\d+)", ret):
        pick, n, w = (lambda s: s.base.regs["r_rax"]), 1, int(m[1])
    else:
        m = re.fullmatch(r"<(\d+) x (?:i(\d+)|(float|double))>", ret)
        n, w = (int(m[1]), int(m[2]) if m[2] else 32 if m[3] == "float" else 64) if m else (1, {"float": 32, "double": 64}[ret])
        pick = lambda s: s.xmm["xmm0"]  # noqa: E731
        if n * w > 128 or w == 1 or m and n * w != 128:
            raise ValueError("a result in several registers")
    v = pick(states[-1])
    for s in reversed(states[:-1]):
        v = z3.If(z3.And(*s.path) if s.path else z3.BoolVal(True), pick(s), v)
    return [z3.Extract(w * i + w - 1, w * i, v) for i in range(n)]


def differs(a: list[Line], b: list[Line], ret: str) -> tuple[Machine, z3.BoolRef]:
    m = Machine()
    one, two = m.run(a), m.run(b)
    unequal = []
    for u, v in zip(result(one, ret), result(two, ret)):
        d = u != v
        if "float" in ret or "double" in ret:           # one NaN is as good as another one
            d = z3.And(d, z3.Not(z3.And(z3.fpIsNaN(fp(u)), z3.fpIsNaN(fp(v)))))
        unequal.append(d)
    stops = [t for s in two for t in s.traps]
    return m, z3.And(*(z3.Not(t) for s in one for t in s.traps), z3.Or(*unequal, *stops))


def proved(a: list[Line], b: list[Line], ret: str, ms: int = 4000) -> tuple[str, dict[str, int]]:
    """'z3', 'different' with the registers of an example, 'time limit' or 'not modelled: ...'."""
    try:
        m, goal = differs(a, b, ret)
        s = z3.Solver()
        s.set("timeout", ms)
        s.add(goal)
        r = s.check()
        if r == z3.unsat:
            return "z3", {}
        if r == z3.unknown:
            return "time limit", {}
        model = s.model()
        value = lambda e: model.eval(e, model_completion=True).as_long()  # noqa: E731
        return "different", {r: value(m.start.base.regs["r_" + r]) for r in ("rcx", "rdx", "r8", "r9")} | {f"xmm{i}": value(m.start.xmm[f"xmm{i}"]) for i in range(4)}
    except (ValueError, KeyError, IndexError, AttributeError, AssertionError, z3.Z3Exception) as e:
        return f"not modelled: {str(e)[:50]}", {}


def self_test() -> int:
    """Pairs with a known answer, and every decimal instruction compared with the real processor."""
    def code(text: str) -> list[Line]:
        return [Line(i, (q := t.partition(" @"))[0], q[2]) for i, t in enumerate(text.split(" | "))]
    cases = [("i32", "mov eax, ecx | xor edx, edx | mov r8d, 0x8 | div r8d | ret", "mov eax, ecx | shr eax, 0x3 | ret", "z3"),
             ("i32", "mov eax, ecx | cdq | mov r8d, 0x8 | idiv r8d | ret", "mov eax, ecx | sar eax, 0x3 | ret", "different"),
             ("i32", "mov eax, edx | test ecx, ecx | je 0x4 | mov eax, r8d | ret", "mov eax, r8d | test ecx, ecx | cmove eax, edx | ret", "z3"),
             ("i32", "bsf eax, ecx | ret", "bsr eax, ecx | ret", "different"),
             ("i32", "bsf eax, ecx | ret", "tzcnt eax, ecx | ret", "different"),
             ("i32", "mov eax, 0x3f | bsr eax, ecx | xor eax, 0x1f | ret", "lzcnt eax, ecx | ret", "z3"),
             ("i32", "mov eax, 0x20 | bsf eax, ecx | ret", "tzcnt eax, ecx | ret", "z3"),
             ("i8", "mov eax, ecx | mov al, ah | ret", "mov eax, ecx | shr eax, 0x8 | ret", "z3"),
             ("i8", "mov eax, ecx | mov ah, al | ret", "mov eax, ecx | shr eax, 0x8 | ret", "different"),
             ("i32", "push rbx | mov ebx, ecx | mov eax, ebx | pop rbx | ret", "mov eax, ecx | ret", "z3"),
             ("double", "sub rsp, 0x18 | movaps xmmword ptr [rsp], xmm6 | movaps xmm6, xmm0 | addsd xmm6, xmm0 | movaps xmm0, xmm6 | movaps xmm6, xmmword ptr [rsp] | add rsp, 0x18 | ret", "addsd xmm0, xmm0 | ret", "z3"),
             ("float", "addss xmm0, xmm1 | ret", "addss xmm1, xmm0 | movaps xmm0, xmm1 | ret", "z3"),
             ("float", "xorps xmm2, xmm2 | subss xmm2, xmm0 | movaps xmm0, xmm2 | ret", "xorps xmm0, xmmword ptr [rip] @__xmm@80000000800000008000000080000000 | ret", "different"),
             ("float", "mulss xmm0, dword ptr [rip] @__real@40000000 | ret", "addss xmm0, xmm0 | ret", "z3"),
             ("float", "minss xmm0, xmm1 | ret", "minss xmm1, xmm0 | movaps xmm0, xmm1 | ret", "different"),
             ("<4 x float>", "movaps xmm0, xmmword ptr [rcx] | addps xmm0, xmmword ptr [rdx] | ret", "movaps xmm0, xmmword ptr [rdx] | addps xmm0, xmmword ptr [rcx] | ret", "z3"),
             ("i1", "ucomiss xmm0, xmm1 | seta al | ret", "ucomiss xmm1, xmm0 | setb al | ret", "different")]        # setb is also true for NaN
    errors = [f"{a}  ==  {b}: {got} instead of {want}" for ret, a, b, want in cases if (got := proved(code(a), code(b), ret)[0]) != want]
    errors += real_processor()
    print("\n".join(errors) or "ASM_SEMANTICS_SELF_TEST: PASS")
    return bool(errors)


def real_processor() -> list[str]:
    """Run each instruction on this processor and in the model with the same numbers. A NaN only has to be a NaN."""
    ops = ["addss", "subss", "mulss", "divss", "minss", "maxss", "sqrtss", "cmpltss", "cmpleps", "cmpunordps", "cmpneqps", "cmpnltps", "addps", "mulps", "divpd", "subpd", "minpd", "andnps", "unpcklps", "unpckhps", "unpcklpd",
           "movhlps", "movlhps", "movss", "movsd", "cvtss2sd", "cvtsd2ss", "cvtdq2ps", "paddd", "psubw", "pcmpgtd", "pcmpeqb", "pmullw", "pminub", "pmaxsw", "pavgb", "punpcklbw", "punpckhwd", "shufps $27,", "pshufd $57,", "pmuludq", "pmulhw", "pmulhuw", "psadbw", "pshuflw $57,", "pshufhw $57,",
           "packuswb", "packsswb", "packssdw", "cvtps2pd", "cvtpd2ps", "psrlq", "pslld", "psraw"]
    values = [(1.5, -2.25, 0.0, 3e38), (-0.0, 0.0, 1e-40, float("inf")), (float("nan"), 7.0, -1.0, 2.0), (2.0, float("nan"), 0.1, -3e38)]
    src = "#include <stdio.h>\n#include <string.h>\ntypedef float V __attribute__((vector_size(16)));\nint main(void){static const unsigned in[4][4]={" + \
        ",".join("{" + ",".join(str(struct.unpack("<I", struct.pack("<f", v))[0]) + "u" for v in row) + "}" for row in values) + "};\nfor(int i=0;i<4;i++)for(int j=0;j<4;j++){V a,b;unsigned r[4];\n" + \
        "".join(f'memcpy(&a,in[i],16);memcpy(&b,in[j],16);__asm__("{op} %1, %0":"+x"(a):"x"(b));memcpy(r,&a,16);printf("%d %d {op.split(" ")[0]} %08x%08x%08x%08x\\n",i,j,r[3],r[2],r[1],r[0]);\n' for op in ops) + \
        '}unsigned long long k=77,z=0;__asm__("bsrq %1, %0":"+r"(k):"r"(z));printf("zero %llu ",k);k=77;__asm__("bsfl %k1, %k0":"+r"(k):"r"(z));printf("%u\\n",(unsigned)k);return 0;}\n'
    with tempfile.TemporaryDirectory(dir=ROOT / "out" / "tmp") as d:
        (Path(d) / "p.c").write_text(src, encoding="utf-8")
        r = subprocess.run(["clang", "-O1", "p.c", "-o", "p.exe"], cwd=d, capture_output=True, text=True, check=False)
        if r.returncode:
            return [f"the processor test did not compile: {r.stderr[:300]}"]
        lines = subprocess.run([str(Path(d) / "p.exe")], capture_output=True, text=True, check=True).stdout.split("\n")
    number = [sum(struct.unpack("<I", struct.pack("<f", v))[0] << (32 * k) for k, v in enumerate(row)) for row in values]
    errors = set()
    if "zero 77 77" not in " ".join(lines):
        errors.add("bsr or bsf does not keep the register for 0 on this processor")
    for ln in filter(None, lines):
        if ln.startswith("zero"):
            continue
        i, j, op, want = ln.split()
        m = Machine()
        st = m.start.copy()
        st.xmm |= {"xmm0": z3.BitVecVal(number[int(i)], 128), "xmm1": z3.BitVecVal(number[int(j)], 128)}
        m.sse(st, op, ["xmm0", "xmm1", {"shufps": "27", "pshufd": "57", "pshuflw": "57", "pshufhw": "57"}.get(op, "")], "")
        got = z3.simplify(st.xmm["xmm0"])
        w = 64 if op.endswith("d") and not op.startswith("p") or op == "cvtss2sd" else 32
        if op.startswith("p"):
            w = 128                 # no decimals: every bit has to be the same
        for k, part in enumerate(lanes(got, w)):
            part, real = z3.simplify(part), int(want, 16) >> (w * k) & ((1 << w) - 1)
            nan = w < 128 and (real >> (23 if w == 32 else 52)) & (255 if w == 32 else 2047) == (255 if w == 32 else 2047) and real & ((1 << (23 if w == 32 else 52)) - 1)
            if z3.is_bv_value(part) and part.as_long() != real or not z3.is_bv_value(part) and not nan:
                errors.add(f"{op}: the processor gives {real:#x}, the model {str(part)[:60]} for rows {i} and {j}")
    return sorted(errors)[:12]


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        raise SystemExit(__doc__)
    raise SystemExit(self_test())
