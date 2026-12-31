#!/usr/bin/env python3
"""xmm_lower.py -- Turn XMM register statements back into plain float/double math. Zero AI.

Every XMM register is followed as four 32-bit slots (or two 64-bit halves) through one straight-line run of
statements. Each slot remembers the value it holds, so shuffles and copies cost nothing and only values that are
used are written out. A run is replaced only if every statement in it is understood and the result is simpler.
`xmm_lower_diff.py` compares lowered and original functions on random inputs, bit for bit.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field

_R = r"x_xmm\d+"
_XREG = re.compile(rf"\b{_R}\b")
_CTRL = re.compile(r"^\s*(?:\}|\{\s*$|if\b|else\b|for\b|while\b|do\b|switch\b|case\b|default\b|break\b|continue\b|goto\b|L\d+_\w+:|//|#)|\{\s*$|\[&\]")
_PTR = r"(?:reinterpret_cast<(?:const )?void\*>\(static_cast<uintptr_t>\((.+)\)\)|&(?!x_xmm)(\w+))"
_LANE = re.compile(rf"\b({_R})\.(?:(f32|f64)\((\d)\)|(lo64|hi64)\(\)|lane<(uint32_t|uint64_t)>\((\d)\))")
_SUFFIX = {"float": "f", "double": "d", "uint32_t": "u", "uint64_t": "q", "XmmReg": "m"}
_REF = re.compile(r"\x01(\d+):(\d)\x02")
_PURE_DECL = re.compile(r"^det_call_ctx\(\)\.has_xmm_args = false$|^const (?:float|double|bool|uint\d+_t) \w+ = (?!.*\bcall_)|^\(void\)\w+$")
_MAX_EXPR = 110


REJECTED: dict[str, int] | None = None  # set to a dict to count why runs were left alone


def _reject(why: str) -> None:
    if REJECTED is not None:
        why = re.sub(r"\d+", "N", why)[:90]
        REJECTED[why] = REJECTED.get(why, 0) + 1


class Unsupported(Exception):
    """This run contains something that is not modeled exactly."""


@dataclass
class Node:
    ty: str
    expr: str
    level: int          # 3 atom, 2 product or unary minus, 1 sum, 0 anything else
    impure: bool        # reads memory, a register variable or a changeable name


@dataclass
class Slot:
    f: str | None = None        # text (with references) of the value as float / uint32_t
    u: str | None = None
    c: int | None = None        # known bits


@dataclass
class Half:
    d: str | None = None
    q: str | None = None


@dataclass
class Val:
    slots: list[Slot]
    halves: list[Half | None] = field(default_factory=lambda: [None, None])
    whole: str | None = None


def _float_text(bits: int) -> str:
    v = struct.unpack("<f", struct.pack("<I", bits))[0]
    if v != v or v in (float("inf"), float("-inf")):
        return f"f32_from_bits(0x{bits:x}U)"
    for p in range(1, 10):
        s = f"{v:.{p}g}"
        if struct.pack("<f", float(s)) == struct.pack("<f", v):
            break
    return (s if any(ch in s for ch in ".e") else s + ".0") + "f"


def _double_text(bits: int) -> str:
    v = struct.unpack("<d", struct.pack("<Q", bits))[0]
    if v != v or v in (float("inf"), float("-inf")):
        return f"f64_from_bits(0x{bits:x}ULL)"
    return repr(v)


def _split(s: str, sep: str = ",") -> list[str]:
    """Split at top-level separators."""
    out, d, cur = [], 0, ""
    for ch in s:
        d += (ch in "({[") - (ch in ")}]")
        if ch == sep and d == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _balanced(s: str) -> bool:
    d = 0
    for ch in s:
        d += (ch in "({") - (ch in ")}")
        if d < 0:
            return False
    return d == 0


def _addr(e: str) -> tuple[str, int]:
    m = re.match(r"^(.+) \+ (0x[0-9a-f]+|\d+)$", e)
    if m and _balanced(m.group(1)) and not re.search(r"[?<>=&|]", re.sub(r"<\w+>", "", m.group(1))):
        return m.group(1), int(m.group(2), 0)
    return e, 0


_NORM = [
    (re.compile(rf"(uint32_t|uint64_t) (\w+) = 0; std::memcpy\(&\2, &({_R}), (?:4|8)\);"), r"\1 \2 = \3.lane<\1>(0);"),
    (re.compile(rf"\{{ const (uint32_t|uint64_t) _gv = static_cast<\1>\((.+)\); std::memset\(&({_R}), 0, 16\); std::memcpy\(&\3, &_gv, (?:4|8)\); \}}"), r"\3 = GPR<\1>(\2);"),
    (re.compile(rf"\{{ const (uint32_t|uint64_t) _lo = ({_R})\.(?:lo64\(\)|lane<uint32_t>\(0\)); ({_R}) = XmmReg\{{\}}; \3\.set_lane<\1>\(0, _lo\); \}}"), r"\3 = LOW<\1>(\2);"),
]


def _statements(ln: str) -> list[str]:
    s = ln.strip()
    for rx, rep in _NORM:
        s = rx.sub(rep, s)
    return _split(s, ";")


class Run:
    """Symbolic execution of one straight-line run."""

    def __init__(self, seq: list[int], fp: bool, local: set[str]) -> None:
        self.names: dict[str, str] = {}                # compared values used only in this run
        self.local = local
        self.nodes: dict[int, Node] = {}
        self.items: list[tuple[str, object]] = []      # ("node", id) or ("stmt", text)
        self.reg: dict[str, Val] = {}
        self.pure: dict[tuple[str, str], str] = {}
        self.seq, self.fp = seq, fp

    # ---- building values
    def node(self, ty: str, expr: str, level: int = 3, impure: bool = False) -> str:
        if not impure and (ty, expr) in self.pure:
            return self.pure[(ty, expr)]
        i = self.seq[0]
        self.seq[0] += 1
        self.nodes[i] = Node(ty, expr, level, impure)
        self.items.append(("node", i))
        ref = f"\x01{i}:0\x02"
        if not impure:
            self.pure[(ty, expr)] = ref
        return ref

    @staticmethod
    def at(ref: str, level: int) -> str:
        """The operand `ref`, to be parenthesized if it binds weaker than `level`."""
        if _REF.fullmatch(ref):
            return ref.replace(":0\x02", f":{level}\x02")
        return f"({ref})" if ref.startswith("-") and level > 2 else ref

    def lanes_of(self, w: str, impure: bool) -> Val:
        a = self.at(w, 3)
        v = Val([Slot(self.node("float", f"{a}.f32({i})", 3, impure), self.node("uint32_t", f"{a}.lane<uint32_t>({i})", 3, impure)) for i in range(4)])
        v.halves = [Half(self.node("double", f"{a}.f64({k})", 3, impure), self.node("uint64_t", f"{a}.{('lo64', 'hi64')[k]}()", 3, impure)) for k in range(2)]
        v.whole = w
        return v

    def get(self, r: str) -> Val:
        if r not in self.reg:
            raise Unsupported(r)
        return self.reg[r]

    def f(self, v: Val, i: int) -> str:
        s = v.slots[i]
        if s.c is not None:
            return _float_text(s.c)
        if s.f is None:
            s.f = self.node("float", f"f32_from_bits({self.u(v, i)})")
        return s.f

    def u(self, v: Val, i: int) -> str:
        s = v.slots[i]
        if s.c is not None:
            return f"0x{s.c:x}U" if s.c > 9 else f"{s.c}U"
        if s.u is None:
            h = v.halves[i // 2]
            if h is None or h.q is None:
                raise Unsupported("bits of a computed float")
            q = self.at(h.q, 3)
            s.u = self.node("uint32_t", f"static_cast<uint32_t>({q} >> 32)" if i % 2 else f"static_cast<uint32_t>({h.q})")
        return s.u

    @staticmethod
    def const_half(v: Val, k: int) -> int | None:
        lo, hi = v.slots[2 * k].c, v.slots[2 * k + 1].c
        return None if lo is None or hi is None else lo | hi << 32

    def q(self, v: Val, k: int) -> str:
        c = self.const_half(v, k)
        if c is not None:
            return f"0x{c:x}ULL" if c > 9 else f"{c}ULL"
        h = v.halves[k]
        if h is None or h.q is None:
            raise Unsupported("64-bit view")
        return h.q

    def d(self, v: Val, k: int) -> str:
        c = self.const_half(v, k)
        if c is not None:
            return _double_text(c)
        h = v.halves[k]
        if h is None:
            raise Unsupported("double view")
        if h.d is None:
            h.d = self.node("double", f"f64_from_bits({self.q(v, k)})")
        return h.d

    def whole(self, v: Val) -> str:
        """The register as one `XmmReg` expression."""
        if v.whole is not None:
            return v.whole
        cs = [self.const_half(v, k) for k in range(2)]
        if cs == [0, 0]:
            return "XmmReg{}"
        if None not in cs:
            return f"xmm_const64(0x{cs[0]:x}ULL, 0x{cs[1]:x}ULL)"
        if cs[1] == 0 and v.slots[1].c == 0 and v.slots[0].f is not None:
            return f"xmm_from_f32({self.f(v, 0)})"
        if cs[1] == 0 and v.halves[0] is not None and v.halves[0].d is not None and v.halves[0].q is None:
            return f"xmm_from_f64({self.d(v, 0)})"
        if all(cs[k] is not None or (v.halves[k] is not None and v.halves[k].q is not None) for k in range(2)):
            return f"xmm_const64({self.q(v, 0)}, {self.q(v, 1)})"
        if all(s.f is not None or s.u is not None or s.c is not None for s in v.slots):
            return f"xmm_f32x4({', '.join(self.f(v, i) for i in range(4))})"
        raise Unsupported("mixed register")

    @staticmethod
    def const(lo: int, hi: int) -> Val:
        return Val([Slot(c=x) for x in (lo & 0xFFFFFFFF, lo >> 32, hi & 0xFFFFFFFF, hi >> 32)])

    # ---- memory
    def load(self, e: str, n: int, old: Val) -> Val:
        b, o = _addr(e)

        def rd(ty: str, off: int) -> str:
            return self.node(ty, f"read_field<{ty}>({b}, {hex(off) if off > 9 else off})", 3, True)
        v = Val(list(old.slots), list(old.halves))
        if n == 4:
            v.slots[0], v.halves[0] = Slot(rd("float", o), rd("uint32_t", o)), None
            return v
        for k in range(n // 8):
            v.halves[k] = Half(rd("double", o + 8 * k), rd("uint64_t", o + 8 * k))
            for i in (2 * k, 2 * k + 1):
                v.slots[i] = Slot(rd("float", o + 4 * i), rd("uint32_t", o + 4 * i))
        if n == 16:
            v.whole = rd("XmmReg", o)
        return v

    def store(self, e: str, n: int, v: Val) -> None:
        b, o = _addr(e)

        def wr(ty: str, off: int, x: str) -> None:
            self.stmt(f"write_field<{ty}>({b}, {hex(off) if off > 9 else off}, {x})")

        def wr32(i: int) -> None:
            s = v.slots[i]
            if s.f is not None and (self.fp or s.u is None) or (s.c is not None and self.fp):
                wr("float", o + 4 * i, self.f(v, i))
            else:
                wr("uint32_t", o + 4 * i, self.u(v, i))
        if n == 4:
            wr32(0)
            return
        if n == 16 and v.whole is not None:
            wr("XmmReg", o, v.whole)
            return
        if n == 16 and all(s.c == 0 for s in v.slots):
            self.stmt(f"write_field_zero({b}, {o}, 16)")
            return
        for k in range(n // 8):
            h = v.halves[k]
            if self.const_half(v, k) is not None or (h is not None and h.q is not None):
                wr("uint64_t", o + 8 * k, self.q(v, k))
            elif h is not None and h.d is not None:
                wr("double", o + 8 * k, h.d)
            else:
                wr32(2 * k)
                wr32(2 * k + 1)

    def stmt(self, text: str) -> None:
        self.items.append(("stmt", text))

    # ---- register expressions
    def pick(self, src: list[tuple[Val, int]]) -> Val:
        """A register whose slot i is slot `src[i][1]` of `src[i][0]`."""
        v = Val([a.slots[i] for a, i in src])
        for k in range(2):
            (a, i), (b, j) = src[2 * k], src[2 * k + 1]
            if a is b and i % 2 == 0 and j == i + 1:
                v.halves[k] = a.halves[i // 2]
        return v

    def binop(self, op: str, a: str, b: str, ty: str) -> str:
        if op in "+-":
            return self.node(ty, f"{self.at(a, 1)} {op} {self.at(b, 2)}", 1)
        return self.node(ty, f"{self.at(a, 2)} {op} {self.at(b, 3)}", 2)

    def neg(self, x: str, ty: str) -> str:
        return self.node(ty, f"-{self.at(x, 3)}", 2)

    def arith(self, op: str, t: str, a: Val, b: Val) -> Val:
        if t == "float":
            return Val([Slot(self.binop(op, self.f(a, i), self.f(b, i), t)) for i in range(4)])
        return Val([Slot() for _ in range(4)], [Half(self.binop(op, self.d(a, k), self.d(b, k), t)) for k in range(2)])

    def bitop(self, a: Val, b: Val, mode: int) -> Val | None:
        """Only the sign and mask patterns that mean something for floats."""
        out = Val([Slot() for _ in range(4)])
        for i in range(4):
            x, y = a.slots[i], b.slots[i]
            if x.c is not None and y.c is not None:
                p, q = x.c, y.c
                out.slots[i] = Slot(c=(p ^ q, p & q, p | q, ~p & q & 0xFFFFFFFF)[mode])
                continue
            if mode == 3:
                if x.c is None:
                    return None
                x, y, m = y, Slot(c=~x.c & 0xFFFFFFFF), 1
                src = b
            else:
                m, src = mode, a
                if x.c is not None:
                    x, y, src = y, x, b
            c = y.c
            if c is None:
                return None
            if (m in (0, 2) and c == 0) or (m == 1 and c == 0xFFFFFFFF):
                out.slots[i] = x
            elif m == 1 and c == 0:
                out.slots[i] = Slot(c=0)
            elif m == 0 and c == 0x80000000 and x.f is not None:
                out.slots[i] = Slot(self.neg(self.f(src, i), "float"))
            elif m == 1 and c == 0x7FFFFFFF and x.f is not None:
                out.slots[i] = Slot(self.node("float", f"std::fabs({self.f(src, i)})"))
            else:
                return None
        return out

    def scalar(self, e: str) -> str:
        """Replace register lanes in a scalar expression by references."""
        def lane(m: re.Match[str]) -> str:
            v = self.get(m.group(1))
            if m.group(2):
                r = self.f(v, int(m.group(3))) if m.group(2) == "f32" else self.d(v, int(m.group(3)))
            elif m.group(4):
                r = self.q(v, int(m.group(4) == "hi64"))
            else:
                r = self.u(v, int(m.group(6))) if m.group(5) == "uint32_t" else self.q(v, int(m.group(6)))
            return r
        if m := _LANE.fullmatch(e):
            return lane(m)
        out = _LANE.sub(lambda m: self.at(lane(m), 3), e)

        def whole(m: re.Match[str]) -> str:
            return self.whole(self.get(m.group(0)))
        if re.search(rf"&{_R}", out):
            raise Unsupported("address of a register")
        return _XREG.sub(whole, out)

    def fp_value(self, e: str, ty: str) -> str:
        """`static_cast<T>(a op b)` and friends as a node."""
        m = re.fullmatch(rf"static_cast<{ty}>\((.+)\)", e)
        body = m.group(1) if m and _balanced(m.group(1)) else e
        get = "f32" if ty == "float" else "f64"
        atom = rf"(?:{_R}\.{get}\(\d\)|read_field<{ty}>\((?:[^()]|\([^()]*\))*\))"

        def one(x: str) -> str:
            if x.startswith("read_field"):
                b, o = _split(x[x.index("(") + 1:-1])
                b, o2 = _addr(b)
                off = int(o, 0) + o2
                return self.node(ty, f"read_field<{ty}>({b}, {hex(off) if off > 9 else off})", 3, True)
            mm = _LANE.fullmatch(x)
            v = self.get(mm.group(1))
            return self.f(v, int(mm.group(3))) if ty == "float" else self.d(v, int(mm.group(3)))
        if mb := re.fullmatch(rf"({atom}) ([-+*/]) ({atom})", body):
            a = one(mb.group(1))
            return self.binop(mb.group(2), a, one(mb.group(3)), ty)
        if ms := re.fullmatch(rf"std::sqrt\(({atom})\)", body):
            return self.node(ty, f"std::sqrt({one(ms.group(1))})")
        if re.fullmatch(atom, body):
            return one(body)
        if re.fullmatch(r"-?[\d.]+(?:e[-+]?\d+)?f?", e):
            return e
        return self.node(ty, self.scalar(e), 3 if re.fullmatch(r"\w+(?:::\w+)?(?:<\w+>)?\(.*\)", e) else 0, True)

    def reg_expr(self, e: str) -> Val:
        if e == "XmmReg{}":
            return self.const(0, 0)
        if re.fullmatch(_R, e):
            return self.get(e)
        m = re.fullmatch(r"(\w+)(?:<(\w+)>)?\((.*)\)", e)
        if not m or not _balanced(m.group(3)):
            raise Unsupported(e)
        fn, t, a = m.group(1), m.group(2), _split(m.group(3))
        if fn == "xmm_const64" and all(re.fullmatch(r"0x[0-9a-f]+ULL|\d+ULL", x) for x in a):
            return self.const(*(int(x[:-3], 0) for x in a))
        if fn == "xmm_load128":
            return self.load(a[0], 16, self.const(0, 0))
        if fn == "xmm_from_f32":
            return Val([Slot(self.fp_value(a[0], "float")), Slot(c=0), Slot(c=0), Slot(c=0)])
        if fn == "GPR":
            z = self.const(0, 0)
            if m0 := re.fullmatch(r"(0x[0-9a-f]+|\d+)(?:U|ULL)?", m.group(3)):
                return self.const(int(m0.group(1), 0) & ((1 << (32 if t == "uint32_t" else 64)) - 1), 0)
            if t == "uint32_t":
                z.slots[0] = Slot(None, self.node(t, f"static_cast<uint32_t>({self.scalar(m.group(3))})", 3, True))
            else:
                z.slots[0], z.slots[1] = Slot(), Slot()
                z.halves[0] = Half(None, self.node(t, f"to_u64({self.scalar(m.group(3))})", 3, True))
            return z
        if fn == "LOW":
            v, z = self.get(a[0]), self.const(0, 0)
            z.slots[0] = v.slots[0]
            if t == "uint64_t":
                z.slots[1], z.halves[0] = v.slots[1], v.halves[0]
            return z
        if t in ("float", "double") and fn in ("xmm_mul", "xmm_div", "xmm_add"):
            op = {"xmm_mul": "*", "xmm_div": "/"}.get(fn) or ("-" if a[2:] == ["true"] else "+")
            return self.arith(op, t, self.reg_expr(a[0]), self.reg_expr(a[1]))
        if fn == "xmm_minmax" and t == "float":
            x, y, c = self.reg_expr(a[0]), self.reg_expr(a[1]), ">" if a[2] == "true" else "<"
            ps = [(self.at(self.f(x, i), 3), self.at(self.f(y, i), 3)) for i in range(4)]
            return Val([Slot(self.node(t, f"({p} {c} {q} ? {p} : {q})")) for p, q in ps])
        if fn == "xmm_shufps":
            x, y, k = self.reg_expr(a[0]), self.reg_expr(a[1]), int(a[2].rstrip("U"), 0)
            return self.pick([(x, k & 3), (x, k >> 2 & 3), (y, k >> 4 & 3), (y, k >> 6 & 3)])
        if fn == "xmm_pshufd":
            x, k = self.reg_expr(a[0]), int(a[1].rstrip("U"), 0)
            return self.pick([(x, k >> 2 * i & 3) for i in range(4)])
        if fn == "xmm_unpck" and t in ("float", "uint32_t", "uint64_t", "double"):
            x, y, h = self.reg_expr(a[0]), self.reg_expr(a[1]), 2 if a[2] == "true" else 0
            return self.pick([(x, h), (y, h), (x, h + 1), (y, h + 1)] if t in ("float", "uint32_t") else [(x, h), (x, h + 1), (y, h), (y, h + 1)])
        if fn == "xmm_bin_u64":
            r = self.bitop(self.reg_expr(a[0]), self.reg_expr(a[1]), int(a[2]))
            if r is not None:
                return r
        if fn.startswith("xmm_") or fn == "det_xmm_ret":
            args = [self.whole(self.reg_expr(x)) if re.match(rf"{_R}$|xmm_|XmmReg", x) else self.scalar(x) for x in a]
            impure = fn == "det_xmm_ret" or "load" in fn or any("read_field" in x or re.search(r"\bv_|\ba\d", x) for x in args)
            w = self.node("XmmReg", f"{fn}{f'<{t}>' if t else ''}({', '.join(args)})", 3, impure)
            return self.lanes_of(w, False)
        raise Unsupported(e)

    # ---- statements
    def step(self, s: str) -> None:
        if self.names:
            s = re.sub(r"\buc[ab]_\w+", lambda m: self.at(self.names[m.group(0)], 3) if m.group(0) in self.names else m.group(0), s)
        if m := re.fullmatch(r"const (?:float|double) (uc[ab]_\w+) = (.+)", s):
            if m.group(1) in self.local and _LANE.fullmatch(m.group(2)):
                self.names[m.group(1)] = self.scalar(m.group(2))
                return
        if re.match(r"\(void\)[\x01(-]|\(void\)[\d.]", s):
            return
        if not _XREG.search(s):
            self.stmt(s)
        elif m := re.fullmatch(rf"({_R}) = (.+)", s):
            self.reg[m.group(1)] = self.reg_expr(m.group(2))
        elif m := re.fullmatch(rf"std::memset\(&({_R}), 0, 16\)", s):
            self.reg[m.group(1)] = self.const(0, 0)
        elif m := re.fullmatch(rf"std::memcpy\(&({_R}), {_PTR}, (4|8|16)\)", s):
            e = m.group(2) or f"to_u64(&{m.group(3)})"
            self.reg[m.group(1)] = self.load(self.scalar(e), int(m.group(4)), self.get(m.group(1)))
        elif m := re.fullmatch(rf"std::mem(?:cpy|move)\({_PTR}, &({_R}), (4|8|16)\)", s):
            e = m.group(1) or f"to_u64(&{m.group(2)})"
            self.store(self.scalar(e), int(m.group(4)), self.get(m.group(3)))
        elif m := re.fullmatch(rf"({_R})\.set64\((.+)\)", s):
            a = _split(m.group(2))
            if not all(re.fullmatch(r"0x[0-9a-f]+ULL|\d+ULL", x) for x in a):
                raise Unsupported(s)
            self.reg[m.group(1)] = self.const(*(int(x[:-3], 0) for x in a))
        elif m := re.fullmatch(rf"({_R})\.(set_f32|set_f64|set_lane<uint32_t>|set_lane<uint64_t>)\((\d), (.+)\)", s):
            self.set_part(m.group(1), m.group(2), int(m.group(3)), m.group(4))
        elif (m := re.fullmatch(rf"write_field<(uint64_t|uint32_t)>\((.+), ({_R})\.(?:lo64\(\)|(hi64)\(\)|lane<uint32_t>\(0\))\)", s)) and len(_split(m.group(2))) == 2:
            v, (e, off) = self.get(m.group(3)), _split(m.group(2))
            if m.group(4):
                v = Val(v.slots[2:] * 2, [v.halves[1], v.halves[1]])
            self.store(self.scalar(e) + (f" + {off}" if int(off, 0) else ""), 8 if m.group(1) == "uint64_t" else 4, v)
        elif m := re.fullmatch(r"(write_field<\w+>)\((.+)\)", s):
            self.stmt(f"{m.group(1)}({', '.join(self.scalar(x) for x in _split(m.group(2)))})")
        elif re.match(r"(?:const )?(?:float|double|bool|uint\d+_t|int\d+_t) \w+ = |\w+ = |return\b|det_set_xmm_(?:ret|args)\(", s):
            self.stmt(self.scalar(s))
        else:
            raise Unsupported(s)

    def set_part(self, r: str, how: str, i: int, e: str) -> None:
        old = self.get(r)
        v = Val(list(old.slots), list(old.halves))
        if how == "set_f32":
            v.slots[i], v.halves[i // 2] = Slot(self.fp_value(e, "float")), None
        elif how == "set_f64":
            v.slots[2 * i], v.slots[2 * i + 1], v.halves[i] = Slot(), Slot(), Half(self.fp_value(e, "double"))
        elif how == "set_lane<uint32_t>":
            if m := re.fullmatch(rf"({_R})\.lane<uint32_t>\((\d)\)", e):
                v.slots[i] = self.get(m.group(1)).slots[int(m.group(2))]
            elif e in ("0U", "0"):
                v.slots[i] = Slot(c=0)
            else:
                v.slots[i] = Slot(None, self.node("uint32_t", self.scalar(e), 0, True))
            v.halves[i // 2] = None
        else:
            if m := re.fullmatch(rf"({_R})\.(lo64|hi64)\(\)", e):
                o, k = self.get(m.group(1)), int(m.group(2) == "hi64")
                v.slots[2 * i], v.slots[2 * i + 1], v.halves[i] = o.slots[2 * k], o.slots[2 * k + 1], o.halves[k]
            elif m := re.fullmatch(r"read_field<uint64_t>\((.+)\)", e):
                b, off = _split(m.group(1))
                t = self.load(self.scalar(b) + (f" + {off}" if int(off, 0) else ""), 8, self.const(0, 0))
                v.slots[2 * i], v.slots[2 * i + 1], v.halves[i] = t.slots[0], t.slots[1], t.halves[0]
            elif re.fullmatch(r"0x[0-9a-f]+ULL|0ULL", e):
                t = self.const(int(e[:-3], 0), 0)
                v.slots[2 * i], v.slots[2 * i + 1], v.halves[i] = t.slots[0], t.slots[1], None
            else:
                raise Unsupported(e)
        self.reg[r] = v

    # ---- output
    def finish(self, live: list[str], start: dict[str, Val]) -> list[str]:
        last = self.items.pop() if self.items and self.items[-1] in (("stmt", "break"), ("stmt", "continue")) else None
        out = [(r, self.whole(self.reg[r])) for r in live if self.reg[r] is not start[r]]
        for r, w in out:
            # All new values are computed before any register changes, so swaps come out right.
            self.stmt(f"{r} = {w}")
        if last is not None:
            self.items.append(last)
        uses: dict[int, int] = {}

        def refs(t: str) -> list[int]:
            return [int(m.group(1)) for m in _REF.finditer(t)]
        for kind, x in reversed(self.items):
            for i in refs(x if kind == "stmt" else (self.nodes[x].expr if uses.get(x) else "")):
                uses[i] = uses.get(i, 0) + 1
        barrier, n = [], 0
        for kind, x in self.items:  # number of statements that may change memory or names so far
            barrier.append(n)
            n += kind == "stmt" and not _PURE_DECL.match(x)
        user = {}
        for pos, (kind, x) in enumerate(self.items):
            if kind == "stmt" or uses.get(x):
                for i in refs(x if kind == "stmt" else self.nodes[x].expr):
                    user[i] = pos
        text: dict[int, tuple[str, int]] = {}
        since: dict[int, int | None] = {}   # barrier count at the earliest impure part folded into an expression
        lines: list[str] = []

        def expand(t: str) -> tuple[str, int | None]:
            lo: int | None = None

            def sub(m: re.Match[str]) -> str:
                nonlocal lo
                i, need = int(m.group(1)), int(m.group(2))
                s, lv = text[i]
                if since.get(i) is not None:
                    lo = since[i] if lo is None else min(lo, since[i])
                return f"({s})" if lv < need else s
            return _REF.sub(sub, t), lo
        for pos, (kind, x) in enumerate(self.items):
            if kind == "stmt":
                lines.append(expand(x)[0] + ";")
                continue
            if not uses.get(x):
                continue
            nd = self.nodes[x]
            s, lo = expand(nd.expr)
            if nd.impure:
                lo = barrier[pos] if lo is None else min(lo, barrier[pos])
            if uses[x] == 1 and len(s) <= _MAX_EXPR and (lo is None or lo == barrier[user[x]]):
                text[x], since[x] = (s, nd.level), lo
            else:
                name = f"{_SUFFIX[nd.ty]}{x}"
                lines.append(f"const {nd.ty} {name} = {s};")
                text[x], since[x] = (name, 3), None
        return lines


def _exposed(stmts: list[str]) -> set[str]:
    """Registers a run may read before fully writing them."""
    need: set[str] = set()
    done: set[str] = set()
    for s in stmts:
        m = re.match(rf"({_R}) = |std::memset\(&({_R}), 0, 16\)|std::memcpy\(&({_R}), .*, 16\)$|({_R})\.set64\(", s)
        full = next((g for g in m.groups() if g), None) if m else None
        rest = s[m.end():] if m and m.group(1) else s
        for r in _XREG.findall(rest):
            if r not in done and r != (full if not (m and m.group(1)) else None):
                need.add(r)
        if full:
            done.add(full)
    return need


_UCOMI = re.compile(r"xmm_ucomi\(((?:[^(),]|\((?:[^()]|\([^()]*\))*\))+), ((?:[^(),]|\((?:[^()]|\([^()]*\))*\))+), ([2-5])\)")


def _compare_ops(code: str) -> str:
    """The four orderings are plain comparisons; "or unordered" is the negated opposite, also for NaN."""
    def sub(m: re.Match[str]) -> str:
        a, b = (x if re.fullmatch(r"-?[\w.]+(?:e-\d+f?)?|[\w:]+(?:<\w+>)?\((?:[^()]|\([^()]*\))*\)", x) else f"({x})" for x in m.group(1, 2))
        op = {"2": ">=", "3": ">=", "4": ">", "5": ">"}[m.group(3)]
        return f"{'!' if m.group(3) in '24' else ''}({a} {op} {b})"
    return _UCOMI.sub(sub, code)


def _brace_cases(lines: list[str]) -> list[str]:
    """Give a `case` that declares variables its own block, so no jump to a later label skips them."""
    def indent(ln: str) -> int:
        return len(ln) - len(ln.lstrip())
    out = list(lines)
    for k in range(len(out) - 1, -1, -1):
        if not re.match(r"\s*(?:case\b[^;{}]*|default):$", out[k]):
            continue
        ind = indent(out[k])
        end = next((j for j in range(k + 1, len(out)) if out[j].strip() and indent(out[j]) <= ind), len(out))
        body = [ln for ln in out[k + 1:end] if ln.strip()]
        if any(indent(ln) == indent(body[0]) and re.match(r"\s*const \w+ \w+ = ", ln) for ln in body):
            out[k] += " {"
            out.insert(end, " " * ind + "}")
    return out


def lower_function(code: str, rules: set[str] | None = None) -> str:
    """Rewrite the straight-line runs of one function."""
    if not _XREG.search(code):
        return code
    lines = code.split("\n")
    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(lines):
        if (i and lines[i - 1].rstrip().endswith((",", "=", "("))) or _CTRL.search(lines[i]) or not lines[i].strip().endswith((";", "; }")) or not lines[i].startswith("    ") or "consume_xmm_args" in lines[i] \
                or re.match(r"\s*(?:\[\[maybe_unused\]\] )?XmmReg ", lines[i]):
            i += 1
            continue
        j = i
        while j < len(lines) and not _CTRL.search(lines[j]) and lines[j].strip().endswith((";", "; }")) and "consume_xmm_args" not in lines[j] \
                and not re.match(r"\s*(?:\[\[maybe_unused\]\] )?XmmReg ", lines[j]):
            j += 1
            if re.search(r"\b(?:return|break|continue)\b", lines[j - 1]):
                break
        runs.append((i, j))
        i = j
    stmts = {r: [s for ln in lines[r[0]:r[1]] for s in _statements(ln)] for r in runs}
    inside = {k for a, b in runs for k in range(a, b)}
    outside: set[str] = set()
    for k, ln in enumerate(lines):
        if k not in inside and not re.match(r"\s*(?:\[\[maybe_unused\]\] )?XmmReg ", ln):
            outside.update(_XREG.findall(ln))
    exposed = {r: _exposed(stmts[r]) for r in runs}
    seq = [1]
    fp = bool(re.search(r"<float>|<double>|\bf(?:32|64)\(|set_f", code))
    for r in reversed(runs):
        ss = stmts[r]
        if not any(_XREG.search(s) for s in ss):
            continue
        regs = sorted({x for s in ss for x in _XREG.findall(s)})
        own = " ".join(ss)
        rest = "\n".join(lines[:r[0]] + lines[r[1]:])
        run = Run(seq, fp, {x for x in re.findall(r"\buc[ab]_\w+", own) if not re.search(rf"\b{x}\b", rest)})
        for x in regs:
            # The whole register is a value too: its variable may change before the value is used.
            run.reg[x] = run.lanes_of(x, True)
            run.reg[x].whole = run.node("XmmReg", x, 3, True)
        start = dict(run.reg)
        ends = any(re.match(r"return\b", s) for s in ss)
        live = [] if ends else [x for x in regs if x in outside or any(x in exposed[o] for o in runs)]
        try:
            tail = [s for s in ss if re.match(r"return\b", s)]
            if (tail and ss[-1] is not tail[0]) or any(s in ("break", "continue") for s in ss[:-1]):
                raise Unsupported("jump in the middle")
            for s in ss:
                run.step(s)
            new = run.finish(live, start)
        except Unsupported as ex:
            _reject(str(ex))
            continue
        old_x, new_x = sum(len(_XREG.findall(s)) for s in ss), sum(len(re.findall(r"\bx_xmm|\bm\d+\b", s)) for s in new)
        size_old, size_new = sum(map(len, ss)), sum(map(len, new))
        if new_x >= old_x or len(new) > 1.5 * len(ss) or size_new > 1.3 * size_old:
            _reject(f"not simpler: xmm {'worse' if new_x >= old_x else 'ok'}, lines {'worse' if len(new) > 1.5 * len(ss) else 'ok'}")
            continue
        ind = lines[r[0]][:len(lines[r[0]]) - len(lines[r[0]].lstrip())]
        lines[r[0]:r[1]] = [ind + s for s in new]
        if rules is not None:
            rules.add("SIMD-16_XMM_TO_FLOAT_MATH")
    out = _compare_ops("\n".join(_brace_cases(lines)))
    body = re.sub(r"(?m)^\s*(?:\[\[maybe_unused\]\] )?XmmReg x_.*$", "", out)
    used = set(_XREG.findall(body))

    def decl(m: re.Match[str]) -> str:
        keep = [x for x in re.findall(_R, m.group(2)) if x in used]
        return f"{m.group(1)}{', '.join(x + '{}' for x in keep)};\n" if keep else ""
    return re.sub(rf"(?m)^(\s*(?:\[\[maybe_unused\]\] )?XmmReg )({_R}\{{\}}(?:, {_R}\{{\}})*);\n", decl, out)
