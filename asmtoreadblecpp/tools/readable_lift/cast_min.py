#!/usr/bin/env python3
"""cast_min.py -- Remove integer casts that cannot change the result. Zero AI.

Each statement is parsed into a small typed C++ expression tree and rewritten under two questions:
  - how many low bits does the consumer keep (`demand`)?
  - how large can this value be (`max_value`)?
A line that does not parse, or uses anything unknown in a way that matters, is left exactly as it was.
`cast_min_proof.py` proves rewrites with Z3.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

BITS = {"bool": 1, "u8": 8, "i8": 8, "u16": 16, "i16": 16, "u32": 32, "i32": 32, "u64": 64, "i64": 64, "u128": 128, "i128": 128}
CPP = {
    "uint8_t": "u8", "int8_t": "i8", "uint16_t": "u16", "int16_t": "i16", "uint32_t": "u32", "int32_t": "i32",
    "uint64_t": "u64", "int64_t": "i64", "unsigned": "u32", "int": "i32", "uintptr_t": "u64", "size_t": "u64",
    "bool": "bool", "unsigned __int128": "u128", "__int128": "i128",
}
NAMES = {"u8": "uint8_t", "i8": "int8_t", "u16": "uint16_t", "i16": "int16_t", "u32": "uint32_t", "i32": "int32_t",
         "u64": "uint64_t", "i64": "int64_t", "bool": "bool", "u128": "unsigned __int128", "i128": "__int128"}
_TMPL_CALL = re.compile(r"<[\w:*&, ]+(?:<[\w:*&, ]+>[\w:*&, ]*)?>\s*\(")  # `name<T>(` is a template call, never two comparisons
_CALL_T = {"__builtin_bswap64": "u64", "__builtin_bswap32": "u32", "__builtin_bswap16": "u16"}
_BITSCAN = {"__builtin_ctzll": 63, "__builtin_clzll": 63, "__builtin_ctz": 31, "__builtin_clz": 31, "__builtin_popcountll": 64, "__builtin_popcount": 32}
_TOK = re.compile(r"\s*(0x[0-9a-fA-F]+(?:ULL|LL|U)?|\d+(?:ULL|LL|U)?(?![\w.])|[A-Za-z_]\w*(?:::\w+)*|<<|>>|<=|>=|==|!=|&&|\|\||->|[-+*/%&|^~!<>?:(),.\[\]])")
_PREC = {"||": 1, "&&": 2, "|": 3, "^": 4, "&": 5, "==": 6, "!=": 6, "<": 7, "<=": 7, ">": 7, ">=": 7, "<<": 8, ">>": 8, "+": 9, "-": 9, "*": 10, "/": 10, "%": 10}
_CMP = {"==", "!=", "<", "<=", ">", ">="}
OBSERVER = None  # a `Recorder` that receives every accepted rewrite
Env = dict  # name -> (type, max value or None)


class NoParse(Exception):
    """The text is outside the subset understood here."""


@dataclass(frozen=True)
class N:
    k: str                      # lit var cast bin un tern call idx mem
    t: str | None = None        # result type, None when unknown
    a: tuple = field(default=())
    s: str = ""                 # operator, name, or literal text
    v: int = 0                  # literal value
    mx: int | None = None       # known upper bound of a variable


def signed(t: str | None) -> bool:
    return t is not None and t[0] == "i"


def promote(t: str) -> str:
    return "i32" if BITS[t] < 32 else t


def common(x: str, y: str) -> str:
    x, y = promote(x), promote(y)
    if x == y:
        return x
    if BITS[x] != BITS[y]:
        return x if BITS[x] > BITS[y] else y
    return x if not signed(x) else y


def lit(v: int, t: str | None = None) -> N:
    """A literal; without `t` it gets the type C++ gives its plain decimal/hex spelling."""
    if t is None:
        t = "i32" if v < 1 << 31 else ("u32" if v < 1 << 32 else ("i64" if v < 1 << 63 else "u64"))
        if v > 9 and v >= 1 << 31:
            return N("lit", t, s=hex(v), v=v)
        return N("lit", t, s=str(v) if v < 10 else hex(v), v=v)
    sfx = {"u32": "U", "u64": "ULL"}[t]
    return N("lit", t, s=(str(v) if v < 10 else hex(v)) + sfx, v=v)


class _Parser:
    def __init__(self, text: str, env: Env) -> None:
        self.toks: list[str] = []
        self.pos: list[int] = []
        self.text, self.env, self.i = text, env, 0
        p = 0
        while p < len(text):
            if text[p:].strip() == "":
                break
            m = _TOK.match(text, p)
            if not m:
                raise NoParse(text[p:p + 20])
            self.toks.append(m.group(1))
            self.pos.append(m.start(1))
            p = m.end()

    def peek(self) -> str:
        return self.toks[self.i] if self.i < len(self.toks) else ""

    def take(self, want: str = "") -> str:
        t = self.peek()
        if not t or (want and t != want):
            raise NoParse(f"wanted {want!r}, got {t!r}")
        self.i += 1
        return t

    def tern(self) -> N:
        c = self.binary(1)
        if self.peek() != "?":
            return c
        self.take("?")
        x = self.tern()
        self.take(":")
        y = self.tern()
        t = None
        if x.t and y.t and x.t in BITS and y.t in BITS:
            t = x.t if x.t == y.t else common(x.t, y.t)
        return N("tern", t, (c, x, y))

    def binary(self, lo: int) -> N:
        x = self.unary()
        while (op := self.peek()) in _PREC and _PREC[op] >= lo:
            self.take()
            x = mk_bin(op, x, self.binary(_PREC[op] + 1))
        return x

    def unary(self) -> N:
        op = self.peek()
        if op in ("-", "~", "!", "&", "*"):
            self.take()
            return mk_un(op, self.unary())
        return self.postfix(self.primary())

    def postfix(self, x: N) -> N:
        while True:
            t = self.peek()
            if t in (".", "->"):
                self.take()
                nm = t + self.take()
                if self.peek() == "<" and _TMPL_CALL.match(self.text, self.pos[self.i]):
                    targ = self.template()
                    x = N("call", CPP.get(targ), (N("mem", None, (x,), s=f"{nm}<{targ}>"), *self.args()), s="")
                    continue
                x = N("mem", None, (x,), s=nm)
                if self.peek() == "(":
                    x = N("call", "u64" if x.s in (".lo64", ".hi64") else None, (x, *self.args()), s="")
            elif t == "[":
                self.take()
                i = self.tern()
                self.take("]")
                x = N("idx", None, (x, i))
            else:
                return x

    def args(self) -> list[N]:
        self.take("(")
        out: list[N] = []
        while self.peek() != ")":
            out.append(self.tern())
            if self.peek() == ",":
                self.take()
            elif self.peek() != ")":
                raise NoParse("argument list")
        self.take(")")
        return out

    def template(self) -> str:
        """Return the raw text inside `<...>`."""
        self.take("<")
        start, depth = self.pos[self.i], 1
        while depth:
            t = self.take()
            depth += {"<": 1, ">": -1, ">>": -2, "<<": 2}.get(t, 0)
            if depth < 0:
                raise NoParse("template")
        return self.text[start:self.pos[self.i - 1]].strip()

    def primary(self) -> N:
        t = self.take()
        if t == "(":
            x = self.tern()
            self.take(")")
            return x
        if t[0].isdigit():
            m = re.match(r"(0x[0-9a-fA-F]+|\d+)(\w*)$", t)
            if not m or (len(m.group(1)) > 1 and m.group(1)[0] == "0" and m.group(1)[1] != "x"):
                raise NoParse(t)
            v, sfx = int(m.group(1), 0), m.group(2)
            order = ["i32", "u32", "i64", "u64"] if t.startswith("0x") else ["i32", "i64"]
            if "U" in sfx:
                order = [x for x in ("u32", "u64") if x == "u64" or "LL" not in sfx]
            elif "LL" in sfx:
                order = [x for x in order if BITS[x] == 64]
            for ty in order:
                if v < 1 << (BITS[ty] - signed(ty)):
                    return N("lit", ty, s=t, v=v)
            raise NoParse(t)
        if not (t[0].isalpha() or t[0] == "_"):
            raise NoParse(t)
        if self.peek() == "<" and t not in self.env and _TMPL_CALL.match(self.text, self.pos[self.i]):
            targ = self.template()
            args = self.args()
            if t == "static_cast" and len(args) == 1:
                return N("cast", CPP.get(targ), (args[0],), s=targ)
            return N("call", CPP.get(targ) if t == "read_field" else None, tuple(args), s=f"{t}<{targ}>")
        if self.peek() == "(":
            args = self.args()
            if t in CPP and len(args) == 1:
                return N("cast", CPP[t], (args[0],), s=t)
            if t == "to_u64" and len(args) == 1:
                return N("cast", "u64", (args[0],), s="to_u64") if args[0].t in BITS else N("call", "u64", tuple(args), s=t)
            return N("call", _CALL_T.get(t, "i32" if t in _BITSCAN else None), tuple(args), s=t)
        if t in ("true", "false"):
            return N("lit", "bool", s=t, v=int(t == "true"))
        ty, mx = self.env.get(t, (None, None))
        return N("var", ty, s=t, mx=mx)


def mk_bin(op: str, x: N, y: N) -> N:
    if op in _CMP or op in ("&&", "||"):
        return N("bin", "bool", (x, y), s=op)
    if x.t not in BITS or y.t not in BITS:
        return N("bin", None, (x, y), s=op)
    return N("bin", promote(x.t) if op in ("<<", ">>") else common(x.t, y.t), (x, y), s=op)


def mk_un(op: str, x: N) -> N:
    if op == "!":
        return N("un", "bool", (x,), s=op)
    if op in ("-", "~") and x.t in BITS:
        return N("un", promote(x.t), (x,), s=op)
    return N("un", None, (x,), s=op)


def parse(text: str, env: Env) -> N:
    p = _Parser(text, env)
    x = p.tern()
    if p.i != len(p.toks):
        raise NoParse("trailing text")
    return x


# ---------------------------------------------------------------- printing

def show(x: N, outer: int = 0) -> str:
    if x.k in ("lit", "var"):
        return x.s
    if x.k == "cast":
        fn = "to_u64" if x.s == "to_u64" else f"static_cast<{x.s}>"
        return f"{fn}({show(x.a[0])})"
    if x.k == "call":
        if not x.s:
            return f"{show(x.a[0], 99)}({', '.join(show(y) for y in x.a[1:])})"
        return f"{x.s}({', '.join(show(y) for y in x.a)})"
    if x.k == "mem":
        return f"{show(x.a[0], 99)}{x.s}"
    if x.k == "idx":
        return f"{show(x.a[0], 99)}[{show(x.a[1])}]"
    if x.k == "un":
        r = x.s + show(x.a[0], 50)
        return f"({r})" if outer >= 50 else r
    if x.k == "tern":
        return f"({show(x.a[0], 1)} ? {show(x.a[1], 1)} : {show(x.a[2], 1)})"
    op, pr = x.s, _PREC[x.s]

    def side(y: N, right: bool) -> str:
        if y.k != "bin":
            return show(y, 40)
        # Only chains that read unambiguously (and never trigger -Wparentheses) go without parentheses.
        same = y.s == op and op in ("+", "&", "|", "^", "&&", "||", "*") and not right
        plain = same or (op in ("+", "-") and y.s == "*") or (op in ("+", "-") and y.s in ("+", "-") and not right)
        plain = plain or (op in _CMP and y.s in ("+", "-", "*")) or (op == "&&" and y.s in _CMP) or (op == "||" and y.s in _CMP)
        return show(y) if plain else f"({show(y)})"
    r = f"{side(x.a[0], False)} {op} {side(x.a[1], True)}"
    return f"({r})" if outer > 0 and (outer >= 40 or outer > pr) else r


# ---------------------------------------------------------------- value bounds

def max_value(x: N) -> int | None:
    """Largest possible value, or None when it may be negative or is unknown."""
    if x.t not in BITS:
        return None
    full = None if signed(x.t) else (1 << BITS[x.t]) - 1
    top = (1 << (BITS[x.t] - signed(x.t))) - 1
    r: int | None = None
    if x.k == "lit":
        return x.v
    if x.k == "var":
        r = x.mx
    elif x.k == "cast":
        r = max_value(x.a[0])
    elif x.k == "call":
        r = _BITSCAN.get(x.s)
    elif x.k == "tern":
        p, q = max_value(x.a[1]), max_value(x.a[2])
        r = max(p, q) if p is not None and q is not None else None
    elif x.k == "bin" and x.t != "bool":
        p, q = max_value(x.a[0]), max_value(x.a[1])
        if x.s == "&":
            # Masking by a value that cannot be negative bounds the result, whatever the other side is.
            known = [z for z in (p, q) if z is not None]
            r = min(known) if known else None
        elif p is None:
            r = None
        elif x.s == ">>":
            c = _count(x.a[1])
            r = p >> c if c is not None else p
        elif x.s in ("/", "%"):
            r = p
        elif q is not None:
            if x.s == "+":
                r = p + q
            elif x.s == "*":
                r = p * q
            elif x.s in ("|", "^"):
                r = (1 << max(p.bit_length(), q.bit_length())) - 1
            elif x.s == "<<":
                c = _count(x.a[1])
                r = p << c if c is not None else None
    if r is not None and r <= top:
        return r
    return full


def _count(x: N) -> int | None:
    """The shift count when it is a literal, including the lifter's `(static_cast<unsigned>(N) & 63U)`."""
    if x.k == "lit":
        return x.v
    if x.k == "cast" and x.t in BITS and not signed(x.t):
        c = _count(x.a[0])
        return None if c is None else c & ((1 << BITS[x.t]) - 1)
    if x.k == "bin" and x.s == "&":
        p, q = _count(x.a[0]), _count(x.a[1])
        return p & q if p is not None and q is not None else None
    return None


# ---------------------------------------------------------------- rewriting

def _wide(t: str | None, n: int, x: N, y: N) -> bool:
    """May `&|^` on these operands be used when only `n` low bits matter?"""
    return t in BITS and (BITS[t] >= n or (max_value(x) is not None and max_value(y) is not None))


def _bounded(op: str, x: N, y: N) -> bool:
    """`x op y` cannot leave its own type, so its value is exact even if that type is narrow or signed."""
    p, q = max_value(x), max_value(y)
    if p is None or q is None or op not in ("+", "*"):
        return False
    t = common(x.t, y.t)
    return (p + q if op == "+" else p * q) < 1 << (BITS[t] - signed(t))


def demand(x: N, n: int) -> N:
    """An expression whose value equals `x` modulo 2**n. Its type may differ from `x`'s."""
    if x.t not in BITS or x.t == "bool":
        return exact(x)
    mask = (1 << n) - 1
    if x.k == "cast":
        e = x.a[0]
        if e.t not in BITS:
            return exact(x)
        w = BITS[x.t]
        if w >= n:
            return demand(e, n)
        hi = max_value(e)
        if hi is not None and hi < 1 << (w - signed(x.t)):
            return demand(e, n)
        return _recast(x, demand(e, w))
    if x.k == "tern":
        p, q = (lit(y.v & mask) if y.k == "lit" and y.v > mask else y for y in (demand(x.a[1], n), demand(x.a[2], n)))
        # Below n bits, the conversion of a negative arm to the common type would be lost.
        fits = BITS[x.t] >= n or (max_value(x.a[1]) is not None and max_value(x.a[2]) is not None)
        if fits and p.t in BITS and q.t in BITS:
            t = p.t if p.t == q.t else common(p.t, q.t)
            if BITS[t] >= n or (max_value(p) is not None and max_value(q) is not None):
                return N("tern", t, (cond(x.a[0]), p, q))
        return exact(x)
    if x.k == "un" and x.s == "~":
        p = demand(x.a[0], n)
        return mk_un("~", p) if p.t in BITS and p.t != "bool" and BITS[x.t] >= n and BITS[promote(p.t)] >= n else exact(x)
    if x.k != "bin":
        return exact(x)
    op, (a, b), w = x.s, x.a, BITS[x.t]
    m = min(n, w)
    if op in ("&", "|"):
        for z, o in ((a, b), (b, a)):
            if op == "&":
                keep = _known_mask(z)
                if keep is not None:
                    if keep & mask == 0 and _no_effect(o):
                        return lit(0)
                    if keep & mask == mask and w >= n:
                        return demand(o, n)
                    hi = max_value(o)
                    if hi is not None and hi & ~keep == 0 and (hi & (hi + 1)) == 0:
                        return demand(o, n)
    if op in ("+", "-", "*", "&", "|", "^") and a.t in BITS and b.t in BITS and w >= n:
        a2, b2 = demand(a, n), demand(b, n)
        if op == "|":
            for z, o in ((a2, b2), (b2, a2)):
                if z.k == "lit" and z.v == 0:
                    return o
        for p, q in ((a2, b2), (a2, exact(b)), (exact(a), b2)):
            if p.t not in BITS or q.t not in BITS:
                continue
            t = common(p.t, q.t)
            if op in ("&", "|", "^"):
                ok = _wide(t, n, p, q)
            else:
                ok = (not signed(t) and BITS[t] >= n) or _bounded(op, p, q)
            if ok:
                return mk_bin(op, p, q)
        return exact(x)
    if op in ("&", "|", "^") and max_value(a) is not None and max_value(b) is not None:
        p, q = value(a), value(b)
        if max_value(p) is not None and max_value(q) is not None:
            return mk_bin(op, p, q)
    if op == "<<" and w >= n:
        c = _count(b)
        p = demand(a, m)
        if c is not None and p.t in BITS and not signed(promote(p.t)) and BITS[p.t] >= n and c < BITS[p.t]:
            return mk_bin("<<", p, _count_lit(c))
    if op == ">>" and max_value(a) is not None:
        c = _count(b)
        p = value(a)
        if c is not None and p.t in BITS and max_value(p) is not None and c < BITS[promote(p.t)]:
            return mk_bin(">>", p, _count_lit(c))
    return exact(x)


def _count_lit(c: int) -> N:
    return N("lit", "i32", s=str(c), v=c)


def _known_mask(x: N) -> int | None:
    """The constant an `&` operand stands for, as an unsigned 64-bit pattern."""
    if x.k == "lit":
        return x.v
    if x.k == "un" and x.s == "~" and x.a[0].k == "lit" and x.t in BITS:
        return ~x.a[0].v & ((1 << 64) - 1) if signed(x.t) else ~x.a[0].v & ((1 << BITS[x.t]) - 1)
    return None


def _no_effect(x: N) -> bool:
    if x.k == "call" and x.s.split("<")[0] != "read_field" and x.s not in _BITSCAN and x.s not in _CALL_T:
        return False
    return all(_no_effect(y) for y in x.a)


def value(x: N) -> N:
    """An expression with exactly the same mathematical value; its type may differ."""
    if x.t not in BITS or x.t == "bool":
        return exact(x)
    if x.k == "cast" and x.a[0].t in BITS:
        hi = max_value(x.a[0])
        if hi is not None and hi < 1 << (BITS[x.t] - signed(x.t)):
            return value(x.a[0])
        return _recast(x, demand(x.a[0], BITS[x.t]))
    hi = max_value(x)
    if hi is not None and x.k == "bin":
        r = demand(x, BITS[x.t])
        if r.t in BITS and (r.t == x.t or (max_value(r) is not None and _same_value(r, x))):
            return r
    return exact(x)


def _same_value(r: N, x: N) -> bool:
    """`r` equals `x` modulo x's width; it is the same value if `r` cannot reach beyond that width."""
    hi = max_value(r)
    return hi is not None and hi < 1 << BITS[x.t]


def _recast(x: N, e: N) -> N:
    if e.t == x.t:
        return e
    if e.k == "lit" and x.t in ("u32", "u64"):
        return lit(e.v & ((1 << BITS[x.t]) - 1), x.t)
    return N("cast", x.t, (e,), s=x.s)


def exact(x: N) -> N:
    """Same value and same type, with the operands simplified."""
    if not x.a:
        return x
    if x.k == "cast":
        e = x.a[0]
        if x.t not in BITS or e.t not in BITS or x.t == "bool" or e.t == "bool":
            return N(x.k, x.t, (cond(e) if e.t == "bool" else exact(e),), x.s)
        return _recast(x, demand(e, BITS[x.t]))
    if x.k == "call" and x.s.startswith(("read_field<", "write_field<")):
        rest = x.a[2:]
        ty = CPP.get(x.s[x.s.index("<") + 1:-1])
        return N("call", x.t, (stored(x.a[0], "u64"), stored(x.a[1], "u64"), *(stored(r, ty) for r in rest)), x.s)
    if x.k == "bin":
        if x.s in ("&&", "||"):
            return N("bin", "bool", (cond(x.a[0]), cond(x.a[1])), x.s)
        if x.s in _CMP:
            return _compare(x)
        if x.t in BITS and not signed(x.t):
            r = _exact_unsigned(x)
            if r is not None:
                return r
        if x.s in ("<<", ">>") and (c := _count(x.a[1])) is not None and x.a[0].t in BITS and c < BITS[promote(x.a[0].t)]:
            return mk_bin(x.s, exact(x.a[0]), _count_lit(c))
    if x.k == "un" and x.s == "!":
        return N("un", "bool", (cond(x.a[0]),), "!")
    if x.k == "tern":
        return N("tern", x.t, (cond(x.a[0]), exact(x.a[1]), exact(x.a[2])))
    return N(x.k, x.t, tuple(exact(y) for y in x.a), x.s, x.v, x.mx)


def _exact_unsigned(x: N) -> N | None:
    a, b = x.a
    w = BITS[x.t]
    if x.s in ("+", "-", "*", "&", "|", "^") and a.t in BITS and b.t in BITS:
        a2, b2 = demand(a, w), demand(b, w)
        for p, q in ((a2, b2), (a2, exact(b)), (exact(a), b2)):
            if p.t in BITS and q.t in BITS and common(p.t, q.t) == x.t:
                return mk_bin(x.s, p, q)
    return None


def _compare(x: N) -> N:
    a, b = x.a
    if a.t not in BITS or b.t not in BITS:
        return N("bin", "bool", (exact(a), exact(b)), x.s)
    if max_value(a) is not None and max_value(b) is not None:
        p, q = value(a), value(b)
        if _comparable(p, q):
            return N("bin", "bool", (p, q), x.s)
    c = common(a.t, b.t)
    if not signed(c):
        a2, b2 = demand(a, BITS[c]), demand(b, BITS[c])
        for p, q in ((a2, b2), (a2, exact(b)), (exact(a), b2)):
            if p.t in BITS and q.t in BITS and common(p.t, q.t) == c and _comparable(p, q, True):
                return N("bin", "bool", (p, q), x.s)
    return N("bin", "bool", (exact(a), exact(b)), x.s)


def _comparable(p: N, q: N, wrapped: bool = False) -> bool:
    """No sign-compare or always-true warning, and (unless `wrapped`) both values survive the conversion."""
    if p.t not in BITS or q.t not in BITS:
        return False
    if not wrapped and (max_value(p) is None or max_value(q) is None):
        return False
    for y, z in ((p, q), (q, p)):
        if signed(y.t) and y.k != "lit" and not signed(z.t):
            return False
        if y.k == "lit" and z.t in BITS and y.v > (1 << (BITS[z.t] - signed(z.t))) - 1:
            return False
    return p.k != "lit" or q.k != "lit"


def cond(x: N) -> N:
    """`x` used as a condition."""
    if x.k == "cast" and x.t in BITS and x.a[0].t in BITS:
        hi = max_value(x.a[0])
        e = x.a[0]
        if e.k == "bin" and e.s == "|" and any(y.k == "lit" and y.v for y in e.a):
            return N("cast", x.t, (exact(e),), s=x.s)  # without the cast, compilers warn that it is always true
        if x.t == "bool" or x.a[0].t == "bool" or (hi is not None and hi < 1 << (BITS[x.t] - signed(x.t))):
            return cond(x.a[0])
    return exact(x)


def stored(x: N, t: str | None) -> N:
    """`x` implicitly converted to `t` (assignment, by-value argument, or return)."""
    if t not in BITS or x.t not in BITS:
        return exact(x)
    if t == "bool":
        return cond(x) if x.t == "bool" else exact(x)
    if x.t == "bool":
        return exact(x)
    r = demand(x, BITS[t])
    if r.k == "lit" and r.v >= 1 << (BITS[t] - signed(t)):
        if signed(t):
            return exact(x)
        r = lit(r.v & ((1 << BITS[t]) - 1))
    if r.k == "un" and r.s == "-" and r.a[0].k == "lit" and not signed(t):
        if BITS[t] < 64:
            r = lit(-r.a[0].v & ((1 << BITS[t]) - 1))  # avoids a constant-conversion warning
    return r if r.t in BITS and (BITS[r.t] >= BITS[t] or not signed(r.t) or max_value(r) is not None or r.k == "un") else exact(x)


# ---------------------------------------------------------------- statements

_TY_ALT = r"uint8_t|uint16_t|uint32_t|uint64_t|int8_t|int16_t|int32_t|int64_t|unsigned __int128|__int128|unsigned|bool"
_DECL = re.compile(rf"^(\s*(?:const )?({_TY_ALT}) (\w+) = )(.+?)(; \(void\)\3;|;)$")
_ASSIGN = re.compile(r"^(\s*(\w+) = )(.+)(;)$")
_WRITE = re.compile(r"^(\s*)(write_field<\w+>\(.+\))(;)$")
_RETURN = re.compile(r"^(\s*(?:case \d+U: )?return )(.+)(;)$")
_ANY_DECL = re.compile(rf"(?:^|[(;,{{]\s*|\bconst )({_TY_ALT}) (\w+)\b(?=\s*[=,;){{])")
_MULTI_DECL = re.compile(rf"^\s*({_TY_ALT}) (\w+ = [^,;()]+(?:,\s*\w+ = [^,;()]+)+);", re.M)
_IF = re.compile(r"\b(if|while) \(")


def _close(s: str, i: int) -> int:
    """Index of the `)` matching the `(` at `i`."""
    d = 0
    for j in range(i, len(s)):
        d += (s[j] == "(") - (s[j] == ")")
        if d == 0:
            return j
    raise NoParse("unbalanced")


def _shorter(old: str, new: str) -> str:
    return new if len(new) < len(old) else old


def _expr(text: str, env: Env, t: str | None, is_cond: bool = False) -> str:
    try:
        x = parse(text, env)
        new = _shorter(text, show(cond(x) if is_cond else stored(x, t)))
        if OBSERVER is not None and new != text:
            OBSERVER(x, new, env, t, is_cond)
        return new
    except (NoParse, RecursionError):
        return text


def _conditions(ln: str, env: Env) -> str:
    out, p = "", 0
    while m := _IF.search(ln, p):
        try:
            e = _close(ln, m.end() - 1)
        except NoParse:
            break
        out += ln[p:m.end()] + _expr(ln[m.end():e], env, None, True) + ")"
        p = e + 1
    return out + ln[p:]


def build_env(code: str) -> Env:
    """Types of all names, and bounds for names whose every declaration is a bounded constant."""
    types: dict[str, set[str]] = {}
    for ln in code.splitlines():
        for m in _ANY_DECL.finditer(ln):
            types.setdefault(m.group(2), set()).add(CPP[m.group(1)])
    for m in _MULTI_DECL.finditer(code):  # `uint64_t a = 0, b = a1,` may continue over several lines
        for nm in re.findall(r"(\w+) = ", m.group(2)):
            types.setdefault(nm, set()).add(CPP[m.group(1)])
    env: Env = {k: (next(iter(v)), None) for k, v in types.items() if len(v) == 1}
    bounds: dict[str, int | None] = {}
    for ln in code.splitlines():
        m = _DECL.match(ln)
        if not m or not ln.lstrip().startswith("const ") or m.group(3) not in env:
            continue
        try:
            hi = max_value(stored(parse(m.group(4), env), CPP[m.group(2)]))
        except (NoParse, RecursionError):
            hi = None
        nm = m.group(3)
        top = (1 << BITS[env[nm][0]]) - 1
        if hi is None or hi > top or (nm in bounds and bounds[nm] is None):
            bounds[nm] = None
        else:
            bounds[nm] = max(hi, bounds.get(nm) or 0)
        env[nm] = (env[nm][0], bounds[nm])
    # A name declared more than once keeps only a bound that every declaration satisfies.
    return {k: (t, bounds.get(k)) for k, (t, _b) in env.items()}


def minimize_casts(code: str, ret_t: str | None = None, rules: set[str] | None = None) -> str:
    """Rewrite one function's body lines; the text outside understood statements is unchanged."""
    env = build_env(code)
    out: list[str] = []
    for ln in code.splitlines():
        new = ln
        if ln.lstrip().startswith("//") or '"' in ln or "[&]" in ln:
            out.append(ln)
            continue
        if m := _DECL.match(ln):
            new = m.group(1) + _expr(m.group(4), env, CPP[m.group(2)]) + m.group(5)
        elif m := _WRITE.match(ln):
            new = m.group(1) + _expr(m.group(2), env, None) + m.group(3)
        elif (m := _RETURN.match(ln)) and ret_t in BITS:
            new = m.group(1) + _expr(m.group(2), env, ret_t) + m.group(3)
        elif (m := _ASSIGN.match(ln)) and m.group(2) in env:
            new = m.group(1) + _expr(m.group(3), env, env[m.group(2)][0]) + m.group(4)
        elif _IF.search(ln):
            new = _conditions(ln, env)
        if new != ln and rules is not None:
            rules.add("EXPR-30_TYPED_CAST_MINIMIZE")
        out.append(new)
    return "\n".join(out) + ("\n" if code.endswith("\n") else "")


class Recorder:
    """Collects distinct rewrites, with variables renamed so that equal ones are kept once."""

    def __init__(self) -> None:
        self.seen, self.jobs = 0, {}

    def __call__(self, old: N, new: str, env: Env, t: str | None, is_cond: bool) -> None:
        self.seen += 1
        ren: dict[str, str] = {}

        def sub(m: re.Match[str]) -> str:
            nm = m.group(0)
            return ren.setdefault(nm, f"x{len(ren)}") if nm in env else nm
        o, n = (re.sub(r"\b[A-Za-z_]\w*\b", sub, s) for s in (show(old), new))
        e = {v: list(env[k]) for k, v in ren.items()}
        self.jobs.setdefault((o, n, str(e), t, is_cond), [o, n, e, t, is_cond])

    def dump(self) -> dict:
        return {"rewrites": self.seen, "distinct": list(self.jobs.values())}


_SIG = re.compile(r"(?m)^(?:\[\[\w+\]\] )?inline ([\w ]+?) \w+\(")


def minimize_function(code: str, rules: set[str] | None = None) -> str:
    """`minimize_casts` for a complete function, with the return type taken from its signature."""
    m = _SIG.search(code)
    out = minimize_casts(code, CPP.get(m.group(1)) if m else None, rules)
    if m and out != code:
        # A dropped `x & 0` can leave a parameter unused, which -Wextra rejects unless its name is commented out.
        end = out.index("{", m.end())
        sig, body = out[m.end():end], out[end:]
        for nm in re.findall(r"\b(a\d+)\b(?=[,)])", sig):
            if not re.search(rf"\b{nm}\b", body):
                sig = re.sub(rf"\b{nm}\b(?=[,)])", f"/*{nm}*/", sig)
        out = out[:m.end()] + sig + body
        # The same for register variables declared at the top.
        dm = re.search(r"(?m)^    uint64_t (v_\w+ = [^,;()]+(?:, v_\w+ = [^,;()]+)*);\n", out)
        if dm:
            keep = [d for d in dm.group(1).split(", ") if len(re.findall(rf"\b{d.split(' ')[0]}\b", out)) > 1]
            out = out[:dm.start()] + (f"    uint64_t {', '.join(keep)};\n" if keep else "") + out[dm.end():]
    return out
