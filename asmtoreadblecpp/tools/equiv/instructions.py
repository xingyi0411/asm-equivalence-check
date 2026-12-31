"""What one instruction does to a state. A part of the class Prover."""
from __future__ import annotations

from equiv import base
from equiv.base import *  # noqa: F403


class Instructions:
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

    def shifted(self, r: z3.BitVecRef, number: int) -> z3.BitVecRef | None:
        """r * number as (r * C) << k, where C is a constant of the code: compilers write a rotated product as r * (C << k) | r * C >> n."""
        w = r.size()
        k = (number & -number).bit_length() - 1
        if k < 1:
            return None
        if w not in self.factors_of_code:
            found = {int(q, 16) % (1 << w) for c in (*self.code[0], *self.code[1]) for q in c.parts if re.fullmatch(r"-?0x[0-9a-f]{5,}", q)}
            self.factors_of_code[w] = sorted(n for n in found if n & 1)
        c = next((n for n in self.factors_of_code[w] if (n << k) % (1 << w) == number), None)
        return None if c is None else z3.simplify(z3.Concat(z3.Extract(w - 1 - k, 0, self.product_of(r, z3.BitVecVal(c, w))), z3.BitVecVal(0, k)))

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
            if not small and (moved := self.shifted(r, number)) is not None:
                return moved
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
            if self.split and w == 64 and op == "div" and z3.is_bv_value(hi) and hi.as_long() == 0:
                # Compilers divide with 32 bits when both numbers are that small (BypassSlowDivision in LLVM): the same result.
                small = self.fn(f"{op} {name}", z3.BitVecSort(32), z3.BitVecVal(0, 32), *(z3.simplify(z3.Extract(31, 0, x)) for x in (lo, d)))
                v = z3.simplify(z3.If(z3.Extract(63, 32, lo | d) == 0, z3.ZeroExt(32, small), v))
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
