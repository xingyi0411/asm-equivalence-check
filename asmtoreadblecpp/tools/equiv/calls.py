"""Calls, returns and locals that other functions get. A part of the class Prover."""
from __future__ import annotations

from equiv import base
from equiv.base import *  # noqa: F403


class Calls:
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
