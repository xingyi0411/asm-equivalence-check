"""What is known about both sides at a meeting place, and the restart with only that. A part of the class Prover."""
from __future__ import annotations

from equiv import base
from equiv.base import *  # noqa: F403


class Facts:
    def places(self, st: State) -> dict[tuple, z3.BitVecRef]:
        if id(st) in self.seen:
            return self.seen[id(st)]
        out: dict[tuple, z3.BitVecRef] = {("r", r): z3.simplify(st.regs[r]) for r in GPRS}
        out |= {("x", r): z3.simplify(st.regs[r]) for r in XMMS}
        for o, n in st.units.items():
            if n in (1, 2, 4, 8, 16):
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
                    if self.split:      # stays only as the expression that it is (`kept`), never as equal to something of the other side
                        continue
                    raise Unproven("computed stack address kept in a register")
                if has_junk(v) and v.num_args() == 0:
                    continue
                for w in {64: (64, 32), 32: (32,), 128: (128,), 16: (16,), 8: (8,)}[v.size()]:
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
                for w in {64: (64, 32), 32: (32,), 128: (128,), 16: (16,), 8: (8,)}[u.size()]:
                    if (u.size() == v.size() or min(u.size(), v.size()) > 16) and w <= v.size() and v.size() != 128 and (p, w) not in ma and (q, w) not in mb:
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
            keep = {o + i for o, n in st.units.items() for i in range(n) if n in (1, 2, 4, 8, 16)}
            st.gone |= {o for o, x in st.stack.items() if o not in keep and not left_over(x)}
            for o in [o for o in st.stack if o not in keep]:
                del st.stack[o]
            st.units = {o: n for o, n in st.units.items() if n in (1, 2, 4, 8, 16)}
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
        low = self.lowest_local(0, a)
        links = {o for o in a.stack if o < 0 and (low is None or o >= low) and o + d in b.stack and self.same_local(a, b, o, d)}
        if links or a.linked or b.linked:
            a.linked = b.linked = True
        return frozenset(o for o in set(a.stack) | {x - d for x in b.stack} if o < 0 and o not in links and not self.same(a.byte(o), b.byte(o + d), pc))
