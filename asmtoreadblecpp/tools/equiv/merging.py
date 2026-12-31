"""Two ways through the code that meet again become one state (Kuznetsov et al., PLDI 2012; Avgerinos et al., ICSE 2014). A part of the class Prover."""
from __future__ import annotations

from equiv.base import *  # noqa: F403

Way = tuple[int, State, list[z3.BoolRef], bool]


def joins(code: list[Insn]) -> frozenset[int]:
    """The places that are reached from more than one other place."""
    count: Counter[int] = Counter()
    for i, c in enumerate(code):
        to = {int(x) for x in c.sym.removeprefix(".table ").split(",")} if c.op == "jmp" and c.sym.startswith(".table ") else {c.to} if c.op.startswith("j") and c.to >= 0 else set()
        if c.op not in ("jmp", "ret", "ud2", "int3"):
            to.add(i + 1)
        count.update(to)
    return frozenset(i for i, n in count.items() if n > 1)


class Merging:
    def merge_group(self, group: list[tuple[State, list[z3.BoolRef]]]) -> list[tuple[State, list[z3.BoolRef]]]:
        """As few states as possible for ways that are at the same place. The last two ways that parted come first."""
        done: list[tuple[State, list[z3.BoolRef]]] = []
        for s, c in sorted(group, key=lambda g: -len(g[1])):
            again = True
            while again:
                again = False
                for k in reversed(range(len(done))):
                    if (one := self.merge_two(done[k], (s, c))) is not None:
                        s, c = one
                        del done[k]
                        again = True
                        break
            done.append((s, c))
        return done

    def merge_two(self, x: tuple[State, list[z3.BoolRef]], y: tuple[State, list[z3.BoolRef]]) -> tuple[State, list[z3.BoolRef]] | None:
        """One state for two ways, with `If(condition of the first way, value there, value here)`. None where that cannot be written:
        other stack pointers, or a value that is the address of a local on one way only."""
        (s, c1), (t, c2) = x, y
        if (s.pushed, s.shared, s.gone, s.linked) != (t.pushed, t.shared, t.gone, t.linked) or not s.regs["r_rsp"].eq(t.regs["r_rsp"]) or s.flags.keys() != t.flags.keys():
            return None
        n = 0
        while n < min(len(c1), len(c2)) and c1[n].eq(c2[n]):
            n += 1
        r1, r2 = c1[n:], c2[n:]
        if not r1 or not r2:
            return None
        g, h = z3.simplify(z3.And(*r1)), z3.simplify(z3.And(*r2))
        if size_of(g, 400) > 400 or size_of(h, 400) > 400:
            return None
        whole = z3.is_true(z3.simplify(z3.Not(g) == h))
        if not whole and not z3.is_false(z3.simplify(z3.And(r1[0], r2[0]))) and not self.unsat(*r1, *r2, ms=PATH_MS):
            return None             # both could hold, and then the value would not be clear
        out = s.copy()

        def pick(u: z3.ExprRef, v: z3.ExprRef) -> z3.ExprRef | None:
            if u.eq(v):
                return u
            if not z3.is_bool(u) and (on_stack(u) or on_stack(v) or maybe_local(u) or maybe_local(v)):
                return None
            return z3.simplify(z3.If(g, u, v))
        for r in s.regs:
            if (v := pick(s.regs[r], t.regs[r])) is None:
                return None
            out.regs[r] = v
        for f in s.flags:
            out.flags[f] = pick(s.flags[f], t.flags[f])
        same_units = {o: k for o, k in s.units.items() if t.units.get(o) == k}
        inside = {o + q: o for o, k in same_units.items() for q in range(k)}
        for o, k in same_units.items():
            us, vs = [s.byte(o + q) for q in range(k)], [t.byte(o + q) for q in range(k)]
            if all(u.eq(v) for u, v in zip(us, vs)):
                continue
            if (v := pick(z3.simplify(glue(us)), z3.simplify(glue(vs)))) is None:
                return None
            out.stack.update({o + q: z3.Extract(8 * q + 7, 8 * q, v) if k > 1 else v for q in range(k)})
        for o in (s.stack.keys() | t.stack.keys()) - inside.keys():
            if (v := pick(s.byte(o), t.byte(o))) is None:
                return None
            out.stack[o] = v
        out.units = same_units
        if (mem := self.merge_memory(s.mem, t.mem, pick)) is None:
            return None
        out.mem = mem
        return out, [*c1[:n], *([] if whole else [z3.simplify(z3.Or(g, h))])]

    def merge_memory(self, m1: z3.ExprRef, m2: z3.ExprRef, pick: Callable) -> z3.ExprRef | None:
        """The writes of both ways one after the other on what was there before; each writes back the old byte when its way was not taken."""
        if m1.eq(m2):
            return m1

        def chain(m: z3.ExprRef) -> list[z3.ExprRef]:
            out = [m]
            while z3.is_store(out[-1]) and len(out) < 300:
                out.append(out[-1].arg(0))
            return out
        a, b = chain(m1), chain(m2)
        known = {m.get_id(): k for k, m in enumerate(a)}
        j = next((k for k, m in enumerate(b) if m.get_id() in known), None)
        if j is None:
            return None
        i = known[b[j].get_id()]
        mem, first, second = b[j], a[:i][::-1], b[:j][::-1]
        if len(first) == len(second) and all(x.arg(1).eq(y.arg(1)) for x, y in zip(first, second)):
            pairs = [(x.arg(1), x.arg(2), y.arg(2)) for x, y in zip(first, second)]
        else:
            pairs = [(x.arg(1), x.arg(2), None) for x in first] + [(y.arg(1), None, y.arg(2)) for y in second]
        for at, u, v in pairs:
            old = self.look(mem, at) if u is None or v is None else None
            if (byte := pick(old if u is None else u, old if v is None else v)) is None:
                return None
            mem = self.write(mem, at, byte)
        return mem
