"""Questions to Z3 and when two values or memories are equal. A part of the class Prover."""
from __future__ import annotations

from equiv import base
from equiv.base import *  # noqa: F403


class Compare:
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
        key = frozenset(f.get_id() for f in facts)
        if key in self.asked:
            self.gave_up = False
            return self.asked[key][1]
        s = z3.SolverFor("QF_AUFBV")
        s.set("timeout", ms)
        s.add(*facts)
        try:
            r = s.check()
        except z3.Z3Exception:
            r = z3.unknown
        self.gave_up = r == z3.unknown
        self.unknown += self.gave_up
        if not self.gave_up and len(self.asked) < 50000:
            self.asked[key] = facts, r == z3.unsat      # the questions stay alive, so their numbers are not given away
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
            return Compare.look(f[0], addr)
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
