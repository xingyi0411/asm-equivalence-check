"""Guesses about counters in loops: links, limits, sums. A part of the class Prover."""
from __future__ import annotations

from equiv import base
from equiv.base import *  # noqa: F403


class Loops:
    def moved(self, was: dict[str, z3.BitVecRef], a: State, b: State) -> bool:
        """Whether a place differs by a fixed number from the values `was`. After an inner loop a round can hide every step."""
        return any(n in was and was[n].size() == v.size() and not on_stack(v) and z3.is_bv_value(d := z3.simplify(v - was[n])) and d.as_long() for n, v in self.place_values(a, b).items())

    @staticmethod
    def wrote(a: State, b: State) -> dict[str, object]:
        """How many bytes both sides have written since the last meeting where the memory was made new, and that memory."""
        out: dict[str, object] = {}
        for side, st in (("a", a), ("b", b)):
            n, m = 0, st.mem
            while z3.is_app_of(m, z3.Z3_OP_STORE):
                n, m = n + 1, m.arg(0)
            out |= {f"count {side}": n, f"base {side}": m}
        return out

    def behind(self, key: tuple, a: State, b: State) -> int | None:
        """The side that wrote less in this round of the loop. A round with vectors or an unrolled one does the work of several rounds of the
        other side, so that side goes on until both have written as much (Churchill et al., PLDI 2019: 1 to 8 rounds as one step)."""
        was = self.came_from.get(key)
        if not self.split or was is None or "base a" not in was:
            return None
        now = self.wrote(a, b)
        if not all(now[f"base {s}"].eq(was[f"base {s}"]) for s in "ab"):
            return None
        n, m = (now[f"count {s}"] - was[f"count {s}"] for s in "ab")
        return None if n == m or min(n, m) <= 0 else int(n > m)

    @staticmethod
    def at_places(shape: z3.BoolRef, now: dict[str, z3.BitVecRef]) -> z3.BoolRef:
        return z3.simplify(z3.substitute(shape, *((z3.BitVec(n, v.size()), v) for n, v in now.items())))

    def place_values(self, a: State, b: State) -> dict[str, z3.BitVecRef]:
        return {f"place {side} {p}": v for side, st in (("a", a), ("b", b)) for p, v in self.places(st).items() if p[0] != "x"}

    def about_places(self, c: z3.BoolRef, pairs: list[tuple[z3.ExprRef, z3.ExprRef]]) -> z3.BoolRef | None:
        """The condition with places instead of their values. None when it is about something else too."""
        inside = {x.get_id() for x in parts_of(c)}
        pairs = [q for q in pairs if q[0].get_id() in inside]
        got = z3.substitute(c, *pairs) if pairs else c
        return got if pairs and all(z3.is_bv_value(x) or x.decl().name().startswith("place ") for x in leaves(got) if z3.is_bv(x) or z3.is_array(x)) else None

    def relations(self, a: State, b: State, pc: list[z3.BoolRef]) -> list[z3.BoolRef]:
        """How places follow from other places, as `place == expression of places`: the smaller of two, 8 times a counter, one byte replaced.
        Where several places hold a value now, each of them is tried, because later they may differ."""
        holders: dict[int, tuple[z3.BitVecRef, list[tuple[str, z3.BitVecRef]]]] = {}
        values = {n: z3.simplify(v) for n, v in self.place_values(a, b).items()}

        def holds(u: z3.BitVecRef, n: str, x: z3.BitVecRef) -> None:
            if not z3.is_bv_value(u) and not has_old(u):
                holders.setdefault(u.get_id(), (u, []))[1].append((n, x))
        for n, v in values.items():
            if on_stack(v):
                continue
            x = z3.BitVec(n, v.size())
            holds(v, n, x)
            if v.size() == 64:
                holds(self.low(v, 32), n, z3.Extract(31, 0, x))
            if v.decl().kind() == z3.Z3_OP_CONCAT:      # Z3 takes values apart, in bytes from memory or in halves
                end = v.size()
                for c in v.children():
                    end -= c.size()
                    holds(c, n, z3.Extract(end + c.size() - 1, end, x))
        out, seen = [], set()
        for n, v in values.items():
            if not v.num_args() or (n[6], v.get_id()) in seen or on_stack(v) or not 2 <= size_of(v, 400) <= 400:
                continue
            seen.add((n[6], v.get_id()))
            inside = {x.get_id() for x in parts_of(v)}
            # Places of the same side first: there the relation follows from the code of that side alone.
            use = {k: (u, [(m, x) for m, x in sorted(xs, key=lambda q: q[0][6] != n[6]) if m != n]) for k, (u, xs) in holders.items() if k in inside and k != v.get_id()}
            use = {k: q for k, q in use.items() if q[1]}
            # One place for a value and for its halves, or the guess is about two places that may part later.
            others = dict.fromkeys(m for _u, xs in use.values() for m, _x in xs[1:4])
            for chosen in (None, *list(others)[:6]):
                body = self.about_places(v, [(u, next((x for m, x in xs if m == chosen), xs[0][1])) for u, xs in use.values()])
                if body is not None and size_of(body, 40) <= 40 and not any(body.eq(o.arg(1)) for o in out):
                    out.append(z3.BitVec(n, v.size()) == body)
        return out[:36] + self.distances(values, holders) + (self.zero_marks(values, pc) + self.sums(values) if self.peel else [])

    def distances(self, values: dict[str, z3.BitVecRef], holders: dict[int, tuple[z3.BitVecRef, list[tuple[str, z3.BitVecRef]]]]) -> list[z3.BoolRef]:
        """`place == other place + rest` where the rest is a number or follows from places. Z3 merges sums, so the value of the
        other place is no part of the sum any more, and `relations` does not see it."""
        out: list[z3.BoolRef] = []
        pairs = [(u, xs[0][1]) for u, xs in holders.values()]
        wide = [(n, v) for n, v in values.items() if v.size() == 64 and v.num_args() and not on_stack(v) and not has_old(v) and size_of(v, 400) <= 400]
        for n, v in wide:
            if not z3.is_app_of(v, z3.Z3_OP_BADD):
                continue
            found = 0
            for m, u in sorted(wide, key=lambda q: q[0][6] != n[6]):
                if m == n or u.eq(v) or found == 2:
                    continue
                d = z3.simplify(v - u)
                if size_of(d, 400) >= size_of(v, 400):
                    continue
                rest = d if z3.is_bv_value(d) else self.about_places(d, pairs)
                if rest is not None and size_of(rest, 40) <= 40:
                    g = z3.BitVec(n, 64) == z3.BitVec(m, 64) + rest
                    self.guesses[g.get_id()] = g
                    out.append(g)
                    found += 1
        return out[:12]

    def zero_marks(self, values: dict[str, z3.BitVecRef], pc: list[z3.BoolRef]) -> list[z3.BoolRef]:
        """Guesses for a place with one of two numbers in it: it says whether another place of the same side is 0. Checked at every arrival."""
        out: list[z3.BoolRef] = []
        for n, v in values.items():
            bits = [x for x in (v.children() if z3.is_app_of(v, z3.Z3_OP_CONCAT) else [v]) if not z3.is_bv_value(x)]
            if len(bits) != 1 or not z3.is_app_of(bits[0], z3.Z3_OP_ITE) or not all(z3.is_bv_value(x) for x in bits[0].children()[1:]) or has_junk(v):
                continue
            c = bits[0].arg(0)
            yes, no = (z3.simplify(z3.substitute(v, (bits[0], x))) for x in bits[0].children()[1:])
            for m, y in values.items():
                if m == n or m[6] != n[6] or y.size() not in (32, 64) or not y.num_args() or on_stack(y) or has_junk(y):
                    continue
                for p, q in ((yes, no), (no, yes)):
                    if self.unsat(*map(self.flat, self.relevant(pc, [v, y])), self.flat(c) != self.flat((y == 0) if p is yes else (y != 0)), ms=PATH_MS):
                        g = z3.BitVec(n, v.size()) == z3.If(z3.BitVec(m, y.size()) == 0, p, q)
                        self.guesses[g.get_id()] = g
                        out.append(g)
                        break
        return out[:12]

    def steps(self, key: tuple, a: State, b: State, pairs: list[tuple[z3.ExprRef, z3.ExprRef]]) -> list[z3.BoolRef]:
        """Guesses for places that change by a fixed amount in every round: all of them follow from one, `x == x0 + k * (y - y0)`.
        A counter that goes up on one side may be a pointer or go down on the other. All are checked at every arrival."""
        was, moving = self.firsts.get(key, {}), []
        for n, v in self.place_values(a, b).items():
            if n not in was or was[n].size() != v.size() or v.size() not in (32, 64) or on_stack(v):
                continue
            for w in (64, 32) if v.size() == 64 else (32,):
                old, new = self.low(was[n], w), self.low(z3.simplify(v), w)
                d = z3.simplify(new - old)
                if z3.is_bv_value(d) and d.as_long():
                    x = z3.BitVec(n, v.size())
                    start = old if z3.is_bv_value(old) else self.about_places(old, pairs)
                    moving.append((n, w, d.as_signed_long(), x if w == v.size() else z3.Extract(w - 1, 0, x), old if start is None else start))
                    break
        out: list[z3.BoolRef] = []
        for w in (64, 32):
            here = [(n, d, x if x.size() == w else z3.Extract(31, 0, x), s if s.size() == w else z3.Extract(31, 0, s)) for n, v, d, x, s in moving if v >= w]
            bases = sorted((q for q in here if q[0][6] == "a"), key=lambda q: (abs(q[1]), not z3.is_bv_value(q[3])))[:2]
            for base in bases:
                for n, d, x, s in here:
                    if n == base[0] or d % base[1] or (w == 32 and any(m[0] == n and m[1] == 64 for m in moving) and any(m[0] == base[0] and m[1] == 64 for m in moving)):
                        continue
                    g = x == s + z3.BitVecVal(d // base[1], w) * (base[2] - base[3])
                    self.guesses[g.get_id()] = g
                    self.links.add(g.get_id())
                    out.append(g)
        return out[:40] + self.limits(moving)

    def limits(self, moving: list[tuple[str, int, int, z3.BitVecRef, z3.BitVecRef]]) -> list[z3.BoolRef]:
        """Guesses for a place that moves by a fixed step: its lowest bits stay those of the start (steps of 16 keep four bits), and it
        does not pass the number it is compared with. Without them two counters with other steps could part. Checked at every arrival."""
        out: list[z3.BoolRef] = []
        for n, w, d, x, start in moving:
            if w != x.size():
                continue
            low = min(6, (d & -d).bit_length() - 1)
            out += [z3.Extract(k - 1, 0, x) == z3.Extract(k - 1, 0, start) for k in range(1, low + 1)]
            code, step = self.code[n[6] == "b"], z3.BitVecVal(abs(d), w)
            if d < 0:                   # counts down to 0
                out += [z3.And(z3.ULE(x, start), z3.UGE(x, least)) for least in (step, step - 1) if d < -1 or least is step]
            elif not z3.is_bv_value(start) or start.as_signed_long() < 0:      # counts up to 0 from below
                out.append(z3.And(z3.UGE(x, start), z3.ULE(x, z3.BitVecVal(-d, w))))
            if d > 0 and (here := re.fullmatch(r"place \w \('r', '(\w+)'\)", n)):       # the register that it is compared with
                for c in code:
                    regs = [dl.REG_MAP[q][0] for q in c.parts if q in dl.REG_MAP and dl.REG_MAP[q][1] == w] if c.op == "cmp" else []
                    if len(regs) == 2 and here[1] in regs and regs[0] != regs[1]:
                        end = z3.BitVec(f"{n[:8]}('r', '{regs[regs[0] == here[1]]}')", w)
                        out.append(z3.And(z3.ULE(start, x), z3.ULE(x, end - step), z3.UGE(end, step)))
            if not z3.is_bv_value(start):
                continue
            first = start.as_signed_long()
            ends = {int(c.parts[1], 0) for c in code if c.op == "cmp" and re.fullmatch(r"-?0x[0-9a-f]+", c.parts[1])} | {0}
            for end in sorted((e for e in ends if (e - first) * d > 0 and (e - first) % d == 0), key=lambda e: abs(e - first))[:4]:
                a, b = sorted((first, end - d))
                out.append(z3.And(x >= z3.BitVecVal(a, w), x <= z3.BitVecVal(b, w)))
        return out[:60]

    def sums(self, values: dict[str, z3.BitVecRef]) -> list[z3.BoolRef]:
        """Guesses for places without an equal one on the other side: a multiple, a sum of two or a fixed distance. All are checked at every arrival."""
        got: list[tuple[str, int, tuple, bool]] = []
        for n, v in values.items():
            if on_stack(v) or has_old(v) or v.size() not in (32, 64) or size_of(v, 3000) > 3000:
                continue
            for w in (64, 32) if v.size() == 64 else (32,):
                u = self.low(v, w)
                prints = self.fingerprint(u)
                if None not in prints:
                    got.append((n, w, prints, z3.is_bv_value(u)))
        side = lambda n: n[6]  # noqa: E731      "place a ..."
        out: list[z3.BoolRef] = []
        put = lambda n, w: (lambda x: x if x.size() == w else z3.Extract(w - 1, 0, x))(z3.BitVec(n, values[n].size()))  # noqa: E731
        whole = {q[0] for q in got if q[1] == 64 and not q[3] and any(o[1] == 64 and o[2] == q[2] and side(o[0]) != side(q[0]) for o in got)}
        for n, w, x, fixed in got:
            full = values[n].size() == w
            if not full and n in whole:
                continue        # its 64 bits have an equal one
            others = [q for q in got if q[1] == w and side(q[0]) != side(n)]
            if any(q[2] == x for q in others) and not fixed:
                continue
            mask, found = (1 << w) - 1, []
            for m, _w, y, still in others:
                for k in (2, 4, 8, 16):
                    if any(y) and all((k * q) & mask == r for q, r in zip(y, x)):
                        found.append(put(m, w) * k)
                far = {(r - q) & mask for q, r in zip(y, x)}
                if len(far) == 1 and still == fixed and 0 not in far:
                    found.append(put(m, w) + z3.BitVecVal(far.pop(), w))
            if not fixed:
                by = {q[2]: q[0] for q in others}
                for m, _w, y, still in others:
                    rest = tuple((r - q) & mask for q, r in zip(y, x))
                    if not still and rest in by and by[rest] >= m:
                        found.append(put(m, w) + put(by[rest], w))
            for body in found[:6]:
                s = (z3.BitVec(n, w) == body) if full else (z3.Extract(w - 1, 0, z3.BitVec(n, 64)) == body)
                self.guesses[s.get_id()] = s
                out.append(s)
        return out[:60]

    def write_relations(self, a: State, b: State, shapes: list[z3.BoolRef]) -> None:
        """A place whose value is lost is written as what is known about it. This holds because the relation holds at every arrival."""
        for s in shapes:
            low = not z3.is_const(s.arg(0))         # only the lower 32 bits are known
            name = (s.arg(0).arg(0) if low else s.arg(0)).decl().name()
            side, p = next(((st, p) for k, st in (("a", a), ("b", b)) for p in self.places(st) if f"place {k} {p}" == name), (None, None))
            if side is None:
                continue
            now = self.place_values(a, b)
            was = now[name]
            if not has_junk(self.low(was, 32) if low else was) or not all(x.decl().name() in now for x in leaves(s.arg(1)) if not z3.is_bv_value(x)):
                continue
            v = self.at_places(s.arg(1), now)
            v = z3.simplify(z3.Concat(z3.Extract(63, 32, was), v)) if low else v
            if p[0] == "r":
                side.regs[p[1]] = v
            else:
                side.stack.update({p[1] + i: z3.simplify(z3.Extract(8 * i + 7, 8 * i, v)) for i in range(p[2])})

    def place_pairs(self, a: State, b: State) -> list[tuple[z3.ExprRef, z3.ExprRef]]:
        pairs, seen = [], set()
        for n, v in self.place_values(a, b).items():
            for w in (64, 32):
                x = z3.BitVec(n, v.size())
                if v.size() >= w and not on_stack(v) and not has_old(v if v.size() == w else z3.Extract(w - 1, 0, v)):
                    u = self.low(v, w)
                    if not z3.is_bv_value(u) and u.get_id() not in seen:
                        seen.add(u.get_id())
                        pairs.append((u, x if v.size() == w else z3.Extract(w - 1, 0, x)))
        return pairs
