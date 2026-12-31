"""All ways through the code from one meeting place to the next. A part of the class Prover."""
from __future__ import annotations

from equiv import base
from equiv.base import *  # noqa: F403


class Paths:
    def run(self, side: int, at: int, st: State, pc: list[z3.BoolRef]) -> list[tuple[list[z3.BoolRef], str, int, State]]:
        """Every way from `at` to the next call, loop start or end: (conditions, kind, place, state)."""
        code, out, work = self.code[side], [], [(at, st.copy(), pc, True)]
        stops = self.joins[side] if self.merging else frozenset()
        while work:
            i, s, conds, first = work.pop()
            if self.merging and work:       # in the order of the code, so that all ways to a place are there before it goes on
                work.append((i, s, conds, first))
                i = min((w[0] for w in work if w[0] >= 0), default=work[-1][0])
                group, work = [w for w in work if w[0] == i], [w for w in work if w[0] != i]
                first = all(w[3] for w in group)
                pairs = [(w[1], w[2]) for w in group]
                (s, conds), *more = self.merge_group(pairs) if i in stops else pairs       # the two ways of a cmov stay apart up to the next join
                work += [(i, t, c, first) for t, c in more] if first else []
                if not first:               # not stopped here before: look at the loop starts first
                    out_now = [(s, conds), *more]
                    if i in self.heads[side]:
                        out += [(c, "loop", i, t) for t, c in out_now]
                        continue
                    work += [(i, t, c, True) for t, c in more]
                    first = True
            while True:
                if i < 0 or i >= len(code):
                    out.append((conds, "ret" if i == RETURNED else "stop", i, s)); break
                c = code[i]
                if i in self.heads[side] and not first:
                    out.append((conds, "loop", i, s)); break
                if i in stops and not first:
                    work.append((i, s, conds, True)); break
                first = False
                if c.op == "ret":
                    out.append((conds, "ret", i, s)); break
                if c.op in ("ud2", "int3"):
                    out.append((conds, "stop", i, s)); break
                if c.op == "jmp" and c.sym.startswith(".table"):
                    ways = [(to, s.copy(), more, False) for to, more in self.table_ways(s, c, conds)]
                    if len(out) + len(work) + len(ways) > self.most:
                        raise Unproven("too many paths")
                    work += ways
                    break
                if c.op == "call" or (c.op == "jmp" and c.to < 0):
                    if c.op == "jmp" and c.parts[0] in dl.REG_MAP and not z3.is_bv_value(s.regs["r_rsp"]):
                        raise Unproven("jump table")
                    out.append((conds, "call", i, s)); break
                if c.op == "jmp":
                    i = c.to
                    continue
                if c.op.startswith("j"):
                    try:
                        cond = z3.simplify(smt._eval_cc_flags(c.op[1:], s.flags))
                    except (ValueError, KeyError) as e:
                        raise Unproven(f"instruction {c.op}") from e
                    ways = []
                    if c.to < 0 and c.parts[0] != "extern":
                        raise Unproven(f"instruction {c.op}")
                    for to, f in self.possible([(c.to, cond), (i + 1, z3.simplify(z3.Not(cond)))], conds):
                        more = conds if z3.is_true(f) else [*conds, f]
                        if to < 0:          # jumps to another function: a call at the end
                            out.append((more, "call", i, s.copy()))
                        else:
                            ways.append((to, s.copy(), more, False))
                    if len(out) + len(work) > self.most:
                        raise Unproven("too many paths")
                    work += ways
                    break
                if c.op.startswith("cmov") and len(c.parts) == 2 and c.parts[1] in dl.REG_MAP and c.parts[0] in dl.REG_MAP \
                        and (any(on_stack(z3.simplify(s.regs[dl.REG_MAP[q][0]])) for q in c.parts) or self.split and (self.is_pointer(code, i) or self.is_selector(code, i, s))):
                    # A pointer that is either to a local or to something else: two ways, so that each has a plain address.
                    try:
                        cond = z3.simplify(smt._eval_cc_flags(c.op[4:], s.flags))
                    except (ValueError, KeyError) as e:
                        raise Unproven(f"instruction {c.op}") from e
                    ways = []
                    for taken, f in self.possible([(1, cond), (0, z3.simplify(z3.Not(cond)))], conds):
                        t = s.copy()
                        if taken or dl.REG_MAP[c.parts[0]][1] == 32:        # with 32 bits the upper half becomes 0 in any case
                            self.step(t, Insn("mov", c.parts if taken else (c.parts[0], c.parts[0]), c.sym))
                        ways.append((i + 1, t, conds if z3.is_true(f) else [*conds, f], False))
                    if len(out) + len(work) + len(ways) > self.most:
                        raise Unproven("too many paths")
                    work += ways
                    break
                if c.op in ("div", "idiv"):
                    conds = self.no_zero(side, s, c, conds)
                self.step(s, c)
                i += 1
        if self.merging and len(out) > 1:
            groups: dict[tuple[str, int], list] = {}
            for c, kind, i, s in out:
                groups.setdefault((kind, i), []).append((s, c))
            out = [(c, kind, i, s) for (kind, i), g in groups.items() for s, c in (self.merge_group(g) if kind != "stop" else g)]
        return out

    @staticmethod
    def is_pointer(code: list[Insn], i: int) -> bool:
        """Whether the 64-bit register that the cmov at `i` fills is used in an address soon after. Two plain addresses are easier than
        one that is a choice: every read and write behind it would have to ask which of the two it is."""
        name = code[i].parts[0]
        reg, bits = dl.REG_MAP[name]
        if bits != 64:
            return False
        for c in code[i + 1:i + 13]:
            if c.op != "lea" and any("[" in p and re.search(rf"\b{name}\b", p) for p in c.parts):
                return True
            if c.op in ("call", "ret", "jmp") or c.parts and c.op not in ("cmp", "test") and c.parts[0] in dl.REG_MAP and dl.REG_MAP[c.parts[0]][0] == reg:
                return False
        return False

    @staticmethod
    def is_selector(code: list[Insn], i: int, s: State) -> bool:
        """Whether the cmov at `i` chooses between two numbers and one of them is asked for soon after: `way = c ? 5 : 7; if (way == 5)`.
        The lifted code leaves a loop like this where the original jumps. Each number as a way of its own is that jump again (jump threading)."""
        regs = [dl.REG_MAP[p][0] for p in code[i].parts]
        nums = [z3.simplify(z3.Extract(31, 0, s.regs[r])) for r in regs]
        if not all(z3.is_bv_value(n) for n in nums) or nums[0].eq(nums[1]):
            return False
        holds = {regs[0]}
        for c in code[i + 1:i + 17]:
            into = dl.REG_MAP[c.parts[0]][0] if c.parts and c.parts[0] in dl.REG_MAP else ""
            if c.op in ("cmp", "test"):
                if into in holds and (c.op == "test" or re.fullmatch(r"-?(?:0x[0-9a-f]+|\d+)", c.parts[1])):
                    return True
            elif c.op == "mov" and len(c.parts) == 2 and c.parts[1] in dl.REG_MAP and dl.REG_MAP[c.parts[1]][0] in holds and into:
                holds.add(into)
            elif c.op in ("call", "ret", "jmp"):
                return False
            elif c.op in ("mov", "lea", "xor", "movzx") and into in holds:
                holds.discard(into)
        return False

    def no_zero(self, side: int, s: State, c: Insn, conds: list[z3.BoolRef]) -> list[z3.BoolRef]:
        """The original stops with an error when it divides by 0, so behind it the divisor is not 0. The lifted code may not do so where the original does not."""
        p = c.parts[0]
        if p in dl.REG_MAP:
            d = z3.simplify(low_part(s.regs[dl.REG_MAP[p][0]], dl.REG_MAP[p][1]))
        else:
            m = MEM.match(p)
            d = z3.simplify(self.load(s, self.address(s, m[3], c.sym), SIZES[m[1]]))
        f = z3.simplify(d != 0)
        if z3.is_true(f) or any(f.eq(q) for q in conds):
            return conds
        if side and not self.unsat(*self.relevant(conds, [f]), z3.Not(f)):
            self.problem("division by 0")
        return [*conds, f]

    def possible(self, ways: list[tuple[int, z3.BoolRef]], conds: list[z3.BoolRef]) -> list[tuple[int, z3.BoolRef]]:
        """The branches that can be taken. A branch without an answer in time is followed, which is safe."""
        (to1, f), (to2, g) = ways
        if z3.is_true(f) or z3.is_false(f):
            return [ways[0] if z3.is_true(f) else ways[1]]
        if any(c.eq(f) for c in conds):
            return [(to1, z3.BoolVal(True))]
        if any(c.eq(g) for c in conds):
            return [(to2, z3.BoolVal(True))]
        near = [*self.relevant(conds, [f]), f, g]
        flat = [self.flat(c) for c in near]
        if self.unsat(*flat[:-1], ms=PATH_MS):
            return [(to2, g)]
        if self.unsat(*flat[:-2], flat[-1], ms=PATH_MS):
            return [(to1, f)]
        small = [x for c in near[:-1] for x in parts_of(c, 80)]
        if len(small) < 80 and any(z3.is_select(x) and z3.is_store(x.arg(0)) for x in small):      # what was written before may decide it
            if self.unsat(*near[:-1], ms=PATH_MS // 2):
                return [(to2, g)]
            if self.unsat(*near[:-2], g, ms=PATH_MS // 2):
                return [(to1, f)]
        return ways

    def table_ways(self, s: State, c: Insn, conds: list[z3.BoolRef]) -> list[tuple[int, list[z3.BoolRef]]]:
        """Where `jmp reg` through a table leads: the register must be entry + table, as `load` made it."""
        v = z3.simplify(s.regs[dl.REG_MAP[c.parts[0]][0]])
        entry = [x for x in parts_of(v) if z3.is_app(x) and x.decl().name().startswith("entry of .table")]
        if len(entry) != 1:
            raise Unproven("jump table")
        name = entry[0].decl().name().removeprefix("entry of ").split("/")[0]
        if not self.unsat(z3.SignExt(32, entry[0]) + z3.BitVec(f"sym {name}", 64) != v):
            raise Unproven("jump table")
        at, to = entry[0].arg(0), [int(x) for x in name.removeprefix(".table ").split(",")]
        ways = []
        for t in dict.fromkeys(to):
            f = z3.simplify(z3.Or(*(at == 4 * k for k, x in enumerate(to) if x == t)))
            if z3.is_true(f) or not (z3.is_false(f) or self.unsat(*self.relevant(conds, [f]), f, ms=PATH_MS)):
                ways.append((t, [*conds, f]))
        if not self.unsat(*self.relevant(conds, [at]), *(at != 4 * k for k in range(len(to)))):
            raise Unproven("jump table without a limit")
        return ways

    # ------------------------------------------------------------ calls and returns
