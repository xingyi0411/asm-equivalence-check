"""The proof itself: both sides walk from meeting place to meeting place."""
from __future__ import annotations

from equiv import base
from equiv.base import *  # noqa: F403
from equiv.compare import Compare
from equiv.memory import Memory
from equiv.instructions import Instructions
from equiv.paths import Paths
from equiv.calls import Calls
from equiv.facts import Facts
from equiv.loops import Loops
from equiv.merging import Merging, joins


class Prover(Compare, Memory, Instructions, Paths, Calls, Facts, Loops, Merging):
    def __init__(self, orig: list[Insn], lifted: list[Insn], own: Sig, sigs: dict[str, Sig], names: dict[str, str], deadline: float, reads: dict[str, frozenset[str]] | None = None, fixed: dict[str, bytes] | None = None) -> None:
        self.fixed = fixed or {}            # read-only data: symbol -> contents
        self.kept: dict[int, z3.ExprRef] = {}
        self.notes: list[str] | None = None  # a list: write down what cannot be proven and go on as if it were equal
        self.pure = PURE                    # functions that neither read nor write memory
        self.peel, self.peeled = False, []
        self.way: int | None = None         # only this attempt of `attempts`
        self.merging, self.joins = False, (joins(orig), joins(lifted))
        self.asked: dict[frozenset[int], tuple[tuple[z3.BoolRef, ...], bool]] = {}      # questions with an answer
        self.apart = False                  # keep the ways into a loop apart, each with its own facts
        self.split = False
        self.most = 160                     # ways through the code between two meeting places
        self.lowest: dict[int, int | None] = {}     # side -> lowest place in the frame whose address is taken
        self.returns: dict[str, int] = {}   # function -> bytes that it returns, from the C source
        self.name = ""
        self.untouched: set[int] = set()    # values that a round of the loop did not change
        self.guesses: dict[int, z3.ExprRef] = {}
        self.factors_of_code: dict[int, list[int]] = {}     # width -> odd constants in both listings
        self.links: set[int] = set()        # guesses between moving counters, which often hold only under the conditions of the path
        self.reads = reads or {}            # function -> argument registers that its original code reads
        self.code = (orig, lifted)
        self.heads = (loop_heads(orig), loop_heads(lifted))
        self.own, self.sigs, self.names, self.deadline = own, sigs, names, deadline
        self.uf: dict[tuple, z3.FuncDeclRef] = {}
        self.named: dict[str, tuple[z3.ExprRef, z3.ExprRef]] = {}
        self.factors: dict[int, tuple[z3.ExprRef, list[z3.ExprRef], int]] = {}
        self.answers: dict[tuple, tuple] = {}
        self.used: dict[int, tuple[z3.ExprRef, frozenset[str]]] = {}
        self.guessing = False
        self.seen: dict[int, dict[tuple, z3.BitVecRef]] = {}    # places of the two states that meet just now
        self.prints: dict[int, tuple] = {}
        self.flats: dict[int, tuple[z3.ExprRef, z3.ExprRef]] = {}
        self.simple: dict[int, tuple[z3.ExprRef, z3.ExprRef]] = {}
        self.settled: dict[tuple, tuple] = {}
        self.write_lists: dict[int, tuple[z3.ExprRef, tuple[int, ...]]] = {}
        self.comparing: set[tuple[int, int]] = set()        # pairs of memories that are being compared just now
        self.roots: dict[tuple, list[z3.ExprRef]] = {}      # variable parts of addresses, by fingerprint
        self.shown = False                          # whether the last comparison found numbers that show a real difference
        self.gave_up, self.unknown = False, 0        # whether the last question and how many questions had no answer in time

    # ------------------------------------------------------------ questions to Z3

    def entry(self) -> tuple[State, State]:
        mem = z3.Array("mem", z3.BitVecSort(64), z3.BitVecSort(8))
        out = []
        params = [z3.BitVec(f"a{i + 1}", 64) for i in range(len(self.own.params))]
        for _side in range(2):
            st = State({r: junk() for r in GPRS} | {x: junk(128) for x in XMMS}, mem, {}, {}, {k: junk(1) == 1 for k in FLAGS})
            st.regs["r_rsp"] = z3.BitVecVal(BASE, 64)
            for i, (p, n) in enumerate(zip(params, self.own.params)):
                v = p if n == 8 else z3.Concat(junk(32), z3.Extract(31, 0, p))
                if i < 4:
                    st.regs[ARGS[i]] = v
                else:
                    self.store(st, z3.BitVecVal(BASE + 8 + 8 * i, 64), v, 8)
            out.append(st)
        return out[0], out[1]

    def prove(self) -> None:
        """Up to four attempts when there are loops. The first stops only at loops without a call, the next at every loop start.
        Then both again: going round every loop once first and also looking for sums and multiples. The first one that works counts."""
        budget, notes = self.deadline - time.time(), self.notes
        whole = self.heads
        few = tuple(loop_heads(c, self.pure | PURE | {"memset"}) for c in self.code)
        # (loop starts, go round once first, keep the ways in apart, merge ways that meet again)
        kinds = [(few, False, False, False), (whole, False, False, False), (few, True, False, False), (whole, True, False, False),
                 (whole, True, True, False), (few, False, False, True), (whole, True, False, True), (whole, True, True, True)]
        if self.way is not None:
            if (self.way not in (0, 5) and not (whole[0] and whole[1])) or (self.way in (0, 2) and few == whole and whole[0] and whole[1]):
                raise Unproven("no such attempt")
        elif not (whole[0] and whole[1]):
            before = len(notes or ())
            try:
                self.attempt()
                if len(notes or ()) == before:
                    return None
            except Unproven:
                if time.time() > self.deadline:
                    raise
            # Again with divisions and chosen pointers as cases. What the first attempt could not prove stands only when this one fails too.
            self.split, self.notes = True, None if notes is None else []
            try:
                self.attempt()
                if not self.notes and notes is not None:
                    del notes[before:]
            finally:
                self.notes = notes
            return None
        own: list[str] = []
        stop: Unproven | None = None
        ways = [kinds[self.way]] if self.way is not None else kinds[:4] if few != whole else [kinds[1], kinds[3]]
        budget /= len(ways) if base.SHARE else 1
        for k, (self.heads, self.peel, self.apart, self.merging) in enumerate(ways):
            self.deadline, self.seen = time.time() + budget, {}
            self.split = self.apart or self.merging         # one way for each value of a chosen pointer
            self.most = 1000 if self.merging else 160               # ways that meet again are merged, so few are left at the end
            if notes is not None:
                self.notes = []
            try:
                self.attempt()
                if not self.notes:
                    self.notes = notes
                    return None
            except Unproven as e:
                stop = stop or e
            except (z3.Z3Exception, KeyError, RecursionError, ctypes.ArgumentError):
                if k == 0 and len(ways) == 1:
                    raise
            own += [x for x in self.notes or [] if k == 0]
        self.notes = notes
        if notes is not None:
            notes += [x for x in own if x not in notes]
        if stop is not None:
            raise stop
        if not own:
            raise Unproven("no attempt came to the end")
        return None

    def attempt(self) -> None:
        self.peeled: list[tuple] = []
        # By the number of a state: the loops that it is going round for the first time, with the values where that round began.
        self.ways_of: dict[int, dict[tuple, int]] = {}      # by the number of a state: the way by which it came into each loop
        self.way_now: dict[tuple, int] = {}
        self.rounds: dict[int, tuple[State, dict[tuple, dict[str, z3.BitVecRef]]]] = {}
        self.firsts: dict[tuple, dict[str, z3.BitVecRef]] = {}      # values at the first arrival at a loop
        try:
            self.walk(None)
        except SharedEarly as e:
            try:
                self.walk(e.args[0])
            except SharedEarly:
                raise Unproven("local buffers with another layout") from None

    def walk(self, distance: int | None) -> None:
        a, b = self.entry()
        self.shapes: dict[tuple, list[frozenset]] = {}
        if distance is not None:
            # Bytes that were never written are taken as equal: the original gives no meaning to them.
            a.shared, b.shared = (0, 0), (0, distance)
        known: dict[tuple, tuple[set, State, State, frozenset[int]]] = {}
        # A place both sides reach: (index, index, state, state, conditions). The states of loop starts come from `known`.
        work: list[tuple[int, int, State, State, list[z3.BoolRef]]] = [(0, 0, a, b, [])]
        while work:
            i, j, a, b, pc0 = work.pop()
            self.came_from = self.rounds[id(a)][1] if id(a) in self.rounds else {}
            self.way_now = self.ways_of.get(id(a), {})
            for pc1, kind, i2, s1 in self.run(0, i, a, pc0):
                pairs = [(pc, kind, i2, s1, kind2, j2, s2, 0) for pc, kind2, j2, s2 in self.run(1, j, b, pc1)]
                while pairs:
                    pc, kind, i2, s1, kind2, j2, s2, ahead = pairs.pop()
                    if kind != kind2:
                        if self.impossible(pc):
                            continue
                        if ahead >= AHEAD or "loop" not in (kind, kind2) or len(pairs) > self.most:
                            raise Unproven(f"{kind} against {kind2}")
                        # One side is at the start of a loop and the other is behind it: let the loop side go on for a few rounds.
                        if kind == "loop":
                            pairs += [(pc2, k3, i3, s3, kind2, j2, s2, ahead + 1) for pc2, k3, i3, s3 in self.run(0, i2, s1, pc)]
                        else:
                            pairs += [(pc2, kind, i2, s1, k3, j3, s3, ahead + 1) for pc2, k3, j3, s3 in self.run(1, j2, s2, pc)]
                        continue
                    if kind == "ret":
                        self.check_return(s1, s2, pc)
                    elif kind == "call":
                        try:
                            t1, t2, i3, j3 = self.unless_impossible(pc, lambda i2=i2, s1=s1, j2=j2, s2=s2, pc=pc: self.check_call(i2, s1, j2, s2, pc))
                        except Impossible:
                            continue
                        if len(work) > self.most + 40:
                            raise Unproven("too many paths")
                        if self.exact:
                            self.rounds[id(t1)] = (t1, self.came_from)
                            self.ways_of[id(t1)] = self.way_now
                            work.append((i3, j3, t1, t2, pc))   # the memory was not compared, so go on with what it is
                        else:
                            self.meet(("c", i3, j3), i3, j3, t1, t2, pc, known, work)
                    elif kind == "loop":
                        side = self.behind(("l", i2, j2), s1, s2) if ahead < AHEAD else None
                        if side is not None and len(pairs) <= self.most:        # a round here is less than one there: go on on this side alone
                            pairs += [(pc2, k3, i3, s3, kind2, j2, s2, ahead + 1 / 32) for pc2, k3, i3, s3 in self.run(0, i2, s1, pc)] if side == 0 else \
                                     [(pc2, kind, i2, s1, k3, j3, s3, ahead + 1 / 32) for pc2, k3, j3, s3 in self.run(1, j2, s2, pc)]
                            continue
                        if not self.same(s1.mem, s2.mem, pc):
                            if self.impossible(pc):
                                continue
                            self.problem("memory at a loop")
                        self.meet(("l", i2, j2), i2, j2, s1, s2, pc, known, work)

    def meet(self, key: tuple, i: int, j: int, a: State, b: State, pc: list[z3.BoolRef], known: dict, work: list) -> None:
        for st, code in ((a, 0), (b, 1)):
            if not z3.is_bv_value(z3.simplify(st.regs["r_rsp"])):
                raise Unproven("stack pointer")
        ways, way = self.peeled.count(key), self.way_now.get(key, 0)
        if way:
            self.firsts[key] = self.came_from[key]
        elif self.apart and ways < WAYS_IN:
            # What holds in a loop can depend on how it was entered (Churchill et al., PLDI 2019: one product state for each case).
            self.peeled.append(key)
            self.rounds[id(a)] = (a, {**self.came_from, key: self.place_values(a, b) | self.wrote(a, b)})
            self.ways_of[id(a)] = {**self.way_now, key: ways + 1}
            work.append((i, j, a, b, pc))
            return
        elif self.peel and key in self.came_from and (ways >= 4 or self.moved(self.came_from[key], a, b)):
            self.firsts[key] = self.came_from[key]        # this arrival went round once: compare with where that round began
        elif self.peel and not any(k[:3] == key for k in known) and self.peeled.count(key) < 4:
            # Every way into the loop goes round once. A second way in is no second round, and would show no place that moves.
            self.peeled.append(key)
            self.firsts.setdefault(key, self.place_values(a, b))
            self.rounds[id(a)] = (a, {**self.came_from, key: self.place_values(a, b) | self.wrote(a, b)})
            work.append((i, j, a, b, pc))
            return
        # Where a register or a slot holds the address of a local on one way and something else on another, the ways stay apart (at most four).
        shape = frozenset((k, p, v.as_long()) for k, st in enumerate((a, b)) for p, v in self.places(st).items() if v.size() == 64 and z3.is_bv_value(v) and on_stack(v))
        shapes = self.shapes.setdefault(key, [])
        if shape not in shapes and len(shapes) < 4:
            shapes.append(shape)
        key = (*key, shapes.index(shape) if shape in shapes else 0, way)
        old = known.get(key)
        self.seen = {}
        self.seen = {id(a): self.places(a), id(b): self.places(b)}
        bad = self.different_locals(a, b, pc)
        if old is None:
            was = self.firsts.get(key[:3], {}) if self.peel else {}
            self.untouched = {v.get_id() for n, v in self.place_values(a, b).items() if n in was and was[n].eq(v) and not has_junk(v)}
            f = self.facts(a, b, pc, None)
            # (condition, the same about places instead of values)
            pairs = self.place_pairs(a, b)
            conds = [(c, self.about_places(c, pairs)) for c in pc if size_of(c, KEEP) <= KEEP][-40:] + [(None, r) for r in [*self.relations(a, b, pc), *self.steps(key[:3], a, b, pairs)]]
        else:
            if (a.shared is None) != (old[1].shared is None) or (b.shared and b.shared[1] != old[2].shared[1]):
                raise SharedEarly(b.shared[1]) if b.shared and not old[2].shared else Unproven("local buffers with another layout")
            f = self.facts(a, b, pc, old[0])
            bad |= old[3]
            # The symbols in the conditions stand for the same values at every arrival, so what holds at all of them stays known.
            # Others may still hold for the new values of the places, such as "the counter is not 0".
            conds, now = [], self.place_values(a, b)
            for c, shape in old[4]:
                c = c if c is not None and any(c.eq(d) for d in pc) else None
                if shape is not None:
                    q = self.at_places(shape, now) if all(x.decl().name() in now for x in leaves(shape) if x.decl().name().startswith("place ")) else z3.BoolVal(False)
                    guess = shape.get_id() in self.guesses
                    if (guess or is_relation(shape)) and not z3.is_true(q) and (guess and shape.get_id() not in self.links or not self.relevant(pc, [q])) and not self.may_equal(self.at_places(shape.arg(0), now), self.at_places(shape.arg(1), now)):
                        shape = None
                    elif not (z3.is_true(q) or any(q.eq(d) for d in pc) or (not z3.is_false(q) and not has_old(q) and self.unsat(*self.relevant(pc, [q]), z3.Not(q), ms=PATH_MS))):
                        shape = None
                conds.append((c, shape))
            # Bytes with a value here that were taken as never written at the arrivals before.
            real = [st.gone | {o for o, x in st.stack.items() if not left_over(x)} - {o + q for o, n in was.units.items() for q in range(n)} for st, was in ((a, old[1]), (b, old[2]))]
            if f == old[0] and bad == old[3] and real[0] <= old[1].gone and real[1] <= old[2].gone and all((c is None) == (d is None) and (s is None) == (r is None) for (c, s), (d, r) in zip(conds, old[4])):
                return
        # Places that this arrival does not have are gone on both ways.
        na, nb = self.restart(a, b, f, bad, old[1] if old else None)
        if old is not None:
            for new, was, had in ((na, old[1], real[0]), (nb, old[2], real[1])):
                new.gone |= was.gone | had | {o + q for o, n in new.units.items() if was.units.get(o) != n for q in range(n)}
                for o in [o for o in new.units if was.units.get(o) != new.units[o]]:
                    for q in range(new.units.pop(o)):
                        new.stack.pop(o + q, None)
        self.seen = {}
        self.write_relations(na, nb, [s for _c, s in conds if s is not None and (is_relation(s) or s.get_id() in self.guesses)])
        known[key] = (f, na, nb, bad, conds)
        self.rounds[id(na)] = (na, self.came_from)
        self.ways_of[id(na)] = self.way_now
        if self.split and key[:3] in self.came_from:
            self.rounds[id(na)] = (na, {**self.came_from, key[:3]: self.came_from[key[:3]] | self.wrote(na, nb)})
        self.seen = {}
        now = self.place_values(na, nb)
        work.append((i, j, na, nb, [q for c, s in conds for q in ([c] if c is not None else []) + ([self.at_places(s, now)] if s is not None else [])]))
