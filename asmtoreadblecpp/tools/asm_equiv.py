#!/usr/bin/env python3
"""asm_equiv.py -- Prove that the original and the recompiled machine code of a function do the same, without running anything. Zero AI.

  python asmtoreadblecpp/tools/asm_equiv.py --repos xxHash,enet        # after match_check.py; looks at what is not identical
  python asmtoreadblecpp/tools/asm_equiv.py --mutants xxHash,enet      # planted mistakes in proven pairs must be noticed
  python asmtoreadblecpp/tools/asm_equiv.py --self-test

Both listings are walked side by side with symbols instead of values. The walk stops at every call, loop start and return:
  call     same function, same arguments, same memory          loop     what is equal on both sides must stay equal in every round
  return   same result, same memory
Registers, stack places and the order of independent instructions may differ. Z3 decides whether two expressions are equal.
A function counts only when every path is proven; anything unknown to the tool gives "unproven", never "equivalent".
The lifted code is compiled with several optimizer settings (match_check.VARIANTS). The proof is about the C++, so one proven build is
enough; the verdict names the build when it is not the one with the settings of the original.
The proof is modular: a call to another lifted function is taken as equal, and that function has its own verdict.
"""
from __future__ import annotations

import argparse
import sys

from equiv import base
from equiv.base import *  # noqa: F403
from equiv.prover import Prover


def signatures(repo: str) -> dict[tuple[str, str], Sig]:
    """(unit, function) -> what its declaration in the lifted code says."""
    size = lambda t: 0 if t == "void" else 1 if t == "bool" else 4 if re.fullmatch(r"(?:uint32_t|int32_t|int|unsigned)", t) else 8  # noqa: E731
    text, out, unit = (CMP / repo / "readable_cpp" / f"{repo}_decls.hpp").read_text(encoding="utf-8"), {}, ""
    for ln in text.splitlines():
        if m := re.match(r"namespace \S+::tu_(\w+) \{", ln):
            unit = m[1]
        elif m := re.match(r"([\w:]+\s*\*?)\s+(\w+)\((.*)\);$", ln):
            ps = [re.sub(r"\s*(?:/\*)?a\d+(?:\*/)?$", "", p.strip()).strip() for p in m[3].split(",") if p.strip()]
            if ps[-1:] == ["..."]:      # any number of values: as many as a call passes, at most 12
                ps = ps[:-1] + ["uint64_t"] * (13 - len(ps))
            out[unit, m[2]] = Sig(size(m[1].strip()), tuple(size(p) for p in ps))
    return out


@functools.lru_cache(maxsize=None)
def returns(repo: str) -> dict[str, int]:
    """Function -> bytes that it returns, from the C source (`source_returns` in make_cloud_check.py writes the file)."""
    f = OUT / "returns.json"
    return json.loads(f.read_text()).get(repo, {}) if f.is_file() else {}


@functools.lru_cache(maxsize=None)
def constants(repo: str, unit: str, build: int) -> dict[str, bytes]:
    """Read-only data of both sides by symbol. Only names that do not mean two different things."""
    a, b = ROOT / "out" / "oss_bench" / f"{unit}.obj", OUT / repo / f"all{build or ''}.obj"
    plain = lambda s: re.sub(r"^\?(\w+)@.*$", r"\1", s)  # noqa: E731
    out: dict[str, bytes] = {}
    twice: set[str] = set()
    for f in (a, b):
        known = read_only_symbols(f)
        for s, v in dl._coff_load_data_symbols(f).items():
            if s in known:
                n = plain(s)
                if n in out and out[n][:min(len(v), len(out[n]))] != v[:min(len(v), len(out[n]))]:
                    twice.add(n)
                out[n] = v if len(v) > len(out.get(n, b"")) else out[n]
    return {n: v for n, v in out.items() if n not in twice}


@functools.lru_cache(maxsize=None)
def all_reads(repo: str) -> dict[tuple[str, str], frozenset[str]]:
    """(unit, function) -> argument registers whose value at the entry can be read by the original code, also by what it calls."""
    code = {(m[1], m[2]): parse(f) for u in {u for u, _n in signatures(repo)} for f in (OUT / repo).glob(f"{u}__*.original.txt")
            if (m := re.match(rf"({re.escape(u)})__(.+)\.original\.txt$", f.name))}
    return reads_of(code)


@functools.lru_cache(maxsize=None)
def pure_functions(repo: str) -> frozenset[str]:
    """Functions whose original code neither uses memory nor calls anything. Only names with one meaning."""
    good, bad = set(), set()
    for f in (OUT / repo).glob("*__*.original.txt"):
        name = f.name.removesuffix(".original.txt").partition("__")[2]
        try:
            code = parse(f)
        except Unproven:
            code = []
        fine = bool(code) and not any(c.op == "call" or (c.op[0] == "j" and c.to < 0) or (c.op != "lea" and any("[" in p for p in c.parts)) for c in code)
        (good if fine else bad).add(name)
    return frozenset(good - bad) | PURE


def reads_of(code: dict[tuple[str, str], list[Insn]]) -> dict[tuple[str, str], frozenset[str]]:
    owners: dict[str, list[tuple[str, str]]] = {}
    for u, n in code:
        owners.setdefault(n, []).append((u, n))
    reads: dict[tuple[str, str], frozenset[str]] = dict.fromkeys(code, frozenset())

    tables = {u: {s: {n for _off, n in v} for s, v in extract_symbol_relocs(ROOT / "out" / "oss_bench" / f"{u}.obj", True).items()} for u, _n in code}

    def through_table(unit: str, insns: list[Insn], i: int) -> set[str] | None:
        """Functions that `call [table + ...]` can reach: the table is read-only and its address was loaded just before."""
        if insns[i].op != "call" or insns[i].sym or not MEM.match(insns[i].parts[0]):
            return None
        for c in reversed(insns[max(0, i - 8):i]):
            if c.op[0] == "j" or c.op in ("call", "ret"):
                return None
            if c.op == "lea" and c.sym in tables[unit] and regs_of(c.parts[0]) <= regs_of(insns[i].parts[0]):
                return tables[unit][c.sym]
        return None

    def low(r: str) -> str:
        return r + "/low"

    def both(unit: str, insns: list[Insn], i: int) -> tuple[set[str], set[str]]:
        """`used`, where a whole register is its low byte and the rest."""
        return tuple(x | {low(r) for r in x if not r.endswith("/low")} for x in used(unit, insns[i], through_table(unit, insns, i)))

    def used(unit: str, c: Insn, targets: set[str] | None = None) -> tuple[set[str], set[str]]:
        """(registers read, registers written) of one instruction."""
        if targets and all((unit, n) in reads for n in targets):
            return set().union(*(reads[unit, n] for n in targets)) | regs_of(c.parts[0]), set(VOLATILE)
        if c.sym.startswith(".table"):
            return regs_of(" ".join(c.parts)) if c.op == "jmp" else set(), regs_of(c.parts[0]) if c.op == "lea" else set()
        if c.op == "call" or (c.op[0] == "j" and c.to < 0):
            name = c.sym.removeprefix("__imp_") if c.parts and (c.parts[0] == "extern" or c.sym) else ""
            if name == "__chkstk":
                return set(), set()                         # keeps every register
            known = [k for k in ((unit, name), *owners.get(name, ())) if k in reads][:1]
            arity = LIBRARY.get(name, KNOWN_EXT_ARITY.get(dl._sanitize_ident(name))) if name else None
            r = set(reads[known[0]]) if known else set(ARGS[:arity] if arity is not None else ARGS)
            if c.op == "jmp" and not name and c.parts[0] in dl.REG_MAP:
                return regs_of(c.parts[0]), set()           # its arguments are added where the target is known to be a table or not
            return r | regs_of(" ".join(c.parts)), set(VOLATILE) if c.op in ("call", "jmp") else set()
        texts = list(c.parts)
        if c.op in ("xor", "sub") and len(texts) == 2 and texts[0] == texts[1]:
            return set(), regs_of(texts[0])
        if c.op.startswith("set") and texts[0] in dl.REG_MAP:
            return set(), {low(x) for x in regs_of(texts[0])}
        r, w = set(), set()
        for i, q in enumerate(texts):
            if q in dl.REG_MAP and dl.REG_MAP[q][1] == 8:
                (w if not i and c.op == "mov" else r).update(low(x) for x in regs_of(q))
            elif i or MEM.match(q) or c.op not in ("mov", "movzx", "movsx", "movsxd", "lea", "movabs", "pop"):
                r |= regs_of(q)
            elif q in dl.REG_MAP and dl.REG_MAP[q][1] >= 32:
                w |= regs_of(q)
            else:
                r |= regs_of(q)
        if c.op in ("cdq", "cqo"):
            w.add("r_rdx")
        elif c.op.startswith(("rep", "movsb", "movsw", "movsq", "stos", "cmpxchg", "xchg", "div", "idiv", "mul")) or (c.op == "imul" and len(texts) == 1):
            r |= {"r_rcx", "r_rdx"} - w
        return r, w
    facts = {}
    unset: dict[tuple[str, str], set[str]] = {}
    changed = True
    while changed:
        changed = False
        for k, insns in code.items():
            live: list[set[str]] = [set() for _ in insns]
            facts[k] = [both(k[0], insns, i) for i in range(len(insns))]
            again = True
            while again:
                again = False
                for i in range(len(insns) - 1, -1, -1):
                    after = set().union(*(live[s] for s in successors(insns, i)))
                    # A pointer may lead anywhere, and so may a table that the listing could not show.
                    if insns[i].op == "jmp" and insns[i].to < 0 and not insns[i].sym:
                        table = i > 0 and insns[i - 1].op == "add" and insns[i - 1].parts[0] == insns[i].parts[0]
                        after = set().union(*live) if table else {*ARGS, *map(low, ARGS)}
                    n = (after - facts[k][i][1]) | facts[k][i][0]
                    if n != live[i]:
                        live[i], again = n, True
            got = frozenset(r for r in ARGS if live[0] & {r, low(r)}) if insns else frozenset(ARGS)
            got -= unset.get(k, set())
            if got != reads[k]:
                reads[k], changed = got, True
        if not changed:
            # A register that some caller leaves as an earlier call left it is no parameter: the source would pass an undefined value.
            # It looked like one because a call through a pointer may read every argument register.
            for k, insns in code.items():
                old: list[set[str] | None] = [None] * len(insns)
                todo = [(0, set())] if insns else []
                while todo:
                    i, s = todo.pop()
                    if old[i] is not None and s <= old[i]:
                        continue
                    old[i] = s = s | (old[i] or set())
                    r, w = facts[k][i]
                    if insns[i].op == "call" and insns[i].sym != "__chkstk":
                        s = set(ARGS)
                    else:
                        s = s - {x.removesuffix("/low") for x in w}
                    todo += [(n, s) for n in successors(insns, i)]
                for i, c in enumerate(insns):
                    if old[i] and (c.op == "call" or (c.op[0] == "j" and c.to < 0)) and c.parts and c.parts[0] == "extern":
                        callee = next((q for q in ((k[0], c.sym), *owners.get(c.sym, ())) if q in reads), None)
                        if callee and (more := (old[i] & reads[callee]) - unset.get(callee, set())):
                            unset.setdefault(callee, set()).update(more)
                            changed = True
    return reads


def regs_of(text: str) -> set[str]:
    return {r for w in re.findall(r"[a-z]\w*", text) if (r := dl.REG_MAP[w][0] if w in dl.REG_MAP else dl.HI_BYTE_REGS.get(w, "")) in GPRS}


def argument_reads(repo: str, unit: str) -> dict[str, frozenset[str]]:
    reads = all_reads(repo)
    return {n: r for (_u, n), r in reads.items()} | {n: r for (u, n), r in reads.items() if u == unit}


def mutate(code: list[Insn], pick: int) -> tuple[list[Insn], str]:
    """One planted mistake: another constant, another condition or a missing store."""
    flip = {"je": "jne", "jne": "je", "jb": "jbe", "ja": "jae", "jae": "ja", "jbe": "jb", "jl": "jle", "jg": "jge", "jle": "jl", "jge": "jg", "js": "jns", "jns": "js",
            "add": "sub", "sub": "add", "shr": "sar", "sar": "shr", "or": "and", "and": "or", "cmove": "cmovne", "cmovne": "cmove", "cmovb": "cmovbe", "cmovae": "cmova", "movzx": "movsx", "sete": "setne", "setne": "sete"}
    spots = []
    for i, c in enumerate(code):
        if "rsp" in " ".join(c.parts):
            continue
        if c.op in flip:
            spots.append((i, Insn(flip[c.op], c.parts, c.sym, c.to)))
        for k, q in enumerate(c.parts):
            if c.op != "nop" and (m := re.search(r"0x[0-9a-f]+(?=\]?$)", q)):
                spots.append((i, Insn(c.op, (*c.parts[:k], q[:m.start()] + hex(int(m[0], 16) ^ 1) + q[m.end():], *c.parts[k + 1:]), c.sym, c.to)))
        if c.op.startswith("mov") and c.parts[0].endswith("]"):
            spots.append((i, Insn("nop", (), "")))
    if not spots:
        return code, ""
    i, new = spots[pick % len(spots)]
    return [*code[:i], new, *code[i + 1:]], f"{i}: {code[i].op} {', '.join(code[i].parts)} -> {new.op} {', '.join(new.parts)}"


def prove_pair(job: tuple[str, str, int] | tuple[str, str, int, int]) -> tuple[str, str]:
    """`pick`: plant that mistake, in the build named behind it. Otherwise all builds are tried; the reason of the first one is reported."""
    repo, name, seconds, *pick = job
    first, only = "", pick.pop() if len(pick) == 2 else 0
    for build in (only,) if pick else range(len(VARIANTS) + 1):
        if build and not (listing_file(repo, name, build).is_file() and listing_file(repo, name, build).stat().st_size > 2):
            continue
        v = prove_build(repo, name, seconds, build, *pick)
        if v.startswith("equivalent"):
            return name, v + (f" (build {build})" if build else "")
        first = first or v
    return name, first


def listing_file(repo: str, name: str, build: int) -> Path:
    return OUT / repo / f"{name.replace('::', '__')}.lifted{build or ''}.txt"


def prove_build(repo: str, name: str, seconds: int, build: int, *pick: int) -> str:
    unit, fn = name.split("::")
    gentle()
    try:
        orig, lifted = parse(OUT / repo / f"{name.replace('::', '__')}.original.txt"), parse(listing_file(repo, name, build))
        planted = ""
        if pick:
            lifted, planted = mutate(lifted, pick[0])
            if not planted:
                return "nothing to change"
        sigs = signatures(repo)
        by_name = {n: s for (u, n), s in sigs.items()} | {n: s for (u, n), s in sigs.items() if u == unit}
        names, bad = data_names(repo, unit, orig, lifted, build)
        if bad:
            return f"unproven: data {bad}"
        reads = argument_reads(repo, unit)      # before the clock starts
        prover = Prover(orig, lifted, sigs[unit, fn], by_name, names, time.time() + seconds, reads, constants(repo, unit, build))
        prover.pure, prover.way = pure_functions(repo), base.WAY
        try:
            prover.prove()
        except Unproven as e:
            raise Unproven(f"{e}{' (Z3 gave up)' if prover.gave_up else ''}") from None
        return "equivalent" + (f" although {planted}" if planted else "")
    except Unproven as e:
        return f"unproven: {e}"
    except (z3.Z3Exception, RecursionError, ctypes.ArgumentError, KeyError, AttributeError, TypeError, ValueError, IndexError) as e:
        return f"unproven: internal {type(e).__name__} {str(e)[:60]}"


def survey_one(job: tuple[str, str, int]) -> tuple[str, str, list[str]]:
    """All problems of one function, in the build with the original settings or in the one named last in `job`."""
    repo, name, seconds, build, way = (*job, *(0, None)[len(job) - 3:])
    unit, fn = name.split("::")
    gentle()
    notes: list[str] = []
    try:
        orig, lifted = parse(OUT / repo / f"{name.replace('::', '__')}.original.txt"), parse(listing_file(repo, name, build))
        sigs = signatures(repo)
        by_name = {n: s for (u, n), s in sigs.items()} | {n: s for (u, n), s in sigs.items() if u == unit}
        names, bad = data_names(repo, unit, orig, lifted, build)
        if bad:
            notes.append(f"data {bad}")
        reads = argument_reads(repo, unit)      # before the clock starts
        prover = Prover(orig, lifted, sigs[unit, fn], by_name, names, time.time() + seconds, reads, constants(repo, unit, build))
        prover.pure = pure_functions(repo)
        prover.returns, prover.name = returns(repo), fn
        prover.notes, prover.way = notes, way
        prover.prove()
    except Unproven as e:
        notes.append(f"STOP {e}")
    except (z3.Z3Exception, RecursionError, ctypes.ArgumentError, KeyError, AttributeError, TypeError, ValueError, IndexError) as e:
        notes.append(f"STOP internal {type(e).__name__} {str(e)[:60]}")
    return repo, name, notes


def survey_builds(job: tuple[str, str, int]) -> tuple[str, str, list[str], int]:
    """`survey_one` for every build until one is proven: each is the same C++, compiled with other settings. The problems are those of the first."""
    repo, name, seconds = job
    known = json.loads((OUT / "known.json").read_text()) if (OUT / "known.json").is_file() else {}
    if (how := known.get(f"{repo} {name}")) and not survey_one((repo, name, seconds, *how))[2]:
        return repo, name, [], *how         # the build and the attempt that worked the last time
    first, seen = survey_one(job)[2], {listing_file(repo, name, 0).read_bytes()}
    for build in range(1, len(VARIANTS) + 1) if first else ():
        f = listing_file(repo, name, build)
        if not f.is_file() or f.stat().st_size < 3 or f.read_bytes() in seen:
            continue
        seen.add(f.read_bytes())
        if not survey_one((repo, name, seconds, build))[2]:
            return repo, name, [], build
    return repo, name, first, 0


def survey(repos: list[str], seconds: int, longest: int, left: bool = False, part: str = "") -> int:
    """One queue for all repos. Writes survey.json: {repo: {function: [size, problems, build]}}; no problems means equivalent in that build."""
    jobs, out = [], {r: {} for r in repos}
    before = json.loads((OUT / "survey.json").read_text()) if left else {}
    for r in repos:
        for n, k in json.loads((OUT / r / "result.json").read_text()).items():
            if k in ("identical", "same_code"):
                continue
            size = fingerprint(r, n, signatures(r))[1]
            out[r][n] = [size, ["STOP too long"]]
            if left and before.get(r, {}).get(n, [0, [""]])[1] == []:
                out[r][n][1:] = before[r][n][1:]        # proven in the last survey of the same listings
            elif size <= longest:
                jobs.append((size, r, n))
    todo = sorted(jobs, reverse=True)
    if part:        # K/N: every Nth function, for N machines; the parts are put together with --join
        k, n = map(int, part.split("/"))
        todo = todo[k - 1::n]
        out = {r: {} for r in repos}
        for s, r, name in todo:
            out[r][name] = [s, ["STOP not run"]]
    with ProcessPoolExecutor(JOBS) as ex:
        for r, n, notes, *how in ex.map(survey_builds, [(r, n, seconds) for _s, r, n in todo]):
            out[r][n][1:] = [notes, *how]
    if part:
        (OUT / f"part{part.split('/')[0]}.json").write_text(json.dumps(out), encoding="utf-8")
        print(f"part {part}: {len(todo)} functions, {sum(not v[1] for x in out.values() for v in x.values())} equivalent")
        return 0
    others = json.loads((OUT / "survey.json").read_text()) if (OUT / "survey.json").is_file() else {}
    (OUT / "survey.json").write_text(json.dumps(others | out, indent=1), encoding="utf-8")
    group = Counter()
    for r in repos:
        print(r, "equivalent:", sum(not v[1] for v in out[r].values()), "of", len(out[r]), "not identical;", sum(not v[1] and v[2:] not in ([], [0]) for v in out[r].values()), "of them only with other settings")
        for _size, notes, *_build in out[r].values():
            group.update({re.sub(r"0x[0-9a-f]+|\d+", "N", re.sub(r" (?:of|the call of) .*", " of a call", x)) for x in notes})
    for k, c in group.most_common(40):
        print(f"{c:4} {k}")
    return 0


def data_names(repo: str, unit: str, orig: list[Insn], lifted: list[Insn], build: int = 0) -> tuple[dict[str, str], str]:
    """Lifted global -> original symbol, only where both hold the same bytes."""
    real = dl._coff_load_data_symbols(ROOT / "out" / "oss_bench" / f"{unit}.obj")
    file = OUT / repo / f"all{build or ''}.obj"
    dl._coff_load_data_symbols(file)
    empty = {re.sub(r"^\?(\w+)@.*$", r"\1", k) for k in dl._COFF_SIZE_CACHE.get(str(file.resolve()), {})}       # nothing but zeros, so not in the file
    mine = {re.sub(r"^\?(\w+)@.*$", r"\1", k): v for k, v in dl._coff_load_data_symbols(OUT / repo / f"all{build or ''}.obj").items()}
    # The address of a function: the lifted code gives out a small function that only passes its arguments on to it.
    out: dict[str, str] = {f"{unit}__{n}": n for u, n in signatures(repo) if u == unit}
    for s in {c.sym for c in orig if c.sym and not c.sym.startswith(".table") and any("[rip" in p for p in c.parts)}:
        g = data_name(unit, s)
        if g in {c.sym for c in lifted}:
            if s.startswith("."):
                return out, s
            if s in real and g not in mine and g in empty and not real[s].strip(b"\0"):
                out[g] = s
                continue
            if s in real:
                n = min(len(real[s].rstrip(b"\0")), len(mine.get(g, b"")))
                if g not in mine or real[s][:n] != mine[g][:n] or len(real[s].rstrip(b"\0")) > len(mine[g]):
                    return out, s
            out[g] = s
    return out, ""


def fingerprint(repo: str, name: str, sigs: dict[tuple[str, str], Sig], build: int = 0) -> tuple[str, int]:
    """What a proof depends on: both listings and the declarations of all functions named in them. And the longer length."""
    texts = [f.read_text(encoding="utf-8") if f.is_file() else "" for f in (OUT / repo / f"{name.replace('::', '__')}.original.txt", listing_file(repo, name, build))]
    words = set(re.findall(r"\w+", " ".join(texts))) | {name.split("::")[1]}
    used = sorted(f"{u} {n} {s}" for (u, n), s in sigs.items() if n in words)
    return hashlib.sha256("\n".join([*texts, *used]).encode()).hexdigest()[:24], max(x.count("\n") for x in texts)


def check(repo: str, seconds: int = 8, longest: int = 400, again: bool = False) -> dict[str, object]:
    """Proofs of unchanged pairs stay valid; `again` proves everything from the start."""
    result = json.loads((OUT / repo / "result.json").read_text())
    count = Counter("identical" if k in ("identical", "same_code") else "other" for k in result.values())
    store = OUT / repo / "proofs.json"
    proofs = json.loads(store.read_text()) if store.is_file() and not again else {}
    jobs, verdicts, sigs = [], {}, signatures(repo)
    for n, k in result.items():
        if k in ("identical", "same_code"):
            continue
        mark, size = fingerprint(repo, n, sigs)
        old, build = proofs.get(n) or ("", 0)
        if old and old == (fingerprint(repo, n, sigs, build)[0] if build else mark):
            verdicts[n] = "equivalent" + (f" (build {build})" if build else "")
        elif size > longest:
            verdicts[n] = "unproven: too long"
        else:
            jobs.append((size, repo, n, seconds))
    with ProcessPoolExecutor(JOBS) as ex:
        verdicts.update(ex.map(prove_pair, [j[1:] for j in sorted(jobs, reverse=True)]))
    done = {n: int(v[:-1].rpartition(" ")[2]) if v.endswith(")") else 0 for n, v in verdicts.items() if v.startswith("equivalent")}
    store.write_text(json.dumps({n: (fingerprint(repo, n, sigs, k)[0], k) for n, k in done.items()}, indent=1), encoding="utf-8")
    (OUT / repo / "equivalent.json").write_text(json.dumps(verdicts, indent=1), encoding="utf-8")
    eq = len(done)
    return {"functions": len(result), "identical": count["identical"], "equivalent": eq, "match": count["identical"] + eq, "same_settings": count["identical"] + sum(not k for k in done.values()), "unproven": len(verdicts) - eq,
            "why": dict(Counter(re.sub(r"^unproven: |\d+", "", v) for v in verdicts.values() if not v.startswith("equivalent")).most_common(14))}


def _slow_try(job: tuple, out: object) -> None:
    out.put((job[3:], survey_one(job)[2]))


def slow(k: int, minutes: float) -> int:
    """Function number k of slow.json. Every attempt in every build gets a short turn, then those that ran out of time get longer ones: more time
    alone rarely helps, another attempt does. The attempts with the rules for hard functions (4 to 7) come first. Each turn is a process that is killed at its end. The first proof ends it all. Writes partK.json."""
    repo, name = json.loads((OUT / "slow.json").read_text())[k - 1][:2]
    size = max(len(parse(p)) for p in (OUT / repo / f"{name.replace('::', '__')}.original.txt", listing_file(repo, name, 0)))
    write = lambda notes, *how: (OUT / f"part{k}.json").write_text(json.dumps({repo: {name: [size, notes, *how]}}))  # noqa: E731
    write(["STOP killed after the time"], 0)
    texts: dict[bytes, int] = {}
    for b in range(len(VARIANTS) + 1):
        f = listing_file(repo, name, b)
        if f.is_file() and f.stat().st_size > 2:
            texts.setdefault(f.read_bytes(), b)
    todo, reasons, end = [(b, way) for way in (6, 5, 4, 7, 3, 1) for b in texts.values()], {}, time.time() + 60 * minutes
    for turn in (60, 180, 600):
        waiting, runs, answers, late = list(todo), {}, multiprocessing.Queue(), []
        while (waiting or runs) and time.time() < end:
            while waiting and len(runs) < JOBS:
                job = waiting.pop(0)
                p = multiprocessing.Process(target=_slow_try, args=((repo, name, turn, *job), answers), daemon=True)
                p.start()
                runs[job] = p, time.time() + turn + 30
            try:
                job, notes = answers.get(timeout=1)
                reasons[job] = notes
                print(f"{turn}s build {job[0]} attempt {job[1]}: {'; '.join(notes)[:160] or 'PROVEN'}", flush=True)
                if not notes:
                    write([], *job)
                    for p, _end in runs.values():
                        p.kill()
                    return 0
                if any("time limit" in x for x in notes):
                    late.append(job)
            except queue.Empty:
                job = None
            for q, (p, stop) in list(runs.items()):
                if q == job or time.time() > stop or not p.is_alive() and answers.empty():
                    if q != job and q not in reasons:
                        late.append(q)
                    p.kill()
                    del runs[q]
        for p, _end in runs.values():
            p.kill()
        todo = list(dict.fromkeys(late))
        if not todo or time.time() > end:
            break
    said = [v for _q, v in sorted(reasons.items(), key=lambda x: (x[0][0], x[0][1])) if "no such attempt" not in v[0]]
    write(next((v for v in said if not any("time limit" in x for x in v)), said[0] if said else ["STOP time limit"]), 0)
    print(f"{repo} {name} {size}: not proven, {len(reasons)} attempts, {len(todo)} out of time")
    return 0


def _planted(job: tuple, out: object) -> None:
    *job, base.WAY = job
    out.put((job[3], prove_pair(tuple(job))[1]))


def slow_planted(k: int, minutes: float) -> int:
    """Six planted mistakes in function number k of planted.json, with as much time as its proof may have had. A mistake is only
    noticed when a difference is named: running out of time is listed on its own."""
    repo, name, build, way = json.loads((OUT / "planted.json").read_text())[k - 1]
    waiting, runs, got = [1, 5, 8, 17, 29, 43], {}, {}
    answers = multiprocessing.Queue()
    while waiting or runs:
        while waiting and len(runs) < JOBS:
            pick = waiting.pop(0)
            p = multiprocessing.Process(target=_planted, args=((repo, name, int(60 * minutes) - 20, pick, build, way), answers), daemon=True)
            p.start()
            runs[pick] = p, time.time() + 60 * minutes
        try:
            pick, text = answers.get(timeout=2)
            got[pick] = text
        except queue.Empty:
            pass
        for pick, (p, end) in list(runs.items()):
            if pick in got or time.time() > end or not p.is_alive() and answers.empty():
                p.kill()
                del runs[pick]
    late = [p for p in (1, 5, 8, 17, 29, 43) if p not in got or "time limit" in got[p]]
    alive = [v for v in got.values() if v.startswith("equivalent")]
    for p, v in sorted(got.items()):
        print(f"  {p}: {v[:300]}")
    print(f"PLANTED {name}: {sum(v != 'nothing to change' for v in got.values())} answered, {len(alive)} not noticed, {len(late)} ran out of time {late}")
    return 0


def merge(folder: Path) -> int:
    """Put what a slow run has proven into survey.json. Everything else there stays."""
    d, new, seen = json.loads((OUT / "survey.json").read_text()), [], 0
    for f in sorted(folder.rglob("part*.json")):
        for r, fs in json.loads(f.read_text()).items():
            for n, v in fs.items():
                seen += 1
                if not v[1] and d[r][n][1]:
                    d[r][n] = v
                    new.append(f"{r} {n.split('::')[1]} ({v[0]}, build {v[2]})")
                elif d[r][n][1] and "killed" not in v[1][0]:
                    d[r][n] = v         # more time: a better reason
    (OUT / "survey.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"MERGE: {seen} functions came back, {len(new)} newly proven: {', '.join(new)}")
    return 0


def join(folder: Path) -> int:
    """Put the parts of a split survey together. Every function that is not identical must be in exactly one part, or be too long."""
    d: dict[str, dict[str, list]] = {}
    files = sorted(folder.rglob("part*.json"))
    for f in files:
        for r, fs in json.loads(f.read_text()).items():
            for n, v in fs.items():
                assert n not in d.setdefault(r, {}), f"{n} is in two parts"
                d[r][n] = v
    total = [0, 0, 0]
    for r in sorted(p.parent.name for p in OUT.glob("*/result.json")):
        if r not in d:
            continue
        res = json.loads((OUT / r / "result.json").read_text())
        same = sum(k in ("identical", "same_code") for k in res.values())
        for n, k in res.items():
            if k not in ("identical", "same_code"):
                d[r].setdefault(n, [0, ["STOP too long"]])
        eq = sum(not v[1] for v in d[r].values())
        total = [total[0] + same, total[1] + eq, total[2] + len(res)]
        other = sum(not v[1] and v[2:] not in ([], [0]) for v in d[r].values())
        print(f"{r}: {same} identical + {eq} proven ({other} only with other settings) = {same + eq} of {len(res)}")
    print(f"TOTAL from {len(files)} parts: {total[0]} identical + {total[1]} proven = {total[0] + total[1]} of {total[2]}")
    (OUT / "survey_joined.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    return 0


def sample(count: int, offset: int, seconds: int, longest: int, only: str = "") -> int:
    """`count` functions that are not proven yet, evenly over all sizes and repos, and what became of them. Updates survey.json.
    `only`: these functions (names with commas between) instead, or the `count` smallest open ones for "smallest"."""
    d = json.loads((OUT / "survey.json").read_text())
    open_ = sorted((v[0], r, n) for r in d for n, v in d[r].items() if v[1] and v[0] <= longest)
    step = max(1, len(open_) // count)
    pick = open_[offset % step::step][:count]
    if only == "smallest":
        pick = [x for x in open_ if x[0]][offset:offset + count]
    elif only:
        same = {(r, n) for r in d for n, k in json.loads((OUT / r / "result.json").read_text()).items() if k in ("identical", "same_code")}
        pick = sorted((v[0], r, n) for r in d for n, v in d[r].items() if n.split("::")[1] in only.split(","))
        for _s, r, n in [x for x in pick if x[1:] in same]:
            print(f"IDENTICAL {r} {n.split('::')[1]}")
            del d[r][n]
        pick = [x for x in pick if x[1:] not in same]
    start = time.time()
    with ProcessPoolExecutor(JOBS) as ex:
        got = list(ex.map(survey_builds, [(r, n, seconds) for _s, r, n in reversed(pick)]))
    for r, n, notes, build in sorted(got, key=lambda x: d[x[0]][x[1]][0]):
        print(f"{'NEW ' if not notes else '    '}{d[r][n][0]:4} {r} {n.split('::')[1]}: {'; '.join(notes)[:110] or 'equivalent'}   (was: {'; '.join(d[r][n][1])[:60]})")
        d[r][n][1:] = [notes, build]
    (OUT / "survey.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"SAMPLE: {sum(not x[2] for x in got)} of {len(got)} now equivalent, {len(open_)} were open, {time.time() - start:.0f} s")
    return 0


def mutants(repos: str, count: int = 0) -> int:
    """Plant three mistakes in every proven pair. A few are harmless by nature, so the survivors are printed for a look.
    `repos` may also be the file of one part of a survey."""
    part = repos.endswith(".json")
    found = json.loads((OUT / (repos if part else "survey.json")).read_text())
    jobs = [(r, n, 4, k, *(v[2:] or [0])) for r in (found if part else repos.split(",")) for n, v in found[r].items() if not v[1] for k in (1, 8, 29)]
    if count:
        jobs = jobs[::max(1, len(jobs) // count)][:count]
    with ProcessPoolExecutor(JOBS) as ex:
        got = list(ex.map(prove_pair, jobs))
    alive = [f"{n}: {v}" for n, v in got if v.startswith("equivalent")]
    print("\n".join(alive))
    print(f"MUTANTS: {sum(v != 'nothing to change' for _n, v in got)} planted, {len(alive)} not noticed")
    return 0


def self_test() -> int:
    from equiv import selftest
    return selftest.self_test()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    sys.setrecursionlimit(20000)
    if sys.argv[1:2] == ["--mutants"]:
        gentle()
        raise SystemExit(mutants(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos", default="")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--seconds", type=int, default=8, help="time for one function")
    ap.add_argument("--longest", type=int, default=400, help="instructions of the longer listing")
    ap.add_argument("--survey", action="store_true", help="all problems of all functions, in one run")
    ap.add_argument("--left", action="store_true", help="like --survey, but only what the last survey could not prove (same listings)")
    ap.add_argument("--sample", type=int, default=0, metavar="N", help="try N functions that are not proven yet")
    ap.add_argument("--only", default="", metavar="NAMES", help="these functions, or `smallest` with --sample N for the N smallest open ones")
    ap.add_argument("--offset", type=int, default=0, help="another sample")
    ap.add_argument("--part", default="", metavar="K/N", help="only part K of N of a survey, written to partK.json")
    ap.add_argument("--join", default="", metavar="FOLDER", help="put the parts together and count")
    ap.add_argument("--slow", type=int, default=0, metavar="K", help="only function K of slow.json, killed after --minutes")
    ap.add_argument("--planted", type=int, default=0, metavar="K", help="six planted mistakes in function K of planted.json")
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--merge", default="", metavar="FOLDER", help="put what --slow has proven into survey.json")
    ap.add_argument("--again", action="store_true", help="also prove what was proven before")
    args = ap.parse_args()
    if args.self_test:
        raise SystemExit(self_test())
    if args.slow:
        raise SystemExit(slow(args.slow, args.minutes))
    if args.planted:
        raise SystemExit(slow_planted(args.planted, args.minutes))
    if args.merge:
        raise SystemExit(merge(Path(args.merge)))
    if args.join:
        raise SystemExit(join(Path(args.join)))
    if args.sample or args.only:
        raise SystemExit(sample(args.sample or 5, args.offset, args.seconds, args.longest, args.only))
    if args.survey or args.left:
        raise SystemExit(survey(args.repos.split(","), args.seconds, args.longest, args.left, args.part))
    for name in filter(None, args.repos.split(",")):
        print(name, json.dumps(check(name, args.seconds, args.longest, args.again)), flush=True)
