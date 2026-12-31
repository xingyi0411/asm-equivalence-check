#!/usr/bin/env python3
"""match_check.py -- Compile the lifted C++ again and compare its machine code with the original object files.

A function whose instructions and call targets are the same is proven equal: no inputs are needed for it. The other way
round says nothing: correct code may compile to other instructions. So this only adds proofs, it never reports a fault.

  identical       same instructions, same functions called, same data symbols
  same_code       same instructions; names of data differ and the contents could not be shown to be the same
  same_opcodes    same operations in the same order, other registers or stack slots: no proof
  different       anything else: no proof

The numbers are for a build with the settings of the original (-O2). VARIANTS holds more settings: machine code that was
unrolled once gives C++ with unrolled loops, and -O2 would unroll them again. Their listings are kept for asm_equiv.py;
`identical_other` counts functions that are identical only in one of those builds.

  python asmtoreadblecpp/tools/match_check.py --repos zlib,lz4
  python asmtoreadblecpp/tools/match_check.py --show zlib_adler32::adler32_combine     # both listings, after --repos has run
  python asmtoreadblecpp/tools/match_check.py --self-test
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import det_lifter as dl
from build_oss_bench import FUNC_HDR_RE, INSN_RE, RELOC_RE
from readable_lift.coff_data import jump_tables, read_only_symbols
from repo_diff import CMP, OPT, ROOT, WORKERS, _sh, gentle, unit_names

OUT = ROOT / "out" / "oss_bench" / "match_check"
KINDS = ("identical", "same_code", "same_opcodes", "different")
_NO_LOOPS = ("-fno-unroll-loops", "-fno-vectorize", "-fno-slp-vectorize")
VARIANTS: tuple[tuple[str, ...], ...] = (_NO_LOOPS, (*_NO_LOOPS, "-mllvm", "-rotation-max-header-size=0", "-mllvm", "-jump-threading-threshold=0"), ("-O1",))
Listing = list[tuple[str, str]]   # (instruction with places replaced by labels, symbol it refers to)


def short(symbol: str) -> str:
    """The plain function name of a symbol: the lifted ones are mangled, the originals are C."""
    m = re.match(r"\?(\w+)@", symbol)
    return m.group(1) if m else re.sub(r"[+-]0x[0-9a-fA-F]+$", "", symbol)


def listings(obj: Path) -> dict[str, Listing]:
    """Every function of an object file, without addresses, so that two compilations can be compared."""
    text = _sh(["llvm-objdump", "-d", "-r", "--x86-asm-syntax=intel", str(obj)], dict(os.environ)).stdout
    raw: dict[str, list[list[str]]] = {}
    cur: list[list[str]] = []
    for ln in text.splitlines():
        if h := FUNC_HDR_RE.match(ln):
            cur = raw.setdefault(h.group(1), [])
        elif i := INSN_RE.match(ln):
            cur.append([i.group(1), re.sub(r"\s+", " ", i.group(2)).strip(), ""])
        elif (r := RELOC_RE.match(ln)) and cur:
            cur[-1][2] = r.group(1).strip()
    out: dict[str, Listing] = {}
    tables = jump_tables(obj)
    for name, rows in raw.items():
        targets = {int(rows[0][0], 16) + t for (n, _o), to in tables.items() if n == name for t in to} if rows else set()
        while rows and re.match(r"(nop|int3|cs nop|data16)", rows[-1][1]) and int(rows[-1][0], 16) not in targets:   # padding behind the function
            rows.pop()
        at = {int(a, 16): i for i, (a, _t, _r) in enumerate(rows)}
        done: Listing = []
        for _a, ins, rel in rows:
            ins = re.sub(r"\s*#.*$", "", ins)
            if m := re.match(r"((?:j\w+|call|loop\w*)) 0x([0-9a-fA-F]+)(?: <(.+)>)?$", ins):
                inside = not rel and int(m.group(2), 16) in at
                done.append((f"{m.group(1)} {'L' + str(at[int(m.group(2), 16)]) if inside else 'extern'}", "" if inside else short(rel or m.group(3) or "")))
            else:
                to = tables.get((name, int(_a, 16) - int(rows[0][0], 16) + 3)) if ins.startswith("lea ") and rel.startswith(".rdata") else None
                if to and all(int(rows[0][0], 16) + t in at for t in to):
                    done.append((re.sub(r"\[rip[^\]]*\]", "[rip]", ins), ".table " + ",".join(str(at[int(rows[0][0], 16) + t]) for t in to)))
                else:
                    done.append((ins, short(rel)))
        out[name] = done
    return out


def compare(a: Listing, b: Listing) -> str:
    if a == b:   # a section such as .rdata has no name for its contents, so they could differ
        return "same_code" if any(s.startswith(".") for _i, s in a) else "identical"
    if [i for i, _s in a] == [i for i, _s in b]:
        # A direct call to another function is a real difference, not another name for the same data.
        calls = [(x, y) for (i, x), (_i, y) in zip(a, b) if x != y and i.endswith(" extern")]
        tables = [(x, y) for (_i, x), (_j, y) in zip(a, b) if x != y and (x.startswith(".table") or y.startswith(".table"))]
        return "different" if calls or tables else "same_code"
    return "same_opcodes" if [i.split()[0] for i, _s in a] == [i.split()[0] for i, _s in b] else "different"


def data_name(unit: str, symbol: str) -> str:
    """The name that the lifted code gives to a data symbol of the original."""
    return f"g_{unit}_{dl._sanitize_ident(symbol)}"


def same_data(unit: str, a: Listing, b: Listing, real: dict[str, bytes], lifted: dict[str, bytes]) -> Listing:
    """b with the original data names, where the lifted global is the same symbol and has the same contents."""
    out: Listing = []
    for (_i, x), (j, y) in zip(a, b):
        ok = x != y and y.startswith("g_") and re.fullmatch(rf"g_\w+?_{re.escape(dl._sanitize_ident(x))}", y) and (data_name(unit, x) == y or not x.startswith("."))
        if ok and x in real and y in lifted:
            n = min(len(real[x].rstrip(b"\0")), len(lifted[y]))
            ok = real[x][:n] == lifted[y][:n] and len(real[x].rstrip(b"\0")) <= len(lifted[y])
        out.append((j, x if ok else y))
    return out


def closeness(a: Listing, b: Listing) -> float:
    """1.0 when both sides use the same operations equally often."""
    x, y = Counter(i.split()[0] for i, _s in a), Counter(i.split()[0] for i, _s in b)
    return 2 * sum((x & y).values()) / max(1, len(a) + len(b))


def compile_lifted(repo: str, work: Path) -> list[Path]:
    """The lifted code of a repo as one object with every function in it, built with the flags of the originals (-O2) and with each of VARIANTS."""
    bundle = CMP / repo / "readable_cpp"
    for f in bundle.rglob("*.*pp"):   # what the original compiler left as a call must stay one
        t = f.read_text(encoding="utf-8")
        if f.parent == bundle and f.suffix == ".cpp":
            t = re.sub(r"(?m)^inline (?=[\w:]+\*? \w+\()", "__attribute__((noinline)) inline ", t)
        to = work / f.relative_to(bundle)
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_text(t, encoding="utf-8")
    ns = re.search(r"namespace (ssere::\w+)::abi", next((bundle / "_detail").glob("*abi_fwd.hpp")).read_text(encoding="utf-8")).group(1)
    keep = "".join(f"    reinterpret_cast<void*>(&{ns}::tu_{u}::{n}),\n" for u, n in unit_names(bundle))
    (work / "all.cpp").write_text(f'#include "{repo}_all.cpp"\nextern "C" void* const g_keep[] = {{\n{keep}}};\n', encoding="utf-8")
    rt = work / f"{repo}_runtime.hpp"   # the original does not check a pointer that the lifter could not name
    rt.write_text(rt.read_text(encoding="utf-8").replace("    if (!fp) return 0ULL;\n", ""), encoding="utf-8")

    def build(k: int) -> Path:
        obj = work / (f"all{k}.obj" if k else "all.obj")
        p = _sh(["clang++", "-std=c++20", "-O2", "-fno-exceptions", "-D_HAS_EXCEPTIONS=0", "-DLIFT_DIRECT_IMPORTS", "-w", *OPT[1:], *(VARIANTS[k - 1] if k else ()), f"-I{work}", f"-I{ROOT / 're_platform' / 'include'}", "-c", str(work / "all.cpp"), "-o", str(obj)], {**os.environ, "TMP": str(work), "TEMP": str(work)})
        if p.returncode:
            raise SystemExit(f"{repo}: compile failed\n{p.stderr[:3000]}")
        return obj
    with ThreadPoolExecutor(2) as pool:
        return list(pool.map(build, range(len(VARIANTS) + 1)))


def as_text(code: Listing) -> str:
    return "\n".join(f"{i}: {x}{'   ; ' + s if s else ''}" for i, (x, s) in enumerate(code)) + "\n"


def check(repo: str) -> dict[str, object]:
    work = OUT / repo
    work.mkdir(parents=True, exist_ok=True)
    builds = [{(m.group(2), m.group(1)): v for k, v in listings(obj).items() if (m := re.match(r"\?(\w+)@tu_(\w+?)@", k))} for obj in compile_lifted(repo, work)]
    lifted, other = builds[0], 0
    names = unit_names(CMP / repo / "readable_cpp")
    real = {u: listings(ROOT / "out" / "oss_bench" / f"{u}.obj") for u in sorted({u for u, _n in names})}
    data = {short(k): v for k, v in dl._coff_load_data_symbols(work / "all.obj").items()}
    result: dict[str, str] = {}
    close: list[tuple[int, float]] = []
    size: Counter[str] = Counter()
    for u, n in names:
        a, b = real[u].get(n), lifted.get((u, n))
        for k, more in enumerate(builds[1:], 1):
            c = more.get((u, n))
            (work / f"{u}__{n}.lifted{k}.txt").write_text(as_text(c or []), encoding="utf-8")
        if a and b and len(a) == len(b):
            b = same_data(u, a, b, dl._coff_load_data_symbols(ROOT / "out" / "oss_bench" / f"{u}.obj"), data)
        kind = compare(a, b) if a and b else "not_found"
        close.append((len(a or []), closeness(a or [], b or [])))
        result[f"{u}::{n}"] = kind
        size[kind] += len(a or [])
        other += kind not in ("identical", "same_code") and any(c and a and compare(a, same_data(u, a, c, dl._coff_load_data_symbols(ROOT / "out" / "oss_bench" / f"{u}.obj"), data) if len(a) == len(c) else c) == "identical"
                                                                for c in (more.get((u, n)) for more in builds[1:]))
        for side, code in (("original", a), ("lifted", b)):
            (work / f"{u}__{n}.{side}.txt").write_text(as_text(code or []), encoding="utf-8")
    (work / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    count = Counter(result.values())
    lifted_size = sum(len(lifted.get(k, [])) for k in names)
    return {"functions": len(result), **{k: count[k] for k in (*KINDS, "not_found")}, "identical_other": other, "instructions": sum(size.values()), "instructions_identical": size["identical"],
            "instructions_lifted": lifted_size, "closeness": round(sum(n * c for n, c in close) / max(1, sum(n for n, _c in close)), 3), "closeness_median": round(sorted(c for _n, c in close)[len(close) // 2], 3)}


def self_test() -> int:
    code = "int g; int other(int); int third(int);\nint f(int a, int b) {{ for (int i = 0; i < b; ++i) a = {call}(a * {k} + g); return a; }}\nint shift(int a, int b) {{ return {ret}; }}\n"
    (ROOT / "out" / "tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "out" / "tmp") as d:
        def build(name: str, **kw: str) -> dict[str, Listing]:
            src = Path(d) / f"{name}.c"
            src.write_text(code.format(**{"call": "other", "k": "77", "ret": "a - b", **kw}), encoding="utf-8")
            assert _sh(["clang", "-O2", "-w", "-c", str(src), "-o", str(src.with_suffix(".obj"))], dict(os.environ)).returncode == 0
            return listings(src.with_suffix(".obj"))
        base = build("a")
        assert len(base["f"]) > 8 and any(" L" in i for i, _s in base["f"]), base["f"]
        assert compare(base["f"], build("b", ret="b")["f"]) == "identical"
        assert compare(base["f"], build("c", k="79")["f"]) == "same_opcodes"          # another constant is no match
        assert compare(base["f"], build("d", call="third")["f"]) == "different"      # another callee is no match
        assert compare(base["shift"], build("e", ret="b - a")["shift"]) == "same_opcodes"
        assert compare(base["shift"], build("g", ret="a / b")["shift"]) == "different"
        # A switch whose impossible case leads behind the last instruction still has all its targets; a table of numbers is read-only, also next to one of addresses.
        (Path(d) / "s.cpp").write_text("""extern "C" int g(int); extern "C" const long long numbers[4] = {5, 6, 7, 1LL << 40}; extern "C" const char *const names[2] = {"a", "b"};
extern "C" int f(int x) { switch (x) { case 0: return g(1); case 1: g(2); return 7; case 2: return g(3) + 1; case 3: return g(9) * 3; case 5: g(8); g(4); return 1; default: __builtin_unreachable(); } }""", encoding="utf-8")
        assert _sh(["clang++", "-O2", "-w", "-c", str(Path(d) / "s.cpp"), "-o", str(Path(d) / "s.obj")], dict(os.environ)).returncode == 0
        switch = listings(Path(d) / "s.obj")["f"]
        assert any(s.startswith(".table ") for _i, s in switch), switch
        known = read_only_symbols(Path(d) / "s.obj")
        assert "numbers" in known and "names" not in known, known
    assert compare([("lea rax, [rip]", ".rdata")], [("lea rax, [rip]", ".rdata")]) == "same_code"
    assert short("?adler32_z@tu_zlib_adler32@repo_zlib@ssere@@YA_K_K00@Z") == "adler32_z" and short("memcpy") == "memcpy"
    print("MATCH_CHECK_SELF_TEST: PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos", default="")
    ap.add_argument("--show", default="", metavar="UNIT::FUNCTION")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    gentle()
    if args.self_test:
        return self_test()
    if args.show:
        for f in sorted(OUT.glob(f"*/{args.show.replace('::', '__')}.*.txt"), reverse=True):
            print(f"--- {f.name}\n{f.read_text(encoding='utf-8')}")
    repos = [r for r in args.repos.split(",") if r]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for repo, got in zip(repos, pool.map(check, repos)):
            print(repo, json.dumps(got), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
