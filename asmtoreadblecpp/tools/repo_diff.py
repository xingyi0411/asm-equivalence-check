#!/usr/bin/env python3
"""repo_diff.py -- Run the same scenarios on a repo's original object files and on its lifted code, and compare every result.

Scenarios live in `asmtoreadblecpp/tests/repo_diff/<repo>.cpp`. They call the public API through `F(function)`, which
picks the original function or the lifted one. Each seed gives new random inputs, options and call orders.

  python asmtoreadblecpp/tools/repo_diff.py --repos xxHash,zlib,enet,lz4,yyjson
  python asmtoreadblecpp/tools/repo_diff.py --repos zlib --coverage      # also list lifted code that no scenario reached
  python asmtoreadblecpp/tools/repo_diff.py --repos zlib --bug           # planted mistake; must be noticed
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import re
import sqlite3
import struct
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
CMP = ROOT / "out" / "oss_bench" / "repo_compare"
SCN = ROOT / "asmtoreadblecpp" / "tests" / "repo_diff"
OPT = ["-O1", "-w", "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH", "-D_CRT_SECURE_NO_WARNINGS", "-D_CRT_NONSTDC_NO_DEPRECATE", "-D_WINSOCK_DEPRECATED_NO_WARNINGS"]
LIBS = {"enet": ["-lws2_32", "-lwinmm"]}
INC = {"xxHash": ["", "lib"], "zlib": [""], "enet": ["include"], "lz4": ["lib"], "yyjson": ["src"]}
# (constant, replacement) for --bug: changed everywhere in the first file that uses it.
BUGS = {"xxHash": ("0x9e3779b185ebca87", "0x9e3779b185ebca85"), "zlib": ("0xfff1", "0xfff3"), "enet": ("0x1000000", "0x2000000"), "lz4": ("0x30e4432345000000", "0x30e4432349000000"),
        "yyjson": ("0x7538dcfb76180000", "0x7538dcfb76180001")}

WORKERS = int(os.environ.get("REPO_WORKERS", "2"))   # processes at once. Tools that start this one run their steps one after the other, so this is the total


def gentle() -> None:
    """Below-normal priority for this process and everything it starts, so that the PC stays usable."""
    if os.name == "nt":
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)


def _sh(cmd: list[str], env: dict[str, str], timeout: int = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, errors="replace")


def source_files(repo: str, units: list[str]) -> list[Path]:
    """The original C file of every unit."""
    with sqlite3.connect(f"file:{(ROOT / 'asmtoreadblecpp' / 'bench' / 'bench.db').as_posix()}?mode=ro", uri=True) as db:
        names = {u: Path(f).name for u, f in db.execute("SELECT DISTINCT unit, src_file FROM ground_truth WHERE repo = ?", (repo,))}
    return [next((CMP / repo / "original_src").rglob(names[u])) for u in units]


def source_defines(unit: str) -> list[str]:
    """The -D flags the original object was compiled with."""
    f = ROOT / "asmtoreadblecpp" / "tests" / "det_lifter_waves" / "units" / f"{unit}.json"
    return [x for x in json.loads(f.read_text(encoding="utf-8")).get("flags", []) if x.startswith("-D")] if f.is_file() else []


def include_flags(repo: str, unit: str = "") -> list[str]:
    """The include folders of the original C; for a repo without an entry in INC they come from the unit's own flags."""
    if repo in INC:
        return [f"-I{CMP / repo / 'original_src' / d}" for d in INC[repo]]
    units = ROOT / "asmtoreadblecpp" / "tests" / "det_lifter_waves" / "units"
    files = [units / f"{unit}.json"] if unit else sorted(units.glob("*.json"))
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in files if f.is_file()]
    return sorted({f"-I{ROOT / x[2:]}" for r in rows if r.get("repo") == repo for x in r.get("flags", []) if x.startswith("-I")})


def unit_names(bundle: Path) -> list[tuple[str, str]]:
    """(unit, function) of everything in the lifted code."""
    return [(f.stem, n) for f in sorted(bundle.glob("*.cpp")) if not f.name.endswith("_all.cpp") for n in re.findall(r"(?m)^inline [\w:]+\*? (\w+)\(", f.read_text(encoding="utf-8"))]


def import_names(bundle: Path) -> list[str]:
    """The functions that the lifted code imports."""
    return [e for e in re.findall(r"(?m)^ExtRef (\w+) = ", next((bundle / "_detail").glob("*bridge.hpp")).read_text(encoding="utf-8")) if e != "callbacks_1"]


def repo_cli(doc: str | None, work: Callable[[str], Any], self_test: Callable[[], int]) -> int:
    """The command line of a tool that does one thing per repo: --repos a,b | --self-test."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos", default="")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    for repo in filter(None, args.repos.split(",")):
        print(repo, json.dumps(work(repo)))
    return 0

# --self only: blocks of random sizes and contents, half of them freed again. Another HEAP_SEED gives other addresses and other
# left-over bytes, so an input that reads freed memory or compares unrelated pointers does not get the same answer twice.
SHUFFLE_HEAP = """#include <cstdlib>
#include <cstring>
static void shuffle_heap() {
    const char* e = std::getenv("HEAP_SEED"); unsigned s = e ? static_cast<unsigned>(std::atoi(e)) : 0; static void* held[4000];
    auto next = [&s] { s = s * 1103515245U + 12345U; return s >> 8; };
    for (void*& h : held) { const size_t n = next() % (next() % 8 ? 600 : 40000) + 1; h = std::malloc(n); if (h) std::memset(h, static_cast<int>(next()), n); }
    for (void*& h : held) if (next() % 2) { std::free(h); h = nullptr; }
}
"""
CLEAN_PASSES = 10


def build(repo: str, coverage: bool, source: bool, asan: bool, bug: bool, bundle: Path, env: dict[str, str], work: Path, scn: Path, fuzz: bool = False, same: bool = False) -> Path:
    units = [f.stem for f in sorted(bundle.glob("*.cpp")) if not f.name.endswith("_all.cpp")]
    names = unit_names(bundle)
    fwd = next((bundle / "_detail").glob("*abi_fwd.hpp")).read_text(encoding="utf-8")
    ns = re.search(r"namespace (ssere::\w+)::abi", fwd).group(1)
    def width(unit: str, name: str) -> range:
        m = re.search(rf"(?m)^uint64_t {unit}__{name}\((.*)\);", fwd)
        return range(1, m.group(1).count("uint64_t") + 1)
    seen: set[str] = set()
    uniq = [(u, n) for u, n in names if n not in seen and not seen.add(n)]
    (work / "lifted.h").write_text("#pragma once\nextern \"C\" {\n" + "".join(f"void L_{n}();\n" for _u, n in uniq) + "}\n", encoding="utf-8")
    body = "".join(f"uint64_t L_{n}({', '.join(f'uint64_t a{i}' for i in width(u, n))}) {{ return {ns}::abi::{u}__{n}({', '.join(f'a{i}' for i in width(u, n))}); }}\n" for u, n in uniq)
    real_exts = import_names(bundle)
    # The globals come last: tables of function pointers copy the ext:: values.
    (work / "lifted.cpp").write_text(
        (SHUFFLE_HEAP if same else "") + f'#include "{repo}_all.cpp"\nextern "C" {{\nextern void* g_ext_{repo}[];\n{body}void lift_init() {{\n'
        + "".join(f"    {ns}::ext::{e} = reinterpret_cast<{ns}::ExtFn>(g_ext_{repo}[{i}]);\n" for i, e in enumerate(real_exts))
        + f"    {ns}::init_repo_globals();\n{"    shuffle_heap();" if same else ""}\n}}\n}}\n", encoding="utf-8")
    # A separate C file, so the names do not clash with the declarations in the C++ headers.
    # Imports listed on the scenario's `// fakes:` line are replaced on both sides by its fake_<name> functions.
    fakes = set(" ".join(re.findall(r"(?m)^// fakes: (.*)$", scn.read_text(encoding="utf-8"))).split())
    c_names = [f"fake_{e}" if e in fakes else e for e in real_exts]
    (work / "ext.c").write_text("".join(f"void {e}();\n" for e in c_names) + "".join(f"void* __imp_{e} = (void*)&fake_{e};\n" for e in real_exts if e in fakes)
                                + f"void* g_ext_{repo}[] = {{{', '.join(f'(void*)&{e}' for e in c_names) or '0'}}};\n", encoding="utf-8")
    inc = bundle
    if bug:
        inc = work / "bundle"
        old, new = BUGS[repo]
        done = False
        for f in sorted(bundle.rglob("*.*pp")):
            t = f.read_text(encoding="utf-8")
            if not done and f.parent == bundle and f.suffix == ".cpp" and re.search(rf"\b{old}(?=U|\b)", t):
                t, done = re.sub(rf"\b{old}(?=U|\b)", new, t), True
            (inc / f.relative_to(bundle)).parent.mkdir(parents=True, exist_ok=True)
            (inc / f.relative_to(bundle)).write_text(t, encoding="utf-8")
        assert done, "the planted mistake was not applied"
    instr = ["-fprofile-instr-generate", "-fcoverage-mapping"]
    cov = instr if coverage else []
    if asan:   # both sides and the scenario itself, so a wrong scenario is found too
        source, instr, cov = True, ["-fsanitize=address", "-g"], ["-fsanitize=address", "-g", "-D_DISABLE_STL_ANNOTATION"]
    if fuzz:   # the original with coverage feedback and memory checks that report and go on
        source, instr = True, ["-fsanitize=address,fuzzer-no-link", "-fsanitize-recover=address", "-gline-tables-only"]
        cov = ["-fsanitize=address", "-fsanitize-recover=address", "-gline-tables-only", "-D_DISABLE_STL_ANNOTATION", "-DREPO_FUZZ"]
    orig = include_flags(repo)
    jobs = [["clang++", "-std=c++17", *OPT, *([] if fuzz else cov), "-gline-tables-only", f"-I{inc}", f"-I{ROOT / 're_platform' / 'include'}", "-c", str(work / "lifted.cpp"), "-o", str(work / "lifted.obj")],
            ["clang", *OPT, "-c", str(work / "ext.c"), "-o", str(work / "ext.obj")],
            ["clang++", "-std=c++17", *OPT, *(cov if asan or fuzz else []), *(["-DREPO_SELF"] if same else []), f"-I{work}", f"-I{SCN}", *orig, "-c", str(scn), "-o", str(work / "scn.obj")]]
    objs = [ROOT / "out" / "oss_bench" / f"{u}.obj" for u in units]
    if source:   # the original C again, this time with coverage
        objs = [work / f"src_{u}.obj" for u in units]
        jobs += [["clang", "-O1", "-w", *instr, *orig, *source_defines(u), "-c", str(c), "-o", str(o)] for u, c, o in zip(units, source_files(repo, units), objs)]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for p in pool.map(lambda c: _sh(c, env), jobs):
            if p.returncode:
                raise SystemExit(f"{repo}: compile failed\n{p.stderr[:3500]}")
    if fakes:   # a statically linked import is called by name, so it is renamed in a copy of the original object
        renamed = [work / f"fake_{o.name}" for o in objs]
        for o, n in zip(objs, renamed):
            r = _sh(["llvm-objcopy", *(f"--redefine-sym={e}=fake_{e}" for e in sorted(fakes)), str(o), str(n)], env)
            if r.returncode:
                raise SystemExit(f"{repo}: llvm-objcopy failed\n{r.stderr[:2000]}")
        objs = renamed
    exe = work / "diff.exe"
    p = _sh(["clang++", *(instr if source else cov), "-g", str(work / "lifted.obj"), str(work / "ext.obj"), str(work / "scn.obj"), *map(str, objs),
             *LIBS.get(repo, []), *([fuzz_library(env)] if fuzz else []), "-Wl,/INCREMENTAL:NO", "-o", str(exe)], env)
    if p.returncode:
        raise SystemExit(f"{repo}: link failed\n{(p.stdout + p.stderr)[:3500]}")
    return exe


def runtime_folder(env: dict[str, str]) -> Path:
    return Path(_sh(["clang", "-print-resource-dir"], env).stdout.strip()) / "lib" / "windows"


def fuzz_library(env: dict[str, str]) -> str:
    return str(runtime_folder(env) / "clang_rt.fuzzer_no_main-x86_64.lib")


def pack(inputs: list[bytes]) -> bytes:
    return b"".join(struct.pack("<I", len(b)) + b for b in inputs)


def unpack(data: bytes) -> list[bytes]:
    out, at = [], 0
    while at + 4 <= len(data):
        n = struct.unpack_from("<I", data, at)[0]
        out.append(data[at + 4:at + 4 + n])
        at += 4 + n
    return out


def drop_undefined(exe: Path, env: dict[str, str], work: Path, store: Path) -> int:
    """The driver compares the original with itself. Remove stored inputs it answers in two ways or crashes on; returns how many."""
    total = clean = turn = 0
    while clean < CLEAN_PASSES:   # every pass has another heap; what one input leaves in memory can also change the next ones
        turn += 1
        if turn > 200:
            raise SystemExit(f"{store.name}: still finds undefined inputs after {turn} passes")
        dropped: set[int] = set()
        at = 0
        while True:
            p = subprocess.run([str(exe), "replay", str(store), str(at)], env={**env, "HEAP_SEED": str(turn)}, cwd=work, capture_output=True, text=True, errors="replace", timeout=300)
            dropped |= {int(x) for x in re.findall(r"(?m)^DIFF \w+ input=(\d+) ", p.stdout)}
            crash = re.search(r"(?m)^CRASH \S+ seed=(\d+) ", p.stdout)
            if not crash:
                break
            at = int(crash[1]) + 1
            dropped.add(at - 1)
        clean = 0 if dropped else clean + 1
        if dropped:
            store.write_bytes(pack([b for i, b in enumerate(unpack(store.read_bytes())) if i not in dropped]))
            total += len(dropped)
    return total


def search(exe: Path, env: dict[str, str], work: Path, store: Path, seconds: int) -> dict[str, object]:
    """Let the fuzzer look for inputs that reach new code, keep the well defined ones and store the smallest set."""
    env = {**env, "PATH": os.pathsep.join([str(runtime_folder(env)), env["PATH"]]), "ASAN_OPTIONS": "allocator_may_return_null=1:detect_leaks=0:halt_on_error=0:handle_segv=0:handle_sigfpe=0:handle_sigill=0:suppress_equal_pcs=0:symbolize=0"}
    pool, good, small = work / "pool", work / "good", work / "small"
    for d in (pool, good, small):
        d.mkdir(exist_ok=True)
        for f in d.iterdir():
            f.unlink()
    why: Counter[str] = Counter()

    def well_defined(cand: list[bytes]) -> list[bytes]:
        """The inputs the original answers in one way and without a memory error; generated ones are cut before the first bad call."""
        (work / "cand.bin").write_bytes(pack(cand))
        keep: dict[int, int] = {}
        at = 0
        while at < len(cand):   # restart behind an input that kills the process
            p = subprocess.run([str(exe), "keep", str(work / "cand.bin"), str(at)], env=env, cwd=work, capture_output=True, text=True, errors="replace", timeout=900)
            keep.update({int(i): int(b) for i, b in re.findall(r"(?m)^KEEP (\d+) (\d+)", p.stdout)})
            why.update(re.findall(r"(?m)^DROP \d+ (.*?)\s*$", p.stdout))
            at = max((int(x) for x in re.findall(r"(?m)^TRY (\d+)", p.stdout)), default=at) + 1
        return [cand[i][:3] + bytes([b]) + cand[i][4:] for i, b in sorted(keep.items())]
    before = unpack(store.read_bytes()) if store.is_file() else []
    start = [random.Random(i).randbytes(8 + 12 * i) for i in range(64)]   # something to start from
    if store.name.endswith(".auto.bin"):   # every function as the goal, and every group: [scenario, 2 bytes for failures, calls, goal, ...]
        rnd = random.Random(1)
        start += [bytes([0, *rnd.randbytes(2), n, i]) + rnd.randbytes(400) for n in (0, 2, 6) for i in range(256)] + [bytes([i, *rnd.randbytes(2), 5]) + rnd.randbytes(400) for i in range(256)]
        start = well_defined([*before, *start])
        why.clear()
    else:
        start += before
    for i, b in enumerate(start):
        (pool / f"start{i}").write_bytes(b)
    common = ["-max_len=3000", "-timeout=5", "-rss_limit_mb=1500", "-verbosity=0", "-print_final_stats=0", f"-artifact_prefix={work.as_posix()}/crash_"]
    def fuzz(k: int) -> None:   # a wrong call can kill the process; the found inputs stay in the pool and the next round goes on
        end, turn = time.time() + seconds, 0
        while (left := int(end - time.time())) > 1:
            turn += 1
            subprocess.run([str(exe), str(pool), f"-max_total_time={left}", f"-seed={k * 1000 + turn}", "-use_value_profile=1", "-reload=5", "-len_control=20", *common], env=env, cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            bad = {f.read_bytes() for f in work.glob("crash_*")}
            for f in list(pool.iterdir()) if bad else []:
                try:
                    if f.read_bytes() in bad:
                        f.unlink()
                except OSError:   # the other fuzzer replaced it
                    pass
    with ThreadPoolExecutor(max_workers=WORKERS) as two:
        list(two.map(fuzz, range(WORKERS)))
    cand = [f.read_bytes() for f in sorted(pool.iterdir()) if f.stat().st_size >= 4]
    kept = well_defined(cand)
    for f in [*work.glob("asan*"), *work.glob("crash_*")]:
        if f.is_file():
            f.unlink()
    for i, b in enumerate(kept):
        (good / f"{i:06d}").write_bytes(b)
    subprocess.run([str(exe), "-merge=1", str(small), str(good), *common], env=env, cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
    best = [f.read_bytes() for f in sorted(small.iterdir())]
    store.parent.mkdir(exist_ok=True)
    store.write_bytes(pack(best))
    return {"tried": len(cand), "started_with": len(start), "well_defined": len(kept), "dropped_because": dict(why.most_common(4)), "smallest_set": len(best), "stored_before": len(before), "bytes": store.stat().st_size}


def coverage_functions(exe: Path, env: dict[str, str], work: Path) -> list[dict]:
    raws = [str(p) for p in work.glob("*.profraw")]
    _sh(["llvm-profdata", "merge", "-sparse", *raws, "-o", str(work / "m.profdata")], env)
    p = _sh(["llvm-cov", "export", str(exe), f"-instr-profile={work / 'm.profdata'}", "-format=text"], env)
    return json.loads(p.stdout)["data"][0]["functions"]


def report_source_coverage(exe: Path, env: dict[str, str], work: Path) -> None:
    """Write how often every condition of the original C was true and false; scenario_gaps.py reads it."""
    out = [{"name": fn["name"].split(":")[-1], "file": fn["filenames"][0], "count": fn["count"], "branches": [[*b[:6], fn["filenames"][b[6]]] for b in fn["branches"]]}
           for fn in coverage_functions(exe, env, work)]
    # The compiler decides some conditions itself ("Folded"), so no scenario can change them. A place counts only if it is folded everywhere.
    show = _sh(["llvm-cov", "show", str(exe), f"-instr-profile={work / 'm.profdata'}", "-show-branches=count", "-show-expansions"], env).stdout
    folded: dict[str, set[str]] = {"0": set(), "1": set()}
    varies: dict[str, set[str]] = {"0": set(), "1": set()}
    for place, true, false in re.findall(r"Branch \((\d+:\d+)\): \[([^,\]]+), ([^\]]+)\]", show):
        for side, text in (("0", true), ("1", false)):
            (folded if text == "Folded" else varies)[side].add(place)
    (work / "branches.json").write_text(json.dumps({"functions": out, "folded": {k: sorted(folded[k] - varies[k]) for k in folded}}), encoding="utf-8")


def report_coverage(repo: str, exe: Path, bundle: Path, env: dict[str, str], work: Path) -> dict[str, object]:
    fns: dict[str, list[int]] = {}
    for fn in coverage_functions(exe, env, work):
        f = Path(fn["filenames"][0])
        if f.parent != bundle or f.suffix != ".cpp" or f.name.endswith("_all.cpp"):
            continue
        name = re.sub(r"^\d+", "", fn["name"].split(f"tu_{f.stem}")[-1]).split("Ey")[0]
        m = re.search(r"\?(\w+?)@", fn["name"])
        regs = [r for r in fn["regions"] if r[7] == 0]
        fns[f"{f.stem}::{m.group(1) if m else name}"] = [sum(1 for r in regs if r[4]), len(regs)]
    (work / "coverage.json").write_text(json.dumps(fns, indent=1), encoding="utf-8")
    return {"functions": len(fns), "functions_reached": sum(1 for h, _ in fns.values() if h), "regions": sum(t for _, t in fns.values()),
            "regions_reached": sum(h for h, _ in fns.values()), "not_reached": sorted(k for k, (h, _) in fns.items() if not h)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos", default="xxHash,zlib,enet,lz4,yyjson")
    ap.add_argument("--scale", type=float, default=1.0, help="Multiply the number of seeds")
    ap.add_argument("--first", type=int, default=1, help="First seed")
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--source-coverage", action="store_true", help="Measure the original C source instead; used by scenario_gaps.py")
    ap.add_argument("--asan", action="store_true", help="Build the original C, the lifted code and the scenarios with the address sanitizer")
    ap.add_argument("--bug", action="store_true")
    ap.add_argument("--auto", action="store_true", help="Use the generated scenarios of scenario_gen.py (<repo>.auto.cpp)")
    ap.add_argument("--self", dest="same", action="store_true", help="Compare the original with itself: a difference means that a scenario uses undefined data")
    ap.add_argument("--fuzz", type=int, default=0, metavar="SECONDS", help="Search for inputs that reach new conditions and store them in tests/repo_diff/corpus/")
    ap.add_argument("--bundle-root", type=Path, default=None, help="Folder with another <repo>/ copy of the lifted code")
    args = ap.parse_args()
    gentle()
    ok, report = True, {}
    for repo in args.repos.split(","):
        bundle = (args.bundle_root.resolve() / repo) if args.bundle_root else CMP / repo / "readable_cpp"
        work = ROOT / "out" / "tmp" / f"repo_diff_{repo}{'_cov' if args.coverage else ''}{'_src' if args.source_coverage else ''}{'_asan' if args.asan else ''}{'_bug' if args.bug else ''}{'_other' if args.bundle_root else ''}{'_auto' if args.auto else ''}{'_self' if args.same else ''}{'_fuzz' if args.fuzz else ''}"
        scn_file = SCN / f"{repo}{'.auto' if args.auto else ''}.cpp"
        store = SCN / "corpus" / f"{scn_file.stem}.bin"
        work.mkdir(parents=True, exist_ok=True)
        for f in work.glob("*.profraw"):
            f.unlink()
        env = {**os.environ, "TMP": str(work), "TEMP": str(work)}
        if args.asan:
            env["PATH"] = os.pathsep.join([str(runtime_folder(env)), env["PATH"]])
            env["ASAN_OPTIONS"] = "allocator_may_return_null=1:detect_leaks=0:handle_segv=0"
        t0 = time.time()
        exe = build(repo, args.coverage, args.source_coverage, args.asan, args.bug, bundle, env, work, scn_file, bool(args.fuzz), args.same)
        t1 = time.time()
        if args.fuzz:
            report[repo] = search(exe, env, work, store, args.fuzz)
            continue
        scn = [ln.split() for ln in _sh([str(exe)], {**env, "LLVM_PROFILE_FILE": str(work / "list.unused")}).stdout.splitlines()]

        dropped = drop_undefined(exe, env, work, store) if args.same and store.is_file() else 0

        def one(job: tuple[int, int, int]) -> str:
            i, first, n = job
            try:
                p = subprocess.run([str(exe), *(["replay", str(store), "0"] if i < 0 else [str(i), str(first), str(n)])], capture_output=True, text=True, timeout=180, cwd=work, errors="replace",
                                   env={**env, "LLVM_PROFILE_FILE": str(work / f"r{i}_{first}.profraw")})
                if args.asan and re.search(r"ERROR: \w*Sanitizer", p.stderr):   # a WARNING about a refused huge allocation is no error
                    return "ASAN " + " | ".join(re.findall(r"(?m)^(?:==\d+==ERROR.*|(?:READ|WRITE) of.*|\s+#[0-4] .*)$", p.stderr)[:8])[:900]
                return p.stdout.strip() or f"CRASH {scn[i][0] if i >= 0 else 'replay'} seeds={first}+{n} rc={p.returncode:#x}"
            except subprocess.TimeoutExpired as ex:
                return f"TIMEOUT {scn[i][0] if i >= 0 else 'replay'} seeds={first}+{n} {(ex.stdout or b'')[-300:]!r}"
        jobs = [(-1, 0, 0)] if store.is_file() else []
        for i, (_n, w) in enumerate([] if args.auto else scn):   # generated calls are only valid when the fuzzer kept them
            n = max(1, int(int(w) * args.scale / 2))
            jobs += [(i, args.first, n), (i, args.first + n, n)]
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            out = [ln for o in pool.map(one, jobs) for ln in o.splitlines()]
        good = [ln.split() for ln in out if ln.startswith("OK ")]
        bad = [ln for ln in out if not ln.startswith("OK ")]
        rep: dict[str, object] = {"scenarios": len(scn), "seeds": sum(int(g[2][6:]) for g in good), "values_compared": sum(int(g[3][7:]) for g in good),
                                  "problems": bad[:40], **({"undefined_inputs_removed": dropped} if args.same else {}), "build_s": round(t1 - t0, 1), "run_s": round(time.time() - t1, 1)}
        if args.coverage:
            rep["coverage"] = report_coverage(repo, exe, bundle, env, work)
        if args.source_coverage:
            report_source_coverage(exe, env, work)
        report[repo] = rep
        if not good and not bad:   # nothing compared is not a success
            bad = rep["problems"] = ["no input was compared"]
        ok = ok and (bool(bad) if args.bug else not bad)
        if args.bug:
            print(f"{repo}: planted mistake {'noticed' if bad else 'MISSED'}")
    print(json.dumps(report, indent=1))
    print(f"REPO_DIFF: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
