#!/usr/bin/env python3
"""build_oss_bench.py -- Compile MIT mimalloc (Win32 OS/allocator) + MIT imgui
(DX11 COM vtables + Win32 backend) into Win64 x86-64 COFF objects with clang -O2,
extract real Intel-syntax disassembly into a blind benchmark queue + separate ground
truth map, and seed asmtoreadblecpp/bench/bench.db (same SQLite schema as asm_db.py).

Nothing is written to C:\\; all build outputs stay under out/oss_bench/.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_OBJ = ROOT / "out" / "oss_bench"
BENCH_DIR = ROOT / "asmtoreadblecpp" / "bench"
MIMALLOC = ROOT / "_tools" / "third_party" / "mimalloc"
IMGUI = ROOT / "_tools" / "third_party" / "imgui"
PHYSFS = ROOT / "_tools" / "third_party" / "physfs"
MINIAUDIO = ROOT / "_tools" / "third_party" / "miniaudio"
ENET = ROOT / "_tools" / "third_party" / "enet"
LUA = ROOT / "_tools" / "third_party" / "lua"
LZ4 = ROOT / "_tools" / "third_party" / "lz4"
ZLIB = ROOT / "_tools" / "third_party" / "zlib"
BOX2D = ROOT / "_tools" / "third_party" / "box2d_v2"         # 2.4.1, the last C++ line
VCVARS = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat"
MSVC_FLAGS = ("/O2", "/MD", "/GS-", "/EHs-c-", "/D_HAS_EXCEPTIONS=0", "/DNDEBUG", "/std:c++17")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import asm_db  # noqa: E402
import asm_fuzzy  # noqa: E402

WAVE_UNITS_DIR = ROOT / "asmtoreadblecpp" / "tests" / "det_lifter_waves" / "units"

FUNC_HDR_RE = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:\s*$")
INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(?:[0-9a-fA-F]{2}\s+)+\s*(.*)$")
RELOC_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s+[A-Z0-9_]+\s+(.+)$")


def _env() -> dict[str, str]:
    env = dict(os.environ)
    tmp = ROOT / "out" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env["TMP"] = str(tmp)
    env["TEMP"] = str(tmp)
    return env


@functools.lru_cache(maxsize=1)
def msvc_env() -> dict[str, str]:
    """The environment of Microsoft's compiler (Build Tools 2022, x64)."""
    p = subprocess.run(f'"{VCVARS}" >nul && set', shell=True, capture_output=True, text=True, env=_env())
    env = dict(ln.split("=", 1) for ln in p.stdout.splitlines() if "=" in ln)
    if "VCToolsVersion" not in env:
        raise RuntimeError(f"Microsoft's compiler was not found: {VCVARS}")
    return env


def compile_msvc(obj: Path, src: Path, flags: list[str]) -> subprocess.CompletedProcess:
    env = msvc_env()
    cl = Path(env["VCToolsInstallDir"]) / "bin" / "Hostx64" / "x64" / "cl.exe"
    return subprocess.run([str(cl), "/nologo", "/c", *MSVC_FLAGS, *flags, str(src), f"/Fo{obj}"], env=env, capture_output=True, text=True)


def compile_unit(name: str, compiler: str, src: Path, flags: list[str], env: dict[str, str]) -> Path:
    obj = OUT_OBJ / f"{name}.obj"
    cmd = [compiler, "-O2", "-c", str(src), "-o", str(obj), *flags]
    p = compile_msvc(obj, src, flags) if compiler == "cl" else subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Compile failed for {name} (rc={p.returncode}):\n{(p.stderr or p.stdout)[:1500]}")
    return obj


def extract_functions(obj: Path, repo: str, unit: str, src_path: Path, env: dict[str, str]) -> list[dict]:
    p = subprocess.run(
        ["llvm-objdump", "-d", "-r", "--x86-asm-syntax=intel", str(obj)],
        env=env, capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"objdump failed for {obj}: {p.stderr[:800]}")

    funcs: list[dict] = []
    cur_sym = ""
    cur_lines: list[str] = []
    cur_callees: set[str] = set()
    cur_data: set[str] = set()
    cur_start = 0
    cur_end = 0

    def _flush() -> None:
        if not cur_sym or not cur_lines:
            return
        size = max(1, cur_end - cur_start) if cur_end > cur_start else len(cur_lines) * 4
        # Deterministic synthetic RVA-like ID so blind bench doesn't leak symbol names.
        h = hashlib.sha1(f"{repo}:{unit}:{cur_sym}".encode()).hexdigest()[:6]
        funcs.append({
            "bench_id": f"0x{h}",
            "repo": repo,
            "unit": unit,
            "src_file": str(src_path.relative_to(ROOT)).replace("\\", "/"),
            "gt_symbol": cur_sym,
            "size": size,
            "disasm": "\n".join(cur_lines),
            "insn_count": len(cur_lines),
            "callees": sorted(cur_callees),
            "data_refs": sorted(cur_data),
        })

    for raw in p.stdout.splitlines():
        mh = FUNC_HDR_RE.match(raw)
        if mh and mh.group(1).startswith("$"):
            continue        # a label of Microsoft's compiler inside a function
        if mh:
            _flush()
            cur_sym = mh.group(1)
            cur_lines = []
            cur_callees = set()
            cur_data = set()
            cur_start = 0
            cur_end = 0
            continue
        if not cur_sym:
            continue
        mi = INSN_RE.match(raw)
        if mi:
            addr = int(mi.group(1), 16)
            insn = mi.group(2).strip()
            if not cur_lines:
                cur_start = addr
            cur_end = addr + 1
            cur_lines.append(f"0x{addr:x}: {insn}")
            continue
        mr = RELOC_RE.match(raw)
        if mr and cur_lines:
            target = mr.group(1).strip()
            last = cur_lines[-1]
            # Attach relocation target as comment (mirrors Skyrim `; IAT`/`rva=` annotations).
            if "call" in last or "jmp" in last:
                cur_callees.add(target)
                cur_lines[-1] = f"{last}  ; target={target}"
            else:
                cur_data.add(target)
                cur_lines[-1] = f"{last}  ; ref={target}"

    _flush()
    return funcs


def _load_wave_targets() -> list[tuple[str, str, str, Path, list[str]]]:
    extra: list[tuple[str, str, str, Path, list[str]]] = []
    if not WAVE_UNITS_DIR.is_dir():
        return extra
    for jp in sorted(WAVE_UNITS_DIR.glob("*.json")):
        desc = json.loads(jp.read_text(encoding="utf-8"))
        if desc.get("existing_unit"):
            continue
        unit = str(desc["unit"])
        repo = str(desc["repo"])
        compiler = str(desc.get("compiler", "clang"))
        wsrc = str(desc.get("wrapper_src") or "")
        wcode = str(desc.get("wrapper_code") or "")
        if wsrc:
            src_path = ROOT / wsrc
            if wcode and not src_path.is_file():
                src_path.parent.mkdir(parents=True, exist_ok=True)
                src_path.write_text(wcode, encoding="utf-8")
        else:
            src_path = ROOT / str(desc["src"])
        raw_flags = [str(f) for f in (desc.get("flags") or [])]
        flags: list[str] = []
        for fl in raw_flags:
            if fl.startswith("-I") and not Path(fl[2:]).is_absolute():
                flags.append("-I" + str(ROOT / fl[2:]))
            else:
                flags.append(fl)
        extra.append((unit, repo, compiler, src_path, flags))
    return extra


def seed_bench_db(db_path: Path, funcs: list[dict]) -> dict[str, int]:
    conn = asm_db.open_db(db_path)
    now = time.time()
    for fn in funcs:
        rv = fn["bench_id"]
        # Non-destructive upsert: preserve status, has_proper_draft, attempts, and proofs!
        conn.execute(
            """INSERT INTO functions(rva, size, name, name_source, hint, status, disasm, has_asm, updated_at)
               VALUES(?,?,?,?,?,'unanalyzed',?,1,?)
               ON CONFLICT(rva) DO UPDATE SET
                 size=excluded.size,
                 hint=excluded.hint,
                 disasm=excluded.disasm,
                 has_asm=1,
                 updated_at=excluded.updated_at""",
            (rv, fn["size"], "", "", f"{fn['repo']}:{fn['unit']}", fn["disasm"], now),
        )
        conn.execute("DELETE FROM edges WHERE src_rva=?", (rv,))
        for c in fn["callees"]:
            conn.execute("INSERT OR IGNORE INTO edges(src_rva, dst_ref, kind) VALUES(?,?,?)", (rv, c, "direct_call"))
        for d in fn["data_refs"]:
            conn.execute("INSERT OR IGNORE INTO edges(src_rva, dst_ref, kind) VALUES(?,?,?)", (rv, d, "data_ref"))
    conn.execute(
        """CREATE TABLE IF NOT EXISTS ground_truth (
               rva TEXT PRIMARY KEY,
               repo TEXT NOT NULL,
               unit TEXT NOT NULL,
               src_file TEXT NOT NULL,
               gt_symbol TEXT NOT NULL
           )"""
    )
    conn.executemany(
        "INSERT OR REPLACE INTO ground_truth(rva, repo, unit, src_file, gt_symbol) VALUES(?,?,?,?,?)",
        [(f["bench_id"], f["repo"], f["unit"], f["src_file"], f["gt_symbol"]) for f in funcs],
    )
    conn.commit()
    conn.close()
    return asm_fuzzy.index_db(db_path, vacuum=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--only", default="", metavar="REPO", help="build only this repo; the objects of the others stay as they are")
    args = ap.parse_args()

    OUT_OBJ.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    env = _env()

    ma_unit = OUT_OBJ / "miniaudio_unit.c"
    ma_unit.write_text('#define MINIAUDIO_IMPLEMENTATION\n#include "miniaudio.h"\n', encoding="utf-8")

    targets = [
        ("mimalloc_static", "mimalloc", "clang", MIMALLOC / "src" / "static.c",
         ["-I" + str(MIMALLOC / "include"), "-DMI_STATIC_LIB"]),
        ("imgui_dx11", "imgui", "clang++", IMGUI / "backends" / "imgui_impl_dx11.cpp",
         ["-std=c++17", "-I" + str(IMGUI), "-I" + str(IMGUI / "backends")]),
        ("imgui_win32", "imgui", "clang++", IMGUI / "backends" / "imgui_impl_win32.cpp",
         ["-std=c++17", "-I" + str(IMGUI), "-I" + str(IMGUI / "backends")]),
        ("physfs_win", "physfs", "clang", PHYSFS / "src" / "physfs_platform_windows.c",
         ["-I" + str(PHYSFS / "src"), "-DPHYSFS_DECL="]),
        ("miniaudio_win", "miniaudio", "clang", ma_unit,
         ["-I" + str(MINIAUDIO)]),
        ("enet_win", "enet", "clang", ENET / "win32.c",
         ["-I" + str(ENET / "include"), "-D_WINSOCK_DEPRECATED_NO_WARNINGS"]),
        ("enet_proto", "enet", "clang", ENET / "protocol.c",
         ["-I" + str(ENET / "include"), "-D_WINSOCK_DEPRECATED_NO_WARNINGS"]),
        ("lua_lvm", "lua", "clang", LUA / "lvm.c",
         ["-I" + str(LUA)]),
        ("lz4_core", "lz4", "clang", LZ4 / "lib" / "lz4.c",
         ["-I" + str(LZ4 / "lib")]),
        ("zlib_inflate", "zlib", "clang", ZLIB / "inflate.c",
         ["-I" + str(ZLIB)]),
    ]

    targets.extend(_load_wave_targets())
    targets.extend((f.stem, "box2d2", "cl", f, ["/I" + str(BOX2D / "include"), "/I" + str(BOX2D / "src")]) for f in sorted((BOX2D / "src").rglob("*.cpp")))
    with ThreadPoolExecutor(6) as ex:
        for u in ex.map(lambda x: compile_unit(x[0], x[2], x[3], x[4], env).name, [x for x in targets if args.only and x[1] == args.only]):
            print("built", u)

    all_funcs: list[dict] = []
    summary: dict[str, dict] = {}
    for unit, repo, compiler, src, flags in targets:
        obj = OUT_OBJ / f"{unit}.obj"
        if not (args.skip_build or args.only) or not obj.is_file():
            obj = compile_unit(unit, compiler, src, flags, env)
        funcs = extract_functions(obj, repo, unit, src, env)
        # Filter out pure compiler thunks / empty stubs (< 3 insns) for clean summary.
        nontrivial = [f for f in funcs if f["insn_count"] >= 3]
        win_apis = sorted({
            c for f in funcs for c in f["callees"]
            if "__imp_" in c or any(k in c for k in ("Virtual", "Heap", "Tls", "Critical", "D3D11", "CreateWindow", "Peek", "Get"))
        })
        summary[unit] = {
            "obj_bytes": obj.stat().st_size,
            "functions_total": len(funcs),
            "functions_ge3_insns": len(nontrivial),
            "win32_or_dx_refs_sample": win_apis[:15],
        }
        all_funcs.extend(funcs)

    # Collision-free deterministic bench_id assignment (preserves all existing 2,634 RVAs!)
    id_owner: dict[str, str] = {}
    uniq_funcs: list[dict] = []
    for f in all_funcs:
        key = f"{f['repo']}:{f['unit']}:{f['gt_symbol']}"
        bid = f["bench_id"]
        if bid in id_owner:
            if id_owner[bid] == key:
                continue
            base = int(bid, 16)
            step = 1
            while True:
                cand = f"0x{(base + step) & 0xffffff:06x}"
                if cand not in id_owner:
                    bid = cand
                    break
                step += 1
            f["bench_id"] = bid
        id_owner[bid] = key
        uniq_funcs.append(f)

    # Blind queue omits gt_symbol & src_file so lifters never cheat.
    q_path = BENCH_DIR / "bench_queue.jsonl"
    with q_path.open("w", encoding="utf-8") as fh:
        for f in uniq_funcs:
            fh.write(json.dumps({
                "rva": f["bench_id"],
                "repo": f["repo"],
                "unit": f["unit"],
                "size": f["size"],
                "insn_count": f["insn_count"],
                "disasm": f["disasm"],
                "callees": f["callees"],
                "data_refs": f["data_refs"],
            }, ensure_ascii=False) + "\n")

    gt_path = BENCH_DIR / "ground_truth.json"
    gt_path.write_text(json.dumps({
        "generated_at": time.time(),
        "total_functions": len(uniq_funcs),
        "units": summary,
        "functions": [
            {"rva": f["bench_id"], "repo": f["repo"], "unit": f["unit"],
             "src_file": f["src_file"], "gt_symbol": f["gt_symbol"],
             "size": f["size"], "insn_count": f["insn_count"]}
            for f in uniq_funcs
        ],
    }, indent=2) + "\n", encoding="utf-8")

    db_path = BENCH_DIR / "bench.db"
    fuzzy_stats = seed_bench_db(db_path, uniq_funcs)

    print("OSS_BENCH_SUMMARY", json.dumps({
        "bench_db": str(db_path),
        "bench_db_mb": round(db_path.stat().st_size / (1024 * 1024), 2),
        "total_functions": len(uniq_funcs),
        "fuzzy_index": fuzzy_stats,
        "units": summary,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
