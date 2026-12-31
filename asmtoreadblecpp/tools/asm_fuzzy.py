#!/usr/bin/env python3
"""asm_fuzzy.py -- AI-agent-friendly exact + 1-2 line delta + fuzzy ASM matcher
backed by SQLite (works on both bench.db and ssere_re.db).

Normalizes Intel-syntax x86-64 disassembly (strips addresses, comments, and optionally
immediates/branch targets), indexes fingerprints in `asm_fingerprints`, and returns
ranked JSON matches with exact `diff_lines` and unified-style line deltas.

Usage:
  python tools/re/asm_fuzzy.py index --db asmtoreadblecpp/bench/bench.db
  python tools/re/asm_fuzzy.py query --db asmtoreadblecpp/bench/bench.db --rva 0xd3f5cc --max-diff 2 --top 5
  python tools/re/asm_fuzzy.py query --db asmtoreadblecpp/ssere_re.db --asm-file snippet.asm --min-sim 0.75
  python tools/re/asm_fuzzy.py self-test
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sqlite3
import tempfile
from pathlib import Path

INSN_RE = re.compile(r"^\s*(?:0x[0-9a-fA-F]+:\s+)?([a-z][a-z0-9]*)(?:\s+([^;]*?))?(?:\s*;.*)?$", re.I)
HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
TARGET_TAG_RE = re.compile(r"<[^>]+>")


def normalize_asm(disasm: str) -> tuple[list[str], list[str], list[str], str, str]:
    """Return (exact_lines, shape_lines, opcodes, sha_exact, sha_shape)."""
    exact: list[str] = []
    shape: list[str] = []
    opcodes: list[str] = []
    for raw in disasm.splitlines():
        if raw.lstrip().startswith(";"):
            continue
        cleaned = TARGET_TAG_RE.sub("", raw)
        cleaned = re.sub(r"\s*#\s*0x[0-9a-fA-F]+", "", cleaned)
        m = INSN_RE.match(cleaned)
        if not m:
            continue
        op = m.group(1).lower()
        if op == "nop":
            continue
        args = " ".join((m.group(2) or "").lower().split())
        exact_ln = f"{op} {args}".strip()
        if op in ("jmp", "je", "jne", "jz", "jnz", "ja", "jae", "jb", "jbe", "jg", "jge", "jl", "jle", "js", "jns", "call"):
            shape_args = HEX_RE.sub("ADDR", args)
        else:
            shape_args = HEX_RE.sub("IMM", args)
        shape_ln = f"{op} {shape_args}".strip()
        exact.append(exact_ln)
        shape.append(shape_ln)
        opcodes.append(op)
    sha_exact = hashlib.sha1("\n".join(exact).encode()).hexdigest()[:16]
    sha_shape = hashlib.sha1("\n".join(shape).encode()).hexdigest()[:16]
    return exact, shape, opcodes, sha_exact, sha_shape


def _shingles(opcodes: list[str], k: int = 3) -> set[str]:
    if len(opcodes) < k:
        return {" ".join(opcodes)} if opcodes else set()
    return {" ".join(opcodes[i:i + k]) for i in range(len(opcodes) - k + 1)}


def _ensure_table(conn: sqlite3.Connection) -> None:
    # Rebuild compact schema if legacy duplicate JSON columns exist.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(asm_fingerprints)").fetchall()}
    if cols and ("exact_lines" in cols or "shape_lines" in cols):
        conn.execute("DROP TABLE asm_fingerprints")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS asm_fingerprints (
            rva TEXT PRIMARY KEY,
            insn_count INTEGER NOT NULL,
            sha_exact TEXT NOT NULL,
            sha_shape TEXT NOT NULL,
            opcodes TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_fp_exact ON asm_fingerprints(sha_exact);
        CREATE INDEX IF NOT EXISTS idx_fp_shape ON asm_fingerprints(sha_shape);
        CREATE INDEX IF NOT EXISTS idx_fp_cnt ON asm_fingerprints(insn_count);
        """
    )


def index_db(db_path: Path, vacuum: bool = True) -> dict:
    conn = sqlite3.connect(str(db_path))
    _ensure_table(conn)
    rows = conn.execute("SELECT rva, disasm FROM functions WHERE disasm != ''").fetchall()
    batch = []
    for rva, dis in rows:
        ex, _sh, ops, h_ex, h_sh = normalize_asm(dis)
        if not ex:
            continue
        batch.append((rva, len(ex), h_ex, h_sh, " ".join(ops)))
    conn.executemany(
        """INSERT OR REPLACE INTO asm_fingerprints(rva, insn_count, sha_exact, sha_shape, opcodes)
           VALUES(?,?,?,?,?)""",
        batch,
    )
    conn.commit()
    exact_groups = conn.execute("SELECT COUNT(*) FROM (SELECT sha_exact FROM asm_fingerprints GROUP BY sha_exact HAVING COUNT(*)>1)").fetchone()[0]
    shape_groups = conn.execute("SELECT COUNT(*) FROM (SELECT sha_shape FROM asm_fingerprints GROUP BY sha_shape HAVING COUNT(*)>1)").fetchone()[0]
    if vacuum:
        conn.execute("VACUUM")
    conn.close()
    return {"indexed": len(batch), "exact_dup_groups": exact_groups, "shape_dup_groups": shape_groups}


def query_matches(
    conn: sqlite3.Connection,
    disasm: str,
    exclude_rva: str = "",
    max_diff: int = 2,
    min_sim: float = 0.72,
    top: int = 10,
) -> list[dict]:
    q_ex, q_sh, q_ops, q_hex, q_hsh = normalize_asm(disasm)
    if not q_ex:
        return []
    q_len = len(q_ex)
    q_shing = _shingles(q_ops)
    # Candidate pool: exact/shape hits + length-windowed functions (fast even on 15k+ rows).
    lo = max(1, int(q_len * 0.65) - max_diff)
    hi = int(q_len * 1.35) + max_diff + 2
    rows = conn.execute(
        """SELECT rva, insn_count, sha_exact, sha_shape, opcodes
           FROM asm_fingerprints
           WHERE sha_exact=? OR sha_shape=? OR (insn_count BETWEEN ? AND ?)""",
        (q_hex, q_hsh, lo, hi),
    ).fetchall()

    # Optional enrichment if ground_truth or functions table exists
    has_gt = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ground_truth'").fetchone())
    has_fn = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='functions'").fetchone())

    hits: list[dict] = []
    for rva, icnt, h_ex, h_sh, ops_s in rows:
        if exclude_rva and rva.lower() == exclude_rva.lower():
            continue
        c_ops = ops_s.split()
        # Fast Jaccard pre-filter except for exact/shape matches
        if h_ex != q_hex and h_sh != q_hsh:
            c_shing = _shingles(c_ops)
            if not q_shing or not c_shing:
                continue
            jacc = len(q_shing & c_shing) / len(q_shing | c_shing)
            if jacc < 0.35 and abs(icnt - q_len) > max_diff:
                continue
        # Compute normalized lines on the fly only for shortlisted candidates (keeps DB ~5x smaller!)
        dis_row = conn.execute("SELECT disasm FROM functions WHERE rva=?", (rva,)).fetchone() if has_fn else None
        if not dis_row or not dis_row[0]:
            continue
        c_ex, c_sh, _c_ops, _hx, _hs = normalize_asm(dis_row[0])
        if h_ex == q_hex:
            kind, sim, diff_lines, delta = "exact", 1.0, 0, []
        elif h_sh == q_hsh:
            delta = [ln for ln in difflib.unified_diff(c_ex, q_ex, n=0, lineterm="") if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))]
            diff_lines = max(sum(1 for x in delta if x.startswith("+")), sum(1 for x in delta if x.startswith("-")))
            kind, sim = "shape_clone", round(difflib.SequenceMatcher(None, c_ex, q_ex).ratio(), 4)
        else:
            sm_sh = difflib.SequenceMatcher(None, c_sh, q_sh)
            sim = round(sm_sh.ratio(), 4)
            if sim < min_sim:
                continue
            delta = [ln for ln in difflib.unified_diff(c_sh, q_sh, n=0, lineterm="") if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))]
            diff_lines = max(sum(1 for x in delta if x.startswith("+")), sum(1 for x in delta if x.startswith("-")))
            if diff_lines > max_diff and sim < min_sim:
                continue
            kind = "near_clone" if diff_lines <= max_diff else "fuzzy"

        meta: dict = {}
        if has_fn:
            fr = conn.execute("SELECT name, status, has_proper_draft, has_proper_promoted FROM functions WHERE rva=?", (rva,)).fetchone()
            if fr:
                meta.update({"name": fr[0], "status": fr[1], "has_proper_draft": bool(fr[2]), "has_proper_promoted": bool(fr[3])})
        if has_gt:
            gr = conn.execute("SELECT repo, unit, gt_symbol FROM ground_truth WHERE rva=?", (rva,)).fetchone()
            if gr:
                meta.update({"repo": gr[0], "unit": gr[1], "gt_symbol": gr[2]})

        hits.append({
            "rva": rva,
            "match_kind": kind,
            "similarity": sim,
            "diff_lines": diff_lines,
            "insn_count": icnt,
            "delta_sample": delta[:12],
            **meta,
        })

    rank = {"exact": 0, "shape_clone": 1, "near_clone": 2, "fuzzy": 3}
    hits.sort(key=lambda h: (rank[h["match_kind"]], h["diff_lines"], -h["similarity"]))
    return hits[:top]


def self_test() -> int:
    base = "\n".join([
        "0x10: push rbx",
        "0x11: sub rsp, 0x20",
        "0x15: mov rbx, rcx",
        "0x18: mov eax, dword ptr [rcx + 0x10]",
        "0x1c: test eax, eax",
        "0x1e: je 0x28",
        "0x20: add eax, 1",
        "0x23: mov dword ptr [rbx + 0x10], eax",
        "0x26: add rsp, 0x20",
        "0x2a: pop rbx",
        "0x2b: ret",
    ])
    one_diff = base.replace("add eax, 1", "add eax, 2")
    two_diff = base.replace("add eax, 1", "sub eax, 3").replace("je 0x28", "jne 0x28")
    unrelated = "0x10: xorps xmm0, xmm0\n0x13: mulss xmm0, xmm1\n0x17: ret"

    tmp_root = Path(__file__).resolve().parents[2] / "out" / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as td:
        db = Path(td) / "fp.db"
        conn = sqlite3.connect(str(db))
        conn.execute("CREATE TABLE functions (rva TEXT PRIMARY KEY, disasm TEXT, name TEXT, status TEXT, has_proper_draft INT, has_proper_promoted INT)")
        conn.executemany(
            "INSERT INTO functions VALUES(?,?,?,'unanalyzed',0,0)",
            [("0x100", base, "exact_fn"), ("0x200", one_diff, "one_diff_fn"), ("0x300", two_diff, "two_diff_fn"), ("0x400", unrelated, "other_fn")],
        )
        conn.commit()
        conn.close()
        idx = index_db(db)
        assert idx["indexed"] == 4
        conn = sqlite3.connect(str(db))
        try:
            res = query_matches(conn, base, exclude_rva="", max_diff=2, min_sim=0.72, top=10)
        finally:
            conn.close()
        by_rva = {r["rva"]: r for r in res}
        assert by_rva["0x100"]["match_kind"] == "exact" and by_rva["0x100"]["diff_lines"] == 0, res
        assert by_rva["0x200"]["match_kind"] == "near_clone" and by_rva["0x200"]["diff_lines"] == 1, res
        assert by_rva["0x300"]["match_kind"] == "near_clone" and by_rva["0x300"]["diff_lines"] == 2, res
        assert "0x400" not in by_rva, res
    print("ASM_FUZZY_SELF_TEST: PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_idx = sub.add_parser("index")
    p_idx.add_argument("--db", type=Path, required=True)
    p_q = sub.add_parser("query")
    p_q.add_argument("--db", type=Path, required=True)
    p_q.add_argument("--rva", default="")
    p_q.add_argument("--asm-file", type=Path, default=None)
    p_q.add_argument("--max-diff", type=int, default=2)
    p_q.add_argument("--min-sim", type=float, default=0.72)
    p_q.add_argument("--top", type=int, default=10)
    sub.add_parser("self-test")
    args = ap.parse_args()

    if args.cmd == "self-test":
        return self_test()
    if args.cmd == "index":
        print("FUZZY_INDEX", json.dumps(index_db(args.db)))
        return 0
    conn = sqlite3.connect(str(args.db))
    if args.asm_file:
        dis = args.asm_file.read_text(encoding="utf-8")
        excl = args.rva
    else:
        row = conn.execute("SELECT disasm FROM functions WHERE rva=?", (args.rva.lower(),)).fetchone()
        if not row:
            print(json.dumps({"error": f"RVA not found: {args.rva}"}))
            return 1
        dis = row[0]
        excl = args.rva.lower()
    hits = query_matches(conn, dis, exclude_rva=excl, max_diff=args.max_diff, min_sim=args.min_sim, top=args.top)
    conn.close()
    print(json.dumps({"query_rva": excl or "<file>", "match_count": len(hits), "matches": hits}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
