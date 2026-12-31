#!/usr/bin/env python3
"""asm_db.py -- SQLite (WAL) knowledge base for SSERE asmtoreadblecpp pipeline.

Separates deterministic facts (RVAs, ASM, call/data/IAT edges, decomp matches),
cross-function struct evidence (ReSym-style voting), LLM attempts, and proof gates
(compile/static vs Unicorn diff-fuzz vs MSVC byte-match).

Usage:
  python tools/re/asm_db.py seed [--db asmtoreadblecpp/ssere_re.db]
  python tools/re/asm_db.py stats [--db asmtoreadblecpp/ssere_re.db]
  python tools/re/asm_db.py show 0xd11360
  python tools/re/asm_db.py next --limit 10 --mode asm
  python tools/re/asm_db.py self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "asmtoreadblecpp" / "ssere_re.db"
DECOMP_MAP = ROOT / "gen" / "skyrim_decomp_161170" / "rva_map_161170.json"
QUEUE_V8 = ROOT / "_tools" / "re_api_batch" / "prod_queue_v8_priority.jsonl"
RAW_RESP_DIR = ROOT / "_tools" / "re_api_batch" / "prod_responses_v6"
PROPER_REG = ROOT / "ProperGameSource" / "rva_registry.json"
PILOT_MANIFEST = ROOT / "asmtoreadblecpp" / "manifest.json"
PASSED_ASM_JSONL = ROOT / "asmtoreadblecpp" / "asm_inputs" / "all_passed_asm.jsonl"

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS functions (
    rva TEXT PRIMARY KEY,
    size INTEGER DEFAULT 0,
    name TEXT DEFAULT '',
    name_source TEXT DEFAULT '',
    hint TEXT DEFAULT '',
    status TEXT DEFAULT 'unanalyzed',
    rva_17104 TEXT DEFAULT '',
    decomp_tier TEXT DEFAULT '',
    decomp_cpp TEXT DEFAULT '',
    decomp_h TEXT DEFAULT '',
    proper_file TEXT DEFAULT '',
    proper_symbol TEXT DEFAULT '',
    api_raw_wave TEXT DEFAULT '',
    api_raw_model TEXT DEFAULT '',
    disasm TEXT DEFAULT '',
    has_decomp INTEGER DEFAULT 0,
    has_asm INTEGER DEFAULT 0,
    has_raw_api INTEGER DEFAULT 0,
    has_proper_draft INTEGER DEFAULT 0,
    has_proper_promoted INTEGER DEFAULT 0,
    unicorn_verified INTEGER DEFAULT 0,
    updated_at REAL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS edges (
    src_rva TEXT NOT NULL,
    dst_ref TEXT NOT NULL,
    kind TEXT NOT NULL,
    PRIMARY KEY (src_rva, dst_ref, kind)
);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_ref, kind);

CREATE TABLE IF NOT EXISTS types (
    type_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    kind TEXT DEFAULT 'struct',
    size_bytes INTEGER DEFAULT 0,
    sizeof_verified INTEGER DEFAULT 0,
    status TEXT DEFAULT 'UNVERIFIED'
);

CREATE TABLE IF NOT EXISTS type_fields (
    type_id INTEGER NOT NULL,
    offset INTEGER NOT NULL,
    size INTEGER NOT NULL,
    field_type TEXT NOT NULL,
    field_name TEXT NOT NULL,
    confidence REAL DEFAULT 0.0,
    PRIMARY KEY (type_id, offset, field_type),
    FOREIGN KEY (type_id) REFERENCES types(type_id)
);

CREATE TABLE IF NOT EXISTS field_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rva TEXT NOT NULL,
    type_name TEXT NOT NULL,
    offset INTEGER NOT NULL,
    width INTEGER NOT NULL,
    access_kind TEXT NOT NULL,
    expr_note TEXT DEFAULT '',
    source TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fe_type_off ON field_evidence(type_name, offset);

CREATE TABLE IF NOT EXISTS proofs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rva TEXT NOT NULL,
    code_hash TEXT NOT NULL,
    method TEXT NOT NULL,
    passed INTEGER NOT NULL,
    cases_run INTEGER DEFAULT 0,
    mismatch_summary TEXT DEFAULT '',
    verified_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_proofs_rva ON proofs(rva);

CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rva TEXT NOT NULL,
    pipeline TEXT NOT NULL,
    run_name TEXT NOT NULL,
    model TEXT DEFAULT '',
    gate_ok INTEGER DEFAULT 0,
    calls_used INTEGER DEFAULT 0,
    fix_retries INTEGER DEFAULT 0,
    tokens_in INTEGER DEFAULT 0,
    tokens_out INTEGER DEFAULT 0,
    output_path TEXT DEFAULT '',
    error_summary TEXT DEFAULT '',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attempts_rva ON attempts(rva);
CREATE INDEX IF NOT EXISTS idx_funcs_status ON functions(status);

CREATE TABLE IF NOT EXISTS patterns (
    pattern_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    asm_pattern TEXT NOT NULL,
    cpp_idiom TEXT NOT NULL,
    transform_kind TEXT DEFAULT 'structural',
    transform_spec TEXT DEFAULT '{}',
    notes TEXT DEFAULT '',
    origin TEXT DEFAULT 'manual',
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS function_patterns (
    rva TEXT NOT NULL,
    pattern_id TEXT NOT NULL,
    hit_count INTEGER DEFAULT 1,
    updated_at REAL NOT NULL,
    PRIMARY KEY (rva, pattern_id)
);
CREATE INDEX IF NOT EXISTS idx_fp_pattern ON function_patterns(pattern_id);

CREATE TABLE IF NOT EXISTS function_signatures (
    rva TEXT PRIMARY KEY,
    repo TEXT DEFAULT '',
    unit TEXT DEFAULT '',
    symbol TEXT NOT NULL,
    ret_type TEXT NOT NULL,
    arity INTEGER NOT NULL,
    param_types_json TEXT DEFAULT '[]',
    fn_kind TEXT DEFAULT 'free_fn',
    owner_class TEXT DEFAULT '',
    parent_rva TEXT DEFAULT '',
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS block_functions (
    block_id TEXT PRIMARY KEY,
    parent_rva TEXT NOT NULL,
    start_addr INTEGER NOT NULL,
    end_addr INTEGER NOT NULL,
    fn_name TEXT NOT NULL,
    arity INTEGER DEFAULT 0,
    ret_type TEXT DEFAULT 'uint64_t',
    kind TEXT DEFAULT 'outlined_block',
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS function_comments (
    rva TEXT PRIMARY KEY,
    repo TEXT DEFAULT '',
    unit TEXT DEFAULT '',
    fn_name TEXT DEFAULT '',
    comment_key_a TEXT DEFAULT '',
    comment_key_b TEXT DEFAULT '',
    key_pair TEXT DEFAULT '',
    similarity REAL DEFAULT 0.0,
    accepted INTEGER DEFAULT 0,
    final_comment TEXT DEFAULT '',
    updated_at REAL NOT NULL
);
"""


def norm_rva(val: str) -> str:
    s = str(val).strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    s = s.lstrip("0") or "0"
    return f"0x{s}"


def open_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


def _upsert_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (key, value))


def seed_db(conn: sqlite3.Connection) -> dict[str, int]:
    now = time.time()
    counts = {
        "decomp_rvas": 0, "queue_asm": 0, "edges": 0,
        "raw_api_rvas": 0, "promoted_rvas": 0,
        "pilot_passed_attempts": 0, "pilot_failed_attempts": 0,
        "passed_asm_patched": 0,
    }

    if DECOMP_MAP.is_file():
        rmap = json.loads(DECOMP_MAP.read_text(encoding="utf-8"))
        rows = []
        for raw_k, v in rmap.items():
            rv = norm_rva(raw_k)
            cpp = str(v.get("cpp", ""))
            stem = Path(cpp).stem if cpp else ""
            rows.append((
                rv, int(v.get("size", 0) or 0), stem, "skyrim_decomp_161170",
                norm_rva(v.get("rva_17104", "")) if v.get("rva_17104") else "",
                str(v.get("tier", "")), cpp, str(v.get("h", "")), 1, now,
            ))
        conn.executemany(
            """INSERT INTO functions(rva, size, name, name_source, rva_17104, decomp_tier, decomp_cpp, decomp_h, has_decomp, updated_at)
               VALUES(?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(rva) DO UPDATE SET
                 size=CASE WHEN excluded.size>0 THEN excluded.size ELSE functions.size END,
                 name=CASE WHEN functions.name='' THEN excluded.name ELSE functions.name END,
                 name_source=CASE WHEN functions.name_source='' THEN excluded.name_source ELSE functions.name_source END,
                 rva_17104=excluded.rva_17104, decomp_tier=excluded.decomp_tier,
                 decomp_cpp=excluded.decomp_cpp, decomp_h=excluded.decomp_h,
                 has_decomp=1, updated_at=excluded.updated_at""",
            rows,
        )
        counts["decomp_rvas"] = len(rows)

    def _ingest_asm_record(rec: dict) -> int:
        rv = norm_rva(rec["rva"])
        dis = str(rec.get("disasm", ""))
        hint = str(rec.get("hint", "") or "")
        conn.execute(
            """INSERT INTO functions(rva, size, hint, disasm, has_asm, updated_at)
               VALUES(?,?,?,?,1,?)
               ON CONFLICT(rva) DO UPDATE SET
                 size=CASE WHEN excluded.size>0 THEN excluded.size ELSE functions.size END,
                 hint=CASE WHEN excluded.hint!='' THEN excluded.hint ELSE functions.hint END,
                 disasm=CASE WHEN excluded.disasm!='' THEN excluded.disasm ELSE functions.disasm END,
                 has_asm=1, updated_at=excluded.updated_at""",
            (rv, int(rec.get("size", 0) or 0), hint, dis, now),
        )
        erows = []
        for c in rec.get("callees", []) or []:
            erows.append((rv, norm_rva(c), "direct_call"))
        for g in rec.get("data_refs", []) or []:
            erows.append((rv, norm_rva(g), "data_ref"))
        for iat in rec.get("iat_refs", []) or []:
            erows.append((rv, str(iat), "iat_ref"))
        if erows:
            conn.executemany("INSERT OR IGNORE INTO edges(src_rva, dst_ref, kind) VALUES(?,?,?)", erows)
        return len(erows)

    if QUEUE_V8.is_file():
        with QUEUE_V8.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                counts["edges"] += _ingest_asm_record(rec)
                counts["queue_asm"] += 1

    if PASSED_ASM_JSONL.is_file():
        with PASSED_ASM_JSONL.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                counts["edges"] += _ingest_asm_record(rec)
                counts["passed_asm_patched"] += 1

    if RAW_RESP_DIR.is_dir():
        rrows = []
        for fp in RAW_RESP_DIR.glob("w*.json"):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            wave = fp.name.split("_", 1)[0]
            model = str(data.get("model", ""))
            for fn in data.get("functions", []):
                rv = norm_rva(fn.get("rva", ""))
                if not rv or rv == "0x0":
                    continue
                rrows.append((rv, str(fn.get("name", "")), wave, model, now))
        conn.executemany(
            """INSERT INTO functions(rva, name, name_source, api_raw_wave, api_raw_model, has_raw_api, updated_at)
               VALUES(?,?,'api_raw',?,?,1,?)
               ON CONFLICT(rva) DO UPDATE SET
                 api_raw_wave=excluded.api_raw_wave, api_raw_model=excluded.api_raw_model,
                 has_raw_api=1,
                 name=CASE WHEN functions.name='' THEN excluded.name ELSE functions.name END,
                 name_source=CASE WHEN functions.name_source='' THEN 'api_raw' ELSE functions.name_source END,
                 updated_at=excluded.updated_at""",
            rrows,
        )
        counts["raw_api_rvas"] = len(rrows)

    if PROPER_REG.is_file():
        reg = json.loads(PROPER_REG.read_text(encoding="utf-8"))
        prows = []
        for key, info in (reg.get("entries") or {}).items():
            if not isinstance(info, dict):
                continue
            pfile, _, psym = str(key).partition("::")
            for r in info.get("rvas", []) or []:
                rv = norm_rva(r)
                prows.append((rv, pfile, psym, now))
        conn.executemany(
            """INSERT INTO functions(rva, proper_file, proper_symbol, has_proper_promoted, status, updated_at)
               VALUES(?,?,?,1,'promoted',?)
               ON CONFLICT(rva) DO UPDATE SET
                 proper_file=excluded.proper_file, proper_symbol=excluded.proper_symbol,
                 has_proper_promoted=1, status='promoted', updated_at=excluded.updated_at""",
            prows,
        )
        counts["promoted_rvas"] = len(prows)

    # Clear prior seeded pilot attempts so repeated `seed` stays idempotent.
    conn.execute("DELETE FROM attempts WHERE pipeline='asm_to_proper_pilot'")
    conn.execute("DELETE FROM proofs WHERE method='compile_static_gate'")
    if PILOT_MANIFEST.is_file():
        mf = json.loads(PILOT_MANIFEST.read_text(encoding="utf-8"))
        for run in mf.get("passed_runs", []) or []:
            rn = str(run.get("name") or run.get("run_name") or "")
            mdl = str(run.get("model", ""))
            cpps = [f for f in (run.get("copied_files") or []) if f.endswith(".cpp")]
            out_p = f"asmtoreadblecpp/passed_cpp/{rn}/" + (cpps[0] if cpps else "")
            h = hashlib.sha256((rn + "|" + ",".join(run.get("rvas", []))).encode()).hexdigest()[:16]
            for r in run.get("rvas", []) or []:
                rv = norm_rva(r)
                conn.execute(
                    """INSERT INTO attempts(rva, pipeline, run_name, model, gate_ok, calls_used, fix_retries, tokens_in, tokens_out, output_path, created_at)
                       VALUES(?,'asm_to_proper_pilot',?,?,1,?,?,?,?,?,?)""",
                    (rv, rn, mdl, int(run.get("calls_used", 0) or 0), int(run.get("fix_retries", 0) or 0),
                     int(run.get("in_tok", 0) or 0), int(run.get("out_tok", 0) or 0), out_p, now),
                )
                conn.execute(
                    """INSERT INTO proofs(rva, code_hash, method, passed, cases_run, mismatch_summary, verified_at)
                       VALUES(?,?,'compile_static_gate',1,1,'gate_ok=true (not Unicorn-verified)',?)""",
                    (rv, h, now),
                )
                conn.execute(
                    """UPDATE functions SET has_proper_draft=1,
                       status=CASE WHEN status='promoted' THEN 'promoted' ELSE 'drafted_gate_ok' END,
                       updated_at=? WHERE rva=?""",
                    (now, rv),
                )
                counts["pilot_passed_attempts"] += 1
        for run in mf.get("failed_runs", mf.get("excluded_runs", [])) or []:
            rn = str(run.get("name") or run.get("run_name") or "")
            mdl = str(run.get("model", ""))
            reasons = run.get("reasons") or []
            err = "; ".join(str(x) for x in reasons) if isinstance(reasons, list) and reasons else str(run.get("reason", run.get("status", "")))
            for r in run.get("rvas", []) or ["unknown"]:
                conn.execute(
                    """INSERT INTO attempts(rva, pipeline, run_name, model, gate_ok, calls_used, fix_retries, tokens_in, tokens_out, output_path, error_summary, created_at)
                       VALUES(?,'asm_to_proper_pilot',?,?,0,?,?,?,?,'',?,?)""",
                    (norm_rva(r) if r != "unknown" else r, rn, mdl,
                     int(run.get("calls_used", 0) or 0), int(run.get("fix_retries", 0) or 0),
                     int(run.get("in_tok", 0) or 0), int(run.get("out_tok", 0) or 0),
                     err[:300], now),
                )
                counts["pilot_failed_attempts"] += 1

    # Promote status label for unpromoted rows with decomp/raw_api visibility.
    conn.execute("UPDATE functions SET status='decomp_ready' WHERE status='unanalyzed' AND has_decomp=1")
    conn.execute("UPDATE functions SET status='raw_api_only' WHERE status='unanalyzed' AND has_raw_api=1")
    _upsert_meta(conn, "schema_version", "1")
    _upsert_meta(conn, "last_seeded_at", f"{now:.1f}")
    _upsert_meta(conn, "last_seed_counts", json.dumps(counts))
    conn.commit()
    return counts


def print_stats(conn: sqlite3.Connection, db_path: Path) -> None:
    tot = conn.execute("SELECT COUNT(*) FROM functions").fetchone()[0]
    by_st = dict(conn.execute("SELECT status, COUNT(*) FROM functions GROUP BY status ORDER BY 2 DESC").fetchall())
    edges = conn.execute("SELECT kind, COUNT(*) FROM edges GROUP BY kind ORDER BY 2 DESC").fetchall()
    attempts = conn.execute("SELECT COUNT(*), SUM(gate_ok) FROM attempts").fetchone()
    proofs = conn.execute("SELECT method, COUNT(*), SUM(passed) FROM proofs GROUP BY method").fetchall()
    flags = conn.execute(
        "SELECT SUM(has_decomp), SUM(has_asm), SUM(has_raw_api), SUM(has_proper_draft), SUM(has_proper_promoted), SUM(unicorn_verified) FROM functions"
    ).fetchone()
    size_mb = db_path.stat().st_size / (1024 * 1024) if db_path.is_file() else 0.0
    print(json.dumps({
        "db_path": str(db_path),
        "db_size_mb": round(size_mb, 2),
        "total_functions": tot,
        "flags": {
            "has_decomp": flags[0] or 0, "has_asm": flags[1] or 0, "has_raw_api": flags[2] or 0,
            "has_proper_draft": flags[3] or 0, "has_proper_promoted": flags[4] or 0,
            "unicorn_verified": flags[5] or 0,
        },
        "by_status": by_st,
        "edges_by_kind": dict(edges),
        "attempts_total": attempts[0] or 0,
        "attempts_gate_ok": attempts[1] or 0,
        "proofs": [{"method": m, "total": c, "passed": p or 0} for m, c, p in proofs],
    }, indent=2))


def show_rva(conn: sqlite3.Connection, rva_str: str) -> int:
    rv = norm_rva(rva_str)
    row = conn.execute("SELECT * FROM functions WHERE rva=?", (rv,)).fetchone()
    if not row:
        print(f"NOT_FOUND {rv}")
        return 1
    d = dict(row)
    d["disasm"] = f"<{len(d['disasm'])} chars>" if d.get("disasm") else ""
    callers = [r[0] for r in conn.execute("SELECT src_rva FROM edges WHERE dst_ref=? AND kind='direct_call' LIMIT 20", (rv,)).fetchall()]
    callees = [r[0] for r in conn.execute("SELECT dst_ref FROM edges WHERE src_rva=? AND kind='direct_call' LIMIT 20", (rv,)).fetchall()]
    atts = [dict(r) for r in conn.execute("SELECT pipeline, run_name, model, gate_ok, error_summary FROM attempts WHERE rva=?", (rv,)).fetchall()]
    prfs = [dict(r) for r in conn.execute("SELECT method, passed, cases_run, mismatch_summary FROM proofs WHERE rva=?", (rv,)).fetchall()]
    print(json.dumps({"function": d, "callers": callers, "callees": callees, "attempts": atts, "proofs": prfs}, indent=2))
    return 0


def next_candidates(conn: sqlite3.Connection, limit: int, mode: str) -> None:
    if mode == "asm":
        sql = """SELECT f.rva, f.size, f.hint, f.status,
                 (SELECT COUNT(*) FROM edges e WHERE e.src_rva=f.rva AND e.kind='direct_call') AS out_calls
                 FROM functions f
                 WHERE f.has_asm=1 AND f.has_proper_promoted=0 AND f.has_proper_draft=0 AND f.size>0
                 ORDER BY out_calls ASC, f.size ASC LIMIT ?"""
    else:
        sql = """SELECT f.rva, f.size, f.name, f.status,
                 (SELECT COUNT(*) FROM edges e WHERE e.src_rva=f.rva AND e.kind='direct_call') AS out_calls
                 FROM functions f
                 WHERE f.has_decomp=1 AND f.has_proper_promoted=0 AND f.has_proper_draft=0 AND f.size>0
                 ORDER BY f.size ASC LIMIT ?"""
    rows = [dict(r) for r in conn.execute(sql, (limit,)).fetchall()]
    print(json.dumps(rows, indent=2))


def self_test() -> int:
    tmp_root = ROOT / "out" / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as td:
        db = Path(td) / "test.db"
        conn = open_db(db)
        conn.execute("INSERT INTO functions(rva, size, has_asm) VALUES('0x1000', 40, 1)")
        conn.execute("INSERT INTO edges(src_rva, dst_ref, kind) VALUES('0x1000', '0x2000', 'direct_call')")
        conn.execute("INSERT INTO proofs(rva, code_hash, method, passed, cases_run, verified_at) VALUES('0x1000','abc','unicorn_diff',1,64,1.0)")
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM functions").fetchone()[0] == 1
        assert conn.execute("SELECT dst_ref FROM edges WHERE src_rva='0x1000'").fetchone()[0] == "0x2000"
        assert conn.execute("SELECT passed FROM proofs WHERE method='unicorn_diff'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM function_comments").fetchone()[0] == 0
        conn.close()
    print("ASM_DB_SELF_TEST: PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("seed")
    sub.add_parser("stats")
    p_show = sub.add_parser("show")
    p_show.add_argument("rva")
    p_next = sub.add_parser("next")
    p_next.add_argument("--limit", type=int, default=10)
    p_next.add_argument("--mode", choices=["asm", "decomp"], default="asm")
    sub.add_parser("self-test")
    args = ap.parse_args()

    if args.cmd == "self-test":
        return self_test()
    conn = open_db(args.db)
    try:
        if args.cmd == "seed":
            c = seed_db(conn)
            print("SEED_SUMMARY", json.dumps(c))
            print_stats(conn, args.db)
        elif args.cmd == "stats":
            print_stats(conn, args.db)
        elif args.cmd == "show":
            return show_rva(conn, args.rva)
        elif args.cmd == "next":
            next_candidates(conn, args.limit, args.mode)
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
