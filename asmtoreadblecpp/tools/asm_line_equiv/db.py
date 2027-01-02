"""SQLite knowledge base + in-memory cache + FTS5 trigram fuzzy index for asm_line_equiv.

Soundness contract:
  - `proven_standalone = 1`: independently Z3-proven straight-line window (safe to reuse directly
    when query `flags_live <= cached flags_live` and `ends_ret` matches).
  - `proven_standalone = 0`: legacy hunk slice mined from whole-function proofs. NEVER blindly
    trusted as equivalent; used only for fuzzy hints / candidate ranking until Z3 re-proves it.
  - `smt_unproven`: negative cache preventing repeated Z3 calls on already-failed windows.
  - `window_fts`: SQLite FTS5 trigram index on opcode skeletons for fast fuzzy candidate lookup.
"""
from __future__ import annotations

import difflib
import json
import sqlite3
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from .blocks import split_blocks
from .normalize import canonicalize_idioms, canonicalize_shape, parse_listing, sha1_bag, sha1_lines

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB = ROOT / "out" / "oss_bench" / "asm_line_equiv.db"
MATCH_CHECK_DIR = ROOT / "out" / "oss_bench" / "match_check"
IDENTICAL_JSON = ROOT / "asmtoreadblecpp" / "tests" / "identical_functions.json"
PROVEN_JSON = ROOT / "asmtoreadblecpp" / "tests" / "proven_pairs.json"
REPO_COMPARE_DIR = ROOT / "out" / "oss_bench" / "repo_compare"

# Progressive context radii (no artificial 4-line cap); matcher also appends the full straight-line block.
MAX_WINDOW_LINES = 64
CONTEXT_RADII = (0, 1, 2, 3, 5, 8, 12)
_MAX_MEM_CACHE = 8192

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA temp_store = MEMORY;
PRAGMA mmap_size = 268435456;
PRAGMA cache_size = -65536;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS trusted_functions (
    key TEXT PRIMARY KEY,
    repo TEXT NOT NULL,
    func TEXT NOT NULL,
    verdict TEXT NOT NULL,
    variant INTEGER DEFAULT 0,
    orig_lines INTEGER DEFAULT 0,
    lift_lines INTEGER DEFAULT 0,
    orig_norm_sha TEXT DEFAULT '',
    lift_norm_sha TEXT DEFAULT '',
    orig_shape_sha TEXT DEFAULT '',
    lift_shape_sha TEXT DEFAULT '',
    source TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tf_orig_norm ON trusted_functions(orig_norm_sha);
CREATE INDEX IF NOT EXISTS idx_tf_lift_norm ON trusted_functions(lift_norm_sha);
CREATE INDEX IF NOT EXISTS idx_tf_orig_shape ON trusted_functions(orig_shape_sha);
CREATE INDEX IF NOT EXISTS idx_tf_lift_shape ON trusted_functions(lift_shape_sha);
CREATE INDEX IF NOT EXISTS idx_tf_norm_cov ON trusted_functions(orig_norm_sha, lift_norm_sha, key, verdict, source);

CREATE TABLE IF NOT EXISTS window_pairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    orig_norm_sha TEXT NOT NULL,
    lift_norm_sha TEXT NOT NULL,
    orig_shape_sha TEXT NOT NULL,
    lift_shape_sha TEXT NOT NULL,
    orig_canon_sha TEXT NOT NULL,
    lift_canon_sha TEXT NOT NULL,
    orig_bag_sha TEXT NOT NULL DEFAULT '',
    lift_bag_sha TEXT NOT NULL DEFAULT '',
    orig_len INTEGER NOT NULL,
    lift_len INTEGER NOT NULL,
    ctx_radius INTEGER NOT NULL,
    source_key TEXT NOT NULL,
    proven_standalone INTEGER NOT NULL DEFAULT 0,
    ends_ret INTEGER NOT NULL DEFAULT 0,
    flags_live INTEGER NOT NULL DEFAULT 1,
    orig_ops TEXT NOT NULL DEFAULT '',
    lift_ops TEXT NOT NULL DEFAULT '',
    UNIQUE(orig_norm_sha, lift_norm_sha)
);
CREATE INDEX IF NOT EXISTS idx_wp_norm ON window_pairs(orig_norm_sha, lift_norm_sha);
CREATE INDEX IF NOT EXISTS idx_wp_standalone ON window_pairs(proven_standalone, orig_norm_sha, lift_norm_sha);
CREATE INDEX IF NOT EXISTS idx_wp_standalone_cov ON window_pairs(proven_standalone, orig_norm_sha, lift_norm_sha, ends_ret, flags_live, source_key, ctx_radius);
CREATE INDEX IF NOT EXISTS idx_wp_shape ON window_pairs(orig_shape_sha, lift_shape_sha);
CREATE INDEX IF NOT EXISTS idx_wp_canon ON window_pairs(orig_canon_sha, lift_canon_sha);

CREATE TABLE IF NOT EXISTS smt_unproven (
    orig_norm_sha TEXT NOT NULL,
    lift_norm_sha TEXT NOT NULL,
    ends_ret INTEGER NOT NULL,
    flags_live INTEGER NOT NULL,
    reason TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY(orig_norm_sha, lift_norm_sha, ends_ret, flags_live)
);
CREATE INDEX IF NOT EXISTS idx_neg_cov ON smt_unproven(orig_norm_sha, lift_norm_sha, ends_ret, flags_live, reason);

CREATE TABLE IF NOT EXISTS block_pairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    orig_canon_sha TEXT NOT NULL,
    lift_canon_sha TEXT NOT NULL,
    orig_bag_sha TEXT NOT NULL,
    lift_bag_sha TEXT NOT NULL,
    term_kind TEXT NOT NULL,
    source_key TEXT NOT NULL,
    UNIQUE(orig_canon_sha, lift_canon_sha, term_kind)
);
CREATE INDEX IF NOT EXISTS idx_bp_canon ON block_pairs(orig_canon_sha, lift_canon_sha);
CREATE INDEX IF NOT EXISTS idx_bp_bag ON block_pairs(orig_bag_sha, lift_bag_sha);

CREATE VIRTUAL TABLE IF NOT EXISTS window_fts USING fts5(
    pair_id UNINDEXED,
    orig_ops,
    lift_ops,
    proven_standalone UNINDEXED,
    tokenize='trigram'
);
"""


@dataclass
class DbCache:
    """In-memory LRU cache in front of SQLite for hot-path window/negative/function lookups."""
    verified: OrderedDict[tuple[str, str, int, int], dict | None] = field(default_factory=OrderedDict)
    negative: OrderedDict[tuple[str, str, int, int], str | None] = field(default_factory=OrderedDict)
    funcs: OrderedDict[tuple[str, str], dict | None] = field(default_factory=OrderedDict)
    fuzzy: OrderedDict[tuple[str, str], list[dict]] = field(default_factory=OrderedDict)
    db_hits: int = 0
    mem_hits: int = 0
    neg_hits: int = 0
    fuzzy_hits: int = 0

    def reset_stats(self) -> None:
        self.db_hits = self.mem_hits = self.neg_hits = self.fuzzy_hits = 0

    def clear(self) -> None:
        self.verified.clear()
        self.negative.clear()
        self.funcs.clear()
        self.fuzzy.clear()
        self.reset_stats()

    @staticmethod
    def _lru_put(od: OrderedDict, key, val) -> None:
        od[key] = val
        od.move_to_end(key)
        while len(od) > _MAX_MEM_CACHE:
            od.popitem(last=False)


_CACHE_BY_DB: dict[str, DbCache] = {}


def cache_for(conn: sqlite3.Connection) -> DbCache:
    """Return the process-wide in-memory cache bound to this SQLite connection's DB path."""
    row = conn.execute("PRAGMA database_list").fetchone()
    path = row[2] if row else ":memory:"
    if not path:
        path = f"mem:{id(conn)}"
    c = _CACHE_BY_DB.get(path)
    if c is None:
        c = DbCache()
        _CACHE_BY_DB[path] = c
    return c


def ops_signature(lines: list[str]) -> str:
    """Compact space-separated opcode skeleton used for FTS5 trigram fuzzy indexing."""
    ops = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        ops.append(s.split(None, 1)[0].lower())
    return " ".join(ops)


def _migrate_schema(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(window_pairs)").fetchall()}
    if cols:
        if "orig_bag_sha" not in cols:
            conn.execute("DROP TABLE window_pairs")
        else:
            for col, ddl in (
                ("proven_standalone", "INTEGER NOT NULL DEFAULT 0"),
                ("ends_ret", "INTEGER NOT NULL DEFAULT 0"),
                ("flags_live", "INTEGER NOT NULL DEFAULT 1"),
                ("orig_ops", "TEXT NOT NULL DEFAULT ''"),
                ("lift_ops", "TEXT NOT NULL DEFAULT ''"),
            ):
                if col not in cols:
                    conn.execute(f"ALTER TABLE window_pairs ADD COLUMN {col} {ddl}")
    conn.executescript(SCHEMA_SQL)


def _preload_hot_cache(conn: sqlite3.Connection) -> None:
    """Preload small hot sets (`proven_standalone=1`, `smt_unproven`, `trusted_functions`) into O(1) dicts."""
    cache = cache_for(conn)
    for r in conn.execute(
        "SELECT orig_norm_sha, lift_norm_sha, ends_ret, flags_live, source_key, ctx_radius "
        "FROM window_pairs WHERE proven_standalone=1 LIMIT ?",
        (_MAX_MEM_CACHE // 2,),
    ):
        meta = {"kind": "smt_cached", "source_key": r["source_key"], "db_ctx": r["ctx_radius"]}
        cache._lru_put(cache.verified, (r["orig_norm_sha"], r["lift_norm_sha"], r["ends_ret"], r["flags_live"]), meta)
        if r["flags_live"]:
            cache._lru_put(cache.verified, (r["orig_norm_sha"], r["lift_norm_sha"], r["ends_ret"], 0), meta)
    for r in conn.execute(
        "SELECT orig_norm_sha, lift_norm_sha, ends_ret, flags_live, reason FROM smt_unproven LIMIT ?",
        (_MAX_MEM_CACHE // 2,),
    ):
        cache._lru_put(cache.negative, (r["orig_norm_sha"], r["lift_norm_sha"], r["ends_ret"], r["flags_live"]), r["reason"])
    for r in conn.execute(
        "SELECT orig_norm_sha, lift_norm_sha, key, verdict, source FROM trusted_functions WHERE orig_norm_sha!=''"
    ):
        cache._lru_put(
            cache.funcs,
            (r["orig_norm_sha"], r["lift_norm_sha"]),
            {"kind": "db_func_norm_exact", "key": r["key"], "verdict": r["verdict"], "source": r["source"]},
        )


def open_db(db_path: Path = DEFAULT_DB, preload: bool = True) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.execute("PRAGMA mmap_size = 268435456")
    conn.execute("PRAGMA cache_size = -65536")
    conn.execute("PRAGMA busy_timeout = 5000")
    _migrate_schema(conn)
    if preload:
        _preload_hot_cache(conn)
    return conn


def lookup_verified_window(
    conn: sqlite3.Connection,
    on_sha: str,
    cn_sha: str,
    ends_ret: bool,
    flags_live: bool,
    exclude_key: str = "",
) -> dict | None:
    """Look up ONLY independently Z3-proven (`proven_standalone = 1`) compatible windows."""
    cache = cache_for(conn)
    key = (on_sha, cn_sha, int(ends_ret), int(flags_live))
    if key in cache.verified:
        hit = cache.verified[key]
        cache.verified.move_to_end(key)
        if hit is not None:
            if exclude_key and hit["source_key"] == exclude_key:
                return None
            cache.mem_hits += 1
        return hit
    row = conn.execute(
        "SELECT source_key, ctx_radius, flags_live FROM window_pairs "
        "WHERE proven_standalone=1 AND orig_norm_sha=? AND lift_norm_sha=? "
        "AND ends_ret=? AND flags_live>=? LIMIT 1",
        (on_sha, cn_sha, int(ends_ret), int(flags_live)),
    ).fetchone()
    hit = {"kind": "smt_cached", "source_key": row["source_key"], "db_ctx": row["ctx_radius"]} if row else None
    cache._lru_put(cache.verified, key, hit)
    if hit is not None:
        if exclude_key and hit["source_key"] == exclude_key:
            return None
        cache.db_hits += 1
    return hit


def lookup_negative(
    conn: sqlite3.Connection,
    on_sha: str,
    cn_sha: str,
    ends_ret: bool,
    flags_live: bool,
) -> str | None:
    """Return cached failure reason if this exact window was already tried and not proven."""
    cache = cache_for(conn)
    key = (on_sha, cn_sha, int(ends_ret), int(flags_live))
    if key in cache.negative:
        reason = cache.negative[key]
        cache.negative.move_to_end(key)
        if reason is not None:
            cache.neg_hits += 1
        return reason
    row = conn.execute(
        "SELECT reason FROM smt_unproven "
        "WHERE orig_norm_sha=? AND lift_norm_sha=? AND ends_ret=? AND flags_live<=? LIMIT 1",
        (on_sha, cn_sha, int(ends_ret), int(flags_live)),
    ).fetchone()
    reason = row["reason"] if row else None
    cache._lru_put(cache.negative, key, reason)
    if reason is not None:
        cache.neg_hits += 1
    return reason


def store_negative(
    conn: sqlite3.Connection,
    on_sha: str,
    cn_sha: str,
    ends_ret: bool,
    flags_live: bool,
    reason: str,
) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO smt_unproven(orig_norm_sha, lift_norm_sha, ends_ret, flags_live, reason, updated_at) "
        "VALUES (?,?,?,?,?,?)",
        (on_sha, cn_sha, int(ends_ret), int(flags_live), reason, time.time()),
    )
    cache_for(conn)._lru_put(cache_for(conn).negative, (on_sha, cn_sha, int(ends_ret), int(flags_live)), reason)


def store_proven_window(
    conn: sqlite3.Connection,
    orig_norm: list[str],
    orig_shape: list[str],
    cand_norm: list[str],
    cand_shape: list[str],
    ctx_radius: int,
    ends_ret: bool,
    flags_live: bool,
    source_key: str = "smt_window_proven",
) -> None:
    """Persist an independently Z3-proven window, update FTS5 index, and prime memory cache."""
    on_sha = sha1_lines(orig_norm)
    cn_sha = sha1_lines(cand_norm)
    oc = canonicalize_shape(canonicalize_idioms(orig_norm))
    lc = canonicalize_shape(canonicalize_idioms(cand_norm))
    o_ops = ops_signature(orig_norm)
    c_ops = ops_signature(cand_norm)
    conn.execute(
        """INSERT INTO window_pairs(
               orig_norm_sha, lift_norm_sha, orig_shape_sha, lift_shape_sha,
               orig_canon_sha, lift_canon_sha, orig_bag_sha, lift_bag_sha,
               orig_len, lift_len, ctx_radius, source_key,
               proven_standalone, ends_ret, flags_live, orig_ops, lift_ops
           ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,1,?,?,?,?)
           ON CONFLICT(orig_norm_sha, lift_norm_sha) DO UPDATE SET
               proven_standalone=1,
               ends_ret=excluded.ends_ret,
               flags_live=MAX(window_pairs.flags_live, excluded.flags_live),
               orig_ops=excluded.orig_ops,
               lift_ops=excluded.lift_ops""",
        (
            on_sha, cn_sha, sha1_lines(orig_shape), sha1_lines(cand_shape),
            sha1_lines(oc), sha1_lines(lc), sha1_bag(oc), sha1_bag(lc),
            len(orig_norm), len(cand_norm), ctx_radius, source_key,
            int(ends_ret), int(flags_live), o_ops, c_ops,
        ),
    )
    row = conn.execute(
        "SELECT id FROM window_pairs WHERE orig_norm_sha=? AND lift_norm_sha=?",
        (on_sha, cn_sha),
    ).fetchone()
    if row:
        pid = row["id"]
        conn.execute("DELETE FROM window_fts WHERE pair_id=?", (pid,))
        conn.execute(
            "INSERT INTO window_fts(pair_id, orig_ops, lift_ops, proven_standalone) VALUES (?,?,?,1)",
            (pid, o_ops, c_ops),
        )
    conn.execute(
        "DELETE FROM smt_unproven WHERE orig_norm_sha=? AND lift_norm_sha=?",
        (on_sha, cn_sha),
    )
    conn.commit()
    cache = cache_for(conn)
    meta = {"kind": "smt_cached", "source_key": source_key, "db_ctx": ctx_radius}
    cache._lru_put(cache.verified, (on_sha, cn_sha, int(ends_ret), int(flags_live)), meta)
    if flags_live:
        cache._lru_put(cache.verified, (on_sha, cn_sha, int(ends_ret), 0), meta)
    for k in [k for k in cache.negative if k[0] == on_sha and k[1] == cn_sha]:
        cache.negative.pop(k, None)
    cache.fuzzy.clear()


def find_fuzzy_candidates(
    conn: sqlite3.Connection,
    orig_ops: str,
    lift_ops: str,
    limit: int = 8,
) -> list[dict]:
    """Fast FTS5 trigram candidate search over opcode skeletons (HINT ONLY — never proves equiv!)."""
    cache = cache_for(conn)
    key = (orig_ops, lift_ops)
    if key in cache.fuzzy:
        cache.fuzzy.move_to_end(key)
        cache.fuzzy_hits += 1
        return cache.fuzzy[key]
    q_tok = orig_ops.strip()
    if len(q_tok) < 3:
        return []
    # Build safe quoted trigram phrase from leading/middle opcodes (FTS5 trigram handles substrings).
    words = q_tok.split()
    snippet = " ".join(words[:4])
    if len(snippet) < 3:
        return []
    q_expr = '"' + snippet.replace('"', "") + '"'
    try:
        rows = conn.execute(
            "SELECT f.pair_id, f.orig_ops, f.lift_ops, f.proven_standalone, "
            "       w.source_key, w.orig_len, w.lift_len "
            "FROM ("
            "    SELECT pair_id, orig_ops, lift_ops, proven_standalone "
            "    FROM window_fts WHERE window_fts MATCH ? "
            "    ORDER BY proven_standalone DESC, bm25(window_fts) LIMIT ?"
            ") f JOIN window_pairs w ON w.id = f.pair_id",
            (q_expr, limit * 2),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    q_set_o = set(words)
    q_set_c = set(lift_ops.split())
    scored: list[dict] = []
    for r in rows:
        ro = set(r["orig_ops"].split())
        rc = set(r["lift_ops"].split())
        jo = len(q_set_o & ro) / max(len(q_set_o | ro), 1)
        jc = len(q_set_c & rc) / max(len(q_set_c | rc), 1)
        score = round(0.5 * (jo + jc), 3)
        if score >= 0.35:
            scored.append({
                "pair_id": r["pair_id"],
                "score": score,
                "proven_standalone": bool(r["proven_standalone"]),
                "source_key": r["source_key"],
            })
    scored.sort(key=lambda x: (x["proven_standalone"], x["score"]), reverse=True)
    out = scored[:limit]
    cache._lru_put(cache.fuzzy, key, out)
    if out:
        cache.fuzzy_hits += 1
    return out


def rebuild_fts_index(conn: sqlite3.Connection) -> int:
    """Populate `window_fts` for every row in `window_pairs` that has opcode signatures."""
    conn.execute("DELETE FROM window_fts")
    rows = conn.execute(
        "SELECT id, orig_ops, lift_ops, proven_standalone FROM window_pairs WHERE orig_ops != ''"
    ).fetchall()
    conn.executemany(
        "INSERT INTO window_fts(pair_id, orig_ops, lift_ops, proven_standalone) VALUES (?,?,?,?)",
        [(r["id"], r["orig_ops"], r["lift_ops"], r["proven_standalone"]) for r in rows],
    )
    conn.execute("INSERT INTO window_fts(window_fts) VALUES('optimize')")
    conn.execute("ANALYZE")
    conn.execute("PRAGMA optimize")
    conn.commit()
    cache_for(conn).fuzzy.clear()
    return len(rows)


def _listing_paths(repo: str, func_key: str, variant: int) -> tuple[Path, Path]:
    stem = func_key.replace("::", "__")
    orig = MATCH_CHECK_DIR / repo / f"{stem}.original.txt"
    suffix = "" if not variant else str(variant)
    lift = MATCH_CHECK_DIR / repo / f"{stem}.lifted{suffix}.txt"
    return orig, lift


def _extract_windows(
    orig_norm: list[str],
    orig_shape: list[str],
    lift_norm: list[str],
    lift_shape: list[str],
    source_key: str,
) -> list[tuple]:
    sm = difflib.SequenceMatcher(None, orig_shape, lift_shape, autojunk=False)
    rows: list[tuple] = []
    seen: set[tuple[str, str]] = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        for r in CONTEXT_RADII:
            a1, a2 = max(0, i1 - r), min(len(orig_norm), i2 + r)
            b1, b2 = max(0, j1 - r), min(len(lift_norm), j2 + r)
            if (a2 - a1) > MAX_WINDOW_LINES or (b2 - b1) > MAX_WINDOW_LINES:
                continue
            on_s, ln_s = orig_norm[a1:a2], lift_norm[b1:b2]
            os_s, ls_s = orig_shape[a1:a2], lift_shape[b1:b2]
            on_sha, ln_sha = sha1_lines(on_s), sha1_lines(ln_s)
            if (on_sha, ln_sha) in seen:
                continue
            seen.add((on_sha, ln_sha))
            oc = canonicalize_shape(canonicalize_idioms(on_s))
            lc = canonicalize_shape(canonicalize_idioms(ln_s))
            rows.append((
                on_sha, ln_sha, sha1_lines(os_s), sha1_lines(ls_s),
                sha1_lines(oc), sha1_lines(lc), sha1_bag(oc), sha1_bag(lc),
                len(on_s), len(ln_s), r, source_key,
                0, 0, 1, ops_signature(on_s), ops_signature(ln_s),
            ))
    return rows


def populate_from_existing(db_path: Path = DEFAULT_DB) -> dict:
    t0 = time.perf_counter()
    conn = open_db(db_path)
    now = time.time()
    func_rows: list[tuple] = []
    win_rows: list[tuple] = []
    block_rows: list[tuple] = []
    missing_listings = 0

    def _ingest(repo: str, func: str, verdict: str, variant: int, source: str) -> None:
        nonlocal missing_listings
        op, lp = _listing_paths(repo, func, variant)
        key = f"{repo}/{func}@v{variant}"
        if not op.is_file() or not lp.is_file():
            missing_listings += 1
            func_rows.append((key, repo, func, verdict, variant, 0, 0, "", "", "", "", source, now))
            return
        orig_txt = op.read_text(encoding="utf-8", errors="replace")
        lift_txt = lp.read_text(encoding="utf-8", errors="replace")
        on, os_, _ = parse_listing(orig_txt)
        ln, ls_, _ = parse_listing(lift_txt)
        func_rows.append((
            key, repo, func, verdict, variant, len(on), len(ln),
            sha1_lines(on), sha1_lines(ln), sha1_lines(os_), sha1_lines(ls_),
            source, now,
        ))
        if on != ln:
            win_rows.extend(_extract_windows(on, os_, ln, ls_, key))
            ob = split_blocks(orig_txt)
            lb = split_blocks(lift_txt)
            if len(ob) == len(lb):
                for a, b in zip(ob, lb):
                    if a.canon_sha != b.canon_sha and a.term_kind == b.term_kind and a.calls == b.calls:
                        block_rows.append((a.canon_sha, b.canon_sha, a.bag_sha, b.bag_sha, a.term_kind, key))

    if IDENTICAL_JSON.is_file():
        for repo, funcs in json.loads(IDENTICAL_JSON.read_text(encoding="utf-8")).items():
            for func in funcs:
                _ingest(repo, func, "identical", 0, "identical_functions.json")

    if PROVEN_JSON.is_file():
        for repo, funcs in json.loads(PROVEN_JSON.read_text(encoding="utf-8")).items():
            for func, meta in funcs.items():
                variant = int(meta[1]) if isinstance(meta, list) and len(meta) >= 2 else 0
                _ingest(repo, func, "proven_equiv", variant, "proven_pairs.json")

    if REPO_COMPARE_DIR.is_dir():
        for mig in REPO_COMPARE_DIR.glob("*/c_cpp_migration.json"):
            repo = mig.parent.name
            for func, info in json.loads(mig.read_text(encoding="utf-8")).items():
                if info.get("source_to_c_assembly_equivalent") and info.get("c_to_cpp_assembly_equivalent"):
                    _ingest(repo, func, "c_cpp_proven_equiv", 0, str(mig.relative_to(ROOT)))

    conn.executemany(
        """INSERT OR REPLACE INTO trusted_functions(
               key, repo, func, verdict, variant, orig_lines, lift_lines,
               orig_norm_sha, lift_norm_sha, orig_shape_sha, lift_shape_sha, source, updated_at
           ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        func_rows,
    )
    conn.executemany(
        """INSERT OR IGNORE INTO window_pairs(
               orig_norm_sha, lift_norm_sha, orig_shape_sha, lift_shape_sha,
               orig_canon_sha, lift_canon_sha, orig_bag_sha, lift_bag_sha,
               orig_len, lift_len, ctx_radius, source_key,
               proven_standalone, ends_ret, flags_live, orig_ops, lift_ops
           ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        win_rows,
    )
    conn.executemany(
        """INSERT OR IGNORE INTO block_pairs(
               orig_canon_sha, lift_canon_sha, orig_bag_sha, lift_bag_sha, term_kind, source_key
           ) VALUES (?,?,?,?,?,?)""",
        block_rows,
    )
    conn.commit()
    fts_rows = rebuild_fts_index(conn)
    cache_for(conn).clear()
    stats = get_stats(conn)
    stats["missing_listings"] = missing_listings
    stats["fts_indexed"] = fts_rows
    stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    conn.close()
    return stats


def get_stats(conn: sqlite3.Connection) -> dict:
    total_funcs = conn.execute("SELECT COUNT(*) FROM trusted_functions").fetchone()[0]
    with_asm = conn.execute("SELECT COUNT(*) FROM trusted_functions WHERE orig_lines > 0").fetchone()[0]
    by_verdict = {
        r[0]: r[1]
        for r in conn.execute("SELECT verdict, COUNT(*) FROM trusted_functions GROUP BY verdict").fetchall()
    }
    total_windows = conn.execute("SELECT COUNT(*) FROM window_pairs").fetchone()[0]
    proven_standalone = conn.execute(
        "SELECT COUNT(*) FROM window_pairs WHERE proven_standalone=1"
    ).fetchone()[0]
    neg_count = conn.execute("SELECT COUNT(*) FROM smt_unproven").fetchone()[0]
    fts_count = conn.execute("SELECT COUNT(*) FROM window_fts").fetchone()[0]
    total_blocks = conn.execute("SELECT COUNT(*) FROM block_pairs").fetchone()[0]
    return {
        "trusted_functions": total_funcs,
        "functions_with_asm": with_asm,
        "by_verdict": by_verdict,
        "window_pairs": total_windows,
        "proven_standalone_windows": proven_standalone,
        "smt_negative_cached": neg_count,
        "fts_indexed": fts_count,
        "block_pairs": total_blocks,
    }
