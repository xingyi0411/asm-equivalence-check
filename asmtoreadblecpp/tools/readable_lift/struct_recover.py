#!/usr/bin/env python3
"""struct_recover.py -- Cross-function struct layout recovery backed by bench.db.

Mines `read_field<T>(alias, off)` / `write_field<T>(alias, off)` across functions
of a repo using permanent `a1` alias analysis, persists evidence into `field_evidence`,
clusters non-conflicting multi-field layouts into `types` + `type_fields` in bench.db,
and emits `<repo>_recovered_types.hpp` with `static_assert(offsetof(...))`. Zero AI / Zero API.
"""
from __future__ import annotations

import collections
import re
import sqlite3

FIELD_RE = re.compile(r"\b(read_field|write_field)<(uint(?:8|16|32|64)_t)>\(([A-Za-z0-9_]+),\s*(0x[0-9a-fA-F]+|\d+)")
_DECL_START_RE = re.compile(r"^    (?:\[\[maybe_unused\]\]\s+)?(?:uint(?:8|16|32|64)_t|int(?:8|16|32|64)_t|bool|XmmReg|alignas\(|auto\*\s+_?self\b)")
_CTRL_STOP_RE = re.compile(r"^(?:if\b|while\b|for\b|do\b|switch\b|return\b|\{|\}|case\b|default:)")
_SIMPLE_COPY_RE = re.compile(r"^    (v_[a-z0-9]+)\s*=\s*(a1|v_[a-z0-9]+);\s*$")
_WRITE_RE = re.compile(r"\b(v_[a-z0-9]+)\s*=(?!=)")
_SET_ZERO_RE = re.compile(r"\bset_zero\(([^)]*)\)")
_TIE_RE = re.compile(r"\bstd::tie\(([^)]*)\)")
_ADDR_V_RE = re.compile(r"&\s*(v_[a-z0-9]+)\b")
TYPE_BYTES = {"uint8_t": 1, "uint16_t": 2, "uint32_t": 4, "uint64_t": 8}


def _parse_int(s: str) -> int:
    return int(s, 16) if s.lower().startswith("0x") else int(s)


def _camel_struct_name(repo: str, group_hint: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", "_", group_hint).strip("_")
    return f"{repo.capitalize()}_{clean or 'Struct'}"


def symbol_struct_prefix(repo: str, sym: str) -> str:
    """Group functions by C++ class owner (before `::`) or C API prefix (e.g. `enet_packet`)."""
    if "::" in sym:
        owner = sym.rsplit("::", 1)[0].strip()
        owner = re.sub(r"^(?:std|detail|anonymous namespace)::", "", owner).strip(": ")
        if owner:
            return re.sub(r"[^A-Za-z0-9_]+", "_", owner).strip("_") or repo
    parts = sym.split("_")
    prefix = "_".join(parts[:2]) if len(parts) >= 2 and parts[0].lower() == repo.lower() else parts[0]
    return prefix if len(prefix) >= 2 else repo


def _split_fn_sections(code: str) -> tuple[str, list[str], list[str]]:
    lines = code.splitlines()
    sig_idx = -1
    for i, ln in enumerate(lines):
        if ln.startswith("inline ") and "(" in ln and ln.rstrip().endswith("{"):
            sig_idx = i
            break
    if sig_idx < 0:
        return "", [], []
    end_idx = len(lines)
    for i in range(len(lines) - 1, sig_idx, -1):
        if lines[i].strip() == "}":
            end_idx = i
            break
    body = lines[sig_idx + 1 : end_idx]
    decls: list[str] = []
    k = 0
    while k < len(body):
        ln = body[k]
        if not ln.strip():
            k += 1
            continue
        if _DECL_START_RE.match(ln) or (decls and ln.startswith("        ") and not ln.strip().startswith(("if", "for", "while", "return", "switch"))):
            decls.append(ln)
            k += 1
            continue
        break
    return lines[sig_idx], decls, body[k:]


def _count_v_writes(exec_lines: list[str]) -> collections.Counter[str]:
    writes: collections.Counter[str] = collections.Counter()
    for ln in exec_lines:
        s = ln.lstrip()
        if s.startswith("//"):
            continue
        for v in _WRITE_RE.findall(ln):
            writes[v] += 1
        for m in _SET_ZERO_RE.finditer(ln):
            for v in re.findall(r"\bv_[a-z0-9]+\b", m.group(1)):
                writes[v] += 2
        for m in _TIE_RE.finditer(ln):
            for v in re.findall(r"\bv_[a-z0-9]+\b", m.group(1)):
                writes[v] += 2
        for v in _ADDR_V_RE.findall(ln):
            writes[v] += 2
    return writes


def find_permanent_a1_aliases(code: str) -> set[str]:
    """Return `a1` and any register variable permanently holding `a1` throughout the function."""
    sig_line, decl_lines, exec_lines = _split_fn_sections(code)
    if not sig_line or not re.search(r"\buint64_t\s+a1\b", sig_line):
        return set()
    decls_txt = "\n".join(decl_lines)
    writes = _count_v_writes(exec_lines)
    aliases: set[str] = {"a1"}
    cur_eq: set[str] = {"a1"}
    if re.search(r"\bv_rcx\s*=\s*a1\b", decls_txt):
        cur_eq.add("v_rcx")
        if writes["v_rcx"] == 0:
            aliases.add("v_rcx")

    prior_lines: list[str] = []
    i = 0
    while i < len(exec_lines):
        ln = exec_lines[i]
        s = ln.strip()
        if not s or s.startswith("//"):
            i += 1
            continue
        # Skip over outlined lambda definitions (`auto block_fn_bN = ... { ... };`), recording their refs.
        if re.match(r"^    auto\s+block_fn_b\d+\s*=", ln):
            depth = ln.count("{") - ln.count("}")
            prior_lines.append(ln)
            i += 1
            while i < len(exec_lines):
                prior_lines.append(exec_lines[i])
                depth += exec_lines[i].count("{") - exec_lines[i].count("}")
                i += 1
                if depth <= 0:
                    break
            continue
        if _CTRL_STOP_RE.match(s):
            break
        mc = _SIMPLE_COPY_RE.match(ln)
        if mc:
            dst, src = mc.group(1), mc.group(2)
            if (
                src in cur_eq
                and writes[dst] == 1
                and re.search(rf"\b{re.escape(dst)}\s*=\s*0\b", decls_txt)
                and not re.search(rf"\b{re.escape(dst)}\b", "\n".join(prior_lines))
            ):
                aliases.add(dst)
                cur_eq.add(dst)
            else:
                cur_eq.discard(dst)
            prior_lines.append(ln)
            i += 1
            continue
        for v in _WRITE_RE.findall(ln):
            cur_eq.discard(v)
        for m in _SET_ZERO_RE.finditer(ln):
            for v in re.findall(r"\bv_[a-z0-9]+\b", m.group(1)):
                cur_eq.discard(v)
        for m in _TIE_RE.finditer(ln):
            for v in re.findall(r"\bv_[a-z0-9]+\b", m.group(1)):
                cur_eq.discard(v)
        prior_lines.append(ln)
        i += 1
    return aliases


def _prefixes_compatible(ca: dict[int, dict[str, int]], cb: dict[int, dict[str, int]]) -> bool:
    shared = set(ca) & set(cb)
    if not shared:
        return True
    agree = 0
    for off in shared:
        ta = max(ca[off].items(), key=lambda kv: (kv[1], TYPE_BYTES[kv[0]]))[0]
        tb = max(cb[off].items(), key=lambda kv: (kv[1], TYPE_BYTES[kv[0]]))[0]
        if ta == tb:
            agree += 1
    return (agree / len(shared)) >= 0.8


def build_prefix_alias_map(
    repo: str,
    fn_sources: list[tuple[str, str, str]],
    raw_clusters: dict[str, dict[int, dict[str, int]]],
    prefix_counts: collections.Counter[str],
) -> dict[str, str]:
    """Unify prefixes linked by `caller(a1_alias, ...)` forwarding edges with compatible offsets."""
    sym_to_prefix: dict[str, str] = {}
    for _rva, sym, _code in fn_sources:
        sc = re.sub(r"[^A-Za-z0-9_]+", "_", sym).strip("_")
        p = symbol_struct_prefix(repo, sym)
        sym_to_prefix[sym] = p
        sym_to_prefix[sc] = p

    call_re = re.compile(r"\b(?:tu_[A-Za-z0-9_]+::)?([A-Za-z0-9_]+)\(\s*(a1|v_[a-z0-9]+)\b")
    edge_hits: collections.Counter[tuple[str, str]] = collections.Counter()
    for _rva, sym, code in fn_sources:
        p_caller = symbol_struct_prefix(repo, sym)
        aliases = find_permanent_a1_aliases(code)
        if not aliases:
            continue
        for ln in code.splitlines():
            s = ln.lstrip()
            if s.startswith(("//", "inline ")):
                continue
            for m in call_re.finditer(ln):
                callee, arg1 = m.group(1), m.group(2)
                if arg1 not in aliases or callee not in sym_to_prefix:
                    continue
                p_callee = sym_to_prefix[callee]
                if p_callee != p_caller:
                    edge_hits[(p_caller, p_callee)] += 1

    parent: dict[str, str] = {p: p for p in raw_clusters}
    def _find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _weight(p: str) -> tuple[int, int]:
        hits = sum(sum(d.values()) for d in raw_clusters.get(p, {}).values())
        return (hits, prefix_counts[p])

    merged_clusters: dict[str, dict[int, dict[str, int]]] = {
        p: {off: dict(tm) for off, tm in om.items()} for p, om in raw_clusters.items()
    }
    for (p1, p2), _cnt in edge_hits.most_common():
        if p1 not in merged_clusters or p2 not in merged_clusters:
            continue
        r1, r2 = _find(p1), _find(p2)
        if r1 == r2:
            continue
        if not _prefixes_compatible(merged_clusters[r1], merged_clusters[r2]):
            continue
        # Merge smaller prefix into larger canonical prefix.
        canon, other = (r1, r2) if _weight(r1) >= _weight(r2) else (r2, r1)
        parent[other] = canon
        for off, tm in merged_clusters[other].items():
            dst = merged_clusters[canon].setdefault(off, {})
            for ty, c in tm.items():
                dst[ty] = dst.get(ty, 0) + c

    return {p: _find(p) for p in set(raw_clusters) | set(prefix_counts)}


def recover_repo_structs(
    conn: sqlite3.Connection,
    repo: str,
    fn_sources: list[tuple[str, str, str]],
    class_hints: dict[str, str] | None = None,
) -> tuple[str, dict[str, dict[int, tuple[str, str, str]]], int, dict[str, str]]:
    """Mine field accesses from `(rva, gt_symbol, lifted_cpp)` tuples with call-graph prefix unification.

    Returns (header_cpp, {canon_prefix: {offset: (type_name, field_name, c_type)}}, struct_count, prefix_alias_map).
    """
    rvas = [r[0] for r in fn_sources]
    if rvas:
        conn.executemany("DELETE FROM field_evidence WHERE rva=?", [(rv,) for rv in rvas])

    raw_clusters: dict[str, dict[int, dict[str, int]]] = {}
    prefix_counts: collections.Counter[str] = collections.Counter()
    per_fn_hits: list[tuple[str, str, int, int, str, str, str]] = []
    for rva, sym, code in fn_sources:
        prefix = symbol_struct_prefix(repo, sym)
        prefix_counts[prefix] += 1
        a1_aliases = find_permanent_a1_aliases(code)
        if not a1_aliases:
            continue
        for m in FIELD_RE.finditer(code):
            kind, ty, arg, off_s = m.group(1), m.group(2), m.group(3), m.group(4)
            if arg not in a1_aliases:
                continue
            off = _parse_int(off_s)
            if off > 0x4000:
                continue
            w = TYPE_BYTES[ty]
            per_fn_hits.append((rva, prefix, off, w, kind, arg, ty))
            raw_clusters.setdefault(prefix, {}).setdefault(off, {})[ty] = (
                raw_clusters.get(prefix, {}).get(off, {}).get(ty, 0) + 1
            )

    prefix_alias = build_prefix_alias_map(repo, fn_sources, raw_clusters, prefix_counts)
    clusters: dict[str, dict[int, dict[str, int]]] = {}
    ev_rows: list[tuple] = []
    for rva, prefix, off, w, kind, arg, ty in per_fn_hits:
        canon = prefix_alias.get(prefix, prefix)
        tname = _camel_struct_name(repo, canon)
        ev_rows.append((rva, tname, off, w, kind, arg, "readable_lift"))
        clusters.setdefault(canon, {}).setdefault(off, {})[ty] = (
            clusters.get(canon, {}).get(off, {}).get(ty, 0) + 1
        )

    if ev_rows:
        conn.executemany(
            "INSERT INTO field_evidence(rva, type_name, offset, width, access_kind, expr_note, source) "
            "VALUES(?,?,?,?,?,?,?)",
            ev_rows,
        )

    hdr_lines = [
        f"// Auto-generated deterministically by readable_lift/struct_recover.py (ZERO LLM calls!)",
        f"// Recovered cross-function struct layouts for repo `{repo}` from bench.db field_evidence.",
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        f"namespace ssere::repo_{repo}::types {{",
        "",
    ]
    recovered_map: dict[str, dict[int, tuple[str, str, str]]] = {}
    struct_count = 0

    for prefix in sorted(clusters):
        off_map = clusters[prefix]
        picked: list[tuple[int, str, int]] = []
        for off in sorted(off_map):
            ty, cnt = max(off_map[off].items(), key=lambda kv: (kv[1], TYPE_BYTES[kv[0]]))
            picked.append((off, ty, cnt))
        non_overlap: list[tuple[int, str, int]] = []
        cur_end = 0
        for off, ty, cnt in picked:
            if off >= cur_end:
                non_overlap.append((off, ty, cnt))
                cur_end = off + TYPE_BYTES[ty]
        if len(non_overlap) < 2:
            continue
        tname = _camel_struct_name(repo, prefix)
        size_bytes = cur_end
        is_cls = bool(class_hints and any(prefix.lower() == k.lower() or k.lower() in prefix.lower() for k in class_hints))
        kw = "class" if is_cls else "struct"
        conn.execute(
            "INSERT INTO types(name, kind, size_bytes, sizeof_verified, status) VALUES(?, ?, ?, 0, 'RECOVERED') "
            "ON CONFLICT(name) DO UPDATE SET size_bytes=excluded.size_bytes, kind=excluded.kind",
            (tname, kw, size_bytes),
        )
        tid = conn.execute("SELECT type_id FROM types WHERE name=?", (tname,)).fetchone()[0]
        conn.execute("DELETE FROM type_fields WHERE type_id=?", (tid,))

        need_pack = any(off % TYPE_BYTES[ty] != 0 for off, ty, _cnt in non_overlap)
        if need_pack:
            hdr_lines.append("#pragma pack(push, 1)")
        hdr_lines.append(f"{kw} {tname} {{" + (" public:" if is_cls else ""))
        fmap: dict[int, tuple[str, str, str]] = {}
        cur = 0
        for off, ty, cnt in non_overlap:
            if off > cur:
                hdr_lines.append(f"    uint8_t pad_{cur:x}[0x{off - cur:x}];")
                cur = off
            fname = f"field_{off:x}"
            hdr_lines.append(f"    {ty} {fname}; // evidence_hits={cnt}")
            fmap[off] = (tname, fname, ty)
            conn.execute(
                "INSERT INTO type_fields(type_id, offset, size, field_type, field_name, confidence) VALUES(?,?,?,?,?,?)",
                (tid, off, TYPE_BYTES[ty], ty, fname, min(1.0, cnt / 5.0)),
            )
            cur += TYPE_BYTES[ty]
        hdr_lines.append("};")
        if need_pack:
            hdr_lines.append("#pragma pack(pop)")
        for off, _ty, _cnt in non_overlap:
            _tn, fn, _ct = fmap[off]
            hdr_lines.append(f'static_assert(offsetof({tname}, {fn}) == 0x{off:x}, "{tname}.{fn}");')
        hdr_lines.append("")
        recovered_map[prefix] = fmap
        struct_count += 1

    hdr_lines.append(f"}} // namespace ssere::repo_{repo}::types")
    hdr_lines.append("")
    conn.commit()
    return "\n".join(hdr_lines), recovered_map, struct_count, prefix_alias
