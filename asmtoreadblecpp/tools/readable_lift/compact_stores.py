#!/usr/bin/env python3
"""compact_stores.py -- Field-offset normalization and constant store-run table/zero folding.
Split out of compact_post.py. Zero AI / Zero API.
"""
from __future__ import annotations

import re

_NUM = r"(?:0x[0-9a-fA-F]+|\d+)"
_ADD_BASE_RE = re.compile(rf"\b(read_field|write_field)<(uint(?:8|16|32|64)_t)>\((\w+) \+ ({_NUM}), ({_NUM})(?=[,)])")
_ADD_ZERO_RE = re.compile(rf"\bwrite_field_zero\((\w+) \+ ({_NUM}), ({_NUM}),")
_ADD_NEST_RE = re.compile(rf"\b(read_field|write_field)<(uint(?:8|16|32|64)_t)>\((read_field<uint64_t>\(\w+, {_NUM}\)) \+ ({_NUM}), 0(?=[,)])")
_WF_RE = re.compile(rf"^(\s*)write_field<uint(8|16|32|64)_t>\((\w+), ({_NUM}), ({_NUM})(?:U|UL|ULL|LL)?\);$")
_WZ_RE = re.compile(rf"^(\s*)write_field_zero\((\w+), ({_NUM}), (\d+)\);$")


def _pi(s: str) -> int:
    return int(s, 16) if s.lower().startswith("0x") else int(s)


def normalize_field_calls(text: str) -> str:
    """`write_field<T>(b + K, o, v)` -> `write_field<T>(b, K+o, v)` (also zero fills / nested loads)."""
    text = _ADD_BASE_RE.sub(lambda m: f"{m.group(1)}<{m.group(2)}>({m.group(3)}, 0x{_pi(m.group(4)) + _pi(m.group(5)):x}", text)
    text = _ADD_ZERO_RE.sub(lambda m: f"write_field_zero({m.group(1)}, 0x{_pi(m.group(2)) + _pi(m.group(3)):x},", text)
    return _ADD_NEST_RE.sub(lambda m: f"{m.group(1)}<{m.group(2)}>({m.group(3)}, {m.group(4)}", text)


def _fmt_val(v: int) -> str:
    return str(v) if v < 100000 else f"0x{v:x}"


def _parse_store(ln: str) -> tuple[str, str, int, int, int] | None:
    if (m := _WF_RE.match(ln)):
        sz = int(m.group(2)) // 8
        return m.group(1), m.group(3), _pi(m.group(4)), sz, _pi(m.group(5)) & ((1 << (sz * 8)) - 1)
    if (m := _WZ_RE.match(ln)):
        return m.group(1), m.group(2), _pi(m.group(3)), int(m.group(4)), 0
    return None


def _emit_group(ind: str, base: str, stmts: list[tuple[str, int, int, int, str]]) -> list[str] | None:
    """Emit zero-fills / constexpr tables for one overlap-merged group; None if not smaller."""
    lo, hi = min(s[1] for s in stmts), max(s[1] + s[2] for s in stmts)
    data = {}
    for _b, off, sz, val, _ln in stmts:  # original order: later writes win
        for k in range(sz):
            data[off + k] = 0 if sz > 8 else (val >> (8 * k)) & 0xFF
    raw = [data[a] for a in range(lo, hi)]
    segs: list[tuple[int, int, bool]] = []
    i = 0
    while i < len(raw):
        if raw[i] == 0:
            j = i
            while j < len(raw) and raw[j] == 0: j += 1
            if j - i >= 16 or (i == 0 and j == len(raw)):
                segs.append((i, j, True)); i = j; continue
        j = i
        while j < len(raw):
            if raw[j] == 0:
                k = j
                while k < len(raw) and raw[k] == 0: k += 1
                if k - j >= 16: break
                j = k
            else:
                j += 1
        segs.append((i, j, False)); i = j
    out: list[str] = []
    for s, e, is_zero in segs:
        a = lo + s
        if is_zero:
            out.append(f"{ind}write_field_zero({base}, 0x{a:x}, {e - s});"); continue
        chunk = raw[s:e]
        if a % 4 == 0 and len(chunk) % 4 == 0:
            ety, vals = "uint32_t", [int.from_bytes(bytes(chunk[k:k + 4]), "little") for k in range(0, len(chunk), 4)]
        else:
            ety, vals = "uint8_t", list(chunk)
        nm = f"k_init_{a:x}"
        txt = [_fmt_val(v) for v in vals]
        if len(txt) <= 6:
            out.append(f"{ind}static constexpr {ety} {nm}[] = {{{', '.join(txt)}}};")
        else:
            out.append(f"{ind}static constexpr {ety} {nm}[] = {{")
            out += [f"{ind}    {', '.join(txt[k:k + 8])}," for k in range(0, len(txt), 8)]
            out.append(f"{ind}}};")
        out.append(f"{ind}write_table({base}, 0x{a:x}, {nm});")
    return out if len(out) < len(stmts) else None


def fold_constant_store_runs(lines: list[str], rules: set[str]) -> list[str]:
    """Fold consecutive constant stores on one base into `write_field_zero` / `write_table`."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        p = _parse_store(lines[i])
        if p is None:
            out.append(lines[i]); i += 1; continue
        ind, base = p[0], p[1]
        run = []
        j = i
        while j < len(lines):
            q = _parse_store(lines[j])
            if q is None or q[0] != ind or q[1] != base: break
            run.append((q[1], q[2], q[3], q[4], lines[j])); j += 1
        if len(run) < 2:
            out.append(lines[i]); i += 1; continue
        groups: list[list] = []
        for st in sorted(run, key=lambda s: s[1]):
            if groups and st[1] <= max(x[1] + x[2] for x in groups[-1]):
                groups[-1].append(st)
            else:
                groups.append([st])
        for g in groups:
            g_in_order = [s for s in run if s in g]
            em = _emit_group(ind, base, g_in_order) if len(g) >= 2 else None
            if em is not None:
                rules.add("MEM-03_CONSTANT_STORE_RUN_TABLE"); out.extend(em)
            else:
                out.extend(s[4] for s in g_in_order)
        i = j
    return out
