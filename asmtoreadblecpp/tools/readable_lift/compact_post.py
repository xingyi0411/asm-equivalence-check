#!/usr/bin/env python3
"""compact_post.py -- Post-typing readability compaction passes.
Merges v_* / frame_slot<T> decls, zero assigns -> set_zero(...), chained assigns,
inlines single-use temp/call_b vars, collapses single-line ifs. Zero AI / Zero API.
"""
from __future__ import annotations

import collections
import re

_DECL_RE = re.compile(r"^    uint64_t (v_[a-z0-9]+) = (.+?);( \(void\)\1;)?$")
_LOCAL_RE = re.compile(r"^    (uint(?:8|16|32|64)_t)& (local_[0-9a-f]+) = \*reinterpret_cast<\1\*>\(_locals \+ (0x[0-9a-f]+)\); \(void\)\2;$")
_ZERO_ASSIGN_RE = re.compile(r"^(\s*)((?:v_[a-z0-9]+|local_[0-9a-f]+)) = 0;$")
_ASSIGN_RE = re.compile(r"^(\s*)(\w+) = (.+);$")
_TMP_DECL_RE = re.compile(r"^(\s*)const uint64_t ((?:tmp|val)_b\d+_\d+) = (.+);$")
_CALL_DECL_RE = re.compile(r"^(\s*)uint64_t (call_b\d+_\d+) = (.+);$")
_STMT_START = ("}", "do ", "while", "for ", "else", "switch", "case ", "default", "{", "break", "continue")
_NO_INLINE_IF_START = ("if ", "for ", "while ", "do ", "switch ", "const ", "uint", "int ", "bool ", "auto ", "static ", "XmmReg ")


def _close_idx(s: str, i: int) -> int:
    d = 0
    for k in range(i, len(s)):
        if s[k] == "(": d += 1
        elif s[k] == ")":
            d -= 1
            if d == 0: return k
    return -1


def drop_redundant_casts(text: str) -> str:
    """Remove `static_cast<T>(read_field<T>(..))`, nested casts, and masked-literal shifts."""
    for ty in ("uint8_t", "uint16_t", "uint32_t", "uint64_t"):
        pre, pos = f"static_cast<{ty}>(read_field<{ty}>(", 0
        while (p := text.find(pre, pos)) >= 0:
            c1, c2 = _close_idx(text, p + len(f"static_cast<{ty}>")), _close_idx(text, p + len(pre) - 1)
            if c1 == c2 + 1: text = text[:p] + text[p + len(f"static_cast<{ty}>("):c1] + text[c1 + 1:]
            else: pos = p + 1
    for ty in ("uint8_t", "uint16_t", "uint32_t"):
        pre, pos = f"static_cast<{ty}>(static_cast<uint64_t>(", 0
        while (p := text.find(pre, pos)) >= 0:
            c1, c2 = _close_idx(text, p + len(f"static_cast<{ty}>")), _close_idx(text, p + len(pre) - 1)
            if c1 == c2 + 1: text = text[:p] + f"static_cast<{ty}>(" + text[p + len(pre):c2] + ")" + text[c1 + 1:]
            else: pos = p + 1
    for ty in ("uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t"):
        for inner in (f"static_cast<{ty}>(", "to_u64("):
            pre, pos = f"static_cast<{ty}>({inner}", 0
            while (p := text.find(pre, pos)) >= 0:
                c1, c2 = _close_idx(text, p + len(f"static_cast<{ty}>")), _close_idx(text, p + len(pre) - 1)
                x = text[p + len(pre):c2]
                if c1 == c2 + 1 and not x.startswith(("&", "g_", '"', 'L"')):
                    text = text[:p] + f"static_cast<{ty}>(" + x + ")" + text[c1 + 1:]
                else: pos = p + 1
    text = re.sub(r"= to_u64\((static_cast<uint(?:8|16|32)_t>\([^;]+\))\);", r"= \1;", text)
    text = re.sub(r"\(static_cast<unsigned>\((\d+)\) & (31|63)U\)", lambda m: str(int(m.group(1)) & int(m.group(2))), text)
    return re.sub(r"to_u64\(to_u64\((&\w+)\)\)", r"to_u64(\1)", text)


def _wrap_decl_items(pfx: str, items: list[str]) -> list[str]:
    lines, cur = [], pfx
    for k, it in enumerate(items):
        piece = it + ("," if k < len(items) - 1 else ";")
        if len(cur) + len(piece) > 118 and cur.strip() not in ("uint64_t", "[[maybe_unused]] uint64_t") and not cur.rstrip().endswith(("_t",)):
            lines.append(cur.rstrip()); cur = "        "
        cur += piece + " "
    lines.append(cur.rstrip())
    return lines


def merge_decls(decls: list[str], body_txt: str, _rules: set[str]) -> list[str]:
    out: list[str] = []
    local_groups: dict[str, list[str]] = {}
    i = 0
    while i < len(decls):
        m = _DECL_RE.match(decls[i])
        if m:
            unused, items = bool(m.group(3)), []
            while i < len(decls) and (mm := _DECL_RE.match(decls[i])) and bool(mm.group(3)) == unused:
                items.append(f"{mm.group(1)} = {mm.group(2)}"); i += 1
            out.extend(_wrap_decl_items("    [[maybe_unused]] uint64_t " if unused else "    uint64_t ", items))
            continue
        ml = _LOCAL_RE.match(decls[i])
        if ml:
            ety, lnm, off = ml.group(1), ml.group(2), ml.group(3)
            if re.search(rf"\b{re.escape(lnm)}\b", body_txt):
                local_groups.setdefault(ety, []).append(f"&{lnm} = frame_slot<{ety}>(_locals, {off})")
            i += 1; continue
        out.append(decls[i]); i += 1
    for ety in sorted(local_groups):
        out.extend(_wrap_decl_items(f"    [[maybe_unused]] {ety} ", local_groups[ety]))
    if not local_groups and not re.search(r"\b_locals\b", body_txt) and not any(
        "_locals" in d and not d.strip().startswith("alignas(16) uint8_t _locals[") for d in out
    ):
        out = [d for d in out if not d.strip().startswith("alignas(16) uint8_t _locals[")]
    return out


def merge_zero_assigns(body: list[str], rules: set[str]) -> list[str]:
    out, i = [], 0
    while i < len(body):
        m = _ZERO_ASSIGN_RE.match(body[i])
        if not m: out.append(body[i]); i += 1; continue
        names, j = [], i
        while j < len(body) and (mm := _ZERO_ASSIGN_RE.match(body[j])) and mm.group(1) == m.group(1):
            names.append(mm.group(2)); j += 1
        if len(names) >= 2:
            rules.add("MEM-04_VARIADIC_SET_ZERO"); out.append(f"{m.group(1)}set_zero({', '.join(names)});")
        else: out.append(body[i])
        i = j
    return out


def dedupe_repeated_rhs(body: list[str], decl_txt: str) -> list[str]:
    out: list[str] = []
    i = 0
    def _is_u64_var(nm: str) -> bool:
        return nm.startswith("v_") or f"uint64_t& {nm} =" in decl_txt
    while i < len(body):
        if i + 1 < len(body):
            a, b = _ASSIGN_RE.match(body[i]), _ASSIGN_RE.match(body[i + 1])
            if a and b and a.group(1) == b.group(1) and a.group(2) != b.group(2) and _is_u64_var(a.group(2)) and _is_u64_var(b.group(2)):
                e = a.group(3)
                same_rhs = (b.group(3) == e and "call_" not in e and not re.search(rf"\b{a.group(2)}\b", e))
                copy_next = (b.group(3) in (a.group(2), f"to_u64({a.group(2)})") and "call_" not in e)
                if same_rhs or copy_next:
                    chained = f"{a.group(1)}{b.group(2)} = {a.group(2)} = {e};"
                    if len(chained) <= 118:
                        out.append(chained); i += 2; continue
                    if same_rhs and len(e) >= 12:
                        out.append(body[i]); out.append(f"{b.group(1)}{b.group(2)} = {a.group(2)};"); i += 2; continue
        out.append(body[i]); i += 1
    return out


def _is_single_call(e: str, prefix: str) -> bool:
    return e.startswith(prefix) and _close_idx(e, len(prefix) - 1) == len(e) - 1


def _as_u64(e: str) -> str:
    if re.fullmatch(r"[A-Za-z_]\w*", e): return e
    for pfx in ("read_field<uint64_t>(", "to_u64(", "static_cast<uint64_t>(", "call_ext(", "call_fn_ptr("):
        if _is_single_call(e, pfx): return e
    return f"static_cast<uint64_t>({e})"


def _use_ok(line: str, name: str) -> bool:
    s = line.lstrip()
    if s.startswith(_STMT_START) or not re.search(rf"\b{name}\b", line): return False
    if line.count(";") <= 1: return True
    if s.startswith("if ("):
        end = _close_idx(s, 3)
        return end > 0 and re.search(rf"\b{name}\b", s[:end + 1]) is not None and len(re.findall(rf"\b{name}\b", s)) == 1
    return False


def inline_single_use_temps(body: list[str], rules: set[str]) -> list[str]:
    cur = list(body)
    for _ in range(6):
        counts = collections.Counter(re.findall(r"\b(?:tmp|val)_b\d+_\d+\b", "\n".join(cur)))
        out, i, changed = [], 0, False
        while i < len(cur):
            m = _TMP_DECL_RE.match(cur[i])
            if m and i + 1 < len(cur) and len(m.group(3)) <= 170 and counts[m.group(2)] == 2 \
               and not re.fullmatch(r"-?(?:0x[0-9a-fA-F]+|\d+)(?:U|ULL)?", m.group(3)) and _use_ok(cur[i + 1], m.group(2)):
                e = _as_u64(m.group(3).strip())
                if not re.fullmatch(r"[A-Za-z_]\w*", e) and not any(_is_single_call(e, p) for p in ("read_field<uint64_t>(", "to_u64(", "call_ext(", "call_fn_ptr(", "static_cast<uint64_t>(")):
                    e = f"({e})"
                cur[i + 1] = re.sub(rf"\b{m.group(2)}\b", lambda _m, r=e: r, cur[i + 1]); rules.add("EXPR-17_SINGLE_USE_TEMP_INLINE")
                changed = True; i += 1; continue
            out.append(cur[i]); i += 1
        cur = out
        if not changed: break
    return cur


def inline_call_temps(body: list[str], rules: set[str]) -> list[str]:
    """Fold `uint64_t call_bX_Y = CALL; v_R = call_bX_Y;` and immediate single-use calls."""
    cur, i = list(body), 0
    counts = collections.Counter(re.findall(r"\bcall_b\d+_\d+\b", "\n".join(cur)))
    while i < len(cur):
        mc = _CALL_DECL_RE.match(cur[i])
        if mc and i + 1 < len(cur):
            ind, cv, expr = mc.group(1), mc.group(2), mc.group(3).strip()
            total_cv = counts[cv]
            ma = _ASSIGN_RE.match(cur[i + 1])
            if ma and ma.group(1) == ind and ma.group(2).startswith("v_") and ma.group(3).strip() in (cv, f"to_u64({cv})"):
                vr = ma.group(2)
                if total_cv == 2:
                    cur[i : i + 2] = [f"{ind}{vr} = {expr};"]
                    rules.add("EXPR-17_SINGLE_USE_TEMP_INLINE"); continue
                rep_hits, end_j, vr_re = 0, i + 2, re.compile(rf"^\s*{re.escape(vr)}\s*=|\bset_zero\([^)]*\b{re.escape(vr)}\b|\bstd::tie\([^)]*\b{re.escape(vr)}\b")
                while end_j < len(cur):
                    ln = cur[end_j]
                    if (ln.startswith(ind) and ln.strip() == "}") or ln.strip().startswith(("case ", "default:")) or vr_re.search(ln): break
                    rep_hits += len(re.findall(rf"\b{re.escape(cv)}\b", ln)); end_j += 1
                if rep_hits == total_cv - 2:
                    for k in range(i + 2, end_j): cur[k] = re.sub(rf"\b{re.escape(cv)}\b", vr, cur[k])
                    cur[i : i + 2] = [f"{ind}{vr} = {expr};"]
                    rules.add("EXPR-17_SINGLE_USE_TEMP_INLINE"); continue
            if total_cv == 2 and _use_ok(cur[i + 1], cv) and not any(t in cur[i + 1] for t in ("call_ext(", "call_fn_ptr(", "::")):
                nxt_sub = re.sub(rf"\b{re.escape(cv)}\b", lambda _m, r=expr: r, cur[i + 1])
                if len(nxt_sub) <= 120:
                    cur[i : i + 2] = [nxt_sub]; rules.add("EXPR-17_SINGLE_USE_TEMP_INLINE"); continue
        i += 1
    return cur


def _match_line_brace_end(lines: list[str], start_idx: int) -> int:
    open_pos = lines[start_idx].find("{")
    if open_pos < 0:
        return -1
    depth = 1
    tail = lines[start_idx][open_pos + 1:]
    depth += tail.count("{") - tail.count("}")
    if depth == 0:
        return start_idx
    for k in range(start_idx + 1, len(lines)):
        if lines[k].lstrip().startswith("}") and depth == 1:
            return k
        depth += lines[k].count("{") - lines[k].count("}")
        if depth == 0:
            return k
    return -1


def _is_simple_stmt(st: str) -> bool:
    return (
        st.endswith(";")
        and st.count(";") == 1
        and "{" not in st
        and "}" not in st
        and not st.startswith(_NO_INLINE_IF_START)
    )


def fold_while_to_for(body: list[str], rules: set[str]) -> list[str]:
    """Fold `<v> = <init>;\\nwhile (<cond>) {\\n ...\\n <v> = <step>;\\n}` into `for (...)`."""
    out: list[str] = []
    i, n = 0, len(body)
    while i < n:
        if i + 3 < n:
            ma = re.match(r"^(\s*)(v_[a-z0-9]+)\s*=\s*([^;]+);\s*$", body[i])
            mw = re.match(r"^(\s*)while\s*\((.+)\)\s*\{\s*$", body[i + 1]) if ma else None
            if ma and mw and ma.group(1) == mw.group(1):
                ind, var, init_e, cond = ma.group(1), ma.group(2), ma.group(3).strip(), mw.group(2).strip()
                end_idx = _match_line_brace_end(body, i + 1)
                if end_idx > i + 2 and body[end_idx].strip() == "}" and re.search(rf"\b{re.escape(var)}\b", cond):
                    ms = re.match(rf"^{re.escape(ind)}    {re.escape(var)}\s*=\s*([^;]+);\s*$", body[end_idx - 1])
                    inner = body[i + 2 : end_idx - 1]
                    if ms and not any(re.search(r"\bcontinue\s*;", ln) for ln in inner):
                        step_e = ms.group(1).strip()
                        hdr = f"{ind}for ({var} = {init_e}; {cond}; {var} = {step_e}) {{"
                        if len(hdr) <= 130:
                            rules.add("CFG-11_CLEAN_WHILE_AND_FOR")
                            out.append(hdr)
                            out.extend(inner)
                            out.append(f"{ind}}}")
                            i = end_idx + 1
                            continue
        out.append(body[i])
        i += 1
    return out


def compact_single_line_ifs(body: list[str], rules: set[str]) -> list[str]:
    """Collapse simple 1-stmt `if` / `if-else` / `else` blocks safely."""
    out, i, n = [], 0, len(body)
    while i < n:
        # 5-line `if (c) { s1; } else { s2; }` -> 2-line `if (c) s1;\nelse s2;`.
        m_if = re.match(r"^(\s*)if\s*\((.+)\)\s*\{\s*$", body[i]) if i + 2 < n else None
        if m_if:
            ind, cond = m_if.group(1), m_if.group(2)
            st1 = body[i + 1].strip()
            if i + 4 < n and re.match(rf"^{re.escape(ind)}\}}\s*else\s*\{{\s*$", body[i + 2]):
                st2, cl2 = body[i + 3].strip(), body[i + 4].strip()
                if cl2 == "}" and _is_simple_stmt(st1) and _is_simple_stmt(st2):
                    l1, l2 = f"{ind}if ({cond}) {st1}", f"{ind}else {st2}"
                    if len(l1) <= 118 and len(l2) <= 118:
                        rules.add("CFG-13_SINGLE_LINE_GUARD_IF")
                        out.extend([l1, l2]); i += 5; continue
            cl = body[i + 2].strip()
            nxt_else = (i + 3 < n and bool(re.match(r"^\s*\}?\s*else\b", body[i + 3]))) or (i + 4 < n and bool(re.match(r"^\s*\}?\s*else\b", body[i + 4])))
            if cl == "}" and _is_simple_stmt(st1) and not nxt_else:
                one = f"{ind}if ({cond}) {st1}"
                if len(one) <= 118:
                    rules.add("CFG-13_SINGLE_LINE_GUARD_IF"); out.append(one); i += 3; continue
        # 3-line `} else { s; }` -> `} else s;` (when preceded by closing brace block, never dangling).
        m_el = re.match(r"^(\s*\}\s*else)\s*\{\s*$", body[i]) if i + 2 < n else None
        if m_el:
            st, cl = body[i + 1].strip(), body[i + 2].strip()
            if cl == "}" and _is_simple_stmt(st):
                one = f"{m_el.group(1)} {st}"
                if len(one) <= 118:
                    rules.add("CFG-13_SINGLE_LINE_GUARD_IF"); out.append(one); i += 3; continue
        out.append(body[i]); i += 1
    return out


_SLOT_BYTES = {"uint8_t": 1, "uint16_t": 2, "uint32_t": 4, "uint64_t": 8}
_EXIT_ACT_RE = re.compile(
    r"^(?:return(?:\s+[^;]+)?;|\{\s*return(?:\s+[^;]+)?;\s*\}|break;|continue;|goto L\d+_\w+;)$"
)
_IMMUT_PARAM_RE = re.compile(r"^(?:a\d+|a\d+\s*\+\s*(?:0x[0-9a-fA-F]+|\d+))$")
_SPILL_IMPURE_TOKS = ("call_", "tu_", "ops->", "std::mem", "write_field", "write_table", "set_zero")


def _is_spill_pure(rhs: str) -> bool:
    return not any(tok in rhs for tok in _SPILL_IMPURE_TOKS)


def _strip_outer_p(cond: str) -> str:
    s = cond.strip()
    while s.startswith("(") and s.endswith(")") and _close_idx(s, 0) == len(s) - 1:
        s = s[1:-1].strip()
    return s


def promote_spill_slots(decls: list[str], body: list[str], rules: set[str]) -> tuple[list[str], list[str]]:
    """Promote/propagate provably non-aliased `local_XX` stack spill slots."""
    slots: list[tuple[int, str, str, int]] = []
    for idx, d in enumerate(decls):
        ml = _LOCAL_RE.match(d)
        if ml:
            slots.append((idx, ml.group(1), ml.group(2), int(ml.group(3), 16)))
    if not slots:
        return decls, body
    cur_body = list(body)
    body_txt = "\n".join(cur_body)
    if re.search(r"\b_locals\b", body_txt) or any(
        "_locals" in d and not d.strip().startswith("alignas(16) uint8_t _locals[") and not _LOCAL_RE.match(d)
        for d in decls
    ):
        return decls, cur_body
    addr_offs = [off for _i, _ety, lnm, off in slots if re.search(rf"&\s*{re.escape(lnm)}\b", body_txt)]
    safe_limit = min(addr_offs) if addr_offs else 0x100000

    # Determine non-overlapping slots below the lowest address-taken stack slot.
    intervals = [(off, off + _SLOT_BYTES[ety], lnm) for _i, ety, lnm, off in slots]
    drop_decl_idxs: set[int] = set()
    for d_idx, ety, lnm, off in slots:
        sz = _SLOT_BYTES[ety]
        if off + sz > safe_limit:
            continue
        if any(nm2 != lnm and not (off + sz <= s2 or e2 <= off) for s2, e2, nm2 in intervals):
            continue
        lnm_re = re.compile(rf"\b{re.escape(lnm)}\b")
        wr_re = re.compile(rf"\b{re.escape(lnm)}\s*=(?!=)")
        assign_re = re.compile(rf"^(\s*){re.escape(lnm)}\s*=\s*(.+);\s*$")
        # Skip if passed to set_zero / std::tie / address-taken.
        if re.search(rf"\b(?:set_zero|std::tie)\([^)]*\b{re.escape(lnm)}\b", body_txt) or re.search(rf"&\s*{re.escape(lnm)}\b", body_txt):
            continue
        hit_idxs = [k for k, ln in enumerate(cur_body) if lnm_re.search(ln)]
        if not hit_idxs:
            drop_decl_idxs.add(d_idx)
            continue
        wr_idxs = [k for k in hit_idxs if wr_re.search(cur_body[k])]
        # Check if every occurrence is an LHS-only assignment (no reads at all).
        is_unread = True
        for k in hit_idxs:
            ma = assign_re.match(cur_body[k])
            if not ma or lnm_re.search(ma.group(2)):
                is_unread = False
                break
        if is_unread:
            if all(_is_spill_pure(assign_re.match(cur_body[k]).group(2)) for k in hit_idxs):  # type: ignore[union-attr]
                drop_lines = set(hit_idxs)
                cur_body = [ln for k, ln in enumerate(cur_body) if k not in drop_lines]
                body_txt = "\n".join(cur_body)
                drop_decl_idxs.add(d_idx)
                rules.add("ABI-12_SPILL_SLOT_COPY_PROP")
            continue
        # Single top-level assignment before any read.
        if len(wr_idxs) == 1:
            wk = wr_idxs[0]
            ma = re.match(rf"^    {re.escape(lnm)}\s*=\s*(.+);\s*$", cur_body[wk])
            if ma and not any(k < wk for k in hit_idxs):
                rhs = ma.group(1).strip()
                if ety == "uint64_t" and _IMMUT_PARAM_RE.fullmatch(rhs):
                    repl = f"({rhs})" if "+" in rhs else rhs
                    cur_body = [
                        lnm_re.sub(repl, ln) if (k > wk and not ln.lstrip().startswith("//")) else ln
                        for k, ln in enumerate(cur_body)
                        if k != wk
                    ]
                    body_txt = "\n".join(cur_body)
                    drop_decl_idxs.add(d_idx)
                    rules.add("ABI-12_SPILL_SLOT_COPY_PROP")
                elif not lnm_re.search(rhs):
                    if rhs.startswith(f"static_cast<{ety}>(") or (ety == "uint64_t" and rhs.startswith(("read_field<uint64_t>(", "to_u64("))):
                        cur_body[wk] = f"    const {ety} {lnm} = {rhs};"
                    else:
                        cur_body[wk] = f"    const {ety} {lnm} = static_cast<{ety}>({rhs});"
                    body_txt = "\n".join(cur_body)
                    drop_decl_idxs.add(d_idx)
                    rules.add("ABI-12_SPILL_SLOT_COPY_PROP")

    if drop_decl_idxs:
        decls = [d for i, d in enumerate(decls) if i not in drop_decl_idxs]
    return decls, cur_body


def fold_short_circuit_ifs(body: list[str], rules: set[str]) -> list[str]:
    """Merge nested single-arm ifs -> `&&` and consecutive identical-exit ifs -> `||`."""
    cur = list(body)
    for _ in range(4):
        out: list[str] = []
        i, n, changed = 0, len(cur), False
        while i < n:
            ln = cur[i]
            # (a) Nested braced/single-line if -> &&
            m_out = re.match(r"^(\s*)if\s*\((.+)\)\s*\{\s*$", ln)
            if m_out:
                ind, c1 = m_out.group(1), _strip_outer_p(m_out.group(2))
                end_out = _match_line_brace_end(cur, i)
                nxt_else = end_out >= 0 and end_out + 1 < n and bool(re.match(r"^\s*\}?\s*else\b", cur[end_out + 1]))
                if end_out > i + 2 and not nxt_else and cur[end_out].strip() == "}":
                    # Case A1: outer { inner if (c2) { ... } }
                    m_in_b = re.match(rf"^{re.escape(ind)}    if\s*\((.+)\)\s*\{{\s*$", cur[i + 1])
                    if m_in_b:
                        end_in = _match_line_brace_end(cur, i + 1)
                        in_else = end_in >= 0 and end_in + 1 < n and bool(re.match(r"^\s*\}?\s*else\b", cur[end_in + 1]))
                        if end_in == end_out - 1 and cur[end_in].strip() == "}" and not in_else:
                            c2 = _strip_outer_p(m_in_b.group(1))
                            hdr = f"{ind}if (({c1}) && ({c2})) {{"
                            if len(hdr) <= 122:
                                out.append(hdr)
                                out.extend(k[4:] if k.startswith(ind + "    ") else k for k in cur[i + 2 : end_in])
                                out.append(f"{ind}}}")
                                rules.add("CFG-15_SHORT_CIRCUIT_BOOL")
                                i = end_out + 1
                                changed = True
                                continue
                    # Case A2: outer { single-line if (c2) STMT; }
                    if end_out == i + 2:
                        m_in_s = re.match(rf"^{re.escape(ind)}    if\s*\((.+)\)\s+(.+)$", cur[i + 1])
                        if m_in_s:
                            c2, act = _strip_outer_p(m_in_s.group(1)), m_in_s.group(2).strip()
                            one = f"{ind}if (({c1}) && ({c2})) {act}"
                            if len(one) <= 122 and "{" not in act and "}" not in act and act.endswith(";"):
                                out.append(one)
                                rules.add("CFG-15_SHORT_CIRCUIT_BOOL")
                                i = end_out + 1
                                changed = True
                                continue
            # (b) Consecutive identical pure-exit guards -> ||
            if i + 1 < n:
                m1 = re.match(r"^(\s*)if\s*\((.+)\)\s+(.+?)\s*$", cur[i])
                m2 = re.match(r"^(\s*)if\s*\((.+)\)\s+(.+?)\s*$", cur[i + 1])
                if m1 and m2 and m1.group(1) == m2.group(1) and m1.group(3) == m2.group(3) and _EXIT_ACT_RE.match(m1.group(3)):
                    ind, c1, c2, act = m1.group(1), _strip_outer_p(m1.group(2)), _strip_outer_p(m2.group(2)), m1.group(3)
                    merged = f"{ind}if (({c1}) || ({c2})) {act}"
                    if len(merged) <= 122:
                        out.append(merged)
                        rules.add("CFG-15_SHORT_CIRCUIT_BOOL")
                        i += 2
                        changed = True
                        continue
            out.append(ln)
            i += 1
        cur = out
        if not changed:
            break
    return cur


def compact_post(decls: list[str], body: list[str], rules: set[str], *, do_spills: bool = True) -> tuple[list[str], list[str]]:
    if do_spills:
        decls, body = promote_spill_slots(decls, body, rules)
    body = [drop_redundant_casts(ln) for ln in dedupe_repeated_rhs(body, "\n".join(decls))]
    body = inline_single_use_temps(body, rules)
    body = inline_call_temps(body, rules)
    body = merge_zero_assigns([drop_redundant_casts(ln) for ln in body], rules)
    body = fold_while_to_for(body, rules)
    body = compact_single_line_ifs(body, rules)
    body = fold_short_circuit_ifs(body, rules)
    return merge_decls(decls, "\n".join(body), rules), body
