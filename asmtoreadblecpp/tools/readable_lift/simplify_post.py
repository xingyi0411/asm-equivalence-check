#!/usr/bin/env python3
"""simplify_post.py -- Post-structuring cleanup pass for idiomatic C++17 output:
drops dead v_* decls, strips redundant (void) markers and double parens, removes
no-op self-assignments, unwraps redundant to_u64/static_cast<uint64_t> on known
uint64_t locals/params, and rewrites unused call_b* temporaries. Zero AI / Zero API.
"""
from __future__ import annotations

import collections
import re

from .compact_post import compact_post, promote_spill_slots

_UNUSED_CALL_RE = re.compile(r"^(\s*)uint64_t\s+(call_b\d+_\d+)\s*=\s*(.+);\s*\(void\)\2;\s*$")
_SSA_DECL_RE = re.compile(r"\b((?:tmp|val|call|mul|divq|divr|xm|pm|uca|ucb|sd|ss)_b\d+_\d+)\b")
_V_DECL_RE = re.compile(r"^\s*uint64_t\s+(v_[a-z0-9]+)\s*=\s*(.+?);\s*(?:\(void\)\1;\s*)?$")
_SELF_ASSIGN_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*=\s*(?:to_u64\()?\1\)?;\s*$")
# `mul_b*` must stay out: 64-bit multiplies make it a 128-bit value, so its uint64_t cast truncates.
_U64_VAR_NAME = r"(?:v_[a-z0-9]+|(?:tmp|val|call|divq|divr|xm|pm)_b\d+_\d+|_n_[a-z0-9]+)"
_WRITE_V_RE = re.compile(r"\b(v_[a-z0-9]+)\s*=(?!=)")
_SET_ZERO_RE = re.compile(r"\bset_zero\(([^)]*)\)")
_TIE_RE = re.compile(r"\bstd::tie\(([^)]*)\)")
_ADDR_V_RE = re.compile(r"&\s*(v_[a-z0-9]+)\b")
_COPY_LINE_RE = re.compile(r"^    (v_[a-z0-9]+)\s*=\s*(a\d+|v_[a-z0-9]+);\s*$")
_PREFIX_STOP = ("if ", "if(", "while ", "while(", "for ", "for(", "do ", "do{", "switch ", "switch(", "return", "{", "}", "case ", "default:")


def propagate_entry_copies(decls: list[str], body: list[str], u64_params: set[str], rules: set[str]) -> list[str]:
    """Copy-propagate immutable entry register aliases directly to `a1..a12`."""
    decl_init: dict[str, str] = {}
    for d in decls:
        mv = _V_DECL_RE.match(d)
        if mv:
            decl_init[mv.group(1)] = mv.group(2).strip()
    writes: collections.Counter[str] = collections.Counter()
    for ln in body:
        if ln.lstrip().startswith("//"):
            continue
        for v in _WRITE_V_RE.findall(ln):
            writes[v] += 1
        for m in _SET_ZERO_RE.finditer(ln):
            for v in re.findall(r"\bv_[a-z0-9]+\b", m.group(1)):
                writes[v] += 2
        for m in _TIE_RE.finditer(ln):
            for v in re.findall(r"\bv_[a-z0-9]+\b", m.group(1)):
                writes[v] += 2
        for v in _ADDR_V_RE.findall(ln):
            writes[v] += 2

    cur_body = list(body)
    # 1. Immutable entry param copies (`uint64_t v_rcx = a1;` with 0 writes in body).
    immutable: list[tuple[str, str]] = [
        (vr, ie) for vr, ie in decl_init.items() if ie in u64_params and writes[vr] == 0
    ]
    if immutable:
        for vr, ie in immutable:
            pat = re.compile(rf"\b{re.escape(vr)}\b")
            cur_body = [pat.sub(ie, ln) if not ln.lstrip().startswith("//") else ln for ln in cur_body]
        rules.add("EXPR-18_COPY_PROP_SINGLE_ASSIGN")

    # 2. Straight-line entry prefix single-assign copies (`v_rsi = v_rcx;`).
    cur_map: dict[str, str] = {p: p for p in u64_params}
    for vr, ie in decl_init.items():
        if ie in u64_params:
            cur_map[vr] = ie

    drop_idxs: set[int] = set()
    prior_lines: list[str] = []
    i = 0
    while i < len(cur_body):
        ln = cur_body[i]
        s = ln.strip()
        if not s or s.startswith("//"):
            i += 1
            continue
        if re.match(r"^    auto\s+block_fn_b\d+\s*=", ln):
            depth = ln.count("{") - ln.count("}")
            prior_lines.append(ln)
            i += 1
            while i < len(cur_body):
                prior_lines.append(cur_body[i])
                depth += cur_body[i].count("{") - cur_body[i].count("}")
                i += 1
                if depth <= 0:
                    break
            continue
        if s.startswith(_PREFIX_STOP):
            break
        mc = _COPY_LINE_RE.match(ln)
        if mc:
            dst, src = mc.group(1), mc.group(2)
            if (
                src in cur_map
                and decl_init.get(dst) == "0"
                and writes[dst] == 1
                and not re.search(rf"\b{re.escape(dst)}\b", "\n".join(prior_lines))
            ):
                tgt = cur_map[src]
                pat = re.compile(rf"\b{re.escape(dst)}\b")
                for k in range(i + 1, len(cur_body)):
                    if not cur_body[k].lstrip().startswith("//"):
                        cur_body[k] = pat.sub(tgt, cur_body[k])
                cur_map[dst] = tgt
                drop_idxs.add(i)
                rules.add("EXPR-18_COPY_PROP_SINGLE_ASSIGN")
                i += 1
                continue
        for w in _WRITE_V_RE.findall(ln):
            cur_map.pop(w, None)
        for m in _SET_ZERO_RE.finditer(ln):
            for w in re.findall(r"\bv_[a-z0-9]+\b", m.group(1)):
                cur_map.pop(w, None)
        for m in _TIE_RE.finditer(ln):
            for w in re.findall(r"\bv_[a-z0-9]+\b", m.group(1)):
                cur_map.pop(w, None)
        prior_lines.append(ln)
        i += 1

    if drop_idxs:
        cur_body = [ln for idx, ln in enumerate(cur_body) if idx not in drop_idxs]
    return cur_body


def _unwrap_outer_parens(expr: str) -> str:
    e = expr.strip()
    while e.startswith("(") and e.endswith(")"):
        depth = 0
        ok = True
        for i, ch in enumerate(e):
            depth += 1 if ch == "(" else (-1 if ch == ")" else 0)
            if depth == 0 and i < len(e) - 1:
                ok = False
                break
        if ok and depth == 0:
            e = e[1:-1].strip()
        else:
            break
    return e


def _strip_double_parens(line: str) -> str:
    m = re.match(r"^(\s*(?:case \d+U: )?(?:\}\s*else\s+)?(?:if|while)\s*)\((.+?)\)(\s*(?:\{|break;|continue;|return\b))", line)
    if not m:
        return line
    inner = _unwrap_outer_parens(m.group(2))
    rest = line[m.end(2) + 1 :]
    return f"{m.group(1)}({inner}){rest}"


def _is_v_read(vr: str, body_lines: list[str]) -> bool:
    pat = re.compile(rf"\b{re.escape(vr)}\b")
    lhs_re = re.compile(rf"^\s*{re.escape(vr)}\s*=")
    for ln in body_lines:
        if lhs_re.match(ln):
            rhs = ln.split("=", 1)[1]
            if pat.search(rhs):
                return True
        elif pat.search(ln):
            return True
    return False


def _unwrap_u64_casts(text: str, u64_params: set[str]) -> str:
    names = _U64_VAR_NAME
    if u64_params:
        p_alt = "|".join(sorted(re.escape(p) for p in u64_params))
        names = f"(?:{names}|{p_alt})"
    cur = text
    for _ in range(3):
        nxt = re.sub(rf"\bto_u64\(({names})\)", r"\1", cur)
        nxt = re.sub(rf"\bstatic_cast<uint64_t>\(({names})\)", r"\1", nxt)
        nxt = re.sub(r"\bto_u64\((read_field<uint64_t>\([^()]+\))\)", r"\1", nxt)
        nxt = re.sub(r"\bstatic_cast<uint64_t>\((read_field<uint64_t>\([^()]+\))\)", r"\1", nxt)
        nxt = re.sub(r"\bto_u64\((0x[0-9a-fA-F]+|\d+)\)", r"\1", nxt)
        nxt = re.sub(r"\breturn\s+to_u64\(call_fn_ptr\(", "return call_fn_ptr(", nxt)
        if nxt == cur:
            break
        cur = nxt
    return cur


_PURE_CALL_OK = {
    "read_field", "static_cast", "reinterpret_cast", "to_u64", "frame_slot",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t",
    "uintptr_t", "size_t", "unsigned", "bool", "float", "double",
    "xmm_ucomi", "f32_from_bits", "f64_from_bits",
}
_SIDE_EFFECT_TOKS = (
    "call_ext", "call_fn_ptr", "call_vfunc", "ops->", "std::mem",
    "write_field", "write_table", "set_zero", "tu_",
    "consume_xmm_args", "det_set_xmm_args", "det_set_xmm_ret", "det_xmm_ret",
)
_DEAD_SSA_RE = re.compile(r"^\s*const\s+(?:uint(?:8|16|32|64)_t|float|double|unsigned\s+__int128)\s+((?:tmp|val|mul|uca|ucb|sd|ss)_b\d+_\d+|local_[0-9a-f]+)\s*=\s*(.+);\s*(?:\(void\)\1;\s*)?$")


def _is_pure_rhs(rhs: str) -> bool:
    if any(tok in rhs for tok in _SIDE_EFFECT_TOKS):
        return False
    # Strip template argument lists so `read_field<uint32_t>(` checks `read_field`.
    stripped = re.sub(r"<[^<>]*>", "", rhs)
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", stripped):
        if m.group(1) not in _PURE_CALL_OK:
            return False
    return True


def _eliminate_dead_temps_and_regs(decls: list[str], body: list[str], rules: set[str]) -> list[str]:
    """Iteratively remove pure unused `tmp_b*/val_b*` decls and pure write-only `v_*` assigns."""
    decl_vs = [m.group(1) for d in decls if (m := _V_DECL_RE.match(d))]
    cur = list(body)
    for _ in range(3):
        changed = False
        full = "\n".join(cur)
        ssa_counts = collections.Counter(re.findall(r"\b(?:(?:tmp|val|call|mul|divq|divr|xm|pm|uca|ucb|sd|ss)_b\d+_\d+|local_[0-9a-f]+)\b", full))
        out: list[str] = []
        for ln in cur:
            md = _DEAD_SSA_RE.match(ln)
            if md:
                tm, rhs = md.group(1), md.group(2)
                need = 2 if f"(void){tm}" in ln else 1
                if ssa_counts[tm] == need and _is_pure_rhs(rhs):
                    rules.add("EXPR-19_DEAD_SSA_TEMP_DCE")
                    changed = True
                    continue
            out.append(ln)
        cur = out
        if decl_vs:
            full = "\n".join(cur)
            for vr in decl_vs:
                if re.search(rf"&\s*{re.escape(vr)}\b", full):
                    continue
                if not re.search(rf"\b{re.escape(vr)}\b", full) or _is_v_read(vr, cur):
                    continue
                vr_re = re.compile(rf"\b{re.escape(vr)}\b")
                assign_re = re.compile(rf"^\s*{re.escape(vr)}\s*=\s*(.+);\s*$")
                hit_idxs = [k for k, ln in enumerate(cur) if vr_re.search(ln)]
                if hit_idxs and all((ma := assign_re.match(cur[k])) and _is_pure_rhs(ma.group(1)) for k in hit_idxs):
                    drop = set(hit_idxs)
                    cur = [ln for k, ln in enumerate(cur) if k not in drop]
                    full = "\n".join(cur)
                    rules.add("EXPR-19_DEAD_SSA_TEMP_DCE")
                    changed = True
        if not changed:
            break
    return cur


_LIT_SHIFT_RE = re.compile(r"(?<![\w.])(0x[0-9a-fA-F]+|\d+)( (?:<<|>>) )(?=\()")


def widen_shifted_literals(line: str) -> str:
    """Give a literal shifted by a run-time count its machine width.

    Cast folding leaves `8 << (n & 63U)`, where `8` is a 32-bit int, so any count above 31 is wrong.
    The count mask records the width: 63 means a 64-bit shift, 31 a narrower one.
    """
    def _sfx(m: re.Match[str]) -> str:
        depth = 0
        for k in range(m.end(), len(line)):
            depth += (line[k] == "(") - (line[k] == ")")
            if depth == 0:
                cnt = line[m.end():k]
                sfx = "ULL" if cnt.endswith("& 63U") else ("U" if cnt.endswith("& 31U") else "")
                return f"{m.group(1)}{sfx}{m.group(2)}"
        return m.group(0)
    return _LIT_SHIFT_RE.sub(_sfx, line)


def cleanup_function_body(
    decls: list[str],
    body_lines: list[str],
    u64_params: set[str],
    rules: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Apply safe syntax cleanups keeping `-Wall -Wextra -Werror` 100% green."""
    rset = rules if rules is not None else set()
    # 1. Remove pure no-op self-assignments and unwrap redundant uint64_t casts BEFORE copy-prop.
    body = [_unwrap_u64_casts(ln, u64_params) for ln in body_lines if not _SELF_ASSIGN_RE.match(ln)]
    body = propagate_entry_copies(decls, body, u64_params, rset)

    # 2. Rewrite unused `uint64_t call_bX_Y = EXPR; (void)call_bX_Y;` -> `EXPR;`.
    full_body = "\n".join(body)
    call_counts = collections.Counter(re.findall(r"\bcall_b\d+_\d+\b", full_body))
    new_body: list[str] = []
    for ln in body:
        mc = _UNUSED_CALL_RE.match(ln)
        if mc and call_counts[mc.group(2)] == 2:
            expr_rhs = mc.group(3).strip()
            if expr_rhs in ("0", "0U", "0ULL"):
                continue
            new_body.append(f"{mc.group(1)}{expr_rhs};")
            continue
        new_body.append(ln)
    body = new_body

    # 3. Strip `(void)TMP;` on SSA temporaries referenced more than twice (decl + void + >=1 use)
    #    ONLY when every declaration in the function is followed by a use (safe under arm duplication).
    full_body = "\n".join(body)
    ssa_counts = collections.Counter(_SSA_DECL_RE.findall(full_body))
    ssa_decls = collections.Counter(re.findall(r"\b(?:const\s+)?uint64_t\s+((?:tmp|val|call|mul|divq|divr|xm|pm)_b\d+_\d+)\s*=", full_body))
    used_tmps = {tm for tm, c in ssa_counts.items() if c >= 3 and ssa_decls[tm] == 1}
    if used_tmps:
        tmp_out: list[str] = []
        for ln in body:
            for tm in re.findall(r"\s*\(void\)((?:tmp|val|call|mul|divq|divr|xm|pm)_b\d+_\d+);", ln):
                if tm in used_tmps:
                    ln = re.sub(rf"\s*\(void\){re.escape(tm)};", "", ln)
            tmp_out.append(ln)
        body = tmp_out

    # 4. Promote non-aliased spill slots BEFORE dead-temp/reg DCE & decl pruning!
    decls, body = promote_spill_slots(decls, body, rset)
    body = [_strip_double_parens(_unwrap_u64_casts(ln, u64_params)) for ln in body]
    body = _eliminate_dead_temps_and_regs(decls, body, rset)

    # 5. Drop completely unused `v_<reg>` decls and strip `(void)v_<reg>;` when read.
    new_decls: list[str] = []
    full_body = "\n".join(body)
    for d in decls:
        mv = _V_DECL_RE.match(d)
        if mv:
            vr, init_e = mv.group(1), _unwrap_u64_casts(mv.group(2), u64_params)
            if not re.search(rf"\b{re.escape(vr)}\b", full_body):
                continue
            if _is_v_read(vr, body):
                new_decls.append(f"    uint64_t {vr} = {init_e};")
            else:
                new_decls.append(f"    uint64_t {vr} = {init_e}; (void){vr};")
        else:
            new_decls.append(d)

    new_decls, body = compact_post(new_decls, body, rset, do_spills=False)
    # Final post-compaction sweep: drop orphaned pure SSA temps & unwrap orphaned `call_b* = EXPR;` to `EXPR;`.
    body = _eliminate_dead_temps_and_regs(new_decls, body, rset)
    full_post = "\n".join(body)
    cc_post = collections.Counter(re.findall(r"\bcall_b\d+_\d+\b", full_post))
    post_body: list[str] = []
    for ln in body:
        mc = re.match(r"^(\s*)uint64_t\s+(call_b\d+_\d+)\s*=\s*(.+);\s*$", ln)
        if mc and cc_post[mc.group(2)] == 1:
            post_body.append(f"{mc.group(1)}{mc.group(3).strip()};")
            continue
        post_body.append(ln)
    return new_decls, [widen_shifted_literals(ln) for ln in post_body]
