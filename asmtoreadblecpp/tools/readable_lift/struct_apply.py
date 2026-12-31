#!/usr/bin/env python3
"""struct_apply.py -- Applies vtable calls, MSVC std::vector<T> idioms, and
cross-function recovered structs (`self->field_XX`) onto lifted C++17 code.
Zero AI / Zero API.
"""
from __future__ import annotations

import re

from .struct_recover import find_permanent_a1_aliases

_VTABLE_CALL_RE = re.compile(
    r"call_fn_ptr\(\s*read_field<uint64_t>\(\s*read_field<uint64_t>\(\s*(a\d+|v_[a-z0-9]+)\s*,\s*0x0\s*\)\s*,\s*(0x[0-9a-fA-F]+|\d+)\s*\)\s*,\s*\1\b"
)
_VEC_SHIFT_RE = re.compile(
    r"(?P<cast>static_cast<uint64_t>\(\s*)?\(\s*read_field<uint64_t>\(\s*(?P<base>a\d+|v_[a-z0-9]+)\s*,\s*0x8\s*\)\s*-\s*read_field<uint64_t>\(\s*(?P=base)\s*,\s*0x0\s*\)\s*\)\s*>>\s*(?P<sh>[123])(?(cast)\s*\)|(?!\d))"
)
_VEC_DIFF_RE = re.compile(
    r"\(\s*read_field<uint64_t>\(\s*(a\d+|v_[a-z0-9]+)\s*,\s*0x8\s*\)\s*-\s*read_field<uint64_t>\(\s*\1\s*,\s*0x0\s*\)\s*\)"
)
_WRITE_FIELD_LINE_RE = re.compile(
    r"^(\s*)write_field<(uint(?:8|16|32|64)_t)>\(([A-Za-z0-9_]+),\s*(0x[0-9a-fA-F]+|\d+),\s*(.+)\);\s*$"
)
_READ_FIELD_EXPR_RE = re.compile(
    r"\bread_field<(uint(?:8|16|32|64)_t)>\(([A-Za-z0-9_]+),\s*(0x[0-9a-fA-F]+|\d+)\)"
)
_VEC_ELEM = {"1": "uint16_t", "2": "uint32_t", "3": "uint64_t"}


def _parse_int(s: str) -> int:
    return int(s, 16) if s.lower().startswith("0x") else int(s)


def _refresh_pattern_comment(code: str, matched_rules: set[str]) -> str:
    if not matched_rules:
        return code
    pat_line = f"// patterns: {', '.join(sorted(matched_rules))}"
    if re.search(r"^// patterns: .*$", code, flags=re.M):
        return re.sub(r"^// patterns: .*$", pat_line, code, count=1, flags=re.M)
    return code


def apply_struct_and_cpp_idioms(
    code: str,
    matched_rules: set[str],
    *,
    struct_fmap: dict[int, tuple[str, str, str]] | None = None,
    types_ns: str = "types",
) -> str:
    """Rewrite vtable calls, MSVC std::vector size/byte_size, and cross-fn struct fields."""
    if not code:
        return code

    # 1. Vtable virtual call: call_fn_ptr(read_field<u64>(read_field<u64>(obj, 0x0), off), obj, ...)
    def _vt_sub(m: re.Match[str]) -> str:
        obj, off_s = m.group(1), m.group(2)
        off = _parse_int(off_s)
        if off % 8 != 0 or off > 0x1000:
            return m.group(0)
        matched_rules.add("TYPE-02_CPP_CLASS_THIS_VTABLE")
        return f"call_vfunc<{off // 8}>({obj}"

    code = _VTABLE_CALL_RE.sub(_vt_sub, code)

    # 2. MSVC Win64 std::vector<T> size()/byte_size() when [base + 0x10] (_Myend) is also referenced.
    def _has_vec_end(base: str) -> bool:
        return bool(re.search(rf"\bread_field<uint64_t>\(\s*{re.escape(base)}\s*,\s*(?:0x10|16)\s*\)", code))

    def _keep_cast(m: re.Match[str], expr: str) -> str:
        """The matched `(a - b)` may be the operand of a `static_cast<T>`, which needs its parentheses."""
        return f"({expr})" if m.string[: m.start()].endswith(">") else expr

    def _vec_shift_sub(m: re.Match[str]) -> str:
        base, sh = m.group("base"), m.group("sh")
        if not _has_vec_end(base):
            return m.group(0)
        matched_rules.add("TYPE-03_MSVC_STD_VECTOR")
        return _keep_cast(m, f"reinterpret_cast<const MsvcVector<{_VEC_ELEM[sh]}>*>(static_cast<uintptr_t>({base}))->size()")

    def _vec_diff_sub(m: re.Match[str]) -> str:
        base = m.group(1)
        if not _has_vec_end(base):
            return m.group(0)
        matched_rules.add("TYPE-03_MSVC_STD_VECTOR")
        return _keep_cast(m, f"reinterpret_cast<const MsvcVector<uint8_t>*>(static_cast<uintptr_t>({base}))->byte_size()")

    code = _VEC_SHIFT_RE.sub(_vec_shift_sub, code)
    code = _VEC_DIFF_RE.sub(_vec_diff_sub, code)

    # 3. Cross-function recovered struct field rewriting on permanent `a1` aliases.
    if struct_fmap:
        lines = code.splitlines()
        sig_idx = next((i for i, ln in enumerate(lines) if ln.startswith("inline ") and "(" in ln and ln.rstrip().endswith("{")), -1)
        if sig_idx >= 0 and re.search(r"\buint64_t\s+a1\b", lines[sig_idx]):
            aliases = find_permanent_a1_aliases(code)
            if aliases:
                ptr_var = "self" if not re.search(r"\bself\b", code) else "_self"
                any_write = False
                replaced = 0
                new_lines = list(lines)

                def _rf_sub(m: re.Match[str]) -> str:
                    nonlocal replaced
                    ty, base, off_s = m.group(1), m.group(2), m.group(3)
                    off = _parse_int(off_s)
                    if base in aliases and off in struct_fmap and struct_fmap[off][2] == ty:
                        replaced += 1
                        return f"{ptr_var}->{struct_fmap[off][1]}"
                    return m.group(0)

                for i in range(sig_idx + 1, len(new_lines)):
                    ln = new_lines[i]
                    if ln.lstrip().startswith("//"):
                        continue
                    mw = _WRITE_FIELD_LINE_RE.match(ln)
                    if mw:
                        ind, ty, base, off_s, val_e = mw.groups()
                        off = _parse_int(off_s)
                        if base in aliases and off in struct_fmap and struct_fmap[off][2] == ty:
                            val_rewritten = _READ_FIELD_EXPR_RE.sub(_rf_sub, val_e)
                            new_lines[i] = f"{ind}{ptr_var}->{struct_fmap[off][1]} = {val_rewritten};"
                            any_write = True
                            replaced += 1
                            continue
                    new_lines[i] = _READ_FIELD_EXPR_RE.sub(_rf_sub, ln)

                if replaced > 0:
                    qual = "" if any_write else "const "
                    tname = next(iter(struct_fmap.values()))[0]
                    decl = f"    auto* {ptr_var} = reinterpret_cast<{qual}{types_ns}::{tname}*>(static_cast<uintptr_t>(a1));"
                    new_lines.insert(sig_idx + 1, decl)
                    # Prune dead `v_X = a1;` / `v_X = alias;` copies whose reads were all rewritten to `self->field_*`.
                    dead_aliases: set[str] = set()
                    for al in sorted(aliases - {"a1"}):
                        pat = re.compile(rf"\b{re.escape(al)}\b")
                        copy_re = re.compile(rf"^    {re.escape(al)}\s*=\s*(?:a1|v_[a-z0-9]+);\s*$")
                        other_uses = 0
                        copy_idxs: list[int] = []
                        for k in range(sig_idx + 2, len(new_lines)):
                            ln = new_lines[k]
                            s = ln.lstrip()
                            if s.startswith("//") or re.match(r"^(?:\[\[maybe_unused\]\]\s+)?uint64_t\s+", s):
                                continue
                            if copy_re.match(ln):
                                copy_idxs.append(k)
                            elif pat.search(ln):
                                other_uses += 1
                        if other_uses == 0 and len(copy_idxs) <= 1:
                            for k in copy_idxs:
                                new_lines[k] = ""
                            dead_aliases.add(al)
                    if dead_aliases:
                        # Remove empty lines created above and drop dead alias items from grouped `uint64_t` decls.
                        cleaned: list[str] = []
                        for k, ln in enumerate(new_lines):
                            if k >= sig_idx + 2 and ln == "":
                                continue
                            if k >= sig_idx + 2 and re.match(r"^    (?:\[\[maybe_unused\]\]\s+)?uint64_t\s+", ln):
                                m_pre = re.match(r"^(    (?:\[\[maybe_unused\]\]\s+)?uint64_t\s+)(.+);$", ln)
                                if m_pre:
                                    parts = [p.strip() for p in m_pre.group(2).split(",")]
                                    kept = [p for p in parts if p.split("=")[0].strip() not in dead_aliases]
                                    if not kept:
                                        continue
                                    ln = f"{m_pre.group(1)}{', '.join(kept)};"
                            cleaned.append(ln)
                        new_lines = cleaned
                    matched_rules.add("TYPE-04_CROSS_FN_STRUCT_ACCESS")
                    code = "\n".join(new_lines) + ("\n" if code.endswith("\n") else "")

    return _refresh_pattern_comment(code, matched_rules)
