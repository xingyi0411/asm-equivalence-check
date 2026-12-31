#!/usr/bin/env python3
"""simplify.py -- Expression simplification, contiguous zero-store coalescing,
clean C++17 signature/return/struct recovery, and separate LiftOps harness thunk builder.
Zero AI / Zero API calls.
"""
from __future__ import annotations

import re
from .simplify_post import cleanup_function_body
from .compact_stores import fold_constant_store_runs, normalize_field_calls
from .struct_apply import apply_struct_and_cpp_idioms

ZERO_STORE_RE = re.compile(
    r"^(\s*)write_field<(uint(?:8|16|32|64)_t)>\(([A-Za-z0-9_]+),\s*(0x[0-9a-fA-F]+|\d+),\s*(?:0|0U|0ULL)\);$"
)
ZERO_XMM_RE = re.compile(r"^(\s*)write_field_zero\(([A-Za-z0-9_]+),\s*(0x[0-9a-fA-F]+|\d+),\s*(\d+)\);$")
FIELD_ACCESS_RE = re.compile(r"(read_field|write_field)<(uint(?:8|16|32|64)_t)>\((a[1-8]),\s*(0x[0-9a-fA-F]+|\d+)")
MEMSET_CALL_RE = re.compile(r"std::memset\(reinterpret_cast<void\*>\((a[1-8])\),\s*0,\s*(\d+)\);")
TYPE_BYTES = {"uint8_t": 1, "uint16_t": 2, "uint32_t": 4, "uint64_t": 8}
TYPE_ALIGN = {"uint8_t": 1, "uint16_t": 2, "uint32_t": 4, "uint64_t": 8}
SC_LIT_RE = re.compile(r"static_cast<(uint(?:8|16|32|64)_t|int(?:8|16|32|64)_t)>\((0x[0-9a-fA-F]+|\d+)(?:U|ULL)?\)")
_CAST_BITS = {"uint8_t": 8, "uint16_t": 16, "uint32_t": 32, "uint64_t": 64, "int8_t": 8, "int16_t": 16, "int32_t": 32, "int64_t": 64}


def _fold_sc_lit(m: re.Match[str]) -> str:
    ty, raw = m.group(1), m.group(2)
    val = _parse_int(raw)
    bits = _CAST_BITS[ty]
    u = val & ((1 << bits) - 1)
    if ty.startswith("uint"):
        return raw if val == u else (f"0x{u:x}U" if raw.lower().startswith("0x") else f"{u}U")
    if u & (1 << (bits - 1)):
        s = u - (1 << bits)
        return str(s) if (bits <= 32 and s > -(1 << 31)) else m.group(0)
    return raw if val == u else str(u)
TO_U64_LIT_RE = re.compile(r"to_u64\((0x[0-9a-fA-F]+|\d+)(?:U|ULL)?\)")


def _parse_int(s: str) -> int:
    return int(s, 16) if s.lower().startswith("0x") else int(s)


def _collapse_balanced(text: str, outer_pfx: str, inner_pfxs: tuple[str, ...]) -> str:
    """Collapse `outer_pfx(inner_pfx(X))` -> `outer_pfx(X)` with balanced parens."""
    out, i, n, olen = [], 0, len(text), len(outer_pfx)
    while i < n:
        pos = text.find(outer_pfx, i)
        if pos < 0: out.append(text[i:]); break
        if pos > 0 and (text[pos - 1].isalnum() or text[pos - 1] == "_"):
            out.append(text[i : pos + olen]); i = pos + olen; continue
        j = pos + olen
        mi = next((ip for ip in inner_pfxs if text.startswith(ip, j)), None)
        if mi is None: out.append(text[i:j]); i = j; continue
        depth, k = 1, j
        while k < n and depth > 0:
            depth += (1 if text[k] == "(" else (-1 if text[k] == ")" else 0)); k += 1
        if depth == 0:
            ist = j + len(mi)
            d2, m = 1, ist
            while m < k - 1 and d2 > 0:
                d2 += (1 if text[m] == "(" else (-1 if text[m] == ")" else 0)); m += 1
            inner_body = text[ist : m - 1]
            # Never strip to_u64() around pointers (`&local` or `g_*` global byte arrays).
            ib = inner_body.lstrip()
            if d2 == 0 and m == k - 1 and not (mi == "to_u64(" and (ib.startswith("&") or ib.startswith("g_") or ib.startswith(('"', 'L"')))):
                out.append(text[i:pos]); out.append(f"{outer_pfx}{inner_body})"); i = k; continue
        out.append(text[i:j]); i = j
    return "".join(out)


def simplify_expr(text: str) -> str:
    """Iteratively unwrap redundant casts on literals and collapse nested to_u64/static_cast."""
    cur = text
    for _ in range(8):
        nxt = SC_LIT_RE.sub(_fold_sc_lit, TO_U64_LIT_RE.sub(r"\1", cur))
        nxt = _collapse_balanced(nxt, "to_u64(", ("to_u64(", "static_cast<uint64_t>("))
        for ty in ("uint8_t", "uint16_t", "uint32_t", "uint64_t", "int32_t", "int64_t"):
            ip = (f"static_cast<{ty}>(", "to_u64(") if ty in ("uint64_t", "uint32_t") else (f"static_cast<{ty}>(",)
            nxt = _collapse_balanced(nxt, f"static_cast<{ty}>(", ip)
        nxt = re.sub(r"\breturn\s+to_u64\((0x[0-9a-fA-F]+|\d+)\);", r"return \1;", nxt)
        nxt = re.sub(r"\breturn\s+to_u64\((call_b\d+_\d+)\);", r"return \1;", nxt)
        if nxt == cur: break
        cur = nxt
    return cur


def _parse_zero_store(line: str) -> tuple[str, str, int, int] | None:
    if (m := ZERO_STORE_RE.match(line)):
        return m.group(1), m.group(3), _parse_int(m.group(4)), TYPE_BYTES[m.group(2)]
    if (mx := ZERO_XMM_RE.match(line)):
        return mx.group(1), mx.group(2), _parse_int(mx.group(3)), int(mx.group(4))
    return None


def coalesce_zero_stores(lines: list[str], matched_rules: set[str]) -> list[str]:
    """Merge 2+ contiguous zero writes on the same base covering >= 8 bytes into std::memset."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        first = _parse_zero_store(lines[i])
        if first is None:
            out.append(lines[i])
            i += 1
            continue
        ind, base, _, _ = first
        run = [first]
        j = i + 1
        while j < len(lines):
            nxt = _parse_zero_store(lines[j])
            if nxt is None or nxt[0] != ind or nxt[1] != base:
                break
            run.append(nxt)
            j += 1
        if len(run) >= 2:
            # Merge into maximal contiguous [lo, hi) runs (never overwrite padding gaps!).
            intervals = sorted((off, off + sz) for _i, _b, off, sz in run)
            merged: list[tuple[int, int]] = []
            for s, e in intervals:
                if merged and s <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))
                else:
                    merged.append((s, e))
            if any((e - s) >= 8 for s, e in merged) and len(merged) < len(run):
                matched_rules.add("MEM-01_CONTIGUOUS_ZERO_INIT")
                for lo, hi in merged:
                    addr = base if lo == 0 else f"static_cast<uint64_t>({base}) + 0x{lo:x}"
                    out.append(f"{ind}std::memset(reinterpret_cast<void*>({addr}), 0, {hi - lo});")
                i = j
                continue
        # Emit non-coalesced XMM zero stores as valid std::memset(..., 0, 16)
        for ri, rb, roff, rsz in run:
            if rsz == 16:
                addr = rb if roff == 0 else f"static_cast<uint64_t>({rb}) + 0x{roff:x}"
                out.append(f"{ri}std::memset(reinterpret_cast<void*>({addr}), 0, 16);")
            else:
                out.append(lines[i])
            i += 1
    return out


def _is_only_mem_arg(body: str, arg: str) -> tuple[bool, bool, list[tuple[int, str]]]:
    """Check if `arg` is only dereferenced via read_field/write_field (never raw arithmetic)."""
    hits = [(m.group(1), m.group(2), _parse_int(m.group(4))) for m in FIELD_ACCESS_RE.finditer(body) if m.group(3) == arg]
    if not hits or re.search(rf"\b{arg}\b", re.sub(rf"(?:read_field|write_field)<uint(?:8|16|32|64)_t>\({arg},\s*(?:0x[0-9a-fA-F]+|\d+)", "", body)):
        return False, False, []
    by_off, has_write = {}, False
    for kind, ty, off in hits:
        has_write |= (kind == "write_field")
        if off in by_off and by_off[off] != ty: return False, False, []
        by_off[off] = ty
    fields = sorted(by_off.items())
    if any(fields[i][0] + TYPE_BYTES[fields[i][1]] > fields[i + 1][0] for i in range(len(fields) - 1)):
        return False, False, []
    return True, has_write, fields


def _is_only_memset_arg(body: str, arg: str) -> bool:
    return any(b == arg for b, _ in MEMSET_CALL_RE.findall(body)) and not re.search(rf"\b{arg}\b", re.sub(rf"std::memset\(reinterpret_cast<void\*>\({arg}\),\s*0,\s*\d+\);", "", body))


def _infer_return_type(body_lines: list[str], has_rax_write: bool) -> tuple[str, list[str]]:
    if not has_rax_write:
        out_ln, in_lam = [], False
        for idx, ln in enumerate(body_lines):
            if "auto block_fn_b" in ln: in_lam = True
            if in_lam:
                out_ln.append(ln)
                if ln.strip() == "};": in_lam = False
                continue
            if idx == len(body_lines) - 1 and not ln.startswith("        ") and re.match(r"^\s*return\s+[^;]+;\s*$", ln): continue
            out_ln.append(ln if "[&]()" in ln else re.sub(r"\breturn\s+[^;]+;", "return;", ln))
        return "void", out_ln
    rets = re.findall(r"\breturn\s+([^;]+);", "\n".join(body_lines))
    if rets and all(r.startswith('"') and r.endswith('"') for r in rets):
        return "const char*", body_lines
    if rets and all(r in ("0", "1") or "==" in r or "!=" in r or "<" in r or ">" in r for r in rets) and \
       all(r in ("0", "1", "true", "false") or (r.startswith(("(", "static_cast<uint8_t>(")) and any(op in r for op in ("==", "!=", "<", ">"))) for r in rets):
        return "bool", [re.sub(r"\breturn\s+1;", "return true;", re.sub(r"\breturn\s+0;", "return false;", ln)) for ln in body_lines]
    return "uint64_t", body_lines


def _build_struct_def(name: str, fields: list[tuple[int, str]]) -> tuple[str, dict[int, str]]:
    lines, fmap, cur = [f"struct {name} {{"], {}, 0
    for off, ty in fields:
        if off > cur: lines.append(f"    uint8_t pad_{cur:x}[0x{off - cur:x}];"); cur = off
        fn = f"field_{off:x}"; lines.append(f"    {ty} {fn};"); fmap[off] = fn; cur += TYPE_BYTES[ty]
    lines.append("};")
    lines.extend(f'static_assert(offsetof({name}, {fmap[off]}) == 0x{off:x}, "{name}.{fmap[off]}");' for off, _ in fields)
    return "\n".join(lines), fmap


def format_clean_function(
    rva: str, fn_name: str, rules_note: str, decls: list[str], body_lines: list[str],
    has_rax_write: bool, matched_rules: set[str], values=None,
) -> tuple[str, str]:
    """Return (clean_idiomatic_cpp, harness_thunk_cpp)."""
    simp_lines = [simplify_expr(ln) for ln in body_lines]
    simp_lines = coalesce_zero_stores(simp_lines, matched_rules)
    simp_lines = fold_constant_store_runs([normalize_field_calls(ln) for ln in simp_lines], matched_rules)
    rules_note = ", ".join(sorted(matched_rules)) if matched_rules else rules_note
    ret_type, final_body = _infer_return_type(simp_lines, has_rax_write)
    if ret_type in ("uint64_t", "bool") and values is not None and values.ret == 4:
        ret_type = "uint32_t"
        final_body = [re.sub(r"\breturn to_u64\((.+)\);$", r"return static_cast<uint32_t>(\1);", ln) if ln.count("return") == 1 else ln for ln in final_body]
    body_txt = "\n".join(final_body)
    decls_txt = "\n".join(decls)
    combined_txt = decls_txt + "\n" + body_txt
    uses_ops = "ops->" in body_txt
    max_arg = max((i for i in range(1, 17) if re.search(rf"\ba{i}\b", combined_txt)), default=0)
    used_args = [f"a{i}" for i in range(1, max_arg + 1)]
    struct_defs: list[str] = []
    param_decls: list[str] = []
    call_args: list[str] = []
    u64_params: set[str] = set()
    if uses_ops:
        param_decls.append("const LiftOps* ops")
        call_args.append("ops")

    # Recover typed pointer / void* / struct parameters where safe.
    for arg in used_args:
        if not re.search(rf"\b{arg}\b", combined_txt):
            param_decls.append(f"uint64_t /*{arg}*/")
            call_args.append(arg)
            continue
        if arg in ("a1", "a2", "a3", "a4") and not re.search(rf"\b{arg}\b", decls_txt) and _is_only_memset_arg(body_txt, arg):
            body_txt = re.sub(rf"std::memset\(reinterpret_cast<void\*>\({arg}\),\s*0,\s*(\d+)\);", rf"std::memset({arg}, 0, \1);", body_txt)
            param_decls.append(f"void* {arg}")
            call_args.append(f"reinterpret_cast<void*>(static_cast<uintptr_t>({arg}))")
            continue
        ok_mem, has_wr, fields = _is_only_mem_arg(body_txt, arg) if (arg in ("a1", "a2", "a3", "a4") and not re.search(rf"\b{arg}\b", decls_txt)) else (False, False, [])
        if ok_mem and len(fields) == 1 and fields[0][0] == 0:
            ty, c_pfx = fields[0][1], ("" if has_wr else "const ")
            body_txt = re.sub(rf"read_field<{ty}>\({arg},\s*0x0\)", f"*{arg}", body_txt)
            body_txt = re.sub(rf"write_field<{ty}>\({arg},\s*0x0,\s*([^;]+)\);", rf"*{arg} = \1;", body_txt)
            param_decls.append(f"{c_pfx}{ty}* {arg}"); call_args.append(f"reinterpret_cast<{c_pfx}{ty}*>(static_cast<uintptr_t>({arg}))")
        elif ok_mem and len(fields) >= 2:
            sname = f"Struct_{rva[2:]}_{arg}"; sdef, fmap = _build_struct_def(sname, fields); struct_defs.append(sdef)
            c_pfx = "" if has_wr else "const "
            for off, ty in fields:
                body_txt = re.sub(rf"read_field<{ty}>\({arg},\s*0x{off:x}\)", f"{arg}->{fmap[off]}", body_txt)
                body_txt = re.sub(rf"write_field<{ty}>\({arg},\s*0x{off:x},\s*([^;]+)\);", rf"{arg}->{fmap[off]} = \1;", body_txt)
            param_decls.append(f"{c_pfx}{sname}* {arg}"); call_args.append(f"reinterpret_cast<{c_pfx}{sname}*>(static_cast<uintptr_t>({arg}))")
        else:
            n, uses = int(arg[1:]), len(re.findall(rf"\b{arg}\b", combined_txt))
            if (values is not None and n in values.narrow) or (n > 4 and values is not None and n in (values.stack or ())) or (n > 4 and values is not None and values.stack is None and uses == len(re.findall(rf"static_cast<uint(?:8|16|32)_t>\({arg}\)", combined_txt))):
                param_decls.append(f"uint32_t {arg}"); call_args.append(f"static_cast<uint32_t>({arg})")
            else:
                param_decls.append(f"uint64_t {arg}"); call_args.append(arg); u64_params.add(arg)

    clean_decls, clean_body = cleanup_function_body(decls, body_txt.splitlines(), u64_params, matched_rules)
    clean_name = f"fn_{rva[2:]}"
    body_block = "\n".join(clean_decls + clean_body)
    param_decls = [re.sub(r"\b(a\d+)$", r"/*\1*/", p) if (m := re.search(r"\b(a\d+)$", p)) and not re.search(rf"\b{m.group(1)}\b", body_block) else p for p in param_decls]
    s_pfx = ("\n".join(struct_defs) + "\n") if struct_defs else ""
    clean_code = (
        f"{s_pfx}/// @consists_of {clean_name} ({rva})\n"
        f"// patterns: {', '.join(sorted(matched_rules)) or rules_note}\n"
        f"inline {ret_type} {clean_name}({', '.join(param_decls)}) {{\n"
        f"{body_block}\n"
        "}\n"
    )
    clean_code = apply_struct_and_cpp_idioms(clean_code, matched_rules)
    n_args = max([12] + [int(m) for m in re.findall(r"\ba(\d+)\b", " ".join(call_args))])
    thunk_sig = f"inline uint64_t {fn_name}(const LiftOps* ops, {', '.join(f'uint64_t a{i} = 0' for i in range(1, n_args + 1))})"
    unused = "(void)ops; " + " ".join(f"(void)a{i};" for i in range(1, n_args + 1))
    call_expr = f"{clean_name}({', '.join(call_args)})"
    ret_line = f"    {call_expr}; return 0ULL;" if ret_type == "void" else f"    return to_u64({call_expr});"
    thunk_code = f"{thunk_sig} {{\n    {unused}\n{ret_line}\n}}\n"
    return clean_code, thunk_code
