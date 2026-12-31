#!/usr/bin/env python3
"""expr_mem.py -- Address, RIP-global, memory read/write, and call emission helpers.
Split out of expr_fold.py. Zero AI / Zero API.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import det_lifter as dl  # noqa: E402
from .cfg_ir import IMM_RE, MEM_RE, decode_cstr_symbol, decode_real_literal  # noqa: E402
from .xmm_abi_infer import site_sig  # noqa: E402

REG_MAP, PTR_WIDTH, WIDTH_TYPES = dl.REG_MAP, dl.PTR_WIDTH, dl.WIDTH_TYPES
_BASE_OFF_RE = re.compile(r"^([A-Za-z0-9_]+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?$")
_RSP_DISP_RE = re.compile(r"^rsp(?:\s*\+\s*(0x[0-9a-f]+|\d+))?$")
_RBP_DISP_RE = re.compile(r"^rbp(?:\s*([+-])\s*(0x[0-9a-f]+|\d+))?$")


def fmt_hex(v: int) -> str:
    return "0" if v == 0 else (str(v) if -16 <= v <= 16 else (f"0x{v:x}" if v > 0 else f"-0x{-v:x}"))


def p_int(s: str) -> int: return int(s, 16) if "0x" in s.lower() else int(s)


def is_stack_mem_op(op_s: str, rbp_offset: int | None = None) -> bool:
    mm = MEM_RE.match(op_s.strip())
    if not mm:
        return False
    inner = mm.group(3).strip().lower()
    if _RSP_DISP_RE.match(inner):
        return True
    if rbp_offset is not None and (mb := _RBP_DISP_RE.match(inner)):
        off = p_int(mb.group(2) or "0") * (-1 if mb.group(1) == "-" else 1)
        return rbp_offset + off >= 0
    return False


def import_value(bf: Any, name: str) -> str:
    """Address of an imported function, for uses other than a direct call."""
    if bf.sym_resolver is not None and (own := bf.sym_resolver(name)) is not None:
        return own
    if name not in bf.ext_calls:
        bf.ext_calls.append(name)
    return f"to_u64(ext::{name})"


def global_expr(bf: Any, target: str) -> str | None:
    if not target or not bf.allow_globals:
        return None
    if target.startswith("__imp_"):
        return f"@imp:{dl._sanitize_ident(target)}"
    if bf.sym_resolver is not None:
        resolved = bf.sym_resolver(target)
        if resolved is not None:
            bf.rules.add("ABI-06_INDIRECT_CALL")
            return resolved
    gn = f"{bf.global_prefix}{dl._sanitize_ident(target)}"
    bf.used_globals[gn] = target
    bf.rules.add("EXPR-07_STATIC_GLOBAL_TABLE")
    return f"to_u64({gn})"


def eval_addr(bf: Any, inner: str, target: str) -> tuple[str, int | None, bool]:
    s = inner.strip().lower()
    if s.startswith("rip"):
        m_d = re.match(r"^rip(?:\s*([+-])\s*(0x[0-9a-f]+|\d+))?$", s)
        disp = 0
        if m_d and m_d.group(2):
            disp = p_int(m_d.group(2)) * (-1 if m_d.group(1) == "-" else 1)
        lit = decode_real_literal(target) or decode_cstr_symbol(target, bf.data_syms)
        if lit is not None:
            bf.rules.add("EXPR-05_RIP_CONST_OR_STRING")
            return lit, None, False
        ge = global_expr(bf, target)
        if ge is not None:
            if ge.startswith("@imp:"):
                return ge, None, False
            if disp != 0:
                return f"({ge} + {fmt_hex(disp)})" if disp > 0 else f"({ge} - {fmt_hex(-disp)})", None, True
            return ge, None, True
        bf.rules.add("EXPR-05_RIP_CONST_OR_STRING")
        bf.unsupported.append("rip_global")
        return "rip_sym", None, False
    if (mr := re.match(r"^rsp(?:\s*\+\s*(0x[0-9a-f]+|\d+))?$", s)):
        d = p_int(mr.group(1) or "0")
        return bf._local_rsp(d), d, False
    if bf.rbp_offset is not None and (mb := re.match(r"^rbp(?:\s*([+-])\s*(0x[0-9a-f]+|\d+))?$", s)):
        off = p_int(mb.group(2) or "0") * (-1 if mb.group(1) == "-" else 1)
        d = bf.rbp_offset + off
        if d >= 0:
            return bf._local_rsp(d), d, False
    parts: list[tuple[str, str]] = []
    for t in re.findall(r"[+-]?[^+-]+", s.replace(" ", "")):
        sign, core = ("-" if t.startswith("-") else "+"), t.lstrip("+-")
        if (ms := re.match(r"^(?:([a-z0-9]+)\*([1248])|([1248])\*([a-z0-9]+))$", core)):
            rn, sc = ms.group(1) or ms.group(4), ms.group(2) or ms.group(3)
            parts.append((sign, f"({bf._get(REG_MAP[rn][0])}) * {sc}" if rn in REG_MAP else core))
        elif core in REG_MAP:
            v_e = bf._get(REG_MAP[core][0])
            parts.append((sign, f"to_u64({v_e})" if v_e.startswith(('"', 'L"')) else v_e))
        elif re.match(r"^(?:0x[0-9a-f]+|\d+)$", core):
            parts.append((sign, fmt_hex(p_int(core))))
        else:
            parts.append((sign, core))
    if not parts:
        return "0", None, False
    expr = parts[0][1] if parts[0][0] == "+" else f"-{parts[0][1]}"
    for sg, tx in parts[1:]:
        expr += f" {sg} {tx}"
    return expr, None, True


def _split_low_merge(expr: str, mask: str) -> tuple[str, str] | None:
    """Unwrap `((BASE & ~mask) | static_cast<uint64_t>(static_cast<T>(INNER)))`."""
    e = expr.strip()
    if not (e.startswith("((") and e.endswith("))")): return None
    needle, depth, idx = f" & ~{mask}) | static_cast<uint64_t>(static_cast<", 0, -1
    for i, ch in enumerate(e):
        if ch == "(": depth += 1
        elif ch == ")": depth -= 1
        elif depth == 2 and e.startswith(needle, i): idx = i; break
    if idx < 0: return None
    rest = e[idx + len(needle):]
    gt = rest.find(">(")
    return (e[2:idx], rest[gt + 2:-3]) if (gt >= 0 and rest.endswith(")))")) else None


def read_op(bf: Any, op_s: str, width: int, target: str = "") -> str:
    sl = op_s.strip().lower()
    if sl in dl.HI_BYTE_REGS:
        return f"static_cast<uint8_t>(({bf._get(dl.HI_BYTE_REGS[sl])} >> 8) & 0xffU)"
    if sl in REG_MAP:
        cn, rw = REG_MAP[sl]
        val = bf._get(cn)
        if rw in (8, 16):
            sp = _split_low_merge(val, "0xffULL" if rw == 8 else "0xffffULL")
            if sp is not None:
                return f"static_cast<{WIDTH_TYPES[rw][0]}>({sp[1]})"
        return f"static_cast<{WIDTH_TYPES[rw][0]}>({val})" if (rw < 64 and not re.match(r"^(?:0x[0-9a-f]+|\d+)$", val)) else val
    if IMM_RE.match(sl):
        v = p_int(sl)
        if -0x100000000 < v <= -0x80000000:
            v &= (1 << max(width, 32)) - 1   # C++ reads `-0xffffffff` as unsigned int, i.e. as 1
        return fmt_hex(v)
    if (mm := MEM_RE.match(op_s.strip())):
        mw = PTR_WIDTH.get((mm.group(1) or "").lower(), width)
        ut = WIDTH_TYPES[mw][0]
        addr_e, rsp_d, is_fld = eval_addr(bf, mm.group(3), target)
        if addr_e.startswith("@imp:"):
            return import_value(bf, addr_e[5:])
        if target and (decode_real_literal(target) or decode_cstr_symbol(target, bf.data_syms)):
            return addr_e
        if rsp_d is not None:
            if not addr_e.startswith("local_"):
                return addr_e if mw == 64 else f"static_cast<{ut}>({addr_e})"
            sb = bf.slot_bits.get(rsp_d, 64)
            if mw == sb:
                return addr_e
            if mw < sb:
                return f"static_cast<{ut}>({addr_e})"
            return f"read_field<{ut}>(to_u64(&{addr_e}), 0x0)"
        if is_fld:
            bf.rules.add("EXPR-06_TYPED_OFFSET_FIELD")
            if (mb := _BASE_OFF_RE.match(addr_e)):
                off_v = p_int(mb.group(2) or "0x0")
                return f"{mb.group(1)}->{bf.type_fields[off_v][1]}" if off_v in bf.type_fields else f"read_field<{ut}>({mb.group(1)}, 0x{off_v:x})"
        return f"read_field<{ut}>({addr_e}, 0)"
    return op_s.strip()


def write_op(bf: Any, dst: str, expr: str, width: int, target: str = "") -> None:
    sl = dst.strip().lower()
    if sl in dl.HI_BYTE_REGS:
        cn = dl.HI_BYTE_REGS[sl]
        cur_v = bf.regs.get(cn, '0ULL')
        if cur_v.startswith(('"', 'L"')): cur_v = f"to_u64({cur_v})"
        new_e = f"(({cur_v} & ~0xff00ULL) | (static_cast<uint64_t>(static_cast<uint8_t>({expr})) << 8))"
        if len(new_e) > 140:
            bf.tmp_seq += 1
            tn = f"val_b{bf.bid}_{bf.tmp_seq}"
            bf.stmts.append(f"const uint64_t {tn} = to_u64({new_e}); (void){tn};")
            new_e = tn
        bf.regs[cn] = new_e
        bf.dirty_regs.add(cn)
        return
    if sl in REG_MAP:
        cn, rw = REG_MAP[sl]
        if rw == 32:
            expr = f"to_u64(static_cast<uint32_t>({expr}))"
        elif rw in (8, 16):
            mask = "0xffULL" if rw == 8 else "0xffffULL"
            cur_v = bf.regs.get(cn, '0ULL')
            if cur_v.startswith(('"', 'L"')): cur_v = f"to_u64({cur_v})"
            sp = _split_low_merge(cur_v, mask)
            if sp is not None:
                cur_v = sp[0]
            expr = f"(({cur_v} & ~{mask}) | static_cast<uint64_t>(static_cast<{WIDTH_TYPES[rw][0]}>({expr})))"
        if len(expr) > 140:
            bf.tmp_seq += 1
            tn = f"val_b{bf.bid}_{bf.tmp_seq}"
            bf.stmts.append(f"const uint64_t {tn} = to_u64({expr}); (void){tn};")
            expr = tn
        bf.regs[cn] = expr
        bf.dirty_regs.add(cn)
        return
    if (mm := MEM_RE.match(dst.strip())):
        mw = PTR_WIDTH.get((mm.group(1) or "").lower(), width)
        ut = WIDTH_TYPES[mw][0]
        addr_e, rsp_d, is_fld = eval_addr(bf, mm.group(3), target)
        if rsp_d is not None:
            if rsp_d >= 0x20 and rsp_d < 0x80 and (rsp_d - 0x20) % 8 == 0:
                bf.out_stack_args[rsp_d] = f"to_u64({expr})"
            if not addr_e.startswith("local_"):
                bf._flush_local(addr_e)
                if mw == 64:
                    bf.stmts.append(f"{addr_e} = to_u64({expr});")
                else:
                    mask = {8: "0xffULL", 16: "0xffffULL", 32: "0xffffffffULL"}[mw]
                    bf.stmts.append(f"{addr_e} = (({addr_e} & ~{mask}) | static_cast<uint64_t>(static_cast<{ut}>({expr})));")
                return
            bf._flush_stack_range(rsp_d, mw // 8)
            sb = bf.slot_bits.get(rsp_d, 64)
            if not bf.need_buf:
                bf.stmts.append(f"{addr_e} = to_u64({expr});" if mw == 64 else f"{addr_e} = to_u64(static_cast<{ut}>({expr}));")
            elif mw == sb and (rsp_d % (mw // 8) == 0):
                bf.stmts.append(f"{addr_e} = to_u64({expr});" if sb == 64 else f"{addr_e} = static_cast<{ut}>({expr});")
            else:
                val_e = f"to_u64({expr})" if mw == 64 else f"static_cast<{ut}>(to_u64({expr}))"
                bf.stmts.append(f"write_field<{ut}>(to_u64(&{addr_e}), 0x0, {val_e});")
            return
        if is_fld:
            bf.rules.add("EXPR-06_TYPED_OFFSET_FIELD")
            if (mb := _BASE_OFF_RE.match(addr_e)):
                off_v = p_int(mb.group(2) or "0x0")
                val = f"static_cast<{ut}>(to_u64({expr}))"
                bf.stmts.append(f"{mb.group(1)}->{bf.type_fields[off_v][1]} = {val};" if off_v in bf.type_fields else f"write_field<{ut}>({mb.group(1)}, 0x{off_v:x}, {val});")
                return
        bf.stmts.append(f"write_field<{ut}>({addr_e}, 0, static_cast<{ut}>(to_u64({expr})));")


def out_stack_arg(bf: Any, off: int) -> str:
    """Value of the outgoing argument at [rsp + off]; when another block stored it, read it back from its slot."""
    if off in bf.out_stack_args:
        return bf.out_stack_args[off]
    return f"to_u64({read_op(bf, f'qword ptr [rsp + 0x{off:x}]', 64)})" if off in getattr(bf, "stack_arg_stores", ()) else "0ULL"


def build_xmm_args_stmt(bf: Any, takes: frozenset[str] = frozenset(("xmm0", "xmm1", "xmm2", "xmm3"))) -> str:
    """Format `det_set_xmm_args(...)` for the registers the callee takes; empty when it takes none."""
    if not takes:
        return ""
    slots: list[str] = []
    for i in range(4):
        xn = f"xmm{i}"
        if xn not in takes or xn in bf.zero_xmms:
            slots.append("XmmReg{}")
        elif xn in bf.cross_xmms:
            slots.append(f"x_{xn}")
        else:
            slots.append("XmmReg{}")
    while slots and slots[-1] == "XmmReg{}":
        slots.pop()
    return f"det_set_xmm_args({', '.join(slots)});"


def emit_call(bf: Any, target_name: str, is_indirect: bool, fn_expr: str = "", insn_addr: int = 0) -> None:
    if not is_indirect and dl._sanitize_ident(target_name) in ("__chkstk", "_alloca_probe"):
        return  # stack probe: no observable effect on args/rax in lifted code
    bf._flush_loads()
    xmm_abi = bool(getattr(bf, "xmm_abi_active", False))
    sig = site_sig(getattr(bf, "xmm_sites", None), bf.bid, insn_addr)
    if xmm_abi and sig.takes:
        bf.stmts.append(build_xmm_args_stmt(bf, sig.takes))
    bf.zero_xmms.clear()
    bf.xmm_vals.clear()
    bf.has_call, bf.call_seq = True, bf.call_seq + 1
    rv = f"call_b{bf.bid}_{bf.call_seq}"
    a_list = [f"to_u64({bf.regs.get(r, '0')})" for r in ("r_rcx", "r_rdx", "r_r8", "r_r9")]
    arities = getattr(bf, "call_arities", None)
    n_args = (arities or {}).get((bf.bid, insn_addr), max([4] + [5 + (o - 0x20) // 8 for o in bf.out_stack_args]))
    a_list += [out_stack_arg(bf, 0x20 + 8 * i) for i in range(n_args - 4)]
    call_args = a_list[:n_args] + ["0ULL"] * max(0, n_args - len(a_list))
    is_void_call = False
    if is_indirect:
        bf.rules.add("ABI-06_INDIRECT_CALL")
        c_pfx = (", " + ", ".join(call_args)) if call_args else ""
        bf.stmts.append(f"uint64_t {rv} = call_fn_ptr({fn_expr}{c_pfx}); (void){rv};")
    else:
        cn = dl._sanitize_ident(target_name)
        if cn not in bf.ext_calls:
            bf.ext_calls.append(cn)
        if bf.call_resolver is not None:
            ce = bf.call_resolver(cn, call_args)
            if ce.startswith("@void:"):
                bf.stmts.append(f"{ce[6:]};")
                is_void_call = True
            else:
                bf.stmts.append(f"uint64_t {rv} = {ce}; (void){rv};")
        else:
            bf.stmts.append(f"uint64_t {rv} = (ops && ops->{cn}) ? ops->{cn}({', '.join(a_list[:4])}) : 0ULL; (void){rv};")
    if xmm_abi:
        # A repo callee that takes XMM arguments consumes them itself; only an unknown one may leave the flag set.
        clear = "det_call_ctx().has_xmm_args = false;" if sig.takes else ""
        live = getattr(bf, "xmm_ret_calls", None)
        if "xmm0" in bf.cross_xmms and sig.returns and (live is None or (bf.bid, insn_addr) in live):
            bf.stmts.append((clear + " x_xmm0 = det_xmm_ret();").strip())
            bf.xmm_vals["xmm0"] = ("reg", "x_xmm0")
        elif clear:
            bf.stmts.append(clear)
    if not is_void_call:
        bf.regs["r_rax"] = rv
        bf.dirty_regs.add("r_rax")
    bf.out_stack_args.clear()
