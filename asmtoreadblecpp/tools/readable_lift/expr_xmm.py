#!/usr/bin/env python3
"""expr_xmm.py -- Scalar/16-byte XMM moves, zeroing, and cross-block XMM state.
Split out of expr_fold_ext.py. Zero AI / Zero API.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

_XMM_RE = re.compile(r"^xmm(?:[0-9]|1[0-5])$")

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import det_lifter as dl  # noqa: E402
from .cfg_ir import MEM_RE  # noqa: E402
from .expr_fp import FP_XMM_OPS, real_literal_expr, step_fp_xmm  # noqa: E402
from .expr_simd import step_simd_int  # noqa: E402

REG_MAP, WIDTH_TYPES = dl.REG_MAP, dl.WIDTH_TYPES
_FULL_XMM_MOV = ("movups", "movaps", "movupd", "movapd", "movdqu", "movdqa")
_ALL_XMM_MOV = _FULL_XMM_MOV + ("movsd", "movss", "movq", "movd")


def _xmm_var(nm: str) -> str:
    return f"x_{nm.lower()}"


def step_xmm_ext(bf: Any, op: str, ps: list[str], tgt: str) -> bool:
    """Handle scalar/16-byte XMM moves, zeroing, SSE2 integer, and FP ops."""
    if op in ("xorps", "xorpd", "pxor") and len(ps) == 2:
        d, s = ps[0].lower(), ps[1].lower()
        if _XMM_RE.match(d) and d == s:
            bf.zero_xmms.add(d)
            bf.xmm_vals[d] = ("zero", "0")
            if d in bf.cross_xmms:
                bf.stmts.append(f"std::memset(&{_xmm_var(d)}, 0, 16);")
            return True
    if step_simd_int(bf, op, ps, tgt):
        return True
    if op in FP_XMM_OPS:
        return step_fp_xmm(bf, op, ps, tgt)
    if op in ("movlps", "movlpd", "movhps", "movhpd") and len(ps) == 2:
        dl_s, sl_s = ps[0].lower(), ps[1].lower()
        lane = 1 if op in ("movhps", "movhpd") else 0
        acc = "hi64" if lane == 1 else "lo64"
        if _XMM_RE.match(dl_s) and (mm := MEM_RE.match(ps[1])):
            addr_e, rsp_d, _ = bf._eval_addr(mm.group(3), tgt)
            src_p = f"to_u64(&{addr_e})" if rsp_d is not None else addr_e
            if src_p == "rip_sym" or src_p.startswith("@imp:"):
                bf.unsupported.append(op); return True
            bf.zero_xmms.discard(dl_s); bf.xmm_vals[dl_s] = ("reg", _xmm_var(dl_s))
            bf.stmts.append(f"{_xmm_var(dl_s)}.set_lane<uint64_t>({lane}, read_field<uint64_t>({src_p}, 0x0));")
            bf.rules.add("MEM-02_XMM_MEMORY_COPY"); return True
        if _XMM_RE.match(sl_s) and (mm := MEM_RE.match(ps[0])):
            bf._flush_loads()
            addr_e, rsp_d, _ = bf._eval_addr(mm.group(3), tgt)
            dst_p = f"to_u64(&{addr_e})" if rsp_d is not None else addr_e
            if dst_p == "rip_sym" or dst_p.startswith("@imp:"):
                bf.unsupported.append(op); return True
            bf.stmts.append(f"write_field<uint64_t>({dst_p}, 0x0, {_xmm_var(sl_s)}.{acc}());")
            bf.rules.add("MEM-02_XMM_MEMORY_COPY"); return True
        bf.unsupported.append(op); return True
    if op in ("movlhps", "movhlps") and len(ps) == 2:
        dl_s, sl_s = ps[0].lower(), ps[1].lower()
        if _XMM_RE.match(dl_s) and _XMM_RE.match(sl_s):
            bf.zero_xmms.discard(dl_s); bf.xmm_vals[dl_s] = ("reg", _xmm_var(dl_s))
            if op == "movlhps":
                bf.stmts.append(f"{_xmm_var(dl_s)}.set_lane<uint64_t>(1, {_xmm_var(sl_s)}.lo64());")
            else:
                bf.stmts.append(f"{_xmm_var(dl_s)}.set_lane<uint64_t>(0, {_xmm_var(sl_s)}.hi64());")
            bf.rules.add("SIMD-06_XMM_LANE_SHIFT_UNPACK"); return True
        bf.unsupported.append(op); return True
    if op in _ALL_XMM_MOV and len(ps) == 2:
        d, s = ps[0], ps[1]
        dl_s, sl_s = d.lower(), s.lower()
        sz = 8 if op in ("movsd", "movq") else (4 if op in ("movss", "movd") else 16)
        if _XMM_RE.match(dl_s) and (mm := MEM_RE.match(s)):
            rl = real_literal_expr(tgt, sz) if sz in (4, 8) else None
            if rl is not None:
                ft = "float" if sz == 4 else "double"
                setter = "set_f32" if sz == 4 else "set_f64"
                bf.zero_xmms.discard(dl_s)
                bf.rules.add("EXPR-05_RIP_CONST_OR_STRING")
                if dl_s in bf.cross_xmms:
                    bf.xmm_vals[dl_s] = ("reg", _xmm_var(dl_s))
                    bf.stmts.append(f"{_xmm_var(dl_s)} = XmmReg{{}}; {_xmm_var(dl_s)}.{setter}(0, {rl});")
                else:
                    bf.xmm_vals[dl_s] = ("const_fp", f"{ft}|{rl}")
                return True
            if tgt.startswith("__xmm@") and len(tgt) == 38:
                hx = tgt[6:].lower()
                bf.zero_xmms.discard(dl_s)
                bf.rules.add("EXPR-05_RIP_CONST_OR_STRING")
                if sz == 16:
                    bf.xmm_vals[dl_s] = ("const", f"0x{hx[16:]}ULL,0x{hx[:16]}ULL")
                    if dl_s in bf.cross_xmms:
                        bf.stmts.append(f"{_xmm_var(dl_s)}.set64(0x{hx[16:]}ULL, 0x{hx[:16]}ULL);")
                elif sz == 8:
                    bf.xmm_vals[dl_s] = ("const", f"0x{hx[16:]}ULL,0x0ULL")
                    if dl_s in bf.cross_xmms:
                        bf.stmts.append(f"{_xmm_var(dl_s)} = XmmReg{{}}; {_xmm_var(dl_s)}.set_lane<uint64_t>(0, 0x{hx[16:]}ULL);")
                else:
                    bf.xmm_vals[dl_s] = ("const", f"0x{hx[24:]}ULL,0x0ULL")
                    if dl_s in bf.cross_xmms:
                        bf.stmts.append(f"{_xmm_var(dl_s)} = XmmReg{{}}; {_xmm_var(dl_s)}.set_lane<uint32_t>(0, 0x{hx[24:]}U);")
                return True
            addr_e, rsp_d, is_fld = bf._eval_addr(mm.group(3), tgt)
            if rsp_d is None and addr_e != "rip_sym" and not addr_e.startswith("@imp:"):
                bf.xmm_vals[dl_s] = ("mem", f"{addr_e}|{sz}")
                bf.zero_xmms.discard(dl_s)
                if dl_s in bf.cross_xmms:
                    if sz < 16:
                        bf.stmts.append(f"{_xmm_var(dl_s)} = XmmReg{{}}; std::memcpy(&{_xmm_var(dl_s)}, reinterpret_cast<const void*>(static_cast<uintptr_t>({addr_e})), {sz});")
                    else:
                        bf.stmts.append(f"std::memcpy(&{_xmm_var(dl_s)}, reinterpret_cast<const void*>(static_cast<uintptr_t>({addr_e})), 16);")
                bf.rules.add("MEM-02_XMM_MEMORY_COPY")
                return True
            if rsp_d is not None:
                bf.xmm_vals[dl_s] = ("mem", f"to_u64(&{addr_e})|{sz}")
                bf.zero_xmms.discard(dl_s)
                if dl_s in bf.cross_xmms:
                    if sz < 16:
                        bf.stmts.append(f"{_xmm_var(dl_s)} = XmmReg{{}}; std::memcpy(&{_xmm_var(dl_s)}, &{addr_e}, {sz});")
                    else:
                        bf.stmts.append(f"std::memcpy(&{_xmm_var(dl_s)}, &{addr_e}, 16);")
                return True
            bf.unsupported.append(op)
            return True
        if _XMM_RE.match(sl_s) and (mm := MEM_RE.match(d)):
            bf._flush_loads()
            addr_e, rsp_d, _is_fld = bf._eval_addr(mm.group(3), tgt)
            dst_ptr = f"to_u64(&{addr_e})" if rsp_d is not None else addr_e
            if sl_s in bf.zero_xmms:
                bf.stmts.append(f"write_field_zero({dst_ptr}, 0x0, {sz});")
                bf.rules.add("MEM-01_CONTIGUOUS_ZERO_INIT")
                return True
            if sl_s in bf.cross_xmms:
                bf.rules.add("MEM-02_XMM_MEMORY_COPY")
                bf.stmts.append(f"std::memmove(reinterpret_cast<void*>(static_cast<uintptr_t>({dst_ptr})), &{_xmm_var(sl_s)}, {sz});")
                return True
            xv = bf.xmm_vals.get(sl_s)
            if xv and xv[0] == "const_fp":
                ft, lit = xv[1].split("|", 1)
                bf.rules.add("MEM-02_XMM_MEMORY_COPY")
                w = 4 if ft == "float" else 8
                if sz > w:  # the load zeroed the upper lanes, and the store writes them
                    bf.stmts.append(f"write_field<XmmReg>({dst_ptr}, 0x0, xmm_from_f{8 * w}({lit}));" if sz == 16 else
                                    f"write_field<uint64_t>({dst_ptr}, 0x0, xmm_from_f32({lit}).lo64());")
                    return True
                bf.stmts.append(f"write_field<{ft}>({dst_ptr}, 0x0, {lit});")
                return True
            if xv and xv[0] == "const":
                lo64, hi64 = xv[1].split(",")
                bf.rules.add("MEM-02_XMM_MEMORY_COPY")
                bf.stmts.append(f"write_field<uint64_t>({dst_ptr}, 0x0, {lo64});")
                if sz == 16:
                    bf.stmts.append(f"write_field<uint64_t>({dst_ptr}, 0x8, {hi64});")
                return True
            if xv and xv[0] == "mem":
                src_p, src_sz_s = xv[1].split("|")
                cp_sz = min(sz, int(src_sz_s))
                if sz > cp_sz:
                    lo = f"read_field<uint{8 * cp_sz}_t>({src_p}, 0x0)"
                    bf.stmts.append(f"write_field<XmmReg>({dst_ptr}, 0x0, xmm_const64({lo}, 0ULL));" if sz == 16 else f"write_field<uint64_t>({dst_ptr}, 0x0, {lo});")
                    return True
                bf.rules.add("MEM-02_XMM_MEMORY_COPY")
                bf.stmts.append(f"std::memmove(reinterpret_cast<void*>(static_cast<uintptr_t>({dst_ptr})), reinterpret_cast<const void*>(static_cast<uintptr_t>({src_p})), {cp_sz});")
                return True
            if xv and xv[0] == "gpr":
                if sz == 16:
                    bf.stmts.append(f"write_field_zero({dst_ptr}, 0x0, 16); write_field<uint64_t>({dst_ptr}, 0x0, to_u64({xv[1]}));")
                else:
                    ut = WIDTH_TYPES[sz * 8][0]
                    bf.stmts.append(f"write_field<{ut}>({dst_ptr}, 0x0, static_cast<{ut}>({xv[1]}));")
                return True
            bf.unsupported.append(op)
            return True
        if _XMM_RE.match(dl_s) and sl_s in REG_MAP:
            gval = bf._read(s, sz * 8, tgt)
            bf.xmm_vals[dl_s] = ("gpr", gval)
            bf.zero_xmms.discard(dl_s)
            if dl_s in bf.cross_xmms:
                ut = WIDTH_TYPES[sz * 8][0]
                bf.stmts.append(f"{{ const {ut} _gv = static_cast<{ut}>({gval}); std::memset(&{_xmm_var(dl_s)}, 0, 16); std::memcpy(&{_xmm_var(dl_s)}, &_gv, {sz}); }}")
            return True
        if dl_s in REG_MAP and _XMM_RE.match(sl_s):
            xv = bf.xmm_vals.get(sl_s)
            if xv and xv[0] == "reg":
                ut = WIDTH_TYPES[sz * 8][0]
                bf.tmp_seq += 1; tn = f"xm_b{bf.bid}_{bf.tmp_seq}"
                bf.stmts.append(f"{ut} {tn} = 0; std::memcpy(&{tn}, &{xv[1]}, {sz});")
                bf._write(d, tn, sz * 8, tgt); return True
            if xv and xv[0] == "gpr":
                bf._write(d, xv[1], sz * 8, tgt); return True
            if xv and xv[0] == "zero":
                bf._write(d, "0", sz * 8, tgt); return True
            if xv and xv[0] == "mem":
                src_p, _ = xv[1].split("|")
                bf._write(d, f"read_field<{WIDTH_TYPES[sz * 8][0]}>({src_p}, 0x0)", sz * 8, tgt); return True
            if sl_s in bf.cross_xmms:
                ut = WIDTH_TYPES[sz * 8][0]
                bf.tmp_seq += 1; tn = f"xm_b{bf.bid}_{bf.tmp_seq}"
                bf.stmts.append(f"{ut} {tn} = 0; std::memcpy(&{tn}, &{_xmm_var(sl_s)}, {sz});")
                bf._write(d, tn, sz * 8, tgt); return True
            bf.unsupported.append(op); return True
        if _XMM_RE.match(dl_s) and _XMM_RE.match(sl_s):
            if op == "movss" and dl_s in bf.cross_xmms:
                bf.zero_xmms.discard(dl_s); bf.xmm_vals[dl_s] = ("reg", _xmm_var(dl_s))
                rhs = "0U" if sl_s in bf.zero_xmms else f"{_xmm_var(sl_s)}.lane<uint32_t>(0)"
                bf.stmts.append(f"{_xmm_var(dl_s)}.set_lane<uint32_t>(0, {rhs});")
                return True
            if op == "movsd" and dl_s in bf.cross_xmms:
                bf.zero_xmms.discard(dl_s); bf.xmm_vals[dl_s] = ("reg", _xmm_var(dl_s))
                rhs = "0ULL" if sl_s in bf.zero_xmms else f"{_xmm_var(sl_s)}.lo64()"
                bf.stmts.append(f"{_xmm_var(dl_s)}.set_lane<uint64_t>(0, {rhs});")
                return True
            if op == "movq" and dl_s in bf.cross_xmms:
                if sl_s in bf.zero_xmms:
                    bf.zero_xmms.add(dl_s); bf.xmm_vals[dl_s] = ("zero", "0")
                    bf.stmts.append(f"std::memset(&{_xmm_var(dl_s)}, 0, 16);")
                else:
                    bf.zero_xmms.discard(dl_s); bf.xmm_vals[dl_s] = ("reg", _xmm_var(dl_s))
                    bf.stmts.append(f"{{ const uint64_t _lo = {_xmm_var(sl_s)}.lo64(); {_xmm_var(dl_s)} = XmmReg{{}}; {_xmm_var(dl_s)}.set_lane<uint64_t>(0, _lo); }}")
                return True
            if op == "movd" and dl_s in bf.cross_xmms:
                if sl_s in bf.zero_xmms:
                    bf.zero_xmms.add(dl_s); bf.xmm_vals[dl_s] = ("zero", "0")
                    bf.stmts.append(f"std::memset(&{_xmm_var(dl_s)}, 0, 16);")
                else:
                    bf.zero_xmms.discard(dl_s); bf.xmm_vals[dl_s] = ("reg", _xmm_var(dl_s))
                    bf.stmts.append(f"{{ const uint32_t _lo = {_xmm_var(sl_s)}.lane<uint32_t>(0); {_xmm_var(dl_s)} = XmmReg{{}}; {_xmm_var(dl_s)}.set_lane<uint32_t>(0, _lo); }}")
                return True
            if sl_s in bf.zero_xmms:
                bf.zero_xmms.add(dl_s); bf.xmm_vals[dl_s] = ("zero", "0")
                if dl_s in bf.cross_xmms: bf.stmts.append(f"std::memset(&{_xmm_var(dl_s)}, 0, 16);")
            elif sl_s in bf.xmm_vals and bf.xmm_vals[sl_s][0] == "reg":
                bf.zero_xmms.discard(dl_s); bf.xmm_vals[dl_s] = ("reg", _xmm_var(dl_s))
                bf.stmts.append(f"{_xmm_var(dl_s)} = {_xmm_var(sl_s)};")
            elif sl_s in bf.xmm_vals:
                bf.zero_xmms.discard(dl_s); bf.xmm_vals[dl_s] = bf.xmm_vals[sl_s]
                if dl_s in bf.cross_xmms and sl_s in bf.cross_xmms:
                    bf.stmts.append(f"{_xmm_var(dl_s)} = {_xmm_var(sl_s)};")
            elif dl_s in bf.cross_xmms:
                bf.zero_xmms.discard(dl_s); bf.xmm_vals[dl_s] = ("reg", _xmm_var(dl_s))
                bf.stmts.append(f"{_xmm_var(dl_s)} = {_xmm_var(sl_s)};")
            else:
                bf.unsupported.append(op)
            return True
    bf.unsupported.append(op)
    return True
