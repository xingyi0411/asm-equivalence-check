#!/usr/bin/env python3
"""expr_fp.py -- Scalar & packed SSE/SSE2 FP32/FP64 ops, shuffles, compares,
and conversions on XmmReg for readable_lift. Zero AI / Zero API.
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
from .cfg_ir import IMM_RE, MEM_RE, REAL_RE, decode_real_literal  # noqa: E402

_XMM_RE = re.compile(r"^xmm(?:[0-9]|1[0-5])$")
_CMP_PRED_RE = re.compile(r"^cmp(eq|lt|le|unord|neq|nlt|nle|ord)(ps|pd|ss|sd)$")
_PRED_MODES = {"eq": 0, "lt": 1, "le": 2, "unord": 3, "neq": 4, "nlt": 8, "nle": 5, "ord": 6}
_IMM_PRED_MODES = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 8, 6: 5, 7: 6}

_SCALAR_ARITH = {
    "addss": ("float", "+"), "subss": ("float", "-"), "mulss": ("float", "*"), "divss": ("float", "/"),
    "addsd": ("double", "+"), "subsd": ("double", "-"), "mulsd": ("double", "*"), "divsd": ("double", "/"),
}
_PACKED_ARITH = {
    "addps": ("float", "add", "false"), "subps": ("float", "add", "true"),
    "addpd": ("double", "add", "false"), "subpd": ("double", "add", "true"),
    "mulps": ("float", "mul", ""), "divps": ("float", "div", ""),
    "mulpd": ("double", "mul", ""), "divpd": ("double", "div", ""),
    "minps": ("float", "minmax", "false"), "maxps": ("float", "minmax", "true"),
    "minpd": ("double", "minmax", "false"), "maxpd": ("double", "minmax", "true"),
}
_UNPCK_FP = {
    "unpcklps": ("float", "false"), "unpckhps": ("float", "true"),
    "unpcklpd": ("double", "false"), "unpckhpd": ("double", "true"),
}
_CMP_PRED_OPS = frozenset(
    f"cmp{p}{s}" for p in ("eq", "lt", "le", "unord", "neq", "nlt", "nle", "ord") for s in ("ps", "pd", "ss", "sd")
)

FP_XMM_OPS = frozenset({
    *_SCALAR_ARITH, *_PACKED_ARITH, *_UNPCK_FP, *_CMP_PRED_OPS,
    "minss", "maxss", "sqrtss", "rsqrtss", "rcpss", "minsd", "maxsd", "sqrtsd",
    "sqrtps", "rsqrtps", "rcpps", "sqrtpd",
    "shufps", "shufpd", "movmskps", "movmskpd", "pinsrw", "pextrw",
    "ucomiss", "comiss", "ucomisd", "comisd", "cmpps", "cmppd", "cmpss", "cmpsd",
    "cvtsi2ss", "cvtsi2sd", "cvttss2si", "cvttsd2si", "cvtss2si", "cvtsd2si",
    "cvtsd2ss", "cvtss2sd", "cvtdq2ps", "cvtdq2pd", "cvttps2dq", "cvtps2dq",
    "cvttpd2dq", "cvtpd2ps", "cvtps2pd",
})

UCOMI_MODE = {
    "e": 0, "z": 0, "le": 0, "ng": 0,
    "ne": 1, "nz": 1, "g": 1, "nle": 1,
    "b": 2, "c": 2, "nae": 2,
    "ae": 3, "nb": 3, "nc": 3,
    "be": 4, "na": 4,
    "a": 5, "nbe": 5,
    "p": 6, "pe": 6,
    "np": 7, "po": 7,
}


def _xv(nm: str) -> str:
    return f"x_{nm.lower()}"


def _p_int(s: str) -> int:
    return int(s, 16) if "0x" in s.lower() else int(s)


def real_literal_expr(tgt: str, want_bytes: int) -> str | None:
    """Return bit-exact C++ float/double expr for MSVC `__real@` symbols."""
    m = REAL_RE.match(tgt)
    if not m:
        return None
    hx = m.group(1).lower()
    if len(hx) == 8 and want_bytes == 4:
        return f"f32_from_bits(0x{hx}U)" if hx == "80000000" else decode_real_literal(tgt)
    if len(hx) == 16 and want_bytes == 8:
        return f"f64_from_bits(0x{hx}ULL)" if hx == "8000000000000000" else decode_real_literal(tgt)
    if len(hx) == 8 and want_bytes == 8:
        return f"static_cast<double>(f32_from_bits(0x{hx}U))"
    if len(hx) == 16 and want_bytes == 4:
        return f"f32_from_bits(0x{hx[8:]}U)"
    return None


def _src_scalar_expr(bf: Any, src_s: str, tgt: str, ft: str) -> str | None:
    sl = src_s.strip().lower()
    if _XMM_RE.match(sl):
        return f"{_xv(sl)}.{'f32' if ft == 'float' else 'f64'}(0)"
    mm = MEM_RE.match(src_s.strip())
    if not mm:
        return None
    wb = 4 if ft == "float" else 8
    rl = real_literal_expr(tgt, wb)
    if rl is not None:
        bf.rules.add("EXPR-05_RIP_CONST_OR_STRING")
        return rl
    if tgt.startswith("__xmm@") and len(tgt) == 38:
        hx = tgt[6:].lower()
        bf.rules.add("EXPR-05_RIP_CONST_OR_STRING")
        return f"f64_from_bits(0x{hx[16:]}ULL)" if wb == 8 else f"f32_from_bits(0x{hx[24:]}U)"
    addr_e, rsp_d, _ = bf._eval_addr(mm.group(3), tgt)
    if rsp_d is not None:
        return f"read_field<{ft}>(to_u64(&{addr_e}), 0x0)"
    if addr_e != "rip_sym" and not addr_e.startswith("@imp:"):
        return f"read_field<{ft}>({addr_e}, 0x0)"
    return None


def _src_xmm_expr(bf: Any, src_s: str, tgt: str, width_bytes: int = 16) -> str | None:
    sl = src_s.strip().lower()
    if _XMM_RE.match(sl):
        return _xv(sl)
    mm = MEM_RE.match(src_s.strip())
    if not mm:
        return None
    if width_bytes in (4, 8):
        ft = "float" if width_bytes == 4 else "double"
        sc = _src_scalar_expr(bf, src_s, tgt, ft)
        if sc is not None:
            fn = "xmm_from_f32" if width_bytes == 4 else "xmm_from_f64"
            return f"{fn}({sc})"
        return None
    if tgt.startswith("__xmm@") and len(tgt) == 38:
        hx = tgt[6:].lower()
        bf.rules.add("EXPR-05_RIP_CONST_OR_STRING")
        return f"xmm_const64(0x{hx[16:]}ULL, 0x{hx[:16]}ULL)"
    addr_e, rsp_d, _ = bf._eval_addr(mm.group(3), tgt)
    if rsp_d is not None:
        return f"xmm_load128_ptr(&{addr_e})"
    if addr_e != "rip_sym" and not addr_e.startswith("@imp:"):
        return f"xmm_load128({addr_e})"
    return None


def _mark_dst(bf: Any, dl_s: str) -> str:
    dv = _xv(dl_s)
    bf.zero_xmms.discard(dl_s)
    bf.xmm_vals[dl_s] = ("reg", dv)
    return dv


def step_fp_xmm(bf: Any, op: str, ps: list[str], tgt: str) -> bool:
    """Emit exact portable C++17 semantics for SSE/SSE2 FP32/FP64 instructions."""
    if op not in FP_XMM_OPS:
        return False

    if op in ("ucomiss", "comiss", "ucomisd", "comisd") and len(ps) == 2:
        ft = "float" if op.endswith("ss") else "double"
        dl_s = ps[0].lower()
        rhs = _src_scalar_expr(bf, ps[1], tgt, ft)
        if not _XMM_RE.match(dl_s) or rhs is None:
            bf.unsupported.append(op); return True
        lhs = f"{_xv(dl_s)}.{'f32' if ft == 'float' else 'f64'}(0)"
        bf.tmp_seq += 1
        ta, tb = f"uca_b{bf.bid}_{bf.tmp_seq}", f"ucb_b{bf.bid}_{bf.tmp_seq}"
        bf.stmts.append(f"const {ft} {ta} = {lhs}; const {ft} {tb} = {rhs}; (void){ta}; (void){tb};")
        bf.last_flags = ("ucomi_f32" if ft == "float" else "ucomi_f64", ta, tb, 32 if ft == "float" else 64)
        bf.rules.add("EXPR-27_UCOMISS_IEEE_FLAGS")
        return True

    if op in _SCALAR_ARITH and len(ps) == 2:
        ft, sym = _SCALAR_ARITH[op]
        dl_s = ps[0].lower()
        rhs = _src_scalar_expr(bf, ps[1], tgt, ft)
        if not _XMM_RE.match(dl_s) or rhs is None:
            bf.unsupported.append(op); return True
        dv = _mark_dst(bf, dl_s)
        acc, setter = ("f32", "set_f32") if ft == "float" else ("f64", "set_f64")
        bf.rules.add("SIMD-17_SSE_FP_SCALAR_PACKED_ALU")
        bf.stmts.append(f"{dv}.{setter}(0, static_cast<{ft}>({dv}.{acc}(0) {sym} {rhs}));")
        return True

    if op in ("minss", "maxss", "minsd", "maxsd", "sqrtss", "sqrtsd", "rsqrtss", "rcpss") and len(ps) == 2:
        ft = "float" if op.endswith("ss") else "double"
        dl_s = ps[0].lower()
        rhs = _src_scalar_expr(bf, ps[1], tgt, ft)
        if not _XMM_RE.match(dl_s) or rhs is None:
            bf.unsupported.append(op); return True
        dv = _mark_dst(bf, dl_s)
        acc, setter = ("f32", "set_f32") if ft == "float" else ("f64", "set_f64")
        bf.rules.add("SIMD-17_SSE_FP_SCALAR_PACKED_ALU")
        if op.startswith("sqrt"):
            bf.stmts.append(f"{dv}.{setter}(0, static_cast<{ft}>(std::sqrt({rhs})));")
        elif op == "rsqrtss":
            bf.stmts.append(f"{{ float _sv = std::sqrt({rhs}); {dv}.set_f32(0, (_sv != 0.0f) ? (1.0f / _sv) : 0.0f); }}")
        elif op == "rcpss":
            bf.stmts.append(f"{{ float _rv = {rhs}; {dv}.set_f32(0, (_rv != 0.0f) ? (1.0f / _rv) : 0.0f); }}")
        else:
            cmp_s = ">" if op.startswith("max") else "<"
            bf.stmts.append(f"{{ {ft} _av = {dv}.{acc}(0), _bv = {rhs}; {dv}.{setter}(0, (_av {cmp_s} _bv) ? _av : _bv); }}")
        return True

    if op in _PACKED_ARITH and len(ps) == 2:
        ft, fn, extra = _PACKED_ARITH[op]
        dl_s = ps[0].lower()
        sx = _src_xmm_expr(bf, ps[1], tgt)
        if not _XMM_RE.match(dl_s) or sx is None:
            bf.unsupported.append(op); return True
        dv = _mark_dst(bf, dl_s)
        args = f"{dv}, {sx}, {extra}" if extra else f"{dv}, {sx}"
        bf.rules.add("SIMD-17_SSE_FP_SCALAR_PACKED_ALU")
        bf.stmts.append(f"{dv} = xmm_{fn}<{ft}>({args});")
        return True

    if op in ("sqrtps", "sqrtpd", "rsqrtps", "rcpps") and len(ps) == 2:
        dl_s = ps[0].lower()
        sx = _src_xmm_expr(bf, ps[1], tgt)
        if not _XMM_RE.match(dl_s) or sx is None:
            bf.unsupported.append(op); return True
        dv = _mark_dst(bf, dl_s)
        bf.rules.add("SIMD-17_SSE_FP_SCALAR_PACKED_ALU")
        if op == "sqrtps": bf.stmts.append(f"{dv} = xmm_sqrt<float>({sx}, false);")
        elif op == "sqrtpd": bf.stmts.append(f"{dv} = xmm_sqrt<double>({sx}, false);")
        elif op == "rsqrtps": bf.stmts.append(f"{dv} = xmm_rsqrt({sx}, false);")
        else: bf.stmts.append(f"{dv} = xmm_rcp({sx}, false);")
        return True

    if op in ("shufps", "shufpd") and len(ps) == 3:
        dl_s = ps[0].lower()
        sx = _src_xmm_expr(bf, ps[1], tgt)
        if not _XMM_RE.match(dl_s) or sx is None or not IMM_RE.match(ps[2].strip().lower()):
            bf.unsupported.append(op); return True
        dv = _mark_dst(bf, dl_s)
        imm = _p_int(ps[2]) & 0xFF
        bf.rules.add("SIMD-17_SSE_FP_SCALAR_PACKED_ALU")
        bf.stmts.append(f"{dv} = xmm_{op}({dv}, {sx}, {imm}U);")
        return True

    if op in _UNPCK_FP and len(ps) == 2:
        ft, hi = _UNPCK_FP[op]
        dl_s = ps[0].lower()
        sx = _src_xmm_expr(bf, ps[1], tgt)
        if not _XMM_RE.match(dl_s) or sx is None:
            bf.unsupported.append(op); return True
        dv = _mark_dst(bf, dl_s)
        bf.rules.add("SIMD-06_XMM_LANE_SHIFT_UNPACK")
        bf.stmts.append(f"{dv} = xmm_unpck<{ft}>({dv}, {sx}, {hi});")
        return True

    if op in ("movmskps", "movmskpd") and len(ps) == 2 and _XMM_RE.match(ps[1].lower()):
        bf.tmp_seq += 1
        mn = f"pm_b{bf.bid}_{bf.tmp_seq}"
        bf.rules.add("SIMD-17_SSE_FP_SCALAR_PACKED_ALU")
        bf.stmts.append(f"const uint32_t {mn} = static_cast<uint32_t>(xmm_{op}({_xv(ps[1])}));")
        bf._write(ps[0], mn, 32, tgt)
        return True

    if op == "pextrw" and len(ps) == 3 and _XMM_RE.match(ps[1].lower()) and IMM_RE.match(ps[2].strip().lower()):
        lane = _p_int(ps[2]) & 7
        bf.rules.add("SIMD-06_XMM_LANE_SHIFT_UNPACK")
        bf._write(ps[0], f"{_xv(ps[1])}.lane<uint16_t>({lane})", 32, tgt)
        return True

    if op == "pinsrw" and len(ps) == 3 and _XMM_RE.match(ps[0].lower()) and IMM_RE.match(ps[2].strip().lower()):
        dv = _mark_dst(bf, ps[0].lower())
        lane = _p_int(ps[2]) & 7
        bf.rules.add("SIMD-06_XMM_LANE_SHIFT_UNPACK")
        bf.stmts.append(f"{dv}.set_lane<uint16_t>({lane}, static_cast<uint16_t>({bf._read(ps[1], 16, tgt)}));")
        return True

    if (mc := _CMP_PRED_RE.match(op)) and len(ps) == 2:
        pred, suf = mc.group(1), mc.group(2)
        dl_s = ps[0].lower()
        ft, sc = ("float" if suf in ("ps", "ss") else "double"), suf in ("ss", "sd")
        sx = _src_xmm_expr(bf, ps[1], tgt, (4 if ft == "float" else 8) if sc else 16)
        if not _XMM_RE.match(dl_s) or sx is None:
            bf.unsupported.append(op); return True
        dv = _mark_dst(bf, dl_s)
        bf.rules.add("SIMD-17_SSE_FP_SCALAR_PACKED_ALU")
        bf.stmts.append(f"{dv} = xmm_cmp<{ft}>({dv}, {sx}, {_PRED_MODES[pred]}, {'true' if sc else 'false'});")
        return True

    if op in ("cmpps", "cmppd", "cmpss", "cmpsd") and len(ps) == 3 and IMM_RE.match(ps[2].strip().lower()):
        dl_s = ps[0].lower()
        ft, sc = ("float" if op in ("cmpps", "cmpss") else "double"), op in ("cmpss", "cmpsd")
        sx = _src_xmm_expr(bf, ps[1], tgt, (4 if ft == "float" else 8) if sc else 16)
        if not _XMM_RE.match(dl_s) or sx is None:
            bf.unsupported.append(op); return True
        dv = _mark_dst(bf, dl_s)
        bf.rules.add("SIMD-17_SSE_FP_SCALAR_PACKED_ALU")
        bf.stmts.append(f"{dv} = xmm_cmp<{ft}>({dv}, {sx}, {_IMM_PRED_MODES[_p_int(ps[2]) & 7]}, {'true' if sc else 'false'});")
        return True

    return _step_fp_cvt(bf, op, ps, tgt)


def _step_fp_cvt(bf: Any, op: str, ps: list[str], tgt: str) -> bool:
    if len(ps) != 2:
        bf.unsupported.append(op); return True
    dl_s = ps[0].lower()
    if op in ("cvtsi2ss", "cvtsi2sd") and _XMM_RE.match(dl_s):
        w = dl._op_width(ps[1], ps[1])
        ft, (_, st) = ("float" if op.endswith("ss") else "double"), dl.WIDTH_TYPES[w]
        dv = _mark_dst(bf, dl_s)
        bf.rules.add("SIMD-17_SSE_FP_SCALAR_PACKED_ALU")
        bf.stmts.append(f"{dv}.set_{'f32' if ft == 'float' else 'f64'}(0, static_cast<{ft}>(static_cast<{st}>({bf._read(ps[1], w, tgt)})));")
        return True
    if op in ("cvttss2si", "cvttsd2si", "cvtss2si", "cvtsd2si"):
        w = dl._op_width(ps[0], ps[0])
        ft, (_, st) = ("float" if op.endswith("ss2si") else "double"), dl.WIDTH_TYPES[w]
        sc = _src_scalar_expr(bf, ps[1], tgt, ft)
        if sc is None:
            bf.unsupported.append(op); return True
        arg = f"std::nearbyint({sc})" if not op.startswith("cvtt") else sc
        bf.rules.add("SIMD-17_SSE_FP_SCALAR_PACKED_ALU")
        bf._write(ps[0], f"static_cast<{st}>(f2i_trunc<{st}>({arg}))", w, tgt)
        return True
    if op in ("cvtsd2ss", "cvtss2sd") and _XMM_RE.match(dl_s):
        s_ft, d_ft = ("double", "float") if op == "cvtsd2ss" else ("float", "double")
        sc = _src_scalar_expr(bf, ps[1], tgt, s_ft)
        if sc is None:
            bf.unsupported.append(op); return True
        dv = _mark_dst(bf, dl_s)
        bf.rules.add("SIMD-17_SSE_FP_SCALAR_PACKED_ALU")
        bf.stmts.append(f"{dv}.set_{'f32' if d_ft == 'float' else 'f64'}(0, static_cast<{d_ft}>({sc}));")
        return True
    if op in ("cvtdq2ps", "cvttps2dq", "cvtps2dq", "cvtdq2pd", "cvttpd2dq", "cvtpd2ps", "cvtps2pd") and _XMM_RE.match(dl_s):
        wb = 8 if op in ("cvtdq2pd", "cvtps2pd") else 16
        sx = _src_xmm_expr(bf, ps[1], tgt, wb)
        if sx is None:
            bf.unsupported.append(op); return True
        dv = _mark_dst(bf, dl_s)
        bf.rules.add("SIMD-17_SSE_FP_SCALAR_PACKED_ALU")
        body = {
            "cvtdq2ps": f"{{ XmmReg _b = {sx}; for (int _i = 0; _i < 4; ++_i) {dv}.set_f32(_i, static_cast<float>(_b.lane<int32_t>(_i))); }}",
            "cvtdq2pd": f"{{ XmmReg _b = {sx}; for (int _i = 0; _i < 2; ++_i) {dv}.set_f64(_i, static_cast<double>(_b.lane<int32_t>(_i))); }}",
            "cvttps2dq": f"{{ XmmReg _b = {sx}; for (int _i = 0; _i < 4; ++_i) {dv}.set_lane<int32_t>(_i, f2i_trunc<int32_t>(_b.f32(_i))); }}",
            "cvtps2dq": f"{{ XmmReg _b = {sx}; for (int _i = 0; _i < 4; ++_i) {dv}.set_lane<int32_t>(_i, f2i_trunc<int32_t>(std::nearbyint(_b.f32(_i)))); }}",
            "cvttpd2dq": f"{{ XmmReg _b = {sx}; {dv} = XmmReg{{}}; for (int _i = 0; _i < 2; ++_i) {dv}.set_lane<int32_t>(_i, f2i_trunc<int32_t>(_b.f64(_i))); }}",
            "cvtpd2ps": f"{{ XmmReg _b = {sx}; {dv} = XmmReg{{}}; {dv}.set_f32(0, static_cast<float>(_b.f64(0))); {dv}.set_f32(1, static_cast<float>(_b.f64(1))); }}",
            "cvtps2pd": f"{{ XmmReg _b = {sx}; {dv}.set_f64(0, static_cast<double>(_b.f32(0))); {dv}.set_f64(1, static_cast<double>(_b.f32(1))); }}",
        }[op]
        bf.stmts.append(body)
        return True
    bf.unsupported.append(op)
    return True
