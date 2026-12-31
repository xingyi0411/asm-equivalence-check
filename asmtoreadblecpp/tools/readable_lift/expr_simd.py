#!/usr/bin/env python3
"""expr_simd.py -- SSE2 integer vector ops on XmmReg for readable_lift.
Uses XMM_RUNTIME_CPP helpers (`xmm_add`, `xmm_add_sat_u`, `xmm_shl/shr/sar`, `xmm_unpck`,
`xmm_cmp`, `xmm_pshuflw/pshufhw`, `xmm_pack_i32_i16`, `xmm_psadbw`). Zero AI / Zero API.
"""
from __future__ import annotations

import re
from typing import Any

from .cfg_ir import IMM_RE, MEM_RE

_XMM_RE = re.compile(r"^xmm(?:[0-9]|1[0-5])$")

SIMD_VEC_OPS = frozenset({
    "pshufd", "pshuflw", "pshufhw",
    "pxor", "pand", "pandn", "por",
    "xorps", "xorpd", "andps", "andpd", "orps", "orpd", "andnps", "andnpd",
    "paddb", "paddw", "paddd", "paddq", "psubb", "psubw", "psubd", "psubq",
    "psubusw", "paddusw", "psubusb", "paddusb",
    "pmuludq", "packssdw", "psadbw",
    "pcmpgtd", "pcmpgtb", "pcmpeqb", "pcmpeqd", "pmovmskb",
    "punpcklqdq", "punpckhqdq", "punpckldq", "punpckhdq",
    "punpcklwd", "punpckhwd", "punpcklbw", "punpckhbw",
    "psllw", "pslld", "psllq", "psrlw", "psrld", "psrlq", "psraw", "psrad",
    "pslldq", "psrldq",
})

_ARITH_MAP = {
    "paddb": ("uint8_t", "add", "false"), "paddw": ("uint16_t", "add", "false"),
    "paddd": ("uint32_t", "add", "false"), "paddq": ("uint64_t", "add", "false"),
    "psubb": ("uint8_t", "add", "true"), "psubw": ("uint16_t", "add", "true"),
    "psubd": ("uint32_t", "add", "true"), "psubq": ("uint64_t", "add", "true"),
    "psubusw": ("uint16_t", "add_sat_u", "true"), "paddusw": ("uint16_t", "add_sat_u", "false"),
    "psubusb": ("uint8_t", "add_sat_u", "true"), "paddusb": ("uint8_t", "add_sat_u", "false"),
}
_UNPCK_MAP = {
    "punpcklbw": ("uint8_t", "false"), "punpckhbw": ("uint8_t", "true"),
    "punpcklwd": ("uint16_t", "false"), "punpckhwd": ("uint16_t", "true"),
    "punpckldq": ("uint32_t", "false"), "punpckhdq": ("uint32_t", "true"),
    "punpcklqdq": ("uint64_t", "false"), "punpckhqdq": ("uint64_t", "true"),
}
_SHIFT_MAP = {
    "psllw": ("uint16_t", "shl"), "pslld": ("uint32_t", "shl"), "psllq": ("uint64_t", "shl"),
    "psrlw": ("uint16_t", "shr"), "psrld": ("uint32_t", "shr"), "psrlq": ("uint64_t", "shr"),
    "psraw": ("int16_t", "sar"), "psrad": ("int32_t", "sar"),
}
_CMP_MAP = {
    "pcmpeqb": ("uint8_t", 0), "pcmpeqd": ("uint32_t", 0),
    "pcmpgtd": ("int32_t", 7), "pcmpgtb": ("int8_t", 7),
}


def _xv(nm: str) -> str:
    return f"x_{nm.lower()}"


def _p_int(s: str) -> int:
    return int(s, 16) if "0x" in s.lower() else int(s)


def _src_xmm_expr(bf: Any, src_s: str, tgt: str) -> str | None:
    sl = src_s.strip().lower()
    if _XMM_RE.match(sl):
        return _xv(sl)
    mm = MEM_RE.match(src_s.strip())
    if mm:
        addr_e, rsp_d, _is_fld = bf._eval_addr(mm.group(3), tgt)
        if rsp_d is None and tgt.startswith("__xmm@") and len(tgt) == 38:
            hx = tgt[6:].lower()
            return f"xmm_const64(0x{hx[16:]}ULL, 0x{hx[:16]}ULL)"
        if rsp_d is not None:
            return f"xmm_load128_ptr(&{addr_e})"
        if addr_e != "rip_sym" and not addr_e.startswith("@imp:"):
            return f"xmm_load128({addr_e})"
    return None


def step_simd_int(bf: Any, op: str, ps: list[str], tgt: str) -> bool:
    """Emit exact 128-bit XmmReg semantics for SSE2 integer vector ops."""
    if op not in SIMD_VEC_OPS:
        return False

    if op in ("pshufd", "pshuflw", "pshufhw") and len(ps) == 3:
        dl_s = ps[0].lower()
        sx = _src_xmm_expr(bf, ps[1], tgt)
        if not _XMM_RE.match(dl_s) or sx is None or not IMM_RE.match(ps[2].strip().lower()):
            bf.unsupported.append(op); return True
        imm = _p_int(ps[2]) & 0xFF
        dv = _xv(dl_s)
        bf.zero_xmms.discard(dl_s)
        bf.xmm_vals[dl_s] = ("reg", dv)
        bf.rules.add("SIMD-01_XMM_BROADCAST_PSHUFD" if op == "pshufd" else "SIMD-06_XMM_LANE_SHIFT_UNPACK")
        bf.stmts.append(f"{dv} = xmm_{op}({sx}, {imm}U);")
        return True

    if op == "pmovmskb" and len(ps) == 2:
        sl = ps[1].strip().lower()
        if not _XMM_RE.match(sl):
            bf.unsupported.append(op); return True
        bf.tmp_seq += 1
        mn = f"pm_b{bf.bid}_{bf.tmp_seq}"
        bf.rules.add("SIMD-02_XMM_INT_VEC_ARITH")
        bf.stmts.append(f"const uint32_t {mn} = static_cast<uint32_t>(xmm_pmovmskb({_xv(sl)}));")
        bf._write(ps[0], mn, 32, tgt)
        return True

    if len(ps) != 2:
        bf.unsupported.append(op); return True
    dl_s = ps[0].lower()
    if not _XMM_RE.match(dl_s):
        bf.unsupported.append(op); return True
    dv = _xv(dl_s)

    if op in ("pslldq", "psrldq"):
        if not IMM_RE.match(ps[1].strip().lower()):
            bf.unsupported.append(op); return True
        cnt = min(16, max(0, _p_int(ps[1])))
        bf.zero_xmms.discard(dl_s); bf.xmm_vals[dl_s] = ("reg", dv)
        bf.rules.add("SIMD-06_XMM_LANE_SHIFT_UNPACK")
        if op == "psrldq":
            bf.stmts.append(f"{{ XmmReg _ts{{}}; if ({cnt} < 16) std::memcpy(_ts.u8, {dv}.u8 + {cnt}, 16 - {cnt}); {dv} = _ts; }}")
        else:
            bf.stmts.append(f"{{ XmmReg _ts{{}}; if ({cnt} < 16) std::memcpy(_ts.u8 + {cnt}, {dv}.u8, 16 - {cnt}); {dv} = _ts; }}")
        return True

    if op in _SHIFT_MAP:
        ty, fn = _SHIFT_MAP[op]
        if IMM_RE.match(ps[1].strip().lower()):
            cnt = f"{_p_int(ps[1])}ULL"
        else:
            sx = _src_xmm_expr(bf, ps[1], tgt)
            if sx is None:
                bf.unsupported.append(op); return True
            cnt = f"{sx}.lo64()"
        bf.zero_xmms.discard(dl_s); bf.xmm_vals[dl_s] = ("reg", dv)
        bf.rules.add("SIMD-06_XMM_LANE_SHIFT_UNPACK")
        bf.stmts.append(f"{dv} = xmm_{fn}<{ty}>({dv}, {cnt});")
        return True

    sx = _src_xmm_expr(bf, ps[1], tgt)
    if sx is None:
        bf.unsupported.append(op); return True
    bf.zero_xmms.discard(dl_s)
    bf.xmm_vals[dl_s] = ("reg", dv)

    if op in ("pxor", "pand", "pandn", "por", "xorps", "xorpd", "andps", "andpd", "orps", "orpd", "andnps", "andnpd"):
        mode = {
            "pxor": 0, "xorps": 0, "xorpd": 0,
            "pand": 1, "andps": 1, "andpd": 1,
            "por": 2, "orps": 2, "orpd": 2,
            "pandn": 3, "andnps": 3, "andnpd": 3,
        }[op]
        bf.rules.add("SIMD-02_XMM_INT_VEC_ARITH")
        bf.stmts.append(f"{dv} = xmm_bin_u64({dv}, {sx}, {mode});")
        return True

    if op in _ARITH_MAP:
        ty, fn, is_sub = _ARITH_MAP[op]
        if op in ("paddq", "psubq"):
            bf.rules.add("SIMD-05_XMM_INT64_VEC_MAC")
        elif fn == "add_sat_u":
            bf.rules.add("SIMD-07_XMM_SATURATING_WORD_ARITH")
        else:
            bf.rules.add("SIMD-02_XMM_INT_VEC_ARITH")
        bf.stmts.append(f"{dv} = xmm_{fn}<{ty}>({dv}, {sx}, {is_sub});")
        return True

    if op == "pmuludq":
        bf.rules.add("SIMD-05_XMM_INT64_VEC_MAC")
        bf.stmts.append(
            f"{dv} = xmm_pmuludq({dv}, {sx});"
        )
        return True

    if op in _CMP_MAP:
        ty, mode = _CMP_MAP[op]
        bf.rules.add("SIMD-02_XMM_INT_VEC_ARITH")
        bf.stmts.append(f"{dv} = xmm_cmp<{ty}>({dv}, {sx}, {mode}, false);")
        return True

    if op in _UNPCK_MAP:
        ty, hi = _UNPCK_MAP[op]
        bf.rules.add("SIMD-06_XMM_LANE_SHIFT_UNPACK")
        bf.stmts.append(f"{dv} = xmm_unpck<{ty}>({dv}, {sx}, {hi});")
        return True

    if op == "packssdw":
        bf.rules.add("SIMD-07_XMM_SATURATING_WORD_ARITH")
        bf.stmts.append(f"{dv} = xmm_pack_i32_i16({dv}, {sx});")
        return True

    if op == "psadbw":
        bf.rules.add("SIMD-07_XMM_SATURATING_WORD_ARITH")
        bf.stmts.append(f"{dv} = xmm_psadbw({dv}, {sx});")
        return True

    bf.unsupported.append(op)
    return True
