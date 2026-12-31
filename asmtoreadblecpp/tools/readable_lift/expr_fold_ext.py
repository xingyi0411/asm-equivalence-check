#!/usr/bin/env python3
"""expr_fold_ext.py -- Extended x86-64 integer/bit/endian folding helpers.
Delegates XMM operations to expr_xmm.py. Zero AI.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import det_lifter as dl  # noqa: E402
from .cfg_ir import IMM_RE, MEM_RE  # noqa: E402
from .expr_fp import FP_XMM_OPS  # noqa: E402
from .expr_mem import is_stack_mem_op  # noqa: E402
from .expr_xmm import step_xmm_ext  # noqa: E402

PTR_WIDTH, WIDTH_TYPES = dl.PTR_WIDTH, dl.WIDTH_TYPES

EXT_OPS = {
    "mul", "div", "idiv", "bt", "bts", "btr", "btc",
    "bsf", "bsr", "tzcnt", "lzcnt", "popcnt",
    "bswap", "rol", "ror", "shld", "shrd", "cwde", "adc", "sbb", "xchg",
    "prefetcht0", "prefetcht1", "prefetcht2", "prefetchnta", "pause",
    "movq", "movd", "movsd", "movss", "movapd", "movupd",
    "movlps", "movlpd", "movhps", "movhpd", "movlhps", "movhlps", "pxor",
    "pshufd", "pshuflw", "pshufhw", "punpcklqdq", "punpckhqdq",
    "punpckldq", "punpckhdq", "punpcklwd", "punpckhwd", "punpcklbw", "punpckhbw",
    "pcmpeqb", "pcmpeqd", "pcmpgtb", "pcmpgtd", "pmovmskb",
    "pand", "pandn", "por", "andps", "andpd", "orps", "orpd", "andnps", "andnpd",
    "paddb", "paddw", "paddd", "paddq", "psubb", "psubw", "psubd", "psubq",
    "psubusw", "paddusw", "psubusb", "paddusb", "pmuludq", "packssdw", "psadbw",
    "psllw", "pslld", "psllq", "psrlw", "psrld", "psrlq", "psraw", "psrad",
    "pslldq", "psrldq",
} | FP_XMM_OPS


def _p_int(s: str) -> int:
    return int(s, 16) if "0x" in s.lower() else int(s)


def _split3(parts: list[str]) -> list[str]:
    if len(parts) == 2 and "," in parts[1]:
        a, b = parts[1].split(",", 1)
        return [parts[0].strip(), a.strip(), b.strip()]
    return [p.strip() for p in parts]


def step_ext(bf: Any, insn: dict) -> bool:
    """Handle extended integer/bit/endian/XMM ops on BlockFolder `bf`."""
    op, parts, tgt = insn["op"], insn["parts"], insn["target"]
    ps = _split3(parts)

    if op in ("prefetcht0", "prefetcht1", "prefetcht2", "prefetchnta", "pause"):
        bf.rules.add("MEM-05_PREFETCH_CACHE_HINT")
        return True

    if op == "imul" and len(ps) == 3:
        w = dl._op_width(ps[0], ps[1])
        ut, st = WIDTH_TYPES[w]
        bf.rules.add("EXPR-08_IMUL3_DIV_MUL")
        a_e, b_e = bf._read(ps[1], w, tgt), bf._read(ps[2], w, tgt)
        bf._write(ps[0], f"static_cast<{ut}>(static_cast<{st}>({a_e}) * static_cast<{st}>({b_e}))", w, tgt)
        bf.last_flags = None
        return True

    if op in ("mul", "imul") and len(ps) == 1:
        w = dl._op_width(ps[0], ps[0])
        ut, st = WIDTH_TYPES[w]
        bf.rules.add("EXPR-08_IMUL3_DIV_MUL")
        rhs = bf._read(ps[0], w, tgt)
        lhs = bf._read({"8": "al", "16": "ax", "32": "eax", "64": "rax"}[str(w)], w)
        bf._flush_loads()
        bf.tmp_seq += 1
        tn = f"mul_b{bf.bid}_{bf.tmp_seq}"
        if w == 64:
            ct = "unsigned __int128" if op == "mul" else "__int128"
            cast_t = ut if op == "mul" else st
            # Cast through uint64_t/int64_t first so negative hex literals never sign-extend into 128 bits on unsigned `mul`!
            bf.stmts.append(f"const {ct} {tn} = static_cast<{ct}>(static_cast<{cast_t}>({lhs})) * static_cast<{ct}>(static_cast<{cast_t}>({rhs}));")
            bf._write("rax", f"static_cast<uint64_t>({tn})", 64)
            bf._write("rdx", f"static_cast<uint64_t>({tn} >> 64)", 64)
            ovf = f"(({tn} >> 64) != 0)" if op == "mul" else f"({tn} != static_cast<{ct}>(static_cast<int64_t>({tn})))"
        elif w == 32:
            ct = "uint64_t" if op == "mul" else "int64_t"
            cast_t = ut if op == "mul" else st
            bf.stmts.append(f"const {ct} {tn} = static_cast<{ct}>(static_cast<{cast_t}>({lhs})) * static_cast<{ct}>(static_cast<{cast_t}>({rhs}));")
            bf._write("eax", f"static_cast<uint32_t>({tn})", 32)
            bf._write("edx", f"static_cast<uint32_t>({tn} >> 32)", 32)
            ovf = f"(({tn} >> 32) != 0)" if op == "mul" else f"({tn} != static_cast<{ct}>(static_cast<int32_t>({tn})))"
        else:
            cast_t = ut if op == "mul" else st
            bf.stmts.append(f"const uint32_t {tn} = static_cast<uint32_t>(static_cast<{cast_t}>({lhs}) * static_cast<{cast_t}>({rhs}));")
            bf._write("ax" if w == 16 else "al", f"static_cast<{ut}>({tn})", w)
            if w == 16:
                bf._write("dx", f"static_cast<uint16_t>({tn} >> 16)", 16)
            ovf = f"(({tn} >> {w}) != 0)" if op == "mul" else f"(static_cast<int32_t>({tn}) != static_cast<int32_t>(static_cast<{st}>({tn})))"
        bf.last_flags = ("mul_ovf", ovf, "0", 8)
        bf.rules.add("EXPR-20_MUL_OVERFLOW_FLAG")
        return True

    if op in ("div", "idiv") and len(ps) == 1:
        w = dl._op_width(ps[0], ps[0])
        ut, st = WIDTH_TYPES[w]
        bf.rules.add("EXPR-08_IMUL3_DIV_MUL")
        bf._flush_loads()
        rhs = bf._read(ps[0], w, tgt)
        bf.tmp_seq += 1
        q_n, r_n = f"divq_b{bf.bid}_{bf.tmp_seq}", f"divr_b{bf.bid}_{bf.tmp_seq}"
        if w == 64:
            fn_d = "alu_udiv128" if op == "div" else "alu_idiv128"
            d_arg = f"to_u64({rhs})" if op == "div" else f"static_cast<int64_t>({rhs})"
            bf.stmts.append(f"uint64_t {q_n} = 0, {r_n} = 0; (void){fn_d}(to_u64({bf._get('r_rdx')}), to_u64({bf._get('r_rax')}), {d_arg}, {q_n}, {r_n}); (void){q_n}; (void){r_n};")
            bf._write("rax", q_n, 64)
            bf._write("rdx", r_n, 64)
        elif w == 32:
            lo = f"static_cast<uint32_t>({bf._get('r_rax')})"
            hi = f"static_cast<uint32_t>({bf._get('r_rdx')})"
            num_t = "uint64_t" if op == "div" else "int64_t"
            den_t = "uint32_t" if op == "div" else "int32_t"
            # Multiply hi * 0x100000000ULL so cast simplification never creates `(0 << 32)` UB.
            num_e = f"static_cast<{num_t}>((static_cast<uint64_t>({hi}) * 0x100000000ULL) | static_cast<uint64_t>({lo}))"
            den_e = f"static_cast<{den_t}>({rhs})"
            bf.stmts.append(f"const {den_t} {q_n}_d = {den_e}; const {num_t} {q_n}_n = {num_e}; const uint32_t {q_n} = {q_n}_d ? static_cast<uint32_t>({q_n}_n / {q_n}_d) : 0U; const uint32_t {r_n} = {q_n}_d ? static_cast<uint32_t>({q_n}_n % {q_n}_d) : 0U; (void){q_n}; (void){r_n};")
            bf._write("eax", q_n, 32)
            bf._write("edx", r_n, 32)
        else:
            lo = f"static_cast<{ut}>({bf._get('r_rax')})"
            hi = f"static_cast<{ut}>({bf._get('r_rdx')})" if w == 16 else "0U"
            num_t = "uint32_t" if op == "div" else "int32_t"
            den_t = ut if op == "div" else st
            num_e = f"static_cast<{num_t}>((static_cast<uint32_t>({hi}) * 0x10000U) | static_cast<uint32_t>({lo}))" if w == 16 else f"static_cast<{num_t}>({lo})"
            bf.stmts.append(f"const {den_t} {q_n}_d = static_cast<{den_t}>({rhs}); const {num_t} {q_n}_n = {num_e}; const {ut} {q_n} = {q_n}_d ? static_cast<{ut}>({q_n}_n / {q_n}_d) : 0U; const {ut} {r_n} = {q_n}_d ? static_cast<{ut}>({q_n}_n % {q_n}_d) : 0U; (void){q_n}; (void){r_n};")
            bf._write("ax" if w == 16 else "al", q_n, w)
            if w == 16:
                bf._write("dx", r_n, 16)
            else:
                bf._write("rax", f"(({bf._get('r_rax')} & ~0xff00ULL) | (static_cast<uint64_t>({r_n}) << 8))", 64)
        bf.last_flags = None
        return True

    if op in ("bt", "bts", "btr", "btc") and len(ps) == 2:
        w = dl._op_width(ps[0], ps[1]) if not MEM_RE.match(ps[0]) else PTR_WIDTH.get((MEM_RE.match(ps[0]).group(1) or "").lower(), 32)
        ut = WIDTH_TYPES[w][0]
        bf.rules.add("EXPR-10_BITSCAN_CTZ_CLZ")
        val = bf._read(ps[0], w, tgt)
        bit = f"(static_cast<unsigned>({bf._read(ps[1], w, tgt)}) & {w - 1}U)"
        bf.tmp_seq += 1
        tn = f"bt_b{bf.bid}_{bf.tmp_seq}"
        if op == "bt":
            bf.stmts.append(f"const bool {tn} = ((static_cast<{ut}>({val}) >> {bit}) & {ut}(1)) != 0;")
        else:
            bf.stmts.append(f"const {ut} {tn}_v = static_cast<{ut}>({val}); const bool {tn} = (({tn}_v >> {bit}) & {ut}(1)) != 0;")
            upd = {"bts": f"static_cast<{ut}>({tn}_v | ({ut}(1) << {bit}))",
                   "btr": f"static_cast<{ut}>({tn}_v & ~({ut}(1) << {bit}))",
                   "btc": f"static_cast<{ut}>({tn}_v ^ ({ut}(1) << {bit}))"}[op]
            if MEM_RE.match(ps[0]) and not is_stack_mem_op(ps[0], bf.rbp_offset):
                bf._flush_loads()
            bf._write(ps[0], upd, w, tgt)
        bf.last_flags = ("cf_bool", tn, "0", 8)
        return True

    if op in ("bsf", "bsr", "tzcnt", "lzcnt", "popcnt") and len(ps) == 2:
        w = dl._op_width(ps[0], ps[1])
        ut = WIDTH_TYPES[w][0]
        bf.rules.add("EXPR-10_BITSCAN_CTZ_CLZ")
        src = f"static_cast<{ut}>({bf._read(ps[1], w, tgt)})"
        if op in ("bsf", "tzcnt"):
            fn = "__builtin_ctzll" if w == 64 else "__builtin_ctz"
            res = f"({src} ? static_cast<{ut}>({fn}({src})) : static_cast<{ut}>({w if op == 'tzcnt' else 0}))"
        elif op in ("bsr", "lzcnt"):
            fn = "__builtin_clzll" if w == 64 else "__builtin_clz"
            res = f"({src} ? static_cast<{ut}>({(w - 1) if op == 'bsr' else 0} {'-' if op == 'bsr' else '+'} {fn}({src})) : static_cast<{ut}>({w if op == 'lzcnt' else 0}))"
        else:
            fn = "__builtin_popcountll" if w == 64 else "__builtin_popcount"
            res = f"static_cast<{ut}>({fn}({src}))"
        if MEM_RE.match(ps[0]) and not is_stack_mem_op(ps[0], bf.rbp_offset):
            bf._flush_loads()
        bf._write(ps[0], res, w, tgt)
        bf.last_flags = ("zs", bf._get(dl.REG_MAP[ps[0].strip().lower()][0]), "", w) if op in ("tzcnt", "lzcnt") else ("test_self", src, "0", w)
        return True

    if op == "bswap" and len(ps) == 1:
        w = dl._op_width(ps[0], ps[0])
        bf.rules.add("EXPR-11_BSWAP_ROTATE")
        fn = "__builtin_bswap64" if w == 64 else "__builtin_bswap32"
        bf._write(ps[0], f"{fn}(static_cast<{WIDTH_TYPES[w][0]}>({bf._read(ps[0], w, tgt)}))", w, tgt)
        return True

    if op in ("rol", "ror") and len(ps) in (1, 2):
        w = dl._op_width(ps[0], ps[0])
        ut = WIDTH_TYPES[w][0]
        bf.rules.add("EXPR-11_BSWAP_ROTATE")
        src = f"static_cast<{ut}>({bf._read(ps[0], w, tgt)})"
        cnt_p = ps[1] if len(ps) == 2 else "1"
        if w == 16 and IMM_RE.match(cnt_p.strip().lower()) and _p_int(cnt_p) == 8:
            bf._write(ps[0], f"__builtin_bswap16({src})", 16, tgt)
        else:
            cnt = f"(static_cast<unsigned>({bf._read(cnt_p, 8, tgt)}) & {w - 1}U)"
            sh_a, sh_b = ("<<", ">>") if op == "rol" else (">>", "<<")
            bf.tmp_seq += 1
            cn = f"rc_b{bf.bid}_{bf.tmp_seq}"
            bf.stmts.append(f"const unsigned {cn} = {cnt};")
            if MEM_RE.match(ps[0]) and not is_stack_mem_op(ps[0], bf.rbp_offset):
                bf._flush_loads()
            bf._write(ps[0], f"({cn} ? static_cast<{ut}>(({src} {sh_a} {cn}) | ({src} {sh_b} ({w}U - {cn}))) : {src})", w, tgt)
        return True

    if op == "cwde":
        bf.rules.add("EXPR-28_CWDE_SIGN_EXTEND")
        bf._write("eax", f"static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>({bf._get('r_rax')})))", 32)
        return True

    if op in ("shld", "shrd") and len(ps) == 3:
        w = dl._op_width(ps[0], ps[1])
        ut = WIDTH_TYPES[w][0]
        mask = 63 if w == 64 else 31
        bf.rules.add("EXPR-21_BITFIELD_SHIFT_DOUBLE")
        if MEM_RE.match(ps[0]) and not is_stack_mem_op(ps[0], bf.rbp_offset):
            bf._flush_loads()
        d_e = f"static_cast<{ut}>({bf._read(ps[0], w, tgt)})"
        s_e = f"static_cast<{ut}>({bf._read(ps[1], w, tgt)})"
        if IMM_RE.match(ps[2].strip().lower()):
            c = _p_int(ps[2]) & mask
            if c == 0:
                return True
            if c < w:
                res = (f"static_cast<{ut}>(({d_e} << {c}U) | ({s_e} >> {w - c}U))" if op == "shld"
                       else f"static_cast<{ut}>(({d_e} >> {c}U) | ({s_e} << {w - c}U))")
            else:
                res = s_e if c == w else f"{ut}(0)"
            bf._write(ps[0], res, w, tgt)
            dl_p = ps[0].strip().lower()
            bf.last_flags = ("zs", bf._get(dl.REG_MAP[dl_p][0]) if dl_p in dl.REG_MAP else bf._read(ps[0], w, tgt), "", w)
            return True
        bf.tmp_seq += 1
        sc_n = f"rc_b{bf.bid}_{bf.tmp_seq}"
        sd_n, ss_n = f"sd_b{bf.bid}_{bf.tmp_seq}", f"ss_b{bf.bid}_{bf.tmp_seq}"
        bf.stmts.append(f"const unsigned {sc_n} = static_cast<unsigned>({bf._read(ps[2], 8, tgt)}) & {mask}U; const {ut} {sd_n} = {d_e}, {ss_n} = {s_e};")
        if w == 16:
            core = (f"(({sc_n} >= 16U) ? (({sc_n} == 16U) ? {ss_n} : {ut}(0)) : static_cast<{ut}>(({sd_n} << {sc_n}) | ({ss_n} >> (16U - {sc_n}))))" if op == "shld"
                    else f"(({sc_n} >= 16U) ? (({sc_n} == 16U) ? {ss_n} : {ut}(0)) : static_cast<{ut}>(({sd_n} >> {sc_n}) | ({ss_n} << (16U - {sc_n}))))")
        else:
            core = (f"static_cast<{ut}>(({sd_n} << {sc_n}) | ({ss_n} >> ({w}U - {sc_n})))" if op == "shld"
                    else f"static_cast<{ut}>(({sd_n} >> {sc_n}) | ({ss_n} << ({w}U - {sc_n})))")
        bf._write(ps[0], f"({sc_n} ? {core} : {sd_n})", w, tgt)
        bf.last_flags = None
        return True

    if op in ("adc", "sbb") and len(ps) == 2:
        w = dl._op_width(ps[0], ps[1])
        ut = WIDTH_TYPES[w][0]
        bf.rules.add("EXPR-13_CARRY_BORROW_SELECT")
        cf_e = bf.fold_cond("b")
        if op == "sbb" and ps[0].strip().lower() == ps[1].strip().lower():
            res = f"({cf_e} ? static_cast<{ut}>(~{ut}(0)) : static_cast<{ut}>(0))"
            out_e = cf_e
        else:
            a_e, b_e = f"static_cast<{ut}>({bf._read(ps[0], w, tgt)})", f"static_cast<{ut}>({bf._read(ps[1], w, tgt)})"
            sym = "+" if op == "adc" else "-"
            res = f"static_cast<{ut}>({a_e} {sym} {b_e} {sym} ({cf_e} ? {ut}(1) : {ut}(0)))"
            x, y = (res, a_e) if op == "adc" else (a_e, b_e)
            out_e = f"({cf_e} ? ({x} <= {y}) : ({x} < {y}))"
        # Save the carry-out before the write: the next adc/sbb of a wide add or subtract reads it.
        bf.tmp_seq += 1
        cn = f"tmp_b{bf.bid}_{bf.tmp_seq}"
        bf.stmts.append(f"const uint64_t {cn} = ({out_e} ? uint64_t(1) : uint64_t(0)); (void){cn};")
        if MEM_RE.match(ps[0]) and not is_stack_mem_op(ps[0], bf.rbp_offset):
            bf._flush_loads()
        bf._write(ps[0], res, w, tgt)
        dl_p = ps[0].strip().lower()
        bf.last_flags = ("arith_cf", bf._get(dl.REG_MAP[dl_p][0]) if dl_p in dl.REG_MAP else bf._read(ps[0], w, tgt), cn, w)
        return True

    if op == "xchg" and len(ps) == 2:
        w = dl._op_width(ps[0], ps[1])
        bf.rules.add("EXPR-13_CARRY_BORROW_SELECT")
        bf._flush_loads()
        bf.tmp_seq += 1
        tn = f"xch_b{bf.bid}_{bf.tmp_seq}"
        a_v, b_v = bf._read(ps[0], w, tgt), bf._read(ps[1], w, tgt)
        bf.stmts.append(f"const uint64_t {tn} = to_u64({a_v}); (void){tn};")
        bf._write(ps[0], b_v, w, tgt)
        bf._write(ps[1], tn, w, tgt)
        return True

    return step_xmm_ext(bf, op, ps, tgt)
