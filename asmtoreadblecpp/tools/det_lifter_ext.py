#!/usr/bin/env python3
"""det_lifter_ext.py -- Extended x86-64 instruction lifters + sound CFG backward
dataflow dead-flag eliminator for tools/re/det_lifter.py (100% AI-independent).

Covers:
  - Unified LOCK atomics: cmpxchg, xadd, add/sub/or/and/xor, inc/dec, bts/btr, fence
  - Unlocked cmpxchg + implicit-LOCK xchg [mem]
  - Shifts/rotates: shl, sal, shr, sar, rol, ror (1-op & 2-op, exact count mask & flags)
  - Integer ALU: inc, dec, neg, not, adc, sbb, mul, imul (1/2/3-op, 8/16/32/64), div/idiv (8/16/32/64, UB-free)
  - Bit ops: bt, bts, btr (non-inverted CF + x86 memory bit-base offset), bsf/bsr/tzcnt/lzcnt/popcnt
  - Indirect calls (COM vtables / function pointers): 8-arg Win64 forwarding + call ctx packing
  - Sound CFG backward dataflow fixed-point dead-flag eliminator for {f_cf, f_zf, f_sf, f_of, f_pf}
"""
from __future__ import annotations

import re

import det_lifter_simd as dlsimd  # noqa: E402

XMM_RE = re.compile(r"^xmm([0-9]|1[0-5])$", re.I)
IMM_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+)$")
FLAG_NAMES = ("f_cf", "f_zf", "f_sf", "f_of", "f_pf")
ALL_FLAGS = frozenset(FLAG_NAMES)
FLAG_TOKEN_RE = re.compile(r"\b(f_cf|f_zf|f_sf|f_of|f_pf)\b")
SINGLE_FLAG_WRITE_RE = re.compile(r"^(f_cf|f_zf|f_sf|f_of|f_pf)\s*=\s*(.+);$")
LABEL_RE = re.compile(r"^L_([0-9a-fA-F]+):;$")
GOTO_TGT_RE = re.compile(r"\bgoto\s+L_([0-9a-fA-F]+);")
RAX_FOR_W = {8: "al", 16: "ax", 32: "eax", 64: "rax"}
LOG2_W = {8: 3, 16: 4, 32: 5, 64: 6}
WIDE_ST = {8: "int16_t", 16: "int32_t", 32: "int64_t", 64: "__int128"}
WIDE_UT = {8: "uint16_t", 16: "uint32_t", 32: "uint64_t", 64: "unsigned __int128"}


def _split_all(ops: list[str]) -> list[str]:
    out: list[str] = []
    for p in ops:
        out.extend(x.strip() for x in p.split(",") if x.strip())
    return out


def _bit_mem_expr(mm: re.Match, bit_op: str, w: int, addr_expr, read_op, reg_map: dict) -> tuple[str, str]:
    """Return (effective_addr_expr, bit_index_expr) with x86 memory bit-base offset for reg index."""
    base_ae = addr_expr(mm.group(3), mm.group(2))
    bit_s = bit_op.strip().lower()
    if IMM_RE.match(bit_s):
        return base_ae, f"(static_cast<unsigned>({read_op(bit_op, 64)}) & {w - 1}U)"
    bw = reg_map[bit_s][1] if bit_s in reg_map else w
    signed_t = {8: "int8_t", 16: "int16_t", 32: "int32_t", 64: "int64_t"}[bw]
    raw_b = read_op(bit_op, bw)
    # x86 spec: for memory operand and register bit offset, sign-extend offset and adjust address by (offset >> log2(w)) * (w/8).
    sext = f"static_cast<int64_t>(static_cast<{signed_t}>({raw_b}))"
    # Arithmetic shift right via division-like floor shift without UB on negative signed shift:
    # (sb >= 0 ? sb >> log2 : ~((~sb) >> log2))
    l2 = LOG2_W[w]
    wb = w // 8
    ae_out = (
        f"({base_ae} + static_cast<uint64_t>((([](int64_t sb_) -> int64_t {{ "
        f"return (sb_ >= 0) ? (sb_ >> {l2}) : ~((~sb_) >> {l2}); }})({sext})) * {wb}LL))"
    )
    return ae_out, f"(static_cast<unsigned>(static_cast<uint64_t>({sext})) & {w - 1}U)"


def lift_extended_insn(
    op: str,
    parts: list[str],
    nxt: dict | None,
    *,
    read_op,
    write_stmt,
    op_width,
    set_flags,
    addr_expr,
    reg_map: dict,
    ptr_width: dict,
    width_types: dict,
    mem_re: re.Pattern,
) -> tuple[list[str] | None, int]:
    """Return (emitted_lines_or_None, insns_consumed)."""
    del set_flags  # all ALU ops now route through exact 5-flag inline helpers
    all_p = _split_all(parts)

    # ---- Unified LOCK atomics ----
    if op == "lock":
        if nxt is not None:
            nop = nxt["op"]
            np = _split_all(nxt["parts"])
            if nop == "cmpxchg" and len(np) == 2:
                mm = mem_re.match(np[0].strip())
                w = ptr_width.get((mm.group(1) or "").lower(), op_width(np[0], np[1])) if mm else op_width(np[0], np[1])
                ut, _ = width_types[w]
                if mm:
                    pe = addr_expr(mm.group(3), mm.group(2))
                    src_e = read_op(np[1], w)
                    rax_w = RAX_FOR_W[w]
                    return [
                        f"    {{ {ut} orig_a_ = static_cast<{ut}>(r_rax), exp_v_ = orig_a_; "
                        f"bool ok_ = __atomic_compare_exchange_n(reinterpret_cast<{ut}*>({pe}), &exp_v_, static_cast<{ut}>({src_e}), false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); "
                        f"alu_cmp<{ut}>(orig_a_, exp_v_, f_cf, f_zf, f_sf, f_of, f_pf); "
                        f"if (!ok_) {{ {write_stmt(rax_w, 'exp_v_')} }} }}"
                    ], 2
            if nop == "xadd" and len(np) == 2:
                mm = mem_re.match(np[0].strip())
                w = ptr_width.get((mm.group(1) or "").lower(), op_width(np[0], np[1])) if mm else op_width(np[0], np[1])
                ut, _ = width_types[w]
                if mm:
                    pe = addr_expr(mm.group(3), mm.group(2))
                    src_e = read_op(np[1], w)
                    return [
                        f"    {{ {ut} arg_ = static_cast<{ut}>({src_e}); "
                        f"{ut} prev_ = __atomic_fetch_add(reinterpret_cast<{ut}*>({pe}), arg_, __ATOMIC_SEQ_CST); "
                        f"(void)alu_add<{ut}>(prev_, arg_, f_cf, f_zf, f_sf, f_of, f_pf); "
                        f"{write_stmt(np[1], 'prev_')} }}"
                    ], 2
            if nop in ("inc", "dec") and len(np) == 1:
                mm = mem_re.match(np[0].strip())
                w = ptr_width.get((mm.group(1) or "").lower(), 32) if mm else op_width(np[0], np[0])
                ut, _ = width_types[w]
                if mm:
                    pe = addr_expr(mm.group(3), mm.group(2))
                    fn = "__atomic_fetch_add" if nop == "inc" else "__atomic_fetch_sub"
                    afn = "alu_inc" if nop == "inc" else "alu_dec"
                    return [
                        f"    {{ {ut} prev_ = {fn}(reinterpret_cast<{ut}*>({pe}), static_cast<{ut}>(1), __ATOMIC_SEQ_CST); "
                        f"(void){afn}<{ut}>(prev_, f_zf, f_sf, f_of, f_pf); }}"
                    ], 2
            if nop in ("add", "sub", "or", "and", "xor") and len(np) == 2:
                mm = mem_re.match(np[0].strip())
                w = ptr_width.get((mm.group(1) or "").lower(), op_width(np[0], np[1])) if mm else op_width(np[0], np[1])
                ut, _ = width_types[w]
                if mm:
                    pe = addr_expr(mm.group(3), mm.group(2))
                    ve = read_op(np[1], w)
                    fn = f"__atomic_fetch_{nop}"
                    if nop == "add":
                        fl_expr = f"(void)alu_add<{ut}>(prev_, arg_, f_cf, f_zf, f_sf, f_of, f_pf);"
                    elif nop == "sub":
                        fl_expr = f"(void)alu_sub<{ut}>(prev_, arg_, f_cf, f_zf, f_sf, f_of, f_pf);"
                    else:
                        sym = {"or": "|", "and": "&", "xor": "^"}[nop]
                        fl_expr = f"(void)alu_logic<{ut}>(static_cast<{ut}>(prev_ {sym} arg_), f_cf, f_zf, f_sf, f_of, f_pf);"
                    return [
                        f"    {{ {ut} arg_ = static_cast<{ut}>({ve}); "
                        f"{ut} prev_ = {fn}(reinterpret_cast<{ut}*>({pe}), arg_, __ATOMIC_SEQ_CST); "
                        f"{fl_expr} }}"
                    ], 2
            if nop in ("bts", "btr") and len(np) == 2:
                mm = mem_re.match(np[0].strip())
                w = ptr_width.get((mm.group(1) or "").lower(), 32) if mm else op_width(np[0], np[0])
                ut, _ = width_types[w]
                if mm:
                    pe, bidx = _bit_mem_expr(mm, np[1], w, addr_expr, read_op, reg_map)
                    fn = "__atomic_fetch_or" if nop == "bts" else "__atomic_fetch_and"
                    mask_e = f"(static_cast<{ut}>(1) << bidx_)"
                    op_e = mask_e if nop == "bts" else f"static_cast<{ut}>(~{mask_e})"
                    return [
                        f"    {{ uint64_t ba_ = {pe}; unsigned bidx_ = {bidx}; "
                        f"{ut} prev_ = {fn}(reinterpret_cast<{ut}*>(static_cast<uintptr_t>(ba_)), {op_e}, __ATOMIC_SEQ_CST); "
                        f"f_cf = (((prev_ >> bidx_) & static_cast<{ut}>(1)) != 0); }}"
                    ], 2
        return ["    __atomic_thread_fence(__ATOMIC_SEQ_CST);"], 1

    # ---- Unlocked cmpxchg ----
    if op == "cmpxchg" and len(all_p) == 2:
        w = op_width(all_p[0], all_p[1])
        ut, _ = width_types[w]
        rax_w = RAX_FOR_W[w]
        return [
            f"    {{ {ut} orig_a_ = static_cast<{ut}>(r_rax), cur_v_ = static_cast<{ut}>({read_op(all_p[0], w)}), src_v_ = static_cast<{ut}>({read_op(all_p[1], w)}); "
            f"alu_cmp<{ut}>(orig_a_, cur_v_, f_cf, f_zf, f_sf, f_of, f_pf); "
            f"if (orig_a_ == cur_v_) {{ {write_stmt(all_p[0], 'src_v_')} }} else {{ {write_stmt(rax_w, 'cur_v_')} }} }}"
        ], 1

    # ---- movabs ----
    if op == "movabs" and len(all_p) == 2:
        return [f"    {write_stmt(all_p[0], read_op(all_p[1], 64))}"], 1

    # ---- Double-precision shifts (shld / shrd, 3-op dst, src, imm8/cl) ----
    if op in ("shld", "shrd") and len(all_p) == 3:
        w = op_width(all_p[0], all_p[1])
        ut, _ = width_types[w]
        fn = "alu_shld" if op == "shld" else "alu_shrd"
        return [
            f"    {{ {ut} r_ = {fn}<{ut}>(static_cast<{ut}>({read_op(all_p[0], w)}), static_cast<{ut}>({read_op(all_p[1], w)}), "
            f"static_cast<unsigned>({read_op(all_p[2], 8)}), f_cf, f_zf, f_sf, f_of, f_pf); "
            f"{write_stmt(all_p[0], 'r_')} }}"
        ], 1

    # ---- Shifts / rotates (2-op and implicit-1 1-op) ----
    if op in ("shl", "sal", "shr", "sar", "rol", "ror") and len(all_p) in (1, 2):
        w = op_width(all_p[0], all_p[0])
        ut, _ = width_types[w]
        a_e = read_op(all_p[0], w)
        cnt_e = "1U" if len(all_p) == 1 else f"static_cast<unsigned>({read_op(all_p[1], 8)})"
        fn = "alu_shl" if op in ("shl", "sal") else f"alu_{op}"
        if op in ("rol", "ror"):
            return [
                f"    {{ {ut} r_ = {fn}<{ut}>(static_cast<{ut}>({a_e}), {cnt_e}, f_cf, f_of); "
                f"{write_stmt(all_p[0], 'r_')} }}"
            ], 1
        return [
            f"    {{ {ut} r_ = {fn}<{ut}>(static_cast<{ut}>({a_e}), {cnt_e}, f_cf, f_zf, f_sf, f_of, f_pf); "
            f"{write_stmt(all_p[0], 'r_')} }}"
        ], 1

    # ---- adc / sbb ----
    if op in ("adc", "sbb") and len(all_p) == 2:
        w = op_width(all_p[0], all_p[1])
        ut, _ = width_types[w]
        fn = "alu_adc" if op == "adc" else "alu_sbb"
        return [
            f"    {{ {ut} r_ = {fn}<{ut}>(static_cast<{ut}>({read_op(all_p[0], w)}), static_cast<{ut}>({read_op(all_p[1], w)}), f_cf, f_zf, f_sf, f_of, f_pf); "
            f"{write_stmt(all_p[0], 'r_')} }}"
        ], 1

    # ---- inc / dec / neg / not ----
    if op in ("inc", "dec") and len(all_p) == 1:
        w = op_width(all_p[0], all_p[0])
        ut, _ = width_types[w]
        afn = "alu_inc" if op == "inc" else "alu_dec"
        # inc/dec preserve f_cf!
        return [
            f"    {{ {ut} r_ = {afn}<{ut}>(static_cast<{ut}>({read_op(all_p[0], w)}), f_zf, f_sf, f_of, f_pf); "
            f"{write_stmt(all_p[0], 'r_')} }}"
        ], 1
    if op == "neg" and len(all_p) == 1:
        w = op_width(all_p[0], all_p[0])
        ut, _ = width_types[w]
        return [
            f"    {{ {ut} r_ = alu_neg<{ut}>(static_cast<{ut}>({read_op(all_p[0], w)}), f_cf, f_zf, f_sf, f_of, f_pf); "
            f"{write_stmt(all_p[0], 'r_')} }}"
        ], 1
    if op == "not" and len(all_p) == 1:
        w = op_width(all_p[0], all_p[0])
        ut, _ = width_types[w]
        return [f"    {write_stmt(all_p[0], f'static_cast<{ut}>(~static_cast<{ut}>({read_op(all_p[0], w)}))')}"], 1

    # ---- imul / mul (ALL widths 8/16/32/64, UB-free wide multiply, exact CF=OF) ----
    if op == "imul":
        if len(all_p) in (2, 3):
            w = op_width(all_p[0], all_p[1])
            ut, st = width_types[w]
            wst = WIDE_ST[w]
            s1_e = read_op(all_p[0] if len(all_p) == 2 else all_p[1], w)
            s2_e = read_op(all_p[1] if len(all_p) == 2 else all_p[2], w)
            return [
                f"    {{ {wst} p_ = static_cast<{wst}>(static_cast<{st}>({s1_e})) * static_cast<{wst}>(static_cast<{st}>({s2_e})); "
                f"{ut} lo_ = static_cast<{ut}>(p_); "
                f"f_cf = f_of = (p_ != static_cast<{wst}>(static_cast<{st}>(lo_))); "
                f"{write_stmt(all_p[0], 'lo_')} }}"
            ], 1
        if len(all_p) == 1:
            w = op_width(all_p[0], all_p[0])
            ut, st = width_types[w]
            wst = WIDE_ST[w]
            src_e = read_op(all_p[0], w)
            if w == 8:
                return [
                    f"    {{ int16_t p_ = static_cast<int16_t>(static_cast<int8_t>(r_rax)) * static_cast<int16_t>(static_cast<int8_t>({src_e})); "
                    f"uint16_t u_ = static_cast<uint16_t>(p_); "
                    f"r_rax = (r_rax & ~0xffffULL) | u_; "
                    f"f_cf = f_of = (p_ != static_cast<int16_t>(static_cast<int8_t>(static_cast<uint8_t>(u_)))); }}"
                ], 1
            if w == 16:
                return [
                    f"    {{ int32_t p_ = static_cast<int32_t>(static_cast<int16_t>(r_rax)) * static_cast<int32_t>(static_cast<int16_t>({src_e})); "
                    f"uint32_t u_ = static_cast<uint32_t>(p_); "
                    f"r_rax = (r_rax & ~0xffffULL) | static_cast<uint16_t>(u_); "
                    f"r_rdx = (r_rdx & ~0xffffULL) | static_cast<uint16_t>(u_ >> 16); "
                    f"f_cf = f_of = (p_ != static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(u_)))); }}"
                ], 1
            if w == 32:
                return [
                    f"    {{ int64_t p_ = static_cast<int64_t>(static_cast<int32_t>(r_rax)) * static_cast<int64_t>(static_cast<int32_t>({src_e})); "
                    f"uint64_t u_ = static_cast<uint64_t>(p_); "
                    f"r_rax = static_cast<uint32_t>(u_); r_rdx = static_cast<uint32_t>(u_ >> 32); "
                    f"f_cf = f_of = (p_ != static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(u_)))); }}"
                ], 1
            return [
                f"    {{ {wst} p_ = static_cast<{wst}>(static_cast<{st}>(r_rax)) * static_cast<{wst}>(static_cast<{st}>({src_e})); "
                f"unsigned __int128 u_ = static_cast<unsigned __int128>(p_); "
                f"r_rax = static_cast<uint64_t>(u_); r_rdx = static_cast<uint64_t>(u_ >> 64); "
                f"f_cf = f_of = (p_ != static_cast<{wst}>(static_cast<{st}>(static_cast<{ut}>(u_)))); }}"
            ], 1

    if op == "mul" and len(all_p) == 1:
        w = op_width(all_p[0], all_p[0])
        src_e = read_op(all_p[0], w)
        if w == 8:
            return [
                f"    {{ uint16_t p_ = static_cast<uint16_t>(static_cast<uint8_t>(r_rax)) * static_cast<uint16_t>(static_cast<uint8_t>({src_e})); "
                f"r_rax = (r_rax & ~0xffffULL) | p_; f_cf = f_of = ((p_ >> 8) != 0); }}"
            ], 1
        if w == 16:
            return [
                f"    {{ uint32_t p_ = static_cast<uint32_t>(static_cast<uint16_t>(r_rax)) * static_cast<uint32_t>(static_cast<uint16_t>({src_e})); "
                f"r_rax = (r_rax & ~0xffffULL) | static_cast<uint16_t>(p_); "
                f"r_rdx = (r_rdx & ~0xffffULL) | static_cast<uint16_t>(p_ >> 16); "
                f"f_cf = f_of = ((p_ >> 16) != 0); }}"
            ], 1
        if w == 32:
            return [
                f"    {{ uint64_t p_ = static_cast<uint64_t>(static_cast<uint32_t>(r_rax)) * static_cast<uint64_t>(static_cast<uint32_t>({src_e})); "
                f"r_rax = static_cast<uint32_t>(p_); r_rdx = static_cast<uint32_t>(p_ >> 32); "
                f"f_cf = f_of = ((p_ >> 32) != 0); }}"
            ], 1
        return [
            f"    {{ unsigned __int128 p_ = static_cast<unsigned __int128>(r_rax) * static_cast<unsigned __int128>({src_e}); "
            f"r_rax = static_cast<uint64_t>(p_); r_rdx = static_cast<uint64_t>(p_ >> 64); "
            f"f_cf = f_of = (r_rdx != 0); }}"
        ], 1

    # ---- div / idiv (ALL widths 8/16/32/64, UB-free overflow & div-by-0 guards) ----
    if op == "div" and len(all_p) == 1:
        w = op_width(all_p[0], all_p[0])
        src_e = read_op(all_p[0], w)
        if w == 8:
            return [
                f"    {{ uint8_t d_ = static_cast<uint8_t>({src_e}); uint16_t n_ = static_cast<uint16_t>(r_rax); "
                f"if (d_ != 0 && (n_ / d_) <= 0xffU) {{ uint8_t q_ = static_cast<uint8_t>(n_ / d_), r_ = static_cast<uint8_t>(n_ % d_); "
                f"r_rax = (r_rax & ~0xffffULL) | q_ | (static_cast<uint64_t>(r_) << 8); }} }}"
            ], 1
        if w == 16:
            return [
                f"    {{ uint16_t d_ = static_cast<uint16_t>({src_e}); uint32_t n_ = (static_cast<uint32_t>(static_cast<uint16_t>(r_rdx)) << 16) | static_cast<uint16_t>(r_rax); "
                f"if (d_ != 0 && (n_ / d_) <= 0xffffU) {{ r_rax = (r_rax & ~0xffffULL) | static_cast<uint16_t>(n_ / d_); r_rdx = (r_rdx & ~0xffffULL) | static_cast<uint16_t>(n_ % d_); }} }}"
            ], 1
        if w == 32:
            return [
                f"    {{ uint32_t d_ = static_cast<uint32_t>({src_e}); uint64_t n_ = (static_cast<uint64_t>(static_cast<uint32_t>(r_rdx)) << 32) | static_cast<uint32_t>(r_rax); "
                f"if (d_ != 0 && (n_ / d_) <= 0xffffffffULL) {{ r_rax = static_cast<uint32_t>(n_ / d_); r_rdx = static_cast<uint32_t>(n_ % d_); }} }}"
            ], 1
        return [
            f"    {{ uint64_t d_ = {src_e}; uint64_t q_ = 0, r_ = 0; "
            f"if (alu_udiv128(r_rdx, r_rax, d_, q_, r_)) {{ r_rax = q_; r_rdx = r_; }} }}"
        ], 1

    if op == "idiv" and len(all_p) == 1:
        w = op_width(all_p[0], all_p[0])
        src_e = read_op(all_p[0], w)
        if w == 8:
            return [
                f"    {{ int8_t d_ = static_cast<int8_t>({src_e}); int16_t n_ = static_cast<int16_t>(static_cast<uint16_t>(r_rax)); "
                f"if (d_ != 0 && !(n_ == -32768 && d_ == -1)) {{ int16_t q_ = static_cast<int16_t>(n_ / d_), r_ = static_cast<int16_t>(n_ % d_); "
                f"if (q_ >= -128 && q_ <= 127) {{ r_rax = (r_rax & ~0xffffULL) | static_cast<uint8_t>(static_cast<int8_t>(q_)) | (static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(r_))) << 8); }} }} }}"
            ], 1
        if w == 16:
            return [
                f"    {{ int16_t d_ = static_cast<int16_t>({src_e}); int32_t n_ = static_cast<int32_t>((static_cast<uint32_t>(static_cast<uint16_t>(r_rdx)) << 16) | static_cast<uint16_t>(r_rax)); "
                f"if (d_ != 0 && !(n_ == std::numeric_limits<int32_t>::min() && d_ == -1)) {{ int32_t q_ = n_ / d_, r_ = n_ % d_; "
                f"if (q_ >= -32768 && q_ <= 32767) {{ r_rax = (r_rax & ~0xffffULL) | static_cast<uint16_t>(static_cast<int16_t>(q_)); r_rdx = (r_rdx & ~0xffffULL) | static_cast<uint16_t>(static_cast<int16_t>(r_)); }} }} }}"
            ], 1
        if w == 32:
            return [
                f"    {{ int32_t d_ = static_cast<int32_t>({src_e}); int64_t n_ = static_cast<int64_t>((static_cast<uint64_t>(static_cast<uint32_t>(r_rdx)) << 32) | static_cast<uint32_t>(r_rax)); "
                f"if (d_ != 0 && !(n_ == std::numeric_limits<int64_t>::min() && d_ == -1)) {{ int64_t q_ = n_ / d_, r_ = n_ % d_; "
                f"if (q_ >= std::numeric_limits<int32_t>::min() && q_ <= std::numeric_limits<int32_t>::max()) {{ r_rax = static_cast<uint32_t>(static_cast<int32_t>(q_)); r_rdx = static_cast<uint32_t>(static_cast<int32_t>(r_)); }} }} }}"
            ], 1
        return [
            f"    {{ int64_t d_ = static_cast<int64_t>({src_e}); uint64_t q_ = 0, r_ = 0; "
            f"if (alu_idiv128(r_rdx, r_rax, d_, q_, r_)) {{ r_rax = q_; r_rdx = r_; }} }}"
        ], 1

    if op == "cdq":
        return ["    r_rdx = (static_cast<int32_t>(r_rax) < 0) ? 0xffffffffULL : 0ULL;"], 1
    if op == "cqo":
        return ["    r_rdx = (static_cast<int64_t>(r_rax) < 0) ? ~0ULL : 0ULL;"], 1
    if op == "cdqe":
        return ["    r_rax = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(r_rax)));"], 1

    # ---- xchg (implicit hardware LOCK when either operand is memory!) ----
    if op == "xchg" and len(all_p) == 2:
        w = op_width(all_p[0], all_p[1])
        ut, _ = width_types[w]
        m0 = mem_re.match(all_p[0].strip())
        m1 = mem_re.match(all_p[1].strip())
        if m0 or m1:
            mm, reg_op = (m0, all_p[1]) if m0 else (m1, all_p[0])
            pe = addr_expr(mm.group(3), mm.group(2))
            rv = read_op(reg_op, w)
            return [
                f"    {{ {ut} prev_ = __atomic_exchange_n(reinterpret_cast<{ut}*>({pe}), static_cast<{ut}>({rv}), __ATOMIC_SEQ_CST); "
                f"{write_stmt(reg_op, 'prev_')} }}"
            ], 1
        return [
            f"    {{ {ut} tmp_x_ = static_cast<{ut}>({read_op(all_p[0], w)}); "
            f"{write_stmt(all_p[0], read_op(all_p[1], w))} {write_stmt(all_p[1], 'tmp_x_')} }}"
        ], 1

    if op == "bswap" and len(all_p) == 1:
        w = op_width(all_p[0], all_p[0])
        fn = "__builtin_bswap64" if w == 64 else "__builtin_bswap32"
        return [f"    {write_stmt(all_p[0], f'{fn}({read_op(all_p[0], w)})')}"], 1

    # ---- bsr / bsf / tzcnt / lzcnt / popcnt (exact flags + bsr/bsf preserve dst when v==0!) ----
    if op in ("bsr", "bsf", "tzcnt", "lzcnt", "popcnt") and len(all_p) == 2:
        w = op_width(all_p[0], all_p[1])
        ut, _ = width_types[w]
        v = read_op(all_p[1], w)
        if op == "popcnt":
            return [
                f"    {{ {ut} v_ = static_cast<{ut}>({v}); "
                f"f_zf = (v_ == 0); f_cf = false; f_of = false; f_sf = false; f_pf = false; "
                f"{write_stmt(all_p[0], 'static_cast<uint64_t>(__builtin_popcountll(static_cast<uint64_t>(v_)))')} }}"
            ], 1
        if op == "bsf":
            return [
                f"    {{ {ut} v_ = static_cast<{ut}>({v}); f_zf = (v_ == 0); "
                f"if (v_ != 0) {{ {write_stmt(all_p[0], 'static_cast<uint64_t>(__builtin_ctzll(static_cast<uint64_t>(v_)))')} }} }}"
            ], 1
        if op == "bsr":
            return [
                f"    {{ {ut} v_ = static_cast<{ut}>({v}); f_zf = (v_ == 0); "
                f"if (v_ != 0) {{ {write_stmt(all_p[0], 'static_cast<uint64_t>(63 - __builtin_clzll(static_cast<uint64_t>(v_)))')} }} }}"
            ], 1
        if op == "tzcnt":
            return [
                f"    {{ {ut} v_ = static_cast<{ut}>({v}); "
                f"uint64_t r_ = v_ ? static_cast<uint64_t>(__builtin_ctzll(static_cast<uint64_t>(v_))) : {w}ULL; "
                f"f_cf = (v_ == 0); f_zf = (r_ == 0); {write_stmt(all_p[0], 'r_')} }}"
            ], 1
        return [
            f"    {{ {ut} v_ = static_cast<{ut}>({v}); "
            f"uint64_t r_ = v_ ? static_cast<uint64_t>(__builtin_clzll(static_cast<uint64_t>(v_)) - (64 - {w})) : {w}ULL; "
            f"f_cf = (v_ == 0); f_zf = (r_ == 0); {write_stmt(all_p[0], 'r_')} }}"
        ], 1

    # ---- bt / bts / btr (exact NON-inverted f_cf + x86 memory bit-base offset!) ----
    if op in ("bt", "bts", "btr") and len(all_p) == 2:
        w = op_width(all_p[0], all_p[0])
        ut, _ = width_types[w]
        mm = mem_re.match(all_p[0].strip())
        if mm:
            pe, bidx = _bit_mem_expr(mm, all_p[1], w, addr_expr, read_op, reg_map)
            if op == "bt":
                return [
                    f"    {{ uint64_t ba_ = {pe}; unsigned bidx_ = {bidx}; "
                    f"{ut} v_ = load_mem<{ut}>(ba_); f_cf = (((v_ >> bidx_) & static_cast<{ut}>(1)) != 0); }}"
                ], 1
            mut_e = f"(v_ | (static_cast<{ut}>(1) << bidx_))" if op == "bts" else f"(v_ & static_cast<{ut}>(~(static_cast<{ut}>(1) << bidx_)))"
            return [
                f"    {{ uint64_t ba_ = {pe}; unsigned bidx_ = {bidx}; "
                f"{ut} v_ = load_mem<{ut}>(ba_); f_cf = (((v_ >> bidx_) & static_cast<{ut}>(1)) != 0); "
                f"store_mem<{ut}>(ba_, static_cast<{ut}>({mut_e})); }}"
            ], 1
        bidx = f"(static_cast<unsigned>({read_op(all_p[1], 8)}) & {w - 1}U)"
        if op == "bt":
            return [
                f"    {{ {ut} v_ = static_cast<{ut}>({read_op(all_p[0], w)}); unsigned bidx_ = {bidx}; "
                f"f_cf = (((v_ >> bidx_) & static_cast<{ut}>(1)) != 0); }}"
            ], 1
        mut_e = f"(v_ | (static_cast<{ut}>(1) << bidx_))" if op == "bts" else f"(v_ & static_cast<{ut}>(~(static_cast<{ut}>(1) << bidx_)))"
        return [
            f"    {{ {ut} v_ = static_cast<{ut}>({read_op(all_p[0], w)}); unsigned bidx_ = {bidx}; "
            f"f_cf = (((v_ >> bidx_) & static_cast<{ut}>(1)) != 0); "
            f"{write_stmt(all_p[0], f'static_cast<{ut}>({mut_e})')} }}"
        ], 1

    # ---- Full 128-bit XmmReg SIMD + remaining misc ----
    simd_lines = dlsimd.lift_simd_or_misc(
        op, all_p,
        read_op=read_op, write_stmt=write_stmt, op_width=op_width,
        addr_expr=addr_expr, reg_map=reg_map, ptr_width=ptr_width,
        width_types=width_types, mem_re=mem_re, imm_re=IMM_RE,
    )
    if simd_lines is not None:
        return simd_lines, 1

    # ---- Indirect call (COM vtable / function pointer) with 8-arg Win64 forwarding ----
    if op == "call" and len(all_p) == 1:
        mm = mem_re.match(all_p[0].strip())
        if mm:
            ae = addr_expr(mm.group(3), mm.group(2))
            return [
                f"    {{ det_pack_call_ctx(ops, r_rsp, stack_frame, sizeof(stack_frame), x_xmm0, x_xmm1, x_xmm2, x_xmm3); "
                f"using Fn = uint64_t(*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t); "
                f"uint64_t fp_ = load_mem<uint64_t>({ae}); "
                f"if (fp_) {{ r_rax = reinterpret_cast<Fn>(static_cast<uintptr_t>(fp_))(r_rcx, r_rdx, r_r8, r_r9, det_stack_arg(0), det_stack_arg(1), det_stack_arg(2), det_stack_arg(3)); x_xmm0 = det_xmm_ret(); }} det_call_ctx().has_xmm_args = false; }}"
            ], 1
        if all_p[0].strip().lower() in reg_map:
            cn = reg_map[all_p[0].strip().lower()][0]
            return [
                f"    {{ det_pack_call_ctx(ops, r_rsp, stack_frame, sizeof(stack_frame), x_xmm0, x_xmm1, x_xmm2, x_xmm3); "
                f"using Fn = uint64_t(*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t); "
                f"if ({cn}) {{ r_rax = reinterpret_cast<Fn>(static_cast<uintptr_t>({cn}))(r_rcx, r_rdx, r_r8, r_r9, det_stack_arg(0), det_stack_arg(1), det_stack_arg(2), det_stack_arg(3)); x_xmm0 = det_xmm_ret(); }} det_call_ctx().has_xmm_args = false; }}"
            ], 1

    return None, 1


def _stmt_defs_uses(line: str) -> tuple[frozenset[str], frozenset[str], str | None]:
    """Compute exact (unconditional_defs, uses, droppable_kind) for one emitted line.

    droppable_kind:
      - 'flag': single pure `f_* = <rhs>;` statement (drop iff that flag is dead)
      - 'cmp_test': pure `alu_cmp`/`alu_test` statement (drop iff ALL 5 flags are dead)
      - None: NEVER drop (mutates GPR/XMM/memory/control-flow/calls)
    """
    s = line.strip()
    if not s or s.startswith("//") or s.startswith("/*") or LABEL_RE.match(s):
        return frozenset(), frozenset(), None

    # Pure single-flag assignment: `f_cf = ...;` (reject chained/compound or calls)
    m_sf = SINGLE_FLAG_WRITE_RE.match(s)
    if m_sf and "(" not in m_sf.group(2) and ";" not in m_sf.group(2):
        lhs, rhs = m_sf.group(1), m_sf.group(2)
        return frozenset({lhs}), frozenset(FLAG_TOKEN_RE.findall(rhs)), "flag"

    # Pure flag-only helper calls: alu_cmp / alu_test
    if (s.startswith("alu_cmp<") or s.startswith("alu_test<")) and s.endswith(", f_cf, f_zf, f_sf, f_of, f_pf);"):
        if "ops->" not in s and "__atomic" not in s:
            return ALL_FLAGS, frozenset(), "cmp_test"

    # Conditional branch / return / switch: never unconditionally defines flags
    if s.startswith("if (") or s.startswith("switch (") or s.startswith("return ") or s.startswith("goto "):
        return frozenset(), frozenset(FLAG_TOKEN_RE.findall(s)), None

    # Known ALU helpers (exact def/use sets)
    uses: set[str] = set()
    defs: set[str] = set()
    if "alu_adc<" in s or "alu_sbb<" in s:
        uses.add("f_cf")
        defs.update(ALL_FLAGS)
    elif "alu_inc<" in s or "alu_dec<" in s:
        defs.update(("f_zf", "f_sf", "f_of", "f_pf"))
    elif "alu_rol<" in s or "alu_ror<" in s:
        # rol/ror leave flags unchanged when masked count == 0
        pass
    elif "alu_shl<" in s or "alu_shr<" in s or "alu_sar<" in s:
        # shl/shr/sar leave ALL flags unchanged when masked count == 0
        pass
    elif any(k in s for k in ("alu_add<", "alu_sub<", "alu_neg<", "alu_logic<", "alu_cmp<", "alu_test<")):
        defs.update(ALL_FLAGS)
    elif "std::isnan(fa)" in s:
        defs.update(ALL_FLAGS)
    elif "f_cf = f_of =" in s:
        defs.update(("f_cf", "f_of"))
    elif "__builtin_popcountll" in s:
        defs.update(ALL_FLAGS)
    elif "f_zf = (v_ == 0);" in s:
        defs.add("f_zf")
    elif "f_cf = (v_ == 0); f_zf = (r_ == 0);" in s:
        defs.update(("f_cf", "f_zf"))
    elif "f_cf = (((" in s and "if (" not in s:
        defs.add("f_cf")

    # Any flag token appearing outside known pure def contexts counts conservatively as a use
    toks = set(FLAG_TOKEN_RE.findall(s))
    if not defs:
        uses.update(toks)
    elif "f_cf = f_of =" in s:
        uses.update(toks - {"f_cf", "f_of"})
    elif "__builtin_ctzll" in s or "__builtin_clzll" in s:
        uses.update(toks - defs)

    return frozenset(defs), frozenset(uses), None


def eliminate_dead_flags(lines: list[str]) -> list[str]:
    """Sound CFG backward dataflow fixed-point eliminator over {f_cf, f_zf, f_sf, f_of, f_pf}.

    Builds basic blocks from `L_<hex>:;`, `goto L_<hex>;`, `switch`, and `return`.
    NEVER deletes any statement that mutates a GPR, XMM register, memory, or calls a function.
    """
    n = len(lines)
    if n == 0:
        return []

    label_to_idx: dict[str, int] = {}
    for idx, ln in enumerate(lines):
        ml = LABEL_RE.match(ln.strip())
        if ml:
            label_to_idx[ml.group(1).lower()] = idx

    # Identify block leaders
    leaders: set[int] = {0}
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if LABEL_RE.match(s):
            leaders.add(idx)
        elif s.startswith("goto ") or s.startswith("return ") or s.startswith("switch ("):
            if idx + 1 < n:
                leaders.add(idx + 1)
    sorted_leaders = sorted(leaders)
    leader_to_bid = {li: bi for bi, li in enumerate(sorted_leaders)}

    blocks: list[tuple[int, int]] = []
    for bi, start in enumerate(sorted_leaders):
        end = sorted_leaders[bi + 1] if bi + 1 < len(sorted_leaders) else n
        blocks.append((start, end))

    # Build CFG successors
    num_b = len(blocks)
    succs: list[list[int]] = [[] for _ in range(num_b)]
    for bi, (start, end) in enumerate(blocks):
        s_set: set[int] = set()
        falls_through = True
        for idx in range(start, end):
            s = lines[idx].strip()
            for tgt in GOTO_TGT_RE.findall(s):
                tl = tgt.lower()
                if tl in label_to_idx and label_to_idx[tl] in leader_to_bid:
                    s_set.add(leader_to_bid[label_to_idx[tl]])
            if s.startswith("goto ") or s.startswith("return ") or s.startswith("switch ("):
                falls_through = False
        if falls_through and bi + 1 < num_b:
            s_set.add(bi + 1)
        succs[bi] = sorted(s_set)

    # Precompute per-line def/use/droppable info
    du = [_stmt_defs_uses(ln) for ln in lines]

    # Backward dataflow fixed-point
    live_in: list[set[str]] = [set() for _ in range(num_b)]
    live_out: list[set[str]] = [set() for _ in range(num_b)]
    changed = True
    while changed:
        changed = False
        for bi in range(num_b - 1, -1, -1):
            out_s: set[str] = set()
            for si in succs[bi]:
                out_s.update(live_in[si])
            if out_s != live_out[bi]:
                live_out[bi] = out_s
            cur = set(out_s)
            start, end = blocks[bi]
            for idx in range(end - 1, start - 1, -1):
                defs, uses, _ = du[idx]
                cur.difference_update(defs)
                cur.update(uses)
            if cur != live_in[bi]:
                live_in[bi] = cur
                changed = True

    # Drop ONLY provably dead pure-flag statements
    keep = [True] * n
    for bi in range(num_b):
        cur = set(live_out[bi])
        start, end = blocks[bi]
        for idx in range(end - 1, start - 1, -1):
            defs, uses, kind = du[idx]
            if kind == "flag":
                if not (defs & cur):
                    keep[idx] = False
                    continue
            elif kind == "cmp_test":
                if not (ALL_FLAGS & cur):
                    keep[idx] = False
                    continue
            cur.difference_update(defs)
            cur.update(uses)

    return [ln for idx, ln in enumerate(lines) if keep[idx]]
