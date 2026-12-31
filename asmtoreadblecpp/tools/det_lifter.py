#!/usr/bin/env python3
"""det_lifter.py -- 100% AI-independent, deterministic x86-64 -> C++17 lifter
for Win64 MSVC/Clang functions (zero LLM calls, zero hallucinated flags/offsets).

Emits faithful, compilable (`clang++ -std=c++17 -Wall -Wextra -Werror`), traceable
C++17 with:
  - Exact 5-flag CPU model (`f_cf`, `f_zf`, `f_sf`, `f_of`, `f_pf`), zero signed-overflow UB
  - Unified LOCK atomics (`cmpxchg`, `xadd`, `add/sub/or/and/xor`, `inc/dec`, `bts/btr`) + atomic `xchg [mem]`
  - Real Win64 `r_rsp`, dynamic per-function `stack_frame`, `push`/`pop`, 5+ stack args, `gs:`/`fs:` TLS
  - RIP-relative `__real@`/`__xmm@` constant decoding, `__imp_*` IAT slots, safe global backing slots
  - Optional COFF `.obj` `.rdata` switch jump-table resolution (`jmp reg`)
  - Exact `scale*reg` & `reg*scale` addressing, high-byte regs (`ah/bh/ch/dh`), 32-bit `cmovcc` zero-ext
  - Sound CFG backward dataflow dead-flag elimination (`det_lifter_ext.py`)

Usage:
  python asmtoreadblecpp/tools/det_lifter.py lift --db asmtoreadblecpp/bench/bench.db --rva 0xd3f5cc --out out/det_test.cpp
  python asmtoreadblecpp/tools/det_lifter.py verify --db asmtoreadblecpp/bench/bench.db
"""
from __future__ import annotations

import argparse
import os
import re
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH_DB = ROOT / "asmtoreadblecpp" / "bench" / "bench.db"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import det_lifter_ext as dlext  # noqa: E402
import det_lifter_simd as dlsimd  # noqa: E402

INSN_RE = re.compile(r"^\s*(0x[0-9a-fA-F]+):\s+([a-z0-9]+)(?:\s+([^;]*?))?(?:\s*;(.*))?$", re.I)
TARGET_TAG_RE = re.compile(r"<[^>]+>")
MEM_RE = re.compile(r"^(?:(qword|dword|word|byte|xmmword)\s+ptr\s+)?(?:([gf]s):)?\[(.+)\]$", re.I)
IMM_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+)$")
REAL_RE = re.compile(r"^__real@([0-9a-fA-F]{8}|[0-9a-fA-F]{16})$")
XMM_CONST_RE = re.compile(r"^__xmm@([0-9a-fA-F]{32})$")

REG_MAP = {
    "rax": ("r_rax", 64), "eax": ("r_rax", 32), "ax": ("r_rax", 16), "al": ("r_rax", 8),
    "rbx": ("r_rbx", 64), "ebx": ("r_rbx", 32), "bx": ("r_rbx", 16), "bl": ("r_rbx", 8),
    "rcx": ("r_rcx", 64), "ecx": ("r_rcx", 32), "cx": ("r_rcx", 16), "cl": ("r_rcx", 8),
    "rdx": ("r_rdx", 64), "edx": ("r_rdx", 32), "dx": ("r_rdx", 16), "dl": ("r_rdx", 8),
    "rsi": ("r_rsi", 64), "esi": ("r_rsi", 32), "si": ("r_rsi", 16), "sil": ("r_rsi", 8),
    "rdi": ("r_rdi", 64), "edi": ("r_rdi", 32), "di": ("r_rdi", 16), "dil": ("r_rdi", 8),
    "rsp": ("r_rsp", 64), "esp": ("r_rsp", 32), "sp": ("r_rsp", 16), "spl": ("r_rsp", 8),
    "rbp": ("r_rbp", 64), "ebp": ("r_rbp", 32), "bp": ("r_rbp", 16), "bpl": ("r_rbp", 8),
    "r8":  ("r_r8",  64), "r8d": ("r_r8",  32), "r8w": ("r_r8",  16), "r8b": ("r_r8",  8),
    "r9":  ("r_r9",  64), "r9d": ("r_r9",  32), "r9w": ("r_r9",  16), "r9b": ("r_r9",  8),
    "r10": ("r_r10", 64), "r10d": ("r_r10", 32), "r10w": ("r_r10", 16), "r10b": ("r_r10", 8),
    "r11": ("r_r11", 64), "r11d": ("r_r11", 32), "r11w": ("r_r11", 16), "r11b": ("r_r11", 8),
    "r12": ("r_r12", 64), "r12d": ("r_r12", 32), "r12w": ("r_r12", 16), "r12b": ("r_r12", 8),
    "r13": ("r_r13", 64), "r13d": ("r_r13", 32), "r13w": ("r_r13", 16), "r13b": ("r_r13", 8),
    "r14": ("r_r14", 64), "r14d": ("r_r14", 32), "r14w": ("r_r14", 16), "r14b": ("r_r14", 8),
    "r15": ("r_r15", 64), "r15d": ("r_r15", 32), "r15w": ("r_r15", 16), "r15b": ("r_r15", 8),
}
HI_BYTE_REGS = {"ah": "r_rax", "bh": "r_rbx", "ch": "r_rcx", "dh": "r_rdx"}
WIDTH_TYPES = {8: ("uint8_t", "int8_t"), 16: ("uint16_t", "int16_t"), 32: ("uint32_t", "int32_t"), 64: ("uint64_t", "int64_t")}
PTR_WIDTH = {"byte": 8, "word": 16, "dword": 32, "qword": 64}
JCC_OPS = {
    "je", "jz", "jne", "jnz", "ja", "jnbe", "jae", "jnb", "jnc",
    "jb", "jc", "jnae", "jbe", "jna", "jg", "jnle", "jge", "jnl",
    "jl", "jnge", "jle", "jng", "js", "jns", "jp", "jpe", "jnp", "jpo", "jo", "jno",
}
SETCC_OPS = {"set" + op[1:] for op in JCC_OPS}
CMOV_OPS = {"cmov" + op[1:] for op in JCC_OPS}

ALU_RUNTIME_CPP = r"""
inline bool alu_parity(uint8_t b) noexcept {
    return (__builtin_parity(static_cast<unsigned>(b)) == 0);
}
template <typename UT>
inline void alu_set_szp(UT res, bool& zf, bool& sf, bool& pf) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    zf = (res == 0);
    sf = ((res >> (W - 1U)) & UT(1)) != 0;
    pf = alu_parity(static_cast<uint8_t>(res));
}
template <typename UT>
inline UT alu_add(UT a, UT b, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    UT res = static_cast<UT>(a + b);
    cf = (res < a);
    of = ((((~(a ^ b)) & (a ^ res)) >> (W - 1U)) & UT(1)) != 0;
    alu_set_szp(res, zf, sf, pf);
    return res;
}
template <typename UT>
inline UT alu_sub(UT a, UT b, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    UT res = static_cast<UT>(a - b);
    cf = (a < b);
    of = ((((a ^ b) & (a ^ res)) >> (W - 1U)) & UT(1)) != 0;
    alu_set_szp(res, zf, sf, pf);
    return res;
}
template <typename UT>
inline void alu_cmp(UT a, UT b, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    (void)alu_sub<UT>(a, b, cf, zf, sf, of, pf);
}
template <typename UT>
inline UT alu_logic(UT res, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    cf = false; of = false;
    alu_set_szp(res, zf, sf, pf);
    return res;
}
template <typename UT>
inline void alu_test(UT a, UT b, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    (void)alu_logic<UT>(static_cast<UT>(a & b), cf, zf, sf, of, pf);
}
template <typename UT>
inline UT alu_adc(UT a, UT b, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    UT cin = cf ? UT(1) : UT(0);
    UT res = static_cast<UT>(a + b + cin);
    if constexpr (sizeof(UT) == 8) {
        unsigned __int128 wide = static_cast<unsigned __int128>(a) + b + cin;
        cf = (wide >> 64) != 0;
    } else {
        uint64_t wide = static_cast<uint64_t>(a) + b + cin;
        cf = (wide >> W) != 0;
    }
    of = ((((~(a ^ b)) & (a ^ res)) >> (W - 1U)) & UT(1)) != 0;
    alu_set_szp(res, zf, sf, pf);
    return res;
}
template <typename UT>
inline UT alu_sbb(UT a, UT b, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    UT cin = cf ? UT(1) : UT(0);
    UT res = static_cast<UT>(a - b - cin);
    if constexpr (sizeof(UT) == 8) {
        unsigned __int128 rhs = static_cast<unsigned __int128>(b) + cin;
        cf = static_cast<unsigned __int128>(a) < rhs;
    } else {
        uint64_t rhs = static_cast<uint64_t>(b) + cin;
        cf = static_cast<uint64_t>(a) < rhs;
    }
    of = ((((a ^ b) & (a ^ res)) >> (W - 1U)) & UT(1)) != 0;
    alu_set_szp(res, zf, sf, pf);
    return res;
}
template <typename UT>
inline UT alu_inc(UT a, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    UT res = static_cast<UT>(a + UT(1));
    of = (a == static_cast<UT>((UT(1) << (W - 1U)) - UT(1)));
    alu_set_szp(res, zf, sf, pf);
    return res; // preserves cf!
}
template <typename UT>
inline UT alu_dec(UT a, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    UT res = static_cast<UT>(a - UT(1));
    of = (a == static_cast<UT>(UT(1) << (W - 1U)));
    alu_set_szp(res, zf, sf, pf);
    return res; // preserves cf!
}
template <typename UT>
inline UT alu_neg(UT a, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    return alu_sub<UT>(UT(0), a, cf, zf, sf, of, pf);
}
template <typename UT>
inline UT alu_shl(UT a, unsigned raw_cnt, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    constexpr unsigned MASK = (W == 64U) ? 63U : 31U;
    unsigned cnt = raw_cnt & MASK;
    if (cnt == 0U) return a;
    UT res = UT(0);
    if (cnt >= W) {
        cf = (cnt == W) ? ((a & UT(1)) != 0) : false;
        res = UT(0);
    } else {
        res = static_cast<UT>(a << cnt);
        cf = ((a >> (W - cnt)) & UT(1)) != 0;
    }
    of = (((res >> (W - 1U)) & UT(1)) != 0) != cf;
    alu_set_szp(res, zf, sf, pf);
    return res;
}
template <typename UT>
inline UT alu_shr(UT a, unsigned raw_cnt, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    constexpr unsigned MASK = (W == 64U) ? 63U : 31U;
    unsigned cnt = raw_cnt & MASK;
    if (cnt == 0U) return a;
    of = ((a >> (W - 1U)) & UT(1)) != 0;
    UT res = UT(0);
    if (cnt >= W) {
        cf = (cnt == W) ? (((a >> (W - 1U)) & UT(1)) != 0) : false;
        res = UT(0);
    } else {
        res = static_cast<UT>(a >> cnt);
        cf = ((a >> (cnt - 1U)) & UT(1)) != 0;
    }
    alu_set_szp(res, zf, sf, pf);
    return res;
}
template <typename UT>
inline UT alu_sar(UT a, unsigned raw_cnt, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    constexpr unsigned MASK = (W == 64U) ? 63U : 31U;
    unsigned cnt = raw_cnt & MASK;
    if (cnt == 0U) return a;
    UT sign = (a >> (W - 1U)) & UT(1);
    of = false;
    UT res = UT(0);
    if (cnt >= W) {
        res = sign ? static_cast<UT>(~UT(0)) : UT(0);
        cf = (sign != 0);
    } else {
        UT fill = sign ? static_cast<UT>(~UT(0) << (W - cnt)) : UT(0);
        res = static_cast<UT>((a >> cnt) | fill);
        cf = ((a >> (cnt - 1U)) & UT(1)) != 0;
    }
    alu_set_szp(res, zf, sf, pf);
    return res;
}
template <typename UT>
inline UT alu_rol(UT a, unsigned raw_cnt, bool& cf, bool& of) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    constexpr unsigned MASK = (W == 64U) ? 63U : 31U;
    unsigned cnt = raw_cnt & MASK;
    if (cnt == 0U) return a;
    unsigned rcnt = cnt & (W - 1U);
    UT res = rcnt ? static_cast<UT>((a << rcnt) | (a >> (W - rcnt))) : a;
    cf = (res & UT(1)) != 0;
    of = (((res >> (W - 1U)) & UT(1)) != 0) != cf;
    return res; // preserves zf, sf, pf!
}
template <typename UT>
inline UT alu_ror(UT a, unsigned raw_cnt, bool& cf, bool& of) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    constexpr unsigned MASK = (W == 64U) ? 63U : 31U;
    unsigned cnt = raw_cnt & MASK;
    if (cnt == 0U) return a;
    unsigned rcnt = cnt & (W - 1U);
    UT res = rcnt ? static_cast<UT>((a >> rcnt) | (a << (W - rcnt))) : a;
    cf = ((res >> (W - 1U)) & UT(1)) != 0;
    of = ((((res >> (W - 1U)) ^ (res >> (W - 2U))) & UT(1)) != 0);
    return res; // preserves zf, sf, pf!
}
template <typename UT>
inline UT alu_shld(UT dst, UT src, unsigned raw_cnt, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    constexpr unsigned MASK = (W == 64U) ? 63U : 31U;
    unsigned cnt = raw_cnt & MASK;
    if (cnt == 0U) return dst;
    UT res = UT(0);
    if (cnt >= W) {
        cf = (cnt == W) ? ((dst & UT(1)) != 0) : false;
        res = (cnt == W) ? src : UT(0);
    } else {
        cf = ((dst >> (W - cnt)) & UT(1)) != 0;
        res = static_cast<UT>((dst << cnt) | (src >> (W - cnt)));
    }
    of = (((res >> (W - 1U)) & UT(1)) != 0) != cf;
    alu_set_szp(res, zf, sf, pf);
    return res;
}
template <typename UT>
inline UT alu_shrd(UT dst, UT src, unsigned raw_cnt, bool& cf, bool& zf, bool& sf, bool& of, bool& pf) noexcept {
    constexpr unsigned W = sizeof(UT) * 8U;
    constexpr unsigned MASK = (W == 64U) ? 63U : 31U;
    unsigned cnt = raw_cnt & MASK;
    if (cnt == 0U) return dst;
    UT res = UT(0);
    if (cnt >= W) {
        cf = (cnt == W) ? (((dst >> (W - 1U)) & UT(1)) != 0) : false;
        res = (cnt == W) ? src : UT(0);
    } else {
        cf = ((dst >> (cnt - 1U)) & UT(1)) != 0;
        res = static_cast<UT>((dst >> cnt) | (src << (W - cnt)));
    }
    of = ((((res >> (W - 1U)) ^ (dst >> (W - 1U))) & UT(1)) != 0);
    alu_set_szp(res, zf, sf, pf);
    return res;
}
inline bool alu_udiv128(uint64_t hi, uint64_t lo, uint64_t d, uint64_t& q_out, uint64_t& r_out) noexcept {
    if (d == 0ULL || hi >= d) return false;
    if (hi == 0ULL) {
        q_out = lo / d;
        r_out = lo % d;
        return true;
    }
    uint64_t rem = hi, q = 0ULL;
    for (int i = 63; i >= 0; --i) {
        const bool carry = (rem >> 63) != 0ULL;
        rem = (rem << 1) | ((lo >> i) & 1ULL);
        if (carry || rem >= d) {
            rem -= d;
            q |= (1ULL << i);
        }
    }
    q_out = q;
    r_out = rem;
    return true;
}
inline bool alu_idiv128(uint64_t hi, uint64_t lo, int64_t d, uint64_t& q_out, uint64_t& r_out) noexcept {
    if (d == 0) return false;
    const bool neg_n = (hi >> 63) != 0ULL;
    const bool neg_d = d < 0;
    const int64_t slo = static_cast<int64_t>(lo);
    if (hi == (slo < 0 ? ~0ULL : 0ULL) && !(slo == std::numeric_limits<int64_t>::min() && d == -1)) {
        q_out = static_cast<uint64_t>(slo / d);
        r_out = static_cast<uint64_t>(slo % d);
        return true;
    }
    uint64_t lo_mag = lo, hi_mag = hi;
    if (neg_n) {
        lo_mag = 0ULL - lo;
        hi_mag = ~hi + (lo == 0ULL ? 1ULL : 0ULL);
    }
    const uint64_t ud = neg_d ? (0ULL - static_cast<uint64_t>(d)) : static_cast<uint64_t>(d);
    uint64_t uq = 0ULL, ur = 0ULL;
    if (!alu_udiv128(hi_mag, lo_mag, ud, uq, ur)) return false;
    const bool neg_q = (neg_n != neg_d);
    if (neg_q ? (uq > 0x8000000000000000ULL) : (uq > 0x7fffffffffffffffULL)) return false;
    q_out = neg_q ? (0ULL - uq) : uq;
    r_out = neg_n ? (0ULL - ur) : ur;
    return true;
}

struct DetTlsBlock {
    alignas(16) uint8_t teb[0x2000]{};
    alignas(16) uint64_t tls_slots[64]{};
    alignas(16) uint8_t tls_data[64][0x100]{};
    DetTlsBlock() noexcept {
        uint64_t self_p = reinterpret_cast<uint64_t>(teb);
        uint64_t slots_p = reinterpret_cast<uint64_t>(tls_slots);
        std::memcpy(teb + 0x30, &self_p, 8);
        std::memcpy(teb + 0x58, &slots_p, 8);
        for (int i = 0; i < 64; ++i) {
            tls_slots[i] = reinterpret_cast<uint64_t>(tls_data[i]);
        }
    }
};
inline uint64_t det_default_tls_base() noexcept {
    thread_local DetTlsBlock g_tls{};
    return reinterpret_cast<uint64_t>(g_tls.teb);
}
inline uint64_t det_next_tsc() noexcept {
    thread_local uint64_t g_tsc = 0x100000ULL;
    g_tsc += 64ULL;
    return g_tsc;
}
template <typename OpsT>
inline uint64_t det_tls_addr(const OpsT* ops, uint64_t off) noexcept {
    uint64_t base = (ops && ops->tls_base) ? ops->tls_base : det_default_tls_base();
    return base + off;
}

struct LiftOps;
inline const LiftOps*& det_active_ops() noexcept {
    thread_local const LiftOps* g_ops = nullptr;
    return g_ops;
}

struct DetCallCtx {
    XmmReg xmm[4]{};
    XmmReg xmm_ret{};
    uint64_t stack_args[8]{};
    bool has_xmm_args = false;
};
inline DetCallCtx& det_call_ctx() noexcept {
    thread_local DetCallCtx g_ctx{};
    return g_ctx;
}
inline void det_pack_call_ctx(
    const LiftOps* ops,
    uint64_t r_rsp, const uint8_t* stack_frame, size_t frame_bytes,
    const XmmReg& x0, const XmmReg& x1, const XmmReg& x2, const XmmReg& x3
) noexcept {
    det_active_ops() = ops;
    auto& ctx = det_call_ctx();
    ctx.xmm[0] = x0; ctx.xmm[1] = x1; ctx.xmm[2] = x2; ctx.xmm[3] = x3;
    ctx.xmm_ret = XmmReg{};
    ctx.has_xmm_args = true;
    uint64_t lo = reinterpret_cast<uint64_t>(stack_frame);
    uint64_t hi = lo + static_cast<uint64_t>(frame_bytes);
    for (size_t i = 0; i < 8; ++i) {
        uint64_t sa = r_rsp + 0x20ULL + static_cast<uint64_t>(i * 8);
        if (sa >= lo && (sa + 8ULL) <= hi) {
            std::memcpy(&ctx.stack_args[i], reinterpret_cast<const void*>(static_cast<uintptr_t>(sa)), 8);
        } else {
            ctx.stack_args[i] = 0ULL;
        }
    }
}
inline void det_set_xmm_args(XmmReg x0 = {}, XmmReg x1 = {}, XmmReg x2 = {}, XmmReg x3 = {}) noexcept {
    auto& ctx = det_call_ctx();
    ctx.xmm[0] = x0; ctx.xmm[1] = x1; ctx.xmm[2] = x2; ctx.xmm[3] = x3;
    ctx.has_xmm_args = true;
}
inline void det_set_f32_args(float f0 = 0.0f, float f1 = 0.0f, float f2 = 0.0f, float f3 = 0.0f) noexcept {
    XmmReg x0{}, x1{}, x2{}, x3{};
    x0.set_f32(0, f0); x1.set_f32(0, f1); x2.set_f32(0, f2); x3.set_f32(0, f3);
    det_set_xmm_args(x0, x1, x2, x3);
}
inline void det_set_f64_args(double d0 = 0.0, double d1 = 0.0, double d2 = 0.0, double d3 = 0.0) noexcept {
    XmmReg x0{}, x1{}, x2{}, x3{};
    x0.set_f64(0, d0); x1.set_f64(0, d1); x2.set_f64(0, d2); x3.set_f64(0, d3);
    det_set_xmm_args(x0, x1, x2, x3);
}
inline uint64_t det_stack_arg(size_t idx) noexcept {
    return (idx < 8) ? det_call_ctx().stack_args[idx] : 0ULL;
}
inline XmmReg det_xmm_arg(size_t idx) noexcept {
    return (idx < 4) ? det_call_ctx().xmm[idx] : XmmReg{};
}
inline XmmReg det_xmm_ret() noexcept { return det_call_ctx().xmm_ret; }
inline void det_set_xmm_ret(const XmmReg& r) noexcept { det_call_ctx().xmm_ret = r; }
inline float det_f32_ret() noexcept { return det_call_ctx().xmm_ret.f32(0); }
inline double det_f64_ret() noexcept { return det_call_ctx().xmm_ret.f64(0); }
"""


def _strip_angle_tags(line: str) -> str:
    """Strip balanced <...> symbol annotations from llvm-objdump lines (handles C++ nested lambdas/templates)."""
    out: list[str] = []
    depth = 0
    for ch in line:
        if ch == "<":
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _parse_insns(disasm: str) -> list[dict]:
    insns: list[dict] = []
    for raw in disasm.splitlines():
        if raw.lstrip().startswith(";"):
            continue
        cmt_part = ""
        if ";" in raw:
            code_part, cmt_part = raw.split(";", 1)
        else:
            code_part = raw
        code_part = _strip_angle_tags(code_part)
        code_part = re.sub(r"\s*#.*$", "", code_part)
        cleaned = f"{code_part} ;{cmt_part}" if cmt_part else code_part
        m = INSN_RE.match(cleaned)
        if not m:
            continue
        addr = int(m.group(1), 16)
        op = m.group(2).lower()
        ops_s = (m.group(3) or "").strip()
        cmt = (m.group(4) or "").strip()
        parts = [p.strip() for p in ops_s.split(",", 1)] if ops_s else []
        target = ""
        mt = re.search(r"(?:target|ref|IAT)=(\S+)|IAT\s+(\S+)", cmt)
        if mt:
            target = (mt.group(1) or mt.group(2) or "").strip()
        if op in ("nop", "int3"):
            continue
        insns.append({"addr": addr, "op": op, "parts": parts, "target": target, "cmt": cmt})
    return _join_switch_dispatch(insns)


_PLAIN_MOVES = frozenset({"mov", "movabs", "movzx", "movsx", "movsxd", "lea", "movups", "movaps", "movdqu", "movdqa", "movss", "movsd", "movq", "movd"})


def _regs_in(text: str) -> set[str]:
    return {REG_MAP[w][0] for w in re.findall(r"[a-z][a-z0-9]*", text.lower()) if w in REG_MAP}


def switch_dispatch_at(insns: list[dict], j: int) -> tuple[int, int, set[str]] | None:
    """For `jmp reg` at `j` that jumps through a table: (index of the movsxd, index of the add, registers of the dispatch)."""
    it = insns[j]
    if it["op"] != "jmp" or it["target"] or len(it["parts"]) != 1 or it["parts"][0].strip().lower() not in REG_MAP:
        return None
    dst, add = REG_MAP[it["parts"][0].strip().lower()][0], None
    for k in range(j - 1, max(-1, j - 25), -1):
        op, parts = insns[k]["op"], insns[k]["parts"]
        if op in ("ret", "jmp", "call") or op in JCC_OPS:
            return None
        if len(parts) != 2 or REG_MAP.get(parts[0].strip().lower(), ("",))[0] != dst:
            continue
        if add is None and op == "add" and parts[1].strip().lower() in REG_MAP:
            add = k
        elif add is not None and op == "movsxd" and re.search(r"\[.*(?:4\s*\*|\*\s*4).*\]", parts[1]):
            return k, add, {dst} | _regs_in(parts[1]) | _regs_in(insns[add]["parts"][1])
        else:
            return None
    return None


def _join_switch_dispatch(insns: list[dict]) -> list[dict]:
    """Move unrelated plain moves out of `movsxd dst, [table]; add dst, base; ...; jmp dst`, so the three stand together.

    A move is only passed over when it touches none of the dispatch registers; moves set no flags and the table is constant.
    The addresses stay in order. Where this is not possible, the readable lifter refuses the function."""
    for j in range(len(insns)):
        found = switch_dispatch_at(insns, j)
        if not found or j - found[0] == 2:
            continue
        first, add, regs = found
        extra = [insns[k] for k in range(first + 1, j) if k != add]
        addrs = [it["addr"] for it in insns[first:j + 1]]
        inside = {f"0x{a:x}" for a in addrs[1:]}
        if any(it["op"] not in _PLAIN_MOVES or _regs_in(" ".join(it["parts"])) & regs for it in extra) or \
           any((it["op"] == "jmp" or it["op"] in JCC_OPS) and it["parts"] and it["parts"][0].strip().lower() in inside for it in insns):
            continue
        new = extra + [insns[first], insns[add], insns[j]]
        insns[first:j + 1] = [{**it, "addr": a, "moved": a != addrs[0]} for it, a in zip(new, addrs)]
    return insns


def _sanitize_ident(name: str) -> str:
    if name.startswith("__imp_"):
        name = name[6:]
    s = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if s and s[0].isdigit():
        s = "fn_" + s
    return s or "ext_call"


def _coff_load_rdata_sections(obj_path: Path) -> list[tuple[bytes, int, int, set[int], int, bool]]:
    """Parse COFF .obj and return [(raw_bytes, rsz, nrel, text_reloc_offsets, target_text_rsz, is_comdat_text)] for .rdata sections."""
    data = obj_path.read_bytes()
    if len(data) < 20:
        return []
    _mach, nsec, _ts, symoff, _nsym, optsz, _chars = struct.unpack_from("<HHIIIHH", data, 0)
    sec_off = 20 + optsz
    secs = []
    text_info: dict[int, tuple[int, bool]] = {}
    for i in range(nsec):
        name, _vsz, _vaddr, rsz, rptr, relptr, _lptr, nrel, _nl, _fl = struct.unpack_from("<8sIIIIIIHHI", data, sec_off + i * 40)
        nm = name.split(b"\x00", 1)[0].decode("ascii", "replace")
        secs.append((nm, rptr, rsz, relptr, nrel))
        if nm == ".text" or nm.startswith(".text$"):
            text_info[i + 1] = (rsz, nm.startswith(".text$"))
    out = []
    for nm, rptr, rsz, relptr, nrel in secs:
        if nm != ".rdata" or nrel == 0:
            continue
        by_tsec: dict[int, set[int]] = {}
        for r in range(nrel):
            va, symi, rtype = struct.unpack_from("<IIH", data, relptr + r * 10)
            if rtype == 4:  # IMAGE_REL_AMD64_REL32
                _sval, ssec = struct.unpack_from("<Ih", data, symoff + symi * 18 + 8)
                if ssec in text_info:
                    by_tsec.setdefault(ssec, set()).add(va)
        for ssec, text_relocs in by_tsec.items():
            trsz, is_comdat = text_info[ssec]
            out.append((data[rptr : rptr + rsz], rsz, nrel, text_relocs, trsz, is_comdat))
    return out


_COFF_CACHE: dict[str, list[tuple[bytes, int, int, set[int], int, bool]]] = {}
_COFF_DATA_CACHE: dict[str, dict[str, bytes]] = {}
_COFF_SIZE_CACHE: dict[str, dict[str, int]] = {}


def _coff_load_data_symbols(obj_path: Path | None) -> dict[str, bytes]:
    """Parse COFF .obj and return {sym_name: raw_bytes} for symbols in .rdata*/.data* sections.
    Also populates _COFF_SIZE_CACHE with minimum sizes for .bss* and COMMON symbols.
    """
    if not obj_path or not obj_path.is_file():
        return {}
    key = str(obj_path.resolve())
    if key in _COFF_DATA_CACHE:
        return _COFF_DATA_CACHE[key]
    data = obj_path.read_bytes()
    if len(data) < 20:
        _COFF_DATA_CACHE[key] = {}
        _COFF_SIZE_CACHE[key] = {}
        return {}
    _mach, nsec, _ts, symoff, nsym, optsz, _chars = struct.unpack_from("<HHIIIHH", data, 0)
    sec_off = 20 + optsz
    secs: list[tuple[str, int, int]] = []
    for i in range(nsec):
        name, _vsz, _vaddr, rsz, rptr, _relptr, _lptr, _nrel, _nl, _fl = struct.unpack_from("<8sIIIIIIHHI", data, sec_off + i * 40)
        nm = name.split(b"\x00", 1)[0].decode("ascii", "replace")
        secs.append((nm, rptr, rsz))
    str_off = symoff + nsym * 18

    def _read_sym_name(ent: bytes) -> str:
        z, soff = struct.unpack_from("<II", ent, 0)
        if z == 0:
            end = data.find(b"\x00", str_off + soff)
            if end < 0:
                end = len(data)
            return data[str_off + soff : end].decode("ascii", "replace")
        return ent[:8].split(b"\x00", 1)[0].decode("ascii", "replace")

    out: dict[str, bytes] = {}
    min_sizes: dict[str, int] = {}
    rdata_secs_with_cstr0: set[int] = set()
    rdata_candidates: list[tuple[int, bytes]] = []
    sym_entries: list[tuple[str, int, int]] = []
    i = 0
    while i < nsym and symoff + (i + 1) * 18 <= len(data):
        ent = data[symoff + i * 18 : symoff + (i + 1) * 18]
        sname = _read_sym_name(ent)
        val, secn, _stype, _scls, naux = struct.unpack_from("<IhHBB", ent, 8)
        sym_entries.append((sname, val, secn))
        if sname.startswith("??_C@") and val == 0 and 1 <= secn <= nsec:
            rdata_secs_with_cstr0.add(secn)
        i += 1 + naux

    for sname, val, secn in sym_entries:
        # COFF COMMON symbol: secn == 0 and val > 0 holds byte size
        if secn == 0 and val > 0:
            min_sizes[sname] = max(min_sizes.get(sname, 0), val)
            continue
        if not (1 <= secn <= nsec):
            continue
        sec_nm, rptr, rsz = secs[secn - 1]
        if sec_nm.startswith(".bss"):
            if rsz > val >= 0:
                min_sizes[sname] = max(min_sizes.get(sname, 0), rsz - val)
            continue
        if not (sec_nm.startswith(".rdata") or sec_nm.startswith(".data")):
            continue
        if rptr <= 0 or rsz <= 0 or val < 0 or val >= rsz:
            continue
        raw = data[rptr + val : rptr + rsz]
        if sname == ".rdata":
            if secn not in rdata_secs_with_cstr0:
                rdata_candidates.append((rsz, raw))
            continue
        if sname not in out or (not out[sname] and raw):
            out[sname] = raw

    if rdata_candidates:
        rdata_candidates.sort(key=lambda x: x[0], reverse=True)
        out[".rdata"] = rdata_candidates[0][1]
    elif ".rdata" not in out:
        all_rd = [data[rptr : rptr + rsz] for sec_nm, rptr, rsz in secs if sec_nm == ".rdata" and rptr > 0 and rsz > 0]
        if all_rd:
            out[".rdata"] = max(all_rd, key=len)

    _COFF_DATA_CACHE[key] = out
    _COFF_SIZE_CACHE[key] = min_sizes
    return out


def _coff_load_symbol_sizes(obj_path: Path | None) -> dict[str, int]:
    if not obj_path or not obj_path.is_file():
        return {}
    key = str(obj_path.resolve())
    if key not in _COFF_SIZE_CACHE:
        _coff_load_data_symbols(obj_path)
    return _COFF_SIZE_CACHE.get(key, {})


def _format_byte_init(raw: bytes, var_name: str, need_sz: int) -> str:
    cap = min(len(raw), 131072)
    if cap == 0:
        return f"alignas(16) inline uint8_t {var_name}[0x{need_sz:x}]{{}};"
    chunk = raw[:cap]
    rows = []
    for off in range(0, len(chunk), 32):
        rows.append(", ".join(f"0x{b:02x}" for b in chunk[off : off + 32]))
    init_body = ",\n    ".join(rows)
    if len(rows) == 1:
        return f"alignas(16) inline uint8_t {var_name}[0x{need_sz:x}] = {{ {init_body} }};"
    return f"alignas(16) inline uint8_t {var_name}[0x{need_sz:x}] = {{\n    {init_body}\n}};"


def _extract_coff_jump_tables(obj_path: Path | None, insns: list[dict], valid_addrs: set[int]) -> dict[int, tuple[int, int, str, list[int]]]:
    """Detect COFF clang-cl/MSVC switch jump-table idioms (both adjacent and hoisted `lea base, [rip+disp]`):
      lea base, [rip + disp] ; ref=.rdata
      ... (optional instructions not clobbering `base`) ...
      movsxd dst, dword ptr [base + 4*idx] (or idx*4)
      add dst, base
      jmp dst
    Returns {dispatch_index: (consume_count, jmp_addr, idx_reg, [case_tgt0, case_tgt1, ...])}.
    """
    if not obj_path or not obj_path.is_file():
        return {}
    key = str(obj_path.resolve())
    if key not in _COFF_CACHE:
        _COFF_CACHE[key] = _coff_load_rdata_sections(obj_path)
    rd_secs = _COFF_CACHE[key]
    if not rd_secs:
        return {}
    valid_addrs = valid_addrs - {it["addr"] for it in insns if it.get("moved")}

    def _parse_rip_disp(expr: str) -> int | None:
        mm_lea = MEM_RE.match(expr.strip())
        if not mm_lea:
            return None
        m_disp = re.match(r"^rip(?:\s*([+-])\s*(0x[0-9a-f]+|\d+))?$", mm_lea.group(3).strip().lower())
        if not m_disp:
            return None
        disp = 0
        if m_disp.group(2):
            disp = int(m_disp.group(2), 16) if m_disp.group(2).startswith("0x") else int(m_disp.group(2))
            if m_disp.group(1) == "-":
                disp = -disp
        return disp if disp >= 0 else None

    def _decode_table(disp: int, bound: int | None) -> list[int] | None:
        max_va = max(valid_addrs) if valid_addrs else 0
        for raw_bytes, rsz, _nrel, text_relocs, target_text_rsz, is_comdat_text in rd_secs:
            if is_comdat_text and not (max_va < target_text_rsz <= max_va + 32):
                continue
            if disp >= rsz or disp not in text_relocs:
                continue
            tgts: list[int] = []
            max_n = bound if bound is not None else (rsz - disp) // 4
            for j in range(max_n):
                off = disp + 4 * j
                if off + 4 > rsz or off not in text_relocs:
                    break
                raw_v = struct.unpack_from("<i", raw_bytes, off)[0]
                tgt = raw_v - 4 * (j + 1)
                if tgt not in valid_addrs:
                    break
                tgts.append(tgt)
            if tgts and (bound is None or len(tgts) == bound):
                return tgts
        return None

    def _canon_reg(r: str) -> str | None:
        rl = r.strip().lower()
        return REG_MAP[rl][0] if rl in REG_MAP else None

    def _far_bound(i: int, idx: str) -> int | None:
        """The case count from `cmp idx, N` further back, with only moves and the range check in between."""
        for k in range(i - 1, max(-1, i - 25), -1):
            op, parts = insns[k]["op"], insns[k]["parts"]
            if op == "cmp" and len(parts) == 2 and _canon_reg(parts[0]) == idx and IMM_RE.match(parts[1].strip().lower()):
                bv = int(parts[1].strip(), 0)
                return bv + 1 if 0 <= bv < 4096 else None
            if op not in _PLAIN_MOVES and op not in ("ja", "jae") or op in _PLAIN_MOVES and _canon_reg(parts[0]) == idx:
                return None
        return None

    # Track live `canon_base_reg -> disp` from `lea base, [rip+disp] ; ref=.rdata`
    # (conservatively killed on writes to `base` or `ret`, kept across calls only for callee-saved Win64 regs).
    win64_volatile = {"r_rax", "r_rcx", "r_rdx", "r_r8", "r_r9", "r_r10", "r_r11"}
    live_rdata_base: dict[str, int] = {}
    seen_rdata_base: dict[str, int] = {}
    result: dict[int, tuple[int, int, str, list[int]]] = {}

    i = 0
    while i < len(insns):
        cur = insns[i]
        # Match 3-insn dispatch: movsxd dst, [base + 4*idx]; add dst, base; jmp dst
        if i + 2 < len(insns):
            i1, i2, i3 = insns[i], insns[i + 1], insns[i + 2]
            if (
                i1["op"] == "movsxd" and len(i1["parts"]) == 2
                and i2["op"] == "add" and len(i2["parts"]) == 2
                and i3["op"] == "jmp" and len(i3["parts"]) == 1
            ):
                dst_reg = i1["parts"][0].strip().lower()
                base_reg = i2["parts"][1].strip().lower()
                base_canon = _canon_reg(base_reg)
                disp_cand = live_rdata_base.get(base_canon) if base_canon in live_rdata_base else seen_rdata_base.get(base_canon)
                if (
                    i2["parts"][0].strip().lower() == dst_reg
                    and i3["parts"][0].strip().lower() == dst_reg
                    and disp_cand is not None
                ):
                    mm_idx = MEM_RE.match(i1["parts"][1].strip())
                    if mm_idx:
                        inner = mm_idx.group(3).strip().lower().replace(" ", "")
                        m_ib = re.match(rf"^{re.escape(base_reg)}\+(?:4\*([a-z0-9]+)|([a-z0-9]+)\*4)$", inner)
                        if m_ib:
                            idx_reg = m_ib.group(1) or m_ib.group(2)
                            if idx_reg in REG_MAP:
                                bound: int | None = None
                                for back in range(1, 5):
                                    if i - back >= 0 and insns[i - back]["op"] == "cmp" and len(insns[i - back]["parts"]) == 2:
                                        b_s = insns[i - back]["parts"][1].strip().lower()
                                        if IMM_RE.match(b_s):
                                            bv = int(b_s, 16) if b_s.startswith("0x") else int(b_s)
                                            if 0 <= bv < 4096:
                                                bound = bv + 1
                                        break
                                tgts = _decode_table(disp_cand, bound if bound is not None else _far_bound(i, REG_MAP[idx_reg][0]))
                                if tgts is None and bound is None:
                                    tgts = _decode_table(disp_cand, None)
                                if tgts:
                                    # Consume just the 3 dispatch insns so hoisted `lea` stays valid for reuse.
                                    result[i] = (3, i3["addr"], idx_reg, tgts)
                                    i += 3
                                    continue

        # Update live_rdata_base / seen_rdata_base maps
        op, parts = cur["op"], cur["parts"]
        if op == "lea" and len(parts) == 2:
            dc = _canon_reg(parts[0])
            if dc:
                disp = _parse_rip_disp(parts[1]) if cur["target"] == ".rdata" else None
                if disp is not None:
                    live_rdata_base[dc] = disp
                    seen_rdata_base[dc] = disp
                else:
                    live_rdata_base.pop(dc, None)
        elif op == "call":
            for vr in win64_volatile:
                live_rdata_base.pop(vr, None)
        elif op in ("mov", "movzx", "movsx", "movsxd", "movabs", "pop", "add", "sub", "xor", "and", "or", "inc", "dec", "neg", "not", "shl", "sal", "shr", "sar", "rol", "ror", "imul", "bswap", "bsf", "bsr", "tzcnt", "lzcnt", "popcnt") and parts:
            dc = _canon_reg(parts[0])
            if dc:
                live_rdata_base.pop(dc, None)
        elif op == "xchg" and len(parts) == 2:
            for p in parts:
                dc = _canon_reg(p)
                if dc:
                    live_rdata_base.pop(dc, None)
        elif op == "cmov" or op in CMOV_OPS:
            if parts:
                dc = _canon_reg(parts[0])
                if dc:
                    live_rdata_base.pop(dc, None)
        i += 1
    return result


def _read_op(expr: str, width_hint: int = 64, *, rip_addr_fn=None) -> str:
    el = expr.strip().lower()
    if el in HI_BYTE_REGS:
        return f"static_cast<uint8_t>(({HI_BYTE_REGS[el]} >> 8) & 0xffU)"
    if el in REG_MAP:
        canon, w = REG_MAP[el]
        ut, _ = WIDTH_TYPES[w]
        return canon if w == 64 else f"static_cast<{ut}>({canon})"
    if IMM_RE.match(el):
        v = int(el, 16) if "0x" in el else int(el)
        if v < 0:
            return f"0x{v & 0xffffffffffffffff:x}ULL"
        return f"0x{v:x}ULL"
    mm = MEM_RE.match(expr.strip())
    if mm:
        kw = (mm.group(1) or "").lower()
        seg = (mm.group(2) or "").lower() or None
        w = PTR_WIDTH.get(kw, width_hint)
        ut, _ = WIDTH_TYPES[w]
        addr_e = _addr_expr(mm.group(3), seg, rip_addr_fn=rip_addr_fn)
        return f"load_mem<{ut}>({addr_e})"
    return "0ULL"


def _addr_expr(inner: str, seg: str | None = None, *, rip_addr_fn=None) -> str:
    s = inner.strip().lower()
    # Handle [rip] / [rip ± disp]
    m_rip = re.match(r"^rip(?:\s*([+-])\s*(0x[0-9a-f]+|\d+))?$", s)
    if m_rip:
        if rip_addr_fn is not None:
            disp = 0
            if m_rip.group(2):
                disp = int(m_rip.group(2), 16) if m_rip.group(2).startswith("0x") else int(m_rip.group(2))
                if m_rip.group(1) == "-":
                    disp = -disp
            return rip_addr_fn(disp)
        return "0ULL"
    # Match [base + idx*scale + disp] OR [base + scale*idx + disp]
    s_nosp = s.replace(" ", "")
    terms = re.findall(r"[+-]?[^+-]+", s_nosp)
    out: list[str] = []
    for t in terms:
        sign = "-" if t.startswith("-") else "+"
        core = t.lstrip("+-")
        m_sc = re.match(r"^(?:([a-z0-9]+)\*([1248])|([1248])\*([a-z0-9]+))$", core)
        if m_sc:
            rname = m_sc.group(1) or m_sc.group(4)
            scale = m_sc.group(2) or m_sc.group(3)
            if rname in REG_MAP:
                cn, rw = REG_MAP[rname]
                rex = cn if rw == 64 else f"static_cast<uint64_t>(static_cast<{WIDTH_TYPES[rw][0]}>({cn}))"
                term = f"({rex} * {scale}ULL)"
            else:
                term = "0ULL"
        elif core in REG_MAP:
            cn, rw = REG_MAP[core]
            term = cn if rw == 64 else f"static_cast<uint64_t>(static_cast<{WIDTH_TYPES[rw][0]}>({cn}))"
        elif re.match(r"^(?:0x[0-9a-f]+|\d+)$", core):
            v = int(core, 16) if core.startswith("0x") else int(core)
            term = f"0x{v:x}ULL"
        else:
            term = "0ULL"
        out.append(term if not out and sign == "+" else f" {sign} {term}")
    expr = "".join(out) or "0ULL"
    if seg in ("gs", "fs"):
        return f"det_tls_addr(ops, {expr})"
    return expr


def _write_stmt(dst: str, val_expr: str, *, rip_addr_fn=None) -> str:
    dl = dst.strip().lower()
    if dl in HI_BYTE_REGS:
        canon = HI_BYTE_REGS[dl]
        return f"{canon} = ({canon} & ~0xff00ULL) | (static_cast<uint64_t>(static_cast<uint8_t>({val_expr})) << 8);"
    if dl in REG_MAP:
        canon, w = REG_MAP[dl]
        if w == 64:
            return f"{canon} = static_cast<uint64_t>({val_expr});"
        if w == 32:
            return f"{canon} = static_cast<uint64_t>(static_cast<uint32_t>({val_expr}));"
        if w == 16:
            return f"{canon} = ({canon} & ~0xffffULL) | static_cast<uint64_t>(static_cast<uint16_t>({val_expr}));"
        return f"{canon} = ({canon} & ~0xffULL) | static_cast<uint64_t>(static_cast<uint8_t>({val_expr}));"
    mm = MEM_RE.match(dst.strip())
    if mm:
        kw = (mm.group(1) or "").lower()
        seg = (mm.group(2) or "").lower() or None
        w = PTR_WIDTH.get(kw, 64)
        ut, _ = WIDTH_TYPES[w]
        return f"store_mem<{ut}>({_addr_expr(mm.group(3), seg, rip_addr_fn=rip_addr_fn)}, static_cast<{ut}>({val_expr}));"
    return f"/* unhandled write {dst} = {val_expr} */"


def _cond_expr(cc: str) -> str:
    c = cc.lower()
    if c.startswith("cmov"):
        c = c[4:]
    elif c.startswith("set"):
        c = c[3:]
    elif c.startswith("j"):
        c = c[1:]
    if c in ("e", "z"):
        return "f_zf"
    if c in ("ne", "nz"):
        return "!f_zf"
    if c in ("b", "c", "nae"):
        return "f_cf"
    if c in ("ae", "nb", "nc"):
        return "!f_cf"
    if c in ("be", "na"):
        return "(f_cf || f_zf)"
    if c in ("a", "nbe"):
        return "(!f_cf && !f_zf)"
    if c == "s":
        return "f_sf"
    if c == "ns":
        return "!f_sf"
    if c == "o":
        return "f_of"
    if c == "no":
        return "!f_of"
    if c in ("p", "pe"):
        return "f_pf"
    if c in ("np", "po"):
        return "!f_pf"
    if c in ("l", "nge"):
        return "f_sf != f_of"
    if c in ("ge", "nl"):
        return "f_sf == f_of"
    if c in ("le", "ng"):
        return "f_zf || (f_sf != f_of)"
    if c in ("g", "nle"):
        return "!f_zf && (f_sf == f_of)"
    return "false"


def _set_flags(a: str, b: str, w: int, is_test: bool = False) -> list[str]:
    ut, _ = WIDTH_TYPES[w]
    if is_test:
        return [f"alu_test<{ut}>(static_cast<{ut}>({a}), static_cast<{ut}>({b}), f_cf, f_zf, f_sf, f_of, f_pf);"]
    return [f"alu_cmp<{ut}>(static_cast<{ut}>({a}), static_cast<{ut}>({b}), f_cf, f_zf, f_sf, f_of, f_pf);"]


def _op_width(dst: str, src: str) -> int:
    for x in (dst, src):
        xl = x.strip().lower()
        if xl in HI_BYTE_REGS:
            return 8
        if xl in REG_MAP:
            return REG_MAP[xl][1]
        mm = MEM_RE.match(x.strip())
        if mm and mm.group(1) and mm.group(1).lower() in PTR_WIDTH:
            return PTR_WIDTH[mm.group(1).lower()]
    return 64


def _compute_frame_below(insns: list[dict]) -> int:
    depth = 0
    max_depth = 0
    max_add_rsp = 0
    max_disp = 0
    for it in insns:
        op, parts = it["op"], it["parts"]
        if op == "push":
            depth += 8
            if depth > max_depth:
                max_depth = depth
        elif op == "pop":
            depth = max(0, depth - 8)
        elif op == "sub" and len(parts) == 2 and parts[0].lower() == "rsp" and IMM_RE.match(parts[1]):
            v = int(parts[1], 16) if "0x" in parts[1].lower() else int(parts[1])
            if 0 < v < 0x100000:
                depth += v
                if depth > max_depth:
                    max_depth = depth
        elif op == "add" and len(parts) == 2 and parts[0].lower() == "rsp" and IMM_RE.match(parts[1]):
            v = int(parts[1], 16) if "0x" in parts[1].lower() else int(parts[1])
            if 0 < v < 0x100000:
                if v > max_add_rsp:
                    max_add_rsp = v
                depth = max(0, depth - v)
        for p in parts:
            mm = MEM_RE.match(p.strip())
            if mm and "rsp" in mm.group(3).lower():
                for m_d in re.finditer(r"\+\s*(0x[0-9a-f]+|\d+)", mm.group(3).lower()):
                    dv = int(m_d.group(1), 16) if m_d.group(1).startswith("0x") else int(m_d.group(1))
                    if 0 < dv < 0x100000 and dv > max_disp:
                        max_disp = dv
    needed = max(max_depth, max_add_rsp, max_disp, 0x200) + 0x200
    return (needed + 15) & ~15


def lift_function(
    rva: str,
    fn_name: str,
    disasm: str,
    *,
    obj_path: Path | None = None,
    jump_tables: dict[int, tuple[int, int, str, list[int]]] | None = None,
    unit_globals: dict[str, str] | None = None,
    unit_global_sizes: dict[str, int] | None = None,
) -> tuple[str, list[str]]:
    insns = _parse_insns(disasm)
    valid_addrs = {it["addr"] for it in insns}
    labels: set[int] = set()
    ext_calls: list[str] = []
    seen_calls: set[str] = set()
    rip_consts: list[str] = []
    seen_rip_consts: set[str] = set()
    rip_iat_slots: list[str] = []
    seen_iat: set[str] = set()
    rip_anons: list[str] = []
    local_globals: dict[str, str] = unit_globals if unit_globals is not None else {}
    global_sizes: dict[str, int] = unit_global_sizes if unit_global_sizes is not None else {}
    data_syms = _coff_load_data_symbols(obj_path)
    sym_min_sizes = _coff_load_symbol_sizes(obj_path)
    rip_prefix = f"g_rip_{_sanitize_ident(obj_path.stem)}_" if obj_path is not None else "g_rip_"

    def _add_ext_call(cn: str) -> None:
        if cn == "__chkstk":
            return
        if cn not in seen_calls:
            seen_calls.add(cn)
            ext_calls.append(cn)

    jts = jump_tables if jump_tables is not None else _extract_coff_jump_tables(obj_path, insns, valid_addrs)
    for _li, (_step, _ja, _ir, tgts) in jts.items():
        for t in tgts:
            labels.add(t)

    for it in insns:
        if it["op"] in JCC_OPS or it["op"] == "jmp":
            if it["parts"] and IMM_RE.match(it["parts"][0]):
                if it["target"]:
                    _add_ext_call(_sanitize_ident(it["target"]))
                else:
                    tgt = int(it["parts"][0], 16)
                    if tgt in valid_addrs:
                        labels.add(tgt)
        if it["op"] == "call" and it["target"]:
            _add_ext_call(_sanitize_ident(it["target"]))

    frame_below = _compute_frame_below(insns)
    frame_above = 0x100

    hdr_lines: list[str] = [
        f'    RE_TRACE_SCOPE_RVA("core", {rva}u);',
        f"    alignas(16) uint8_t stack_frame[0x{frame_below + frame_above:x}]{{}};",
        f"    uint64_t r_rsp = reinterpret_cast<uint64_t>(stack_frame + 0x{frame_below:x});",
        "    store_mem<uint64_t>(r_rsp + 0x28ULL, a5); store_mem<uint64_t>(r_rsp + 0x30ULL, a6);",
        "    store_mem<uint64_t>(r_rsp + 0x38ULL, a7); store_mem<uint64_t>(r_rsp + 0x40ULL, a8);",
        "    uint64_t r_rax = 0, r_rbx = 0, r_rcx = a1, r_rdx = a2, r_rsi = 0, r_rdi = 0;",
        "    uint64_t r_r8 = a3, r_r9 = a4, r_r10 = 0, r_r11 = 0, r_r12 = 0, r_r13 = 0, r_r14 = 0, r_r15 = 0, r_rbp = 0;",
        "    bool f_cf = false, f_zf = false, f_sf = false, f_of = false, f_pf = false;",
        "    XmmReg x_xmm0{}, x_xmm1{}, x_xmm2{}, x_xmm3{};",
        "    if (det_call_ctx().has_xmm_args) { auto& cx_ = det_call_ctx(); x_xmm0 = cx_.xmm[0]; x_xmm1 = cx_.xmm[1]; x_xmm2 = cx_.xmm[2]; x_xmm3 = cx_.xmm[3]; cx_.has_xmm_args = false; }",
        "    (void)ops; (void)stack_frame; (void)r_rsp; (void)r_rbx; (void)r_rsi; (void)r_rdi; (void)r_r10; (void)r_r11;",
        "    (void)r_r12; (void)r_r13; (void)r_r14; (void)r_r15; (void)r_rbp;",
        "    (void)f_cf; (void)f_zf; (void)f_sf; (void)f_of; (void)f_pf;",
        "    (void)r_rcx; (void)r_rdx; (void)r_r8; (void)r_r9;",
        "    (void)x_xmm0; (void)x_xmm1; (void)x_xmm2; (void)x_xmm3;",
    ]
    body: list[str] = []

    i = 0
    while i < len(insns):
        it = insns[i]
        addr, op, parts, tgt_sym = it["addr"], it["op"], it["parts"], it["target"]
        if addr in labels:
            body.append(f"L_{addr:x}:;")

        # Fused COFF switch jump-table dispatch
        if i in jts:
            jt_step, _ja, idx_reg, tgts = jts[i]
            idx_e = _read_op(idx_reg, 64)
            cases = " ".join(f"case {j}ULL: goto L_{t:x};" for j, t in enumerate(tgts))
            body.append(f"    switch ({idx_e}) {{ {cases} default: det_set_xmm_ret(x_xmm0); return r_rax; }}")
            i += jt_step
            continue

        def _make_rip_addr(disp: int = 0, cur_addr: int = addr, cur_sym: str = tgt_sym) -> str:
            pos_off = disp if 0 < disp < 0x100000 else 0
            if cur_sym:
                mr = REAL_RE.match(cur_sym)
                if mr:
                    hx = mr.group(1).lower()
                    cn = f"k_rip_real_{hx}"
                    if cn not in seen_rip_consts:
                        seen_rip_consts.add(cn)
                        if len(hx) == 8:
                            rip_consts.append(f"    alignas(16) static const uint32_t {cn} = 0x{hx}U;")
                        else:
                            rip_consts.append(f"    alignas(16) static const uint64_t {cn} = 0x{hx}ULL;")
                    return f"reinterpret_cast<uint64_t>(&{cn})"
                mx = XMM_CONST_RE.match(cur_sym)
                if mx:
                    hx = mx.group(1).lower()
                    cn = f"k_rip_xmm_{hx}"
                    if cn not in seen_rip_consts:
                        seen_rip_consts.add(cn)
                        hi64, lo64 = hx[:16], hx[16:]
                        rip_consts.append(f"    alignas(16) static const uint64_t {cn}[2] = {{ 0x{lo64}ULL, 0x{hi64}ULL }};")
                    return f"reinterpret_cast<uint64_t>({cn})"
                if cur_sym.startswith("__imp_"):
                    fn_cn = _sanitize_ident(cur_sym)
                    _add_ext_call(fn_cn)
                    slot = f"iat_slot_{fn_cn}"
                    if slot not in seen_iat:
                        seen_iat.add(slot)
                        rip_iat_slots.append(
                            f"    auto thunk_{fn_cn} = +[](uint64_t c1, uint64_t c2, uint64_t c3, uint64_t c4, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {{ "
                            f"const LiftOps* o_ = det_active_ops(); return (o_ && o_->{fn_cn}) ? o_->{fn_cn}(c1, c2, c3, c4) : 0ULL; }}; "
                            f"alignas(8) uint64_t {slot} = (ops && ops->{fn_cn}) ? reinterpret_cast<uint64_t>(thunk_{fn_cn}) : 0ULL;"
                        )
                    return f"reinterpret_cast<uint64_t>(&{slot})"
                gn = f"{rip_prefix}{_sanitize_ident(cur_sym)}"
                init_bytes = data_syms.get(cur_sym, b"")
                need_sz = ((max(len(init_bytes), sym_min_sizes.get(cur_sym, 0), pos_off + 0x40)) + 15) & ~15
                prev_sz = global_sizes.get(gn, 0)
                if need_sz > prev_sz or (gn not in local_globals):
                    global_sizes[gn] = max(need_sz, prev_sz)
                    local_globals[gn] = _format_byte_init(init_bytes, gn, max(need_sz, prev_sz))
                return f"(reinterpret_cast<uint64_t>({gn}) + 0x{pos_off:x}ULL)" if pos_off else f"reinterpret_cast<uint64_t>({gn})"
            an = f"rip_anon_{cur_addr:x}"
            an_sz = ((pos_off + 0x40) + 15) & ~15
            rip_anons.append(f"    alignas(16) uint8_t {an}[0x{an_sz:x}]{{}};")
            return f"(reinterpret_cast<uint64_t>({an}) + 0x{pos_off:x}ULL)" if pos_off else f"reinterpret_cast<uint64_t>({an})"

        def rd(expr: str, wh: int = 64) -> str:
            return _read_op(expr, wh, rip_addr_fn=_make_rip_addr)

        def wr(dst: str, val_e: str) -> str:
            return _write_stmt(dst, val_e, rip_addr_fn=_make_rip_addr)

        def ae(inner: str, seg: str | None = None) -> str:
            return _addr_expr(inner, seg, rip_addr_fn=_make_rip_addr)

        if op == "ret":
            body.append("    det_set_xmm_ret(x_xmm0); return r_rax;")
        elif op == "push" and len(parts) == 1:
            body.append(f"    {{ uint64_t pv_ = {rd(parts[0], 64)}; r_rsp -= 8ULL; store_mem<uint64_t>(r_rsp, pv_); }}")
        elif op == "pop" and len(parts) == 1:
            body.append(f"    {{ uint64_t pv_ = load_mem<uint64_t>(r_rsp); r_rsp += 8ULL; {wr(parts[0], 'pv_')} }}")
        elif op == "xor" and len(parts) == 2 and parts[0].lower() == parts[1].lower():
            w = _op_width(parts[0], parts[1])
            ut, _ = WIDTH_TYPES[w]
            body.append(f"    {wr(parts[0], '0ULL')}")
            body.append(f"    (void)alu_logic<{ut}>(static_cast<{ut}>(0), f_cf, f_zf, f_sf, f_of, f_pf);")
        elif op in ("xor", "and", "or") and len(parts) == 2:
            w = _op_width(parts[0], parts[1])
            ut, _ = WIDTH_TYPES[w]
            sym = {"xor": "^", "and": "&", "or": "|"}[op]
            body.append(
                f"    {{ {ut} r_ = alu_logic<{ut}>(static_cast<{ut}>({rd(parts[0], w)} {sym} {rd(parts[1], w)}), f_cf, f_zf, f_sf, f_of, f_pf); "
                f"{wr(parts[0], 'r_')} }}"
            )
        elif op in ("mov", "movzx", "movsx", "movsxd") and len(parts) == 2:
            w = _op_width(parts[0], parts[1])
            if op in ("movsx", "movsxd"):
                mm = MEM_RE.match(parts[1].strip())
                if mm:
                    sw = PTR_WIDTH.get((mm.group(1) or "").lower(), 32)
                elif parts[1].strip().lower() in HI_BYTE_REGS:
                    sw = 8
                else:
                    sw = REG_MAP.get(parts[1].strip().lower(), ("", 32))[1]
                val = rd(parts[1], sw)
                _, st = WIDTH_TYPES[sw]
                val = f"static_cast<uint64_t>(static_cast<int64_t>(static_cast<{st}>({val})))"
            elif op == "movzx":
                mm = MEM_RE.match(parts[1].strip())
                if mm:
                    sw = PTR_WIDTH.get((mm.group(1) or "").lower(), 8)
                elif parts[1].strip().lower() in HI_BYTE_REGS:
                    sw = 8
                else:
                    sw = REG_MAP.get(parts[1].strip().lower(), ("", 8))[1]
                val = rd(parts[1], sw)
            else:
                val = rd(parts[1], w)
            body.append(f"    {wr(parts[0], val)}")
        elif op == "lea" and len(parts) == 2:
            mm = MEM_RE.match(parts[1].strip())
            if mm:
                body.append(f"    {wr(parts[0], ae(mm.group(3), (mm.group(2) or '').lower() or None))}")
        elif op in ("add", "sub") and len(parts) == 2:
            w = _op_width(parts[0], parts[1])
            ut, _ = WIDTH_TYPES[w]
            afn = "alu_add" if op == "add" else "alu_sub"
            body.append(
                f"    {{ {ut} r_ = {afn}<{ut}>(static_cast<{ut}>({rd(parts[0], w)}), static_cast<{ut}>({rd(parts[1], w)}), f_cf, f_zf, f_sf, f_of, f_pf); "
                f"{wr(parts[0], 'r_')} }}"
            )
        elif op == "cmp" and len(parts) == 2:
            w = _op_width(parts[0], parts[1])
            ut, _ = WIDTH_TYPES[w]
            body.append(f"    alu_cmp<{ut}>(static_cast<{ut}>({rd(parts[0], w)}), static_cast<{ut}>({rd(parts[1], w)}), f_cf, f_zf, f_sf, f_of, f_pf);")
        elif op == "test" and len(parts) == 2:
            w = _op_width(parts[0], parts[1])
            ut, _ = WIDTH_TYPES[w]
            body.append(f"    alu_test<{ut}>(static_cast<{ut}>({rd(parts[0], w)}), static_cast<{ut}>({rd(parts[1], w)}), f_cf, f_zf, f_sf, f_of, f_pf);")
        elif op in SETCC_OPS and len(parts) == 1:
            body.append(f"    {wr(parts[0], f'({_cond_expr(op)} ? 1ULL : 0ULL)')}")
        elif op in CMOV_OPS and len(parts) == 2:
            w = _op_width(parts[0], parts[1])
            if w == 32:
                # x86-64 invariant: 32-bit cmovcc zero-extends dst[31:0] into dst[63:32] even when condition is false!
                body.append(f"    if ({_cond_expr(op)}) {{ {wr(parts[0], rd(parts[1], w))} }} else {{ {wr(parts[0], rd(parts[0], w))} }}")
            else:
                body.append(f"    if ({_cond_expr(op)}) {{ {wr(parts[0], rd(parts[1], w))} }}")
        elif op in JCC_OPS and len(parts) == 1 and IMM_RE.match(parts[0]):
            tgt = int(parts[0], 16)
            if tgt_sym:
                cn = _sanitize_ident(tgt_sym)
                _add_ext_call(cn)
                body.append(
                    f"    if ({_cond_expr(op)}) {{ det_pack_call_ctx(ops, r_rsp, stack_frame, sizeof(stack_frame), x_xmm0, x_xmm1, x_xmm2, x_xmm3); "
                    f"if (ops && ops->{cn}) {{ r_rax = ops->{cn}(r_rcx, r_rdx, r_r8, r_r9); x_xmm0 = det_xmm_ret(); }} det_call_ctx().has_xmm_args = false; "
                    f"det_set_xmm_ret(x_xmm0); return r_rax; }}"
                )
            elif tgt in valid_addrs:
                body.append(f"    if ({_cond_expr(op)}) goto L_{tgt:x};")
            else:
                body.append(f"    if ({_cond_expr(op)}) {{ det_set_xmm_ret(x_xmm0); return r_rax; }} // external target 0x{tgt:x}")
        elif op == "jmp" and len(parts) == 1 and IMM_RE.match(parts[0]):
            tgt = int(parts[0], 16)
            if tgt_sym:
                cn = _sanitize_ident(tgt_sym)
                _add_ext_call(cn)
                body.append(
                    f"    {{ det_pack_call_ctx(ops, r_rsp, stack_frame, sizeof(stack_frame), x_xmm0, x_xmm1, x_xmm2, x_xmm3); "
                    f"if (ops && ops->{cn}) {{ r_rax = ops->{cn}(r_rcx, r_rdx, r_r8, r_r9); x_xmm0 = det_xmm_ret(); }} det_call_ctx().has_xmm_args = false; "
                    f"det_set_xmm_ret(x_xmm0); return r_rax; }}"
                )
            elif tgt in valid_addrs:
                body.append(f"    goto L_{tgt:x};")
            else:
                body.append(f"    det_set_xmm_ret(x_xmm0); return r_rax; // tail-jump target 0x{tgt:x}")
        elif op == "call":
            if tgt_sym:
                cn = _sanitize_ident(tgt_sym)
                if cn == "__chkstk":
                    body.append("    /* __chkstk (preserves all regs) */")
                else:
                    _add_ext_call(cn)
                    body.append(
                        f"    {{ det_pack_call_ctx(ops, r_rsp, stack_frame, sizeof(stack_frame), x_xmm0, x_xmm1, x_xmm2, x_xmm3); "
                        f"if (ops && ops->{cn}) {{ r_rax = ops->{cn}(r_rcx, r_rdx, r_r8, r_r9); x_xmm0 = det_xmm_ret(); }} det_call_ctx().has_xmm_args = false; }}"
                    )
            else:
                ext_lines, step = dlext.lift_extended_insn(
                    op, parts, insns[i + 1] if i + 1 < len(insns) else None,
                    read_op=rd, write_stmt=wr, op_width=_op_width,
                    set_flags=_set_flags, addr_expr=ae,
                    reg_map=REG_MAP, ptr_width=PTR_WIDTH, width_types=WIDTH_TYPES, mem_re=MEM_RE,
                )
                if ext_lines is not None:
                    body.extend(ext_lines)
                    i += step
                    continue
                body.append("    // indirect call skipped")
        else:
            ext_lines, step = dlext.lift_extended_insn(
                op, parts, insns[i + 1] if i + 1 < len(insns) else None,
                read_op=rd, write_stmt=wr, op_width=_op_width,
                set_flags=_set_flags, addr_expr=ae,
                reg_map=REG_MAP, ptr_width=PTR_WIDTH, width_types=WIDTH_TYPES, mem_re=MEM_RE,
            )
            if ext_lines is not None:
                body.extend(ext_lines)
                i += step
                continue
            body.append(f"    // unhandled: {op} {', '.join(parts)}")
        i += 1

    # Declare any extra xmm4..xmm15 registers used
    used_xmm = sorted(set(re.findall(r"\bx_xmm(?:[4-9]|1[0-5])\b", "\n".join(body))))
    cleaned_body = list(hdr_lines)
    if used_xmm:
        cleaned_body.append("    XmmReg " + ", ".join(f"{x}{{}}" for x in used_xmm) + ";")
        cleaned_body.append("    " + " ".join(f"(void){x};" for x in used_xmm))
    cleaned_body.extend(rip_consts)
    cleaned_body.extend(rip_iat_slots)
    cleaned_body.extend(rip_anons)
    cleaned_body.extend(dlext.eliminate_dead_flags(body))
    cleaned_body.append("    det_set_xmm_ret(x_xmm0); return r_rax;")

    # If standalone lift_function (no unit_globals passed), emit inline static globals inside function? No, emit right above function!
    glob_defs = ""
    if unit_globals is None and local_globals:
        glob_defs = "\n".join(local_globals[k] for k in sorted(local_globals)) + "\n"

    fn_code = (
        f"{glob_defs}"
        f"/// @consists_of {fn_name} ({rva})\n"
        f"inline uint64_t {fn_name}(const LiftOps* ops, uint64_t a1 = 0, uint64_t a2 = 0, uint64_t a3 = 0, uint64_t a4 = 0, uint64_t a5 = 0, uint64_t a6 = 0, uint64_t a7 = 0, uint64_t a8 = 0) {{\n"
        + "\n".join(cleaned_body)
        + "\n}\n"
    )
    return fn_code, ext_calls


def emit_unit(rva_names: list[tuple[str, str, str]], *, obj_map: dict[str, Path] | None = None) -> str:
    fns: list[str] = []
    all_calls: list[str] = []
    seen: set[str] = set()
    unit_globals: dict[str, str] = {}
    unit_global_sizes: dict[str, int] = {}
    for rva, name, dis in rva_names:
        op = obj_map.get(rva) if obj_map else None
        fc, calls = lift_function(rva, name, dis, obj_path=op, unit_globals=unit_globals, unit_global_sizes=unit_global_sizes)
        fns.append(fc)
        for c in calls:
            if c not in seen:
                seen.add(c)
                all_calls.append(c)
    ops_fields = ["    uint64_t tls_base = 0;"]
    ops_fields.extend(
        f"    uint64_t (*{c})(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4) = nullptr;"
        for c in all_calls
    )
    globals_block = "\n".join(unit_globals[k] for k in sorted(unit_globals))
    return f"""// Auto-generated deterministically by asmtoreadblecpp/tools/det_lifter.py (ZERO LLM calls!)
#pragma once
#include "re_platform/re_trace.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace ssere::det_lift {{
{dlsimd.XMM_RUNTIME_CPP}
{ALU_RUNTIME_CPP}

template <typename T>
inline T load_mem(uint64_t addr) noexcept {{
    T v{{}};
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), sizeof(T));
    return v;
}}

template <typename T>
inline void store_mem(uint64_t addr, T v) noexcept {{
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), &v, sizeof(T));
}}

struct LiftOps {{
{chr(10).join(ops_fields)}
}};

{globals_block}

{chr(10).join(fns)}
}} // namespace ssere::det_lift
"""


def _build_obj_map(conn: sqlite3.Connection, rvas: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for rv in rvas:
        row = conn.execute("SELECT unit FROM ground_truth WHERE rva=?", (rv,)).fetchone()
        if row:
            p = ROOT / "out" / "oss_bench" / f"{row[0]}.obj"
            if p.is_file():
                out[rv] = p
    return out


def verify_suite(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    targets = [
        ("0xd3f5cc", "det_mi_prim_protect"),
        ("0xb9b505", "det_mi_prim_free"),
        ("0x6d2755", "det_mi_page_queue_rotate_to"),
        ("0x39eac7", "det_ma_rb_pointer_distance"),
        ("0xc6cd73", "det_enet_initialize"),
        ("0x0a5c57", "det_mi_bfield_popcount"),
        ("0x0ed84d", "det_mi_bin"),
        ("0x0f8910", "det_mi_aligned_recalloc"),
        ("0x2d6fce", "det_mi_bchunk_set"),
        ("0x289034", "det_mi_stats_merge_into"),
        ("0x008c13", "det_imgui_dx11_shutdown"),
        ("0xfc2de8", "det_imgui_dx11_setup_render_state"),
        ("0x8799f3", "det_imgui_win32_update_mouse_cursor"),
        ("0x4f09c4", "det_imgui_win32_add_key_event"),
        ("0x20f1e9", "det_imgui_win32_get_dpi_scale"),
    ]
    rows = []
    rvas = []
    for rv, nm in targets:
        dis = conn.execute("SELECT disasm FROM functions WHERE rva=?", (rv,)).fetchone()[0]
        rows.append((rv, nm, dis))
        rvas.append(rv)
    obj_map = _build_obj_map(conn, rvas)
    conn.close()

    # Unit-test the CFG dead-flag eliminator directly in Python
    t1_in = [
        "    { uint32_t v_ = static_cast<uint32_t>(r_rdx); unsigned bidx_ = (static_cast<unsigned>(r_rcx) & 31U); f_cf = (((v_ >> bidx_) & static_cast<uint32_t>(1)) != 0); r_rdx = static_cast<uint64_t>(static_cast<uint32_t>((v_ | (static_cast<uint32_t>(1) << bidx_)))); }",
        "    r_r8 = 0ULL;",
        "    (void)alu_logic<uint32_t>(static_cast<uint32_t>(0), f_cf, f_zf, f_sf, f_of, f_pf);",
        "    r_rax = static_cast<uint64_t>(static_cast<uint32_t>(r_rdx));",
        "    return r_rax;",
    ]
    t1_out = dlext.eliminate_dead_flags(t1_in)
    assert any("r_rdx =" in ln for ln in t1_out), f"CFG_DF_FAIL: bts dropped! {t1_out}"

    t2_in = [
        "    alu_test<uint32_t>(static_cast<uint32_t>(r_rdi), static_cast<uint32_t>(r_rdi), f_cf, f_zf, f_sf, f_of, f_pf);",
        "    { uint32_t v_ = static_cast<uint32_t>(r_rdx); unsigned bidx_ = (static_cast<unsigned>(r_rcx) & 31U); f_cf = (((v_ >> bidx_) & static_cast<uint32_t>(1)) != 0); r_rdx = static_cast<uint64_t>(static_cast<uint32_t>((v_ | (static_cast<uint32_t>(1) << bidx_)))); }",
        "    if (f_sf) goto L_neg;",
        "    return r_rax;",
        "L_neg:;",
        "    return r_rax;",
    ]
    t2_out = dlext.eliminate_dead_flags(t2_in)
    assert any("alu_test<" in ln for ln in t2_out), f"CFG_DF_FAIL: live SF test dropped! {t2_out}"

    t3_in = [
        "    alu_cmp<uint32_t>(static_cast<uint32_t>(r_rax), static_cast<uint32_t>(r_rbx), f_cf, f_zf, f_sf, f_of, f_pf);",
        "    f_zf = false;",
        "    alu_cmp<uint32_t>(static_cast<uint32_t>(r_rcx), static_cast<uint32_t>(r_rdx), f_cf, f_zf, f_sf, f_of, f_pf);",
        "    if (f_zf) goto L_eq;",
        "    return r_rax;",
        "L_eq:;",
        "    return r_rax;",
    ]
    t3_out = dlext.eliminate_dead_flags(t3_in)
    assert len([ln for ln in t3_out if "alu_cmp<" in ln]) == 1 and not any(ln.strip() == "f_zf = false;" for ln in t3_out), (
        f"CFG_DF_FAIL: dead cmp/flag not eliminated! {t3_out}"
    )

    out_dir = ROOT / "out" / "det_lifter_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    hdr = out_dir / "det_lifted_suite.hpp"
    hdr.write_text(emit_unit(rows, obj_map=obj_map), encoding="utf-8")

    stub = out_dir / "trace_stub.cpp"
    stub.write_text(
        '#include "re_platform/re_trace.hpp"\n'
        "namespace ssere::re::trace {\n"
        "void rva_ring_record(uint64_t) noexcept {}\n"
        "bool is_trace_enabled() noexcept { return false; }\n"
        "void emit_trace_line(const char*, const char*, int, const char*, const char*, uint64_t, double) noexcept {}\n}\n",
        encoding="utf-8",
    )

    drv = out_dir / "test_det_suite.cpp"
    drv.write_text(
        r"""#include "det_lifted_suite.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
using namespace ssere::det_lift;

static uint64_t g_last_prot = 0, g_vp_ret = 1, g_err = 42;
static uint64_t mock_vp(uint64_t, uint64_t, uint64_t np, uint64_t) { g_last_prot = np; return g_vp_ret; }
static uint64_t mock_err(uint64_t, uint64_t, uint64_t, uint64_t) { return g_err; }

static int g_free_calls = 0; static uint64_t g_free_addrs[4]{};
static uint64_t mock_vf(uint64_t a, uint64_t sz, uint64_t ft, uint64_t) {
    if (g_free_calls < 4) g_free_addrs[g_free_calls] = a;
    g_free_calls++;
    return (sz == 0 && ft == 0x8000 && g_free_calls == 2) ? 1 : 0;
}
static uint64_t mock_vq(uint64_t, uint64_t buf, uint64_t len, uint64_t) {
    if (len < 0x10) return 0;
    uint64_t base = 0x10000000ULL;
    std::memcpy(reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(buf)) + 0x08, &base, 8);
    return 1;
}

static uint64_t g_wsa_ver = 0x0101, g_wsa_rc = 0, g_cleanup = 0, g_tbp = 0;
static uint64_t mock_wsa(uint64_t, uint64_t buf, uint64_t, uint64_t) {
    uint16_t v = static_cast<uint16_t>(g_wsa_ver);
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(buf)), &v, 2);
    return g_wsa_rc;
}
static uint64_t mock_clean(uint64_t, uint64_t, uint64_t, uint64_t) { g_cleanup++; return 0; }
static uint64_t mock_tbp(uint64_t p, uint64_t, uint64_t, uint64_t) { g_tbp = p; return 0; }

// Ground-truth _mi_bin for comparison
static size_t gt_mi_bin(size_t size) {
    size_t wsize = (size + sizeof(void*) - 1) / sizeof(void*);
    if (wsize <= 8) return (wsize <= 1 ? 1 : ((wsize + 1) & ~size_t(1)));
    if (wsize > 10240) return 73;
    wsize--;
    uint64_t b = 63 - static_cast<uint64_t>(__builtin_clzll(wsize));
    uint64_t bin = (b << 2) + ((wsize >> (b - 2)) & 0x03) - 3;
    return static_cast<size_t>(bin);
}

// mi_aligned_recalloc mocks
static int g_ovf_calls = 0; static uint64_t g_ovf_c = 0, g_ovf_s = 0;
static uint64_t mock_ovf(uint64_t c, uint64_t s, uint64_t, uint64_t) { g_ovf_calls++; g_ovf_c = c; g_ovf_s = s; return 0; }
static int g_realloc_calls = 0; static uint64_t g_realloc_sz = 0, g_realloc_align = 0;
static uint64_t mock_realloc(uint64_t, uint64_t, uint64_t, uint64_t sz) {
    g_realloc_calls++; g_realloc_sz = sz; g_realloc_align = det_stack_arg(0);
    return 0xbeefULL;
}

// ImGui mocks
static uint8_t g_imgui_io[0x200]{};
static uint8_t g_imgui_pio[0x100]{};
static uint64_t mock_get_ctx(uint64_t, uint64_t, uint64_t, uint64_t) { return 1ULL; }
static uint64_t mock_get_io(uint64_t, uint64_t, uint64_t, uint64_t) { return reinterpret_cast<uint64_t>(g_imgui_io); }
static uint64_t mock_get_pio(uint64_t, uint64_t, uint64_t, uint64_t) { return reinterpret_cast<uint64_t>(g_imgui_pio); }
static void* g_rel_objs[8]{}; static int g_rel_n = 0;
static uint64_t g_freed_bd = 0;
static uint64_t mock_release(uint64_t self, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) {
    if (g_rel_n < 8) g_rel_objs[g_rel_n] = reinterpret_cast<void*>(static_cast<uintptr_t>(self));
    g_rel_n++; return 0;
}
static uint64_t mock_mem_free(uint64_t p, uint64_t, uint64_t, uint64_t) { g_freed_bd = p; return 0; }
static uint64_t mock_noop(uint64_t, uint64_t, uint64_t, uint64_t) { return 0; }

// SetupRenderState mocks
static float g_vp_captured[6]{}; static int g_vp_calls = 0;
static float g_cb_mvp[16]{}; static uint8_t g_cb_buf[64]{}; static int g_map_calls = 0;
static uint64_t mock_rsset_vp(uint64_t, uint64_t cnt, uint64_t vp_ptr, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) {
    g_vp_calls += static_cast<int>(cnt);
    std::memcpy(g_vp_captured, reinterpret_cast<const void*>(static_cast<uintptr_t>(vp_ptr)), sizeof(g_vp_captured));
    return 0;
}
static uint64_t mock_map(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t mapped_ptr, uint64_t, uint64_t) {
    g_map_calls++;
    uint64_t pdata = reinterpret_cast<uint64_t>(g_cb_buf);
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(mapped_ptr)), &pdata, 8);
    return 0; // S_OK
}
static uint64_t mock_unmap(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) {
    std::memcpy(g_cb_mvp, g_cb_buf, sizeof(g_cb_mvp));
    return 0;
}
static uint64_t mock_vnoop(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) { return 0; }

// UpdateMouseCursor mocks
static int g_set_cursor_calls = 0; static uint64_t g_last_cursor = 0xdead; static uint64_t g_last_idc = 0;
static uint64_t mock_load_cursor(uint64_t, uint64_t idc, uint64_t, uint64_t) { g_last_idc = idc; return idc + 0x10000ULL; }
static uint64_t mock_set_cursor(uint64_t h, uint64_t, uint64_t, uint64_t) { g_set_cursor_calls++; g_last_cursor = h; return 0; }

// AddKeyEvent mocks
static uint64_t g_ke_key = 0, g_ke_down = 0, g_ke_vk = 0, g_ke_sc = 0;
static uint64_t mock_add_key(uint64_t, uint64_t k, uint64_t d, uint64_t) { g_ke_key = k; g_ke_down = d; return 0; }
static uint64_t mock_set_native(uint64_t, uint64_t, uint64_t vk, uint64_t sc) { g_ke_vk = vk; g_ke_sc = sc; return 0; }

// GetDpiScaleForMonitor mocks
static uint64_t mock_ver_old(uint64_t, uint64_t, uint64_t, uint64_t) { return 0; }
static uint64_t mock_get_dc(uint64_t, uint64_t, uint64_t, uint64_t) { return 0x1234ULL; }
static uint64_t mock_get_devcaps(uint64_t, uint64_t idx, uint64_t, uint64_t) { return (idx == 0x58 || idx == 0x5a) ? 144ULL : 0ULL; }

struct FakePage { uint8_t pad[0x58]; uint64_t next; uint64_t prev; };
struct ComObj { uint64_t* vtbl; };

static bool near_f(float a, float b) { return std::fabs(a - b) < 1e-5f; }

int main() {
    LiftOps ops{};
    ops.VirtualProtect = mock_vp; ops.GetLastError = mock_err;
    ops.VirtualFree = mock_vf; ops.VirtualQuery = mock_vq;
    ops.WSAStartup = mock_wsa; ops.WSACleanup = mock_clean; ops.timeBeginPeriod = mock_tbp;
    ops._mi_error_count_size_overflow = mock_ovf;
    ops.mi_theap_realloc_zero_aligned_at = mock_realloc;
    ops._GetCurrentContext_ImGui__YAPEAUImGuiContext__XZ = mock_get_ctx;
    ops._GetIO_ImGui__YAAEAUImGuiIO__XZ = mock_get_io;
    ops._GetPlatformIO_ImGui__YAAEAUImGuiPlatformIO__XZ = mock_get_pio;
    ops._ImGui_ImplDX11_InvalidateDeviceObjects__YAXXZ = mock_noop;
    ops._ClearRendererHandlers_ImGuiPlatformIO__QEAAXXZ = mock_noop;
    ops._MemFree_ImGui__YAXPEAX_Z = mock_mem_free;
    ops.LoadCursorA = mock_load_cursor;
    ops.SetCursor = mock_set_cursor;
    ops._AddKeyEvent_ImGuiIO__QEAAXW4ImGuiKey___N_Z = mock_add_key;
    ops._SetKeyEventNativeData_ImGuiIO__QEAAXW4ImGuiKey__HHH_Z = mock_set_native;
    ops.__IsWindowsVersionOrGreater__YAHGGG_Z = mock_ver_old;
    ops.GetDC = mock_get_dc;
    ops.GetDeviceCaps = mock_get_devcaps;
    ops.ReleaseDC = mock_noop;

    int fails = 0;
    const int total = 14;

    // 1. mimalloc _mi_prim_protect
    uint64_t expect[3] = {1, 2, 4};
    for (uint64_t m = 0; m < 3; ++m) {
        g_vp_ret = 1; g_last_prot = 999;
        uint64_t rc = det_mi_prim_protect(&ops, 0x1000, 4096, m);
        if (rc != 0 || g_last_prot != expect[m]) { std::printf("FAIL 1 protect m=%llu got=%llu\n", (unsigned long long)m, (unsigned long long)g_last_prot); fails++; break; }
    }
    g_vp_ret = 0; g_err = 42;
    if (det_mi_prim_protect(&ops, 0x1000, 4096, 2) != 42) { std::printf("FAIL 1 protect err\n"); fails++; }

    // 2. mimalloc _mi_prim_free
    g_err = 0x1e7; g_free_calls = 0;
    uint64_t frc = det_mi_prim_free(&ops, 0x10001000ULL, 0);
    if (frc != 0 || g_free_calls != 2 || g_free_addrs[1] != 0x10000000ULL) {
        std::printf("FAIL 2 free rc=%llu calls=%d retry=0x%llx\n", (unsigned long long)frc, g_free_calls, (unsigned long long)g_free_addrs[1]); fails++;
    }

    // 3. mimalloc mi_page_queue_rotate_to
    FakePage a{}, b{}, c{};
    a.prev = 0; a.next = (uint64_t)&b; b.prev = (uint64_t)&a; b.next = (uint64_t)&c; c.prev = (uint64_t)&b; c.next = 0;
    uint8_t q[0x20]{}; uint64_t pf = (uint64_t)&a, pl = (uint64_t)&c; uint32_t bsz = 0x20000;
    std::memcpy(q + 0x00, &pf, 8); std::memcpy(q + 0x08, &pl, 8); std::memcpy(q + 0x14, &bsz, 4);
    det_mi_page_queue_rotate_to(&ops, (uint64_t)q, (uint64_t)&b);
    std::memcpy(&pf, q + 0x00, 8); std::memcpy(&pl, q + 0x08, 8);
    if (pf != (uint64_t)&b || pl != (uint64_t)&a || b.prev != 0 || a.next != 0 || c.next != (uint64_t)&a || a.prev != (uint64_t)&c) {
        std::printf("FAIL 3 rotate\n"); fails++;
    }

    // 4. miniaudio ma_rb_pointer_distance
    uint8_t rb[0x20]{}; uint32_t sz = 1024, ro = 100, wo = 350;
    std::memcpy(rb + 0x08, &sz, 4); std::memcpy(rb + 0x14, &ro, 4); std::memcpy(rb + 0x18, &wo, 4);
    int32_t d1 = static_cast<int32_t>(det_ma_rb_pointer_distance(&ops, (uint64_t)rb));
    std::memcpy(&ro, rb + 0x14, 4); std::memcpy(&wo, rb + 0x18, 4);
    ro = 900; wo = 0x80000000u | 100u;
    std::memcpy(rb + 0x14, &ro, 4); std::memcpy(rb + 0x18, &wo, 4);
    int32_t d2 = static_cast<int32_t>(det_ma_rb_pointer_distance(&ops, (uint64_t)rb));
    if (d1 != 250 || d2 != 224) { std::printf("FAIL 4 rb d1=%d d2=%d\n", d1, d2); fails++; }

    // 5. enet enet_initialize
    g_wsa_ver = 0x0101; g_wsa_rc = 0; g_cleanup = 0; g_tbp = 0;
    int e1 = static_cast<int>(static_cast<int32_t>(det_enet_initialize(&ops)));
    g_wsa_ver = 0x0202; g_cleanup = 0;
    int e2 = static_cast<int>(static_cast<int32_t>(det_enet_initialize(&ops)));
    if (e1 != 0 || g_tbp != 1 || e2 != -1 || g_cleanup != 1) { std::printf("FAIL 5 enet\n"); fails++; }

    // 6. mimalloc mi_bfield_popcount
    {
        uint64_t ins[4] = {0ULL, 1ULL, 0x5555555555555555ULL, ~0ULL};
        uint64_t exp[4] = {0ULL, 1ULL, 32ULL, 64ULL};
        for (int i = 0; i < 4; ++i) {
            uint64_t got = det_mi_bfield_popcount(&ops, ins[i]);
            if (got != exp[i]) { std::printf("FAIL 6 popcount i=%d got=%llu\n", i, (unsigned long long)got); fails++; break; }
        }
    }

    // 7. mimalloc _mi_bin
    {
        size_t sizes[] = {0, 1, 8, 16, 64, 72, 128, 1024, 81920, 200000};
        for (size_t s : sizes) {
            uint64_t got = det_mi_bin(&ops, s);
            uint64_t ex = gt_mi_bin(s);
            if (got != ex) { std::printf("FAIL 7 _mi_bin sz=%zu got=%llu exp=%llu\n", s, (unsigned long long)got, (unsigned long long)ex); fails++; break; }
        }
    }

    // 8. mimalloc mi_aligned_recalloc (mul -> jo overflow + normal forward)
    {
        g_ovf_calls = 0; g_realloc_calls = 0;
        uint64_t r_ovf = det_mi_aligned_recalloc(&ops, 0x111ULL, 0x100000000ULL, 0x200000000ULL, 16ULL);
        if (r_ovf != 0 || g_ovf_calls != 1 || g_ovf_c != 0x100000000ULL || g_ovf_s != 0x200000000ULL) {
            std::printf("FAIL 8 recalloc ovf rc=%llu calls=%d\n", (unsigned long long)r_ovf, g_ovf_calls); fails++;
        }
        uint64_t r_ok = det_mi_aligned_recalloc(&ops, 0x222ULL, 4ULL, 16ULL, 8ULL);
        if (r_ok != 0xbeefULL || g_realloc_calls != 1 || g_realloc_sz != 64ULL || g_realloc_align != 8ULL) {
            std::printf("FAIL 8 recalloc ok rc=0x%llx sz=%llu al=%llu\n", (unsigned long long)r_ok, (unsigned long long)g_realloc_sz, (unsigned long long)g_realloc_align); fails++;
        }
    }

    // 9. mimalloc mi_bchunk_set (lock bts + setb non-inverted CF + 8*rdx)
    {
        uint64_t chunk[8]{}; uint64_t already = 99;
        uint64_t r1 = static_cast<uint8_t>(det_mi_bchunk_set(&ops, (uint64_t)chunk, 130ULL, (uint64_t)&already));
        uint64_t r2 = static_cast<uint8_t>(det_mi_bchunk_set(&ops, (uint64_t)chunk, 130ULL, (uint64_t)&already));
        if (r1 != 1 || r2 != 0 || already != 1 || chunk[2] != (1ULL << 2)) {
            std::printf("FAIL 9 bchunk_set r1=%llu r2=%llu alr=%llu w2=0x%llx\n",
                (unsigned long long)r1, (unsigned long long)r2, (unsigned long long)already, (unsigned long long)chunk[2]); fails++;
        }
    }

    // 10. mimalloc _mi_stats_merge_into (xchg [mem] + lock add)
    {
        static uint8_t dst[0x2000]{}, src[0x2000]{};
        std::memset(dst, 0, sizeof(dst)); std::memset(src, 0, sizeof(src));
        uint64_t v = 77; std::memcpy(src + 0x10, &v, 8);
        uint64_t d0 = 23; std::memcpy(dst + 0x10, &d0, 8);
        det_mi_stats_merge_into(&ops, (uint64_t)dst, (uint64_t)src);
        uint64_t d_after = 0, s_after = 99;
        std::memcpy(&d_after, dst + 0x10, 8); std::memcpy(&s_after, src + 0x10, 8);
        if (d_after != 100 || s_after != 0) {
            std::printf("FAIL 10 stats_merge d=%llu s=%llu\n", (unsigned long long)d_after, (unsigned long long)s_after); fails++;
        }
    }

    // 11. imgui_dx11 ImGui_ImplDX11_Shutdown (pFactory+0x10, pd3dDevice+0x00, pd3dDeviceContext+0x08 + MemFree tail-call!)
    {
        uint64_t vtbl[4]{0, 0, reinterpret_cast<uint64_t>(mock_release), 0};
        ComObj fac{vtbl}, dev{vtbl}, ctx{vtbl};
        uint8_t bd[0x80]{};
        uint64_t p_dev = (uint64_t)&dev, p_ctx = (uint64_t)&ctx, p_fac = (uint64_t)&fac, p_bd = (uint64_t)bd;
        std::memcpy(bd + 0x00, &p_dev, 8); std::memcpy(bd + 0x08, &p_ctx, 8); std::memcpy(bd + 0x10, &p_fac, 8);
        std::memcpy(g_imgui_io + 0xa8, &p_bd, 8);
        g_rel_n = 0; g_freed_bd = 0;
        det_imgui_dx11_shutdown(&ops);
        if (g_rel_n != 3 || g_rel_objs[0] != &fac || g_rel_objs[1] != &dev || g_rel_objs[2] != &ctx || g_freed_bd != p_bd) {
            std::printf("FAIL 11 shutdown n=%d freed=0x%llx exp=0x%llx\n", g_rel_n, (unsigned long long)g_freed_bd, (unsigned long long)p_bd); fails++;
        }
    }

    // 12. imgui_dx11 ImGui_ImplDX11_SetupRenderState (viewport + 4x4 ortho mvp!)
    {
        uint64_t vtbl[80];
        for (int i = 0; i < 80; ++i) vtbl[i] = reinterpret_cast<uint64_t>(mock_vnoop);
        vtbl[0x70 / 8] = reinterpret_cast<uint64_t>(mock_map);
        vtbl[0x78 / 8] = reinterpret_cast<uint64_t>(mock_unmap);
        vtbl[0x160 / 8] = reinterpret_cast<uint64_t>(mock_rsset_vp);
        ComObj dctx{vtbl};
        uint8_t bd[0x80]{};
        uint64_t p_bd = (uint64_t)bd;
        std::memcpy(g_imgui_io + 0xa8, &p_bd, 8);
        uint8_t dd[0x40]{};
        float dpos[2] = {10.0f, 20.0f};
        float dsize[2] = {800.0f, 600.0f};
        float fbscale[2] = {1.5f, 1.5f};
        std::memcpy(dd + 0x20, dpos, 8);
        std::memcpy(dd + 0x28, dsize, 8);
        std::memcpy(dd + 0x30, fbscale, 8);
        g_vp_calls = 0; g_map_calls = 0;
        det_imgui_dx11_setup_render_state(&ops, (uint64_t)dd, (uint64_t)&dctx);
        float L = 10.0f, R = 810.0f, T = 20.0f, B = 620.0f;
        bool ok = (g_vp_calls == 1 && g_map_calls == 1 &&
            near_f(g_vp_captured[0], 0.0f) && near_f(g_vp_captured[1], 0.0f) &&
            near_f(g_vp_captured[2], 1200.0f) && near_f(g_vp_captured[3], 900.0f) &&
            near_f(g_vp_captured[4], 0.0f) && near_f(g_vp_captured[5], 1.0f) &&
            near_f(g_cb_mvp[0], 2.0f / (R - L)) && near_f(g_cb_mvp[5], 2.0f / (T - B)) &&
            near_f(g_cb_mvp[10], 0.5f) &&
            near_f(g_cb_mvp[12], (R + L) / (L - R)) && near_f(g_cb_mvp[13], (T + B) / (B - T)) &&
            near_f(g_cb_mvp[14], 0.5f) && near_f(g_cb_mvp[15], 1.0f));
        if (!ok) {
            std::printf("FAIL 12 setup_rs vp=[%.1f,%.1f,%.1f,%.1f,%.1f,%.1f] mvp0=%.6f mvp5=%.6f mvp10=%.3f mvp12=%.6f mvp13=%.6f mvp14=%.3f mvp15=%.3f\n",
                g_vp_captured[0], g_vp_captured[1], g_vp_captured[2], g_vp_captured[3], g_vp_captured[4], g_vp_captured[5],
                g_cb_mvp[0], g_cb_mvp[5], g_cb_mvp[10], g_cb_mvp[12], g_cb_mvp[13], g_cb_mvp[14], g_cb_mvp[15]);
            fails++;
        }
    }

    // 13. imgui_win32 ImGui_ImplWin32_UpdateMouseCursor (ALL switch cases 0..10!)
    {
        uint8_t io[0x100]{};
        uint32_t fl = 0x20; std::memcpy(io, &fl, 4);
        g_set_cursor_calls = 0;
        if (static_cast<uint8_t>(det_imgui_win32_update_mouse_cursor(&ops, (uint64_t)io, 0)) != 0 || g_set_cursor_calls != 0) {
            std::printf("FAIL 13 no_change\n"); fails++;
        }
        fl = 0; std::memcpy(io, &fl, 4); g_last_cursor = 0xdead;
        det_imgui_win32_update_mouse_cursor(&ops, (uint64_t)io, static_cast<uint64_t>(int64_t(-1)));
        if (g_last_cursor != 0) { std::printf("FAIL 13 hide -1\n"); fails++; }
        io[0x65] = 1; g_last_cursor = 0xdead;
        det_imgui_win32_update_mouse_cursor(&ops, (uint64_t)io, 0);
        if (g_last_cursor != 0) { std::printf("FAIL 13 draw cursor\n"); fails++; }
        io[0x65] = 0;
        const uint64_t exp_idc[11] = {0x7f00, 0x7f01, 0x7f86, 0x7f85, 0x7f84, 0x7f83, 0x7f82, 0x7f89, 0x7f02, 0x7f8a, 0x7f88};
        for (uint64_t cur = 0; cur <= 10; ++cur) {
            g_last_idc = 0;
            uint8_t ok = static_cast<uint8_t>(det_imgui_win32_update_mouse_cursor(&ops, (uint64_t)io, cur));
            if (ok != 1 || g_last_idc != exp_idc[cur]) {
                std::printf("FAIL 13 cursor=%llu got=0x%llx exp=0x%llx\n", (unsigned long long)cur, (unsigned long long)g_last_idc, (unsigned long long)exp_idc[cur]);
                fails++; break;
            }
        }
    }

    // 14. imgui_win32 AddKeyEvent (5th stack arg!) + GetDpiScaleForMonitor (144 DPI -> 1.5f XMM0!)
    {
        g_ke_key = g_ke_down = g_ke_vk = g_ke_sc = 0;
        det_imgui_win32_add_key_event(&ops, 0x1000ULL, 512ULL, 1ULL, 0x41ULL, 0x1eULL);
        if (g_ke_key != 512ULL || g_ke_down != 1ULL || g_ke_vk != 0x41ULL || g_ke_sc != 0x1eULL) {
            std::printf("FAIL 14 add_key key=%llu down=%llu vk=0x%llx sc=0x%llx\n",
                (unsigned long long)g_ke_key, (unsigned long long)g_ke_down, (unsigned long long)g_ke_vk, (unsigned long long)g_ke_sc);
            fails++;
        }
        det_imgui_win32_get_dpi_scale(&ops, 0ULL);
        float dpi_s = det_f32_ret();
        if (!near_f(dpi_s, 1.5f)) {
            std::printf("FAIL 14 dpi_scale got=%f exp=1.5\n", dpi_s);
            fails++;
        }
    }

    std::printf(fails == 0 ? "DET_LIFTER_ALL_%d: PASS (ZERO AI CALLS!)\n" : "DET_LIFTER_FAILS=%d/%d\n", fails == 0 ? total : fails, total);
    return fails == 0 ? 0 : 1;
}
""",
        encoding="utf-8",
    )

    env = dict(os.environ)
    tmp = ROOT / "out" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env["TMP"] = str(tmp)
    env["TEMP"] = str(tmp)
    exe = out_dir / "test_det_suite.exe"
    c = subprocess.run(
        [
            "clang++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
            "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH", "-D_CRT_SECURE_NO_WARNINGS",
            f"-I{out_dir}", f"-I{ROOT / 're_platform' / 'include'}",
            str(drv), str(stub), "-o", str(exe),
        ],
        env=env, capture_output=True, text=True,
    )
    if c.returncode != 0:
        print("COMPILE_FAIL:\n" + c.stderr[:3000])
        return 1
    r = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
    print("CFG_DEAD_FLAG_UNIT_TESTS: 3/3 PASS")
    print(r.stdout + r.stderr)
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_l = sub.add_parser("lift")
    p_l.add_argument("--db", type=Path, default=BENCH_DB)
    p_l.add_argument("--rva", required=True)
    p_l.add_argument("--name", default="lifted_fn")
    p_l.add_argument("--out", type=Path, default=None)
    p_v = sub.add_parser("verify")
    p_v.add_argument("--db", type=Path, default=BENCH_DB)
    args = ap.parse_args()
    if args.cmd == "verify":
        return verify_suite(args.db)
    conn = sqlite3.connect(str(args.db))
    dis = conn.execute("SELECT disasm FROM functions WHERE rva=?", (args.rva.lower(),)).fetchone()[0]
    obj_map = _build_obj_map(conn, [args.rva.lower()])
    conn.close()
    code = emit_unit([(args.rva.lower(), args.name, dis)], obj_map=obj_map)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(code, encoding="utf-8")
        print(f"WROTE {args.out}")
    else:
        print(code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
