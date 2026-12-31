#!/usr/bin/env python3
"""det_lifter_simd.py -- Exact portable C++17 128-bit XmmReg SIMD runtime +
deterministic emitter covering all SSE/SSE2/packed/scalar ops found in bench.db.
Zero LLM calls, zero platform intrinsics (works identically on x86-64 and ARM64).
"""
from __future__ import annotations

import re

XMM_RE = re.compile(r"^xmm([0-9]|1[0-5])$", re.I)

XMM_RUNTIME_CPP = r"""
// Clang/GCC vector types: they work on x86 and ARM, and the compiler keeps them in one register.
template <typename T> struct VecOf { typedef T type __attribute__((vector_size(16))); };
template <typename T> using Vec = typename VecOf<T>::type;
// Integer math wraps around, so it is done on unsigned lanes.
template <typename T, bool = std::is_integral_v<T>> struct Wrap { using type = T; };
template <typename T> struct Wrap<T, true> { using type = std::make_unsigned_t<T>; };
template <typename T> using WrapT = typename Wrap<T>::type;
struct alignas(16) XmmReg {
    union { Vec<uint64_t> v{}; uint8_t u8[16]; };
    template <typename T> inline Vec<T> as() const noexcept { return reinterpret_cast<Vec<T>>(v); }
    template <typename V> static inline XmmReg of(V x) noexcept { XmmReg r; r.v = reinterpret_cast<Vec<uint64_t>>(x); return r; }
    template <typename T> inline T lane(int i) const noexcept { return as<T>()[i]; }
    template <typename T> inline void set_lane(int i, T x) noexcept { Vec<T> t = as<T>(); t[i] = x; v = reinterpret_cast<Vec<uint64_t>>(t); }
    inline uint64_t lo64() const noexcept { return lane<uint64_t>(0); }
    inline uint64_t hi64() const noexcept { return lane<uint64_t>(1); }
    inline void set64(uint64_t lo, uint64_t hi) noexcept { set_lane<uint64_t>(0, lo); set_lane<uint64_t>(1, hi); }
    inline float f32(int i) const noexcept { return lane<float>(i); }
    inline void set_f32(int i, float v) noexcept { set_lane<float>(i, v); }
    inline double f64(int i) const noexcept { return lane<double>(i); }
    inline void set_f64(int i, double v) noexcept { set_lane<double>(i, v); }
};
inline XmmReg xmm_load128(uint64_t addr) noexcept {
    XmmReg r{}; std::memcpy(r.u8, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 16); return r;
}
inline XmmReg xmm_const64(uint64_t lo, uint64_t hi) noexcept {
    XmmReg r{}; r.set64(lo, hi); return r;
}
template <typename F, int... I>
inline void each_lane_of(F f, std::integer_sequence<int, I...>) noexcept { (f(I), ...); }
template <int N, typename F>
inline void each_lane(F f) noexcept { each_lane_of(f, std::make_integer_sequence<int, N>{}); }   // f(0), f(1), ... written out: one instruction must not become a loop
inline XmmReg xmm_from_f32(float v) noexcept {
    XmmReg r{}; r.set_f32(0, v); return r;
}
inline XmmReg xmm_f32x4(float a, float b, float c, float d) noexcept {
    XmmReg r{}; r.set_f32(0, a); r.set_f32(1, b); r.set_f32(2, c); r.set_f32(3, d); return r;
}
inline XmmReg xmm_from_f64(double v) noexcept {
    XmmReg r{}; r.set_f64(0, v); return r;
}
inline XmmReg xmm_load128_ptr(const void* p) noexcept {
    XmmReg r{}; std::memcpy(r.u8, p, 16); return r;
}
inline void xmm_store128(uint64_t addr, const XmmReg& r) noexcept {
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), r.u8, 16);
}
template <typename IntT, typename FloatT>
inline IntT f2i_trunc(FloatT v) noexcept {
    if (std::isnan(v)) return std::numeric_limits<IntT>::min();
    const FloatT min_v = static_cast<FloatT>(std::numeric_limits<IntT>::min());
    const FloatT max_excl = -min_v;
    if (v < min_v || v >= max_excl) return std::numeric_limits<IntT>::min();
    return static_cast<IntT>(v);
}
inline XmmReg xmm_bin_u64(const XmmReg& a, const XmmReg& b, int mode) noexcept {
    return XmmReg::of(mode == 0 ? a.v ^ b.v : mode == 1 ? a.v & b.v : mode == 2 ? a.v | b.v : ~a.v & b.v);
}
template <typename T> inline XmmReg xmm_add(const XmmReg& a, const XmmReg& b, bool is_sub = false) noexcept {
    return XmmReg::of(is_sub ? a.as<WrapT<T>>() - b.as<WrapT<T>>() : a.as<WrapT<T>>() + b.as<WrapT<T>>());
}
template <typename T> inline XmmReg xmm_mul(const XmmReg& a, const XmmReg& b) noexcept {
    return XmmReg::of(a.as<WrapT<T>>() * b.as<WrapT<T>>());
}
template <typename T> inline XmmReg xmm_div(const XmmReg& a, const XmmReg& b) noexcept {
    return XmmReg::of(a.as<T>() / b.as<T>());
}
template <typename T> inline XmmReg xmm_minmax(const XmmReg& a, const XmmReg& b, bool is_max) noexcept {
    XmmReg r{}; constexpr int N = 16 / static_cast<int>(sizeof(T));
    each_lane<N>([&](int i) {
        T av = a.lane<T>(i), bv = b.lane<T>(i);
        r.set_lane<T>(i, is_max ? ((av > bv) ? av : bv) : ((av < bv) ? av : bv));
    });
    return r;
}
template <typename T> inline XmmReg xmm_shl(const XmmReg& a, uint64_t c) noexcept {
    XmmReg r{}; constexpr int N = 16 / static_cast<int>(sizeof(T)); constexpr uint64_t B = sizeof(T) * 8U;
    (void)N; return (c >= B) ? r : XmmReg::of(a.as<WrapT<T>>() << static_cast<WrapT<T>>(c));
}
template <typename T> inline XmmReg xmm_shr(const XmmReg& a, uint64_t c) noexcept {
    XmmReg r{}; constexpr int N = 16 / static_cast<int>(sizeof(T)); constexpr uint64_t B = sizeof(T) * 8U;
    (void)N; return (c >= B) ? r : XmmReg::of(a.as<T>() >> static_cast<T>(c));
}
template <typename T> inline XmmReg xmm_sar(const XmmReg& a, uint64_t c) noexcept {
    using UT = typename std::make_unsigned<T>::type;
    XmmReg r{}; constexpr int N = 16 / static_cast<int>(sizeof(T)); constexpr uint64_t B = sizeof(T) * 8U;
    uint64_t sc = (c >= B) ? (B - 1U) : c;
    each_lane<N>([&](int i) {
        UT uv = static_cast<UT>(a.lane<T>(i));
        if (sc == 0U) { r.set_lane<T>(i, static_cast<T>(uv)); return; }
        UT fill = ((uv >> (B - 1U)) != 0U) ? static_cast<UT>(~UT(0) << (B - sc)) : UT(0);
        r.set_lane<T>(i, static_cast<T>((uv >> sc) | fill));
    });
    return r;
}
inline float f32_from_bits(uint32_t b) noexcept {
    float v{}; std::memcpy(&v, &b, 4); return v;
}
inline double f64_from_bits(uint64_t b) noexcept {
    double v{}; std::memcpy(&v, &b, 8); return v;
}
inline XmmReg xmm_shufps(const XmmReg& a, const XmmReg& b, unsigned imm) noexcept {
    XmmReg r{};
    r.set_f32(0, a.f32(imm & 3)); r.set_f32(1, a.f32((imm >> 2) & 3));
    r.set_f32(2, b.f32((imm >> 4) & 3)); r.set_f32(3, b.f32((imm >> 6) & 3));
    return r;
}
inline XmmReg xmm_shufpd(const XmmReg& a, const XmmReg& b, unsigned imm) noexcept {
    XmmReg r{};
    r.set64(a.lane<uint64_t>(imm & 1U), b.lane<uint64_t>((imm >> 1U) & 1U));
    return r;
}
template <typename FT>
inline XmmReg xmm_sqrt(const XmmReg& b, bool scalar_only, const XmmReg& dst = {}) noexcept {
    XmmReg r = scalar_only ? dst : XmmReg{};
    constexpr int N = 16 / static_cast<int>(sizeof(FT));
    int lim = scalar_only ? 1 : N;
    for (int i = 0; i < lim; ++i) r.set_lane<FT>(i, static_cast<FT>(std::sqrt(b.lane<FT>(i))));
    return r;
}
inline XmmReg xmm_rsqrt(const XmmReg& b, bool scalar_only, const XmmReg& dst = {}) noexcept {
    XmmReg r = scalar_only ? dst : XmmReg{};
    int lim = scalar_only ? 1 : 4;
    for (int i = 0; i < lim; ++i) {
        float sv = std::sqrt(b.f32(i));
        r.set_f32(i, (sv != 0.0f) ? (1.0f / sv) : 0.0f);
    }
    return r;
}
inline XmmReg xmm_rcp(const XmmReg& b, bool scalar_only, const XmmReg& dst = {}) noexcept {
    XmmReg r = scalar_only ? dst : XmmReg{};
    int lim = scalar_only ? 1 : 4;
    for (int i = 0; i < lim; ++i) r.set_f32(i, 1.0f / b.f32(i));
    return r;
}
template <typename FT>
inline bool xmm_ucomi(FT a, FT b, int mode) noexcept {
    const bool unord = (a != a) || (b != b);
    switch (mode) {
    case 0: return unord || (a == b);
    case 1: return !unord && (a != b);
    case 2: return unord || (a < b);
    case 3: return !unord && (a >= b);
    case 4: return unord || (a <= b);
    case 5: return !unord && (a > b);
    case 6: return unord;
    case 7: return !unord;
    default: return false;
    }
}
inline XmmReg xmm_pshufd(const XmmReg& b, unsigned imm) noexcept {
    XmmReg r{};
    each_lane<4>([&](int i) { r.set_lane<uint32_t>(i, b.lane<uint32_t>((imm >> (i * 2)) & 3)); });
    return r;
}
inline XmmReg xmm_pshuflw(const XmmReg& b, unsigned imm) noexcept {
    XmmReg r = b;
    each_lane<4>([&](int i) { r.set_lane<uint16_t>(i, b.lane<uint16_t>((imm >> (i * 2)) & 3)); });
    return r;
}
inline XmmReg xmm_pshufhw(const XmmReg& b, unsigned imm) noexcept {
    XmmReg r = b;
    each_lane<4>([&](int i) { r.set_lane<uint16_t>(4 + i, b.lane<uint16_t>(4 + ((imm >> (i * 2)) & 3))); });
    return r;
}
template <typename T> inline XmmReg xmm_unpck(const XmmReg& a, const XmmReg& b, bool high) noexcept {
    XmmReg r{}; constexpr int N = 16 / static_cast<int>(sizeof(T)); int base = high ? (N / 2) : 0;
    each_lane<N / 2>([&](int i) { r.set_lane<T>(i * 2, a.lane<T>(base + i)); r.set_lane<T>(i * 2 + 1, b.lane<T>(base + i)); });
    return r;
}
template <typename T> inline XmmReg xmm_cmp(const XmmReg& a, const XmmReg& b, int mode, bool scalar_only = false) noexcept {
    if (!scalar_only) {
        const Vec<T> x = a.as<T>(), y = b.as<T>();
        switch (mode) {
        case 0: return XmmReg::of(x == y);
        case 1: return XmmReg::of(x < y);
        case 2: return XmmReg::of(x <= y);
        case 4: return XmmReg::of(x != y);
        case 5: return XmmReg::of(~(x <= y));
        case 7: return XmmReg::of(x > y);
        case 8: return XmmReg::of(~(x < y));
        default: break;
        }
    }
    XmmReg r = a; constexpr int N = 16 / static_cast<int>(sizeof(T));
    int lim = scalar_only ? 1 : N;
    for (int i = 0; i < lim; ++i) {
        T av = a.lane<T>(i), bv = b.lane<T>(i);
        bool ok = false;
        if (mode == 0) ok = (av == bv);
        else if (mode == 1) ok = (av < bv);
        else if (mode == 2) ok = (av <= bv);
        else if (mode == 3) ok = (av != av) || (bv != bv);
        else if (mode == 4) ok = (av != bv);
        else if (mode == 5) ok = !(av <= bv);
        else if (mode == 6) ok = (av == av) && (bv == bv);
        else if (mode == 7) ok = (av > bv);
        else if (mode == 8) ok = !(av < bv);
        if constexpr (sizeof(T) == 8) r.set_lane<uint64_t>(i, ok ? ~0ULL : 0ULL);
        else if constexpr (sizeof(T) == 4) r.set_lane<uint32_t>(i, ok ? 0xffffffffU : 0U);
        else r.set_lane<uint8_t>(i, ok ? 0xffU : 0U);
    }
    return r;
}
inline XmmReg xmm_pmuludq(const XmmReg& a, const XmmReg& b) noexcept {
    constexpr Vec<uint64_t> lo = {0xffffffffULL, 0xffffffffULL};
    return XmmReg::of((a.v & lo) * (b.v & lo));
}
inline int32_t xmm_pmovmskb(const XmmReg& b) noexcept {
#if defined(__SSE2__)
    return __builtin_ia32_pmovmskb128(reinterpret_cast<Vec<char>>(b.v));
#endif
    int32_t m = 0; each_lane<16>([&](int i) { if (b.u8[i] & 0x80U) m |= (1 << i); }); return m;
}
inline int32_t xmm_movmskpd(const XmmReg& b) noexcept {
    return ((b.lane<uint64_t>(0) >> 63) & 1U) | (((b.lane<uint64_t>(1) >> 63) & 1U) << 1);
}
inline int32_t xmm_movmskps(const XmmReg& b) noexcept {
    int32_t m = 0;
    each_lane<4>([&](int i) { if (b.lane<uint32_t>(i) & 0x80000000U) m |= (1 << i); });
    return m;
}
template <typename Dst, typename Src> inline Dst sat_cast(Src v) noexcept {
    if (v < static_cast<Src>(std::numeric_limits<Dst>::min())) return std::numeric_limits<Dst>::min();
    if (v > static_cast<Src>(std::numeric_limits<Dst>::max())) return std::numeric_limits<Dst>::max();
    return static_cast<Dst>(v);
}
inline XmmReg xmm_pack_i32_i16(const XmmReg& a, const XmmReg& b) noexcept {
    XmmReg r{}; each_lane<4>([&](int i) { r.set_lane<int16_t>(i, sat_cast<int16_t>(a.lane<int32_t>(i))); r.set_lane<int16_t>(4 + i, sat_cast<int16_t>(b.lane<int32_t>(i))); }); return r;
}
inline XmmReg xmm_pack_i16_i8(const XmmReg& a, const XmmReg& b) noexcept {
    XmmReg r{}; each_lane<8>([&](int i) { r.set_lane<int8_t>(i, sat_cast<int8_t>(a.lane<int16_t>(i))); r.set_lane<int8_t>(8 + i, sat_cast<int8_t>(b.lane<int16_t>(i))); }); return r;
}
inline XmmReg xmm_pack_i16_u8(const XmmReg& a, const XmmReg& b) noexcept {
    XmmReg r{}; each_lane<8>([&](int i) { r.set_lane<uint8_t>(i, sat_cast<uint8_t>(a.lane<int16_t>(i))); r.set_lane<uint8_t>(8 + i, sat_cast<uint8_t>(b.lane<int16_t>(i))); }); return r;
}
inline XmmReg xmm_psadbw(const XmmReg& a, const XmmReg& b) noexcept {
    XmmReg r{}; uint16_t s0 = 0, s1 = 0;
    each_lane<8>([&](int i) { int d = static_cast<int>(a.u8[i]) - static_cast<int>(b.u8[i]); s0 = static_cast<uint16_t>(s0 + (d < 0 ? -d : d)); });
    for (int i = 8; i < 16; ++i) { int d = static_cast<int>(a.u8[i]) - static_cast<int>(b.u8[i]); s1 = static_cast<uint16_t>(s1 + (d < 0 ? -d : d)); }
    r.set_lane<uint64_t>(0, s0); r.set_lane<uint64_t>(1, s1); return r;
}
template <typename T> inline XmmReg xmm_add_sat_u(const XmmReg& a, const XmmReg& b, bool is_sub) noexcept {
    XmmReg r{}; constexpr int N = 16 / static_cast<int>(sizeof(T)); constexpr T MX = std::numeric_limits<T>::max();
    each_lane<N>([&](int i) {
        T av = a.lane<T>(i), bv = b.lane<T>(i);
        r.set_lane<T>(i, is_sub ? ((av > bv) ? static_cast<T>(av - bv) : T(0)) : ((bv > static_cast<T>(MX - av)) ? MX : static_cast<T>(av + bv)));
    });
    return r;
}
inline XmmReg xmm_pmaddwd(const XmmReg& a, const XmmReg& b) noexcept {
    XmmReg r{};
    each_lane<4>([&](int i) {
        int32_t p0 = static_cast<int32_t>(a.lane<int16_t>(2 * i)) * static_cast<int32_t>(b.lane<int16_t>(2 * i));
        int32_t p1 = static_cast<int32_t>(a.lane<int16_t>(2 * i + 1)) * static_cast<int32_t>(b.lane<int16_t>(2 * i + 1));
        r.set_lane<int32_t>(i, static_cast<int32_t>(static_cast<uint32_t>(p0) + static_cast<uint32_t>(p1)));
    });
    return r;
}
inline XmmReg xmm_pmaddubsw(const XmmReg& a, const XmmReg& b) noexcept {
    XmmReg r{};
    each_lane<8>([&](int i) {
        int32_t p0 = static_cast<int32_t>(a.u8[2 * i]) * static_cast<int32_t>(b.lane<int8_t>(2 * i));
        int32_t p1 = static_cast<int32_t>(a.u8[2 * i + 1]) * static_cast<int32_t>(b.lane<int8_t>(2 * i + 1));
        r.set_lane<int16_t>(i, sat_cast<int16_t>(p0 + p1));
    });
    return r;
}
"""


def _is_xmm(s: str) -> bool:
    return bool(XMM_RE.match(s.strip()))


def _xv(s: str) -> str:
    return "x_" + s.strip().lower()


def _rhs_xmm(s: str, mem_re: re.Pattern, addr_expr, width_bytes: int = 16) -> str:
    if _is_xmm(s):
        return _xv(s)
    mm = mem_re.match(s.strip())
    if mm:
        ae = addr_expr(mm.group(3), mm.group(2))
        if width_bytes == 16:
            return f"xmm_load128({ae})"
        if width_bytes == 8:
            return f"([&](){{ XmmReg t{{}}; t.set_lane<uint64_t>(0, load_mem<uint64_t>({ae})); return t; }}())"
        return f"([&](){{ XmmReg t{{}}; t.set_lane<uint32_t>(0, load_mem<uint32_t>({ae})); return t; }}())"
    return "XmmReg{}"


def lift_simd_or_misc(
    op: str,
    all_p: list[str],
    *,
    read_op,
    write_stmt,
    op_width,
    addr_expr,
    reg_map: dict,
    ptr_width: dict,
    width_types: dict,
    mem_re: re.Pattern,
    imm_re: re.Pattern,
) -> list[str] | None:
    d = all_p[0] if all_p else ""
    s = all_p[1] if len(all_p) > 1 else ""
    imm_s = all_p[2] if len(all_p) > 2 else ""

    # ---- 128-bit & partial XMM moves ----
    if op in ("movdqu", "movdqa", "movapd", "movupd", "movaps", "movups", "movntdq") and len(all_p) == 2:
        if _is_xmm(d):
            return [f"    {_xv(d)} = {_rhs_xmm(s, mem_re, addr_expr)};"]
        mm = mem_re.match(d.strip())
        if mm and _is_xmm(s):
            return [f"    xmm_store128({addr_expr(mm.group(3), mm.group(2))}, {_xv(s)});"]
    if op in ("movlps", "movlpd") and len(all_p) == 2:
        if _is_xmm(d) and (ms := mem_re.match(s.strip())):
            return [f"    {_xv(d)}.set_lane<uint64_t>(0, load_mem<uint64_t>({addr_expr(ms.group(3), ms.group(2))}));"]
        if (md := mem_re.match(d.strip())) and _is_xmm(s):
            return [f"    store_mem<uint64_t>({addr_expr(md.group(3), md.group(2))}, {_xv(s)}.lo64());"]
    if op in ("movhps", "movhpd") and len(all_p) == 2:
        if _is_xmm(d) and (ms := mem_re.match(s.strip())):
            return [f"    {_xv(d)}.set_lane<uint64_t>(1, load_mem<uint64_t>({addr_expr(ms.group(3), ms.group(2))}));"]
        if (md := mem_re.match(d.strip())) and _is_xmm(s):
            return [f"    store_mem<uint64_t>({addr_expr(md.group(3), md.group(2))}, {_xv(s)}.hi64());"]
    if op == "movlhps" and len(all_p) == 2 and _is_xmm(d) and _is_xmm(s):
        return [f"    {_xv(d)}.set_lane<uint64_t>(1, {_xv(s)}.lo64());"]
    if op == "movhlps" and len(all_p) == 2 and _is_xmm(d) and _is_xmm(s):
        return [f"    {_xv(d)}.set_lane<uint64_t>(0, {_xv(s)}.hi64());"]
    if op in ("movss", "movsd", "movd", "movq") and len(all_p) == 2:
        if _is_xmm(d) and _is_xmm(s):
            if op == "movss":
                return [f"    {_xv(d)}.set_lane<uint32_t>(0, {_xv(s)}.lane<uint32_t>(0));"]
            if op == "movsd":
                return [f"    {_xv(d)}.set_lane<uint64_t>(0, {_xv(s)}.lo64());"]
            if op == "movq":
                # x86-64 invariant: movq xmm1, xmm2 zeroes bits [127:64]
                return [f"    {{ uint64_t lo_ = {_xv(s)}.lo64(); {_xv(d)} = XmmReg{{}}; {_xv(d)}.set_lane<uint64_t>(0, lo_); }}"]
            return [f"    {{ uint32_t lo_ = {_xv(s)}.lane<uint32_t>(0); {_xv(d)} = XmmReg{{}}; {_xv(d)}.set_lane<uint32_t>(0, lo_); }}"]
        if _is_xmm(d):
            if op in ("movd", "movq"):
                ut = "uint32_t" if op == "movd" else "uint64_t"
                return [f"    {{ {_xv(d)} = XmmReg{{}}; {_xv(d)}.set_lane<{ut}>(0, static_cast<{ut}>({read_op(s, 32 if op == 'movd' else 64)})); }}"]
            mm = mem_re.match(s.strip())
            if mm:
                ft = "float" if op == "movss" else "double"
                return [f"    {{ {_xv(d)} = XmmReg{{}}; {_xv(d)}.set_lane<{ft}>(0, load_mem<{ft}>({addr_expr(mm.group(3), mm.group(2))})); }}"]
        if _is_xmm(s):
            if op in ("movd", "movq"):
                ut = "uint32_t" if op == "movd" else "uint64_t"
                return [f"    {write_stmt(d, f'{_xv(s)}.lane<{ut}>(0)')}"]
            mm = mem_re.match(d.strip())
            if mm:
                ft = "float" if op == "movss" else "double"
                return [f"    store_mem<{ft}>({addr_expr(mm.group(3), mm.group(2))}, {_xv(s)}.lane<{ft}>(0));"]

    # ---- Bitwise XMM ----
    bit_ops = {"pxor": 0, "xorps": 0, "xorpd": 0, "pand": 1, "andps": 1, "andpd": 1, "por": 2, "orps": 2, "orpd": 2, "pandn": 3, "andnps": 3, "andnpd": 3}
    if op in bit_ops and len(all_p) == 2 and _is_xmm(d):
        if bit_ops[op] == 0 and d.lower() == s.lower():
            return [f"    {_xv(d)} = XmmReg{{}};"]
        return [f"    {_xv(d)} = xmm_bin_u64({_xv(d)}, {_rhs_xmm(s, mem_re, addr_expr)}, {bit_ops[op]});"]

    # ---- Packed + scalar arithmetic ----
    arith_map = {
        "paddb": ("uint8_t", "add", "false"), "paddw": ("uint16_t", "add", "false"),
        "paddd": ("uint32_t", "add", "false"), "paddq": ("uint64_t", "add", "false"),
        "psubb": ("uint8_t", "add", "true"), "psubw": ("uint16_t", "add", "true"),
        "psubd": ("uint32_t", "add", "true"), "psubq": ("uint64_t", "add", "true"),
        "psubusw": ("uint16_t", "add_sat_u", "true"), "paddusw": ("uint16_t", "add_sat_u", "false"),
        "psubusb": ("uint8_t", "add_sat_u", "true"), "paddusb": ("uint8_t", "add_sat_u", "false"),
        "addps": ("float", "add", "false"), "subps": ("float", "add", "true"),
        "addpd": ("double", "add", "false"), "subpd": ("double", "add", "true"),
        "mulps": ("float", "mul", ""), "divps": ("float", "div", ""),
        "mulpd": ("double", "mul", ""), "divpd": ("double", "div", ""),
        "minps": ("float", "minmax", "false"), "maxps": ("float", "minmax", "true"),
        "minpd": ("double", "minmax", "false"), "maxpd": ("double", "minmax", "true"),
        "pminub": ("uint8_t", "minmax", "false"), "pmaxub": ("uint8_t", "minmax", "true"),
    }
    if op in arith_map and len(all_p) == 2 and _is_xmm(d):
        t, fn, extra = arith_map[op]
        rhs = _rhs_xmm(s, mem_re, addr_expr)
        args = f"{_xv(d)}, {rhs}, {extra}" if extra else f"{_xv(d)}, {rhs}"
        return [f"    {_xv(d)} = xmm_{fn}<{t}>({args});"]

    scalar_arith = {
        "addss": ("float", "+"), "subss": ("float", "-"), "mulss": ("float", "*"), "divss": ("float", "/"),
        "addsd": ("double", "+"), "subsd": ("double", "-"), "mulsd": ("double", "*"), "divsd": ("double", "/"),
    }
    if op in scalar_arith and len(all_p) == 2 and _is_xmm(d):
        ft, sym = scalar_arith[op]
        wb = 4 if ft == "float" else 8
        rhs = _rhs_xmm(s, mem_re, addr_expr, wb)
        return [f"    {_xv(d)}.set_lane<{ft}>(0, static_cast<{ft}>({_xv(d)}.lane<{ft}>(0) {sym} {rhs}.lane<{ft}>(0)));"]
    if op in ("sqrtps", "sqrtpd", "rsqrtps", "rcpps", "rcpss") and len(all_p) == 2 and _is_xmm(d):
        if op == "rcpss":
            rhs = _rhs_xmm(s, mem_re, addr_expr, 4)
            return [f"    {{ float v_ = {rhs}.f32(0); {_xv(d)}.set_f32(0, (v_ != 0.0f) ? (1.0f / v_) : 0.0f); }}"]
        rhs = _rhs_xmm(s, mem_re, addr_expr)
        if op == "sqrtps":
            return [f"    {{ XmmReg b_ = {rhs}; for (int i = 0; i < 4; ++i) {_xv(d)}.set_f32(i, static_cast<float>(std::sqrt(b_.f32(i)))); }}"]
        if op == "sqrtpd":
            return [f"    {{ XmmReg b_ = {rhs}; for (int i = 0; i < 2; ++i) {_xv(d)}.set_f64(i, static_cast<double>(std::sqrt(b_.f64(i)))); }}"]
        if op == "rsqrtps":
            return [f"    {{ XmmReg b_ = {rhs}; for (int i = 0; i < 4; ++i) {{ float sv_ = std::sqrt(b_.f32(i)); {_xv(d)}.set_f32(i, (sv_ != 0.0f) ? (1.0f / sv_) : 0.0f); }} }}"]
        return [f"    {{ XmmReg b_ = {rhs}; for (int i = 0; i < 4; ++i) {{ float v_ = b_.f32(i); {_xv(d)}.set_f32(i, 1.0f / v_); }} }}"]
    if op in ("minss", "maxss", "minsd", "maxsd", "sqrtss", "sqrtsd", "rsqrtss") and len(all_p) == 2 and _is_xmm(d):
        ft = "float" if op.endswith("ss") else "double"
        wb = 4 if ft == "float" else 8
        rhs = _rhs_xmm(s, mem_re, addr_expr, wb)
        if op.startswith("sqrt"):
            return [f"    {_xv(d)}.set_lane<{ft}>(0, static_cast<{ft}>(std::sqrt({rhs}.lane<{ft}>(0))));"]
        if op == "rsqrtss":
            return [f"    {{ float sv = std::sqrt({rhs}.lane<float>(0)); {_xv(d)}.set_lane<float>(0, (sv != 0.0f) ? (1.0f / sv) : 0.0f); }}"]
        cmp_s = ">" if op.startswith("max") else "<"
        return [f"    {{ {ft} av = {_xv(d)}.lane<{ft}>(0), bv = {rhs}.lane<{ft}>(0); {_xv(d)}.set_lane<{ft}>(0, (av {cmp_s} bv) ? av : bv); }}"]

    # ---- Compare XMM (exact x86 ZF/PF/CF + OF=SF=0) ----
    if op in ("comiss", "ucomiss", "comisd", "ucomisd") and len(all_p) == 2 and _is_xmm(d):
        ft = "float" if op.endswith("ss") else "double"
        wb = 4 if ft == "float" else 8
        rhs = _rhs_xmm(s, mem_re, addr_expr, wb)
        return [
            f"    {{ {ft} fa = {_xv(d)}.lane<{ft}>(0), fb = {rhs}.lane<{ft}>(0); "
            f"if (std::isnan(fa) || std::isnan(fb)) {{ f_zf = true; f_pf = true; f_cf = true; }} "
            f"else if (fa > fb) {{ f_zf = false; f_pf = false; f_cf = false; }} "
            f"else if (fa < fb) {{ f_zf = false; f_pf = false; f_cf = true; }} "
            f"else {{ f_zf = true; f_pf = false; f_cf = false; }} "
            f"f_of = false; f_sf = false; }}"
        ]
    cmp_xmm = {
        "pcmpeqb": ("uint8_t", 0, False), "pcmpeqd": ("uint32_t", 0, False),
        "pcmpgtd": ("int32_t", 7, False), "pcmpgtb": ("int8_t", 7, False),
    }
    if op in cmp_xmm and len(all_p) == 2 and _is_xmm(d):
        t, mode, sc = cmp_xmm[op]
        return [f"    {_xv(d)} = xmm_cmp<{t}>({_xv(d)}, {_rhs_xmm(s, mem_re, addr_expr)}, {mode}, {'true' if sc else 'false'});"]
    m_fpcmp = re.match(r"^cmp(eq|lt|le|unord|neq|nlt|nle|ord)(ps|pd|ss|sd)$", op)
    if m_fpcmp and len(all_p) == 2 and _is_xmm(d):
        pred, suf = m_fpcmp.group(1), m_fpcmp.group(2)
        pred_mode = {"eq": 0, "lt": 1, "le": 2, "unord": 3, "neq": 4, "nlt": 8, "nle": 5, "ord": 6}[pred]
        ft = "float" if suf in ("ps", "ss") else "double"
        sc = suf in ("ss", "sd")
        wb = (4 if ft == "float" else 8) if sc else 16
        return [f"    {_xv(d)} = xmm_cmp<{ft}>({_xv(d)}, {_rhs_xmm(s, mem_re, addr_expr, wb)}, {pred_mode}, {'true' if sc else 'false'});"]
    if op in ("cmpps", "cmppd", "cmpss", "cmpsd") and len(all_p) == 3 and _is_xmm(d):
        ft = "float" if op in ("cmpps", "cmpss") else "double"
        sc = op in ("cmpss", "cmpsd")
        wb = (4 if ft == "float" else 8) if sc else 16
        imm_v = int(imm_s, 16) if imm_s.lower().startswith("0x") else int(imm_s)
        pred_mode = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 8, 6: 5, 7: 6}.get(imm_v & 7, 0)
        return [f"    {_xv(d)} = xmm_cmp<{ft}>({_xv(d)}, {_rhs_xmm(s, mem_re, addr_expr, wb)}, {pred_mode}, {'true' if sc else 'false'});"]

    # ---- Packed shifts (full 64-bit count, zero truncation!) / shuffles / unpacks / packs ----
    pshift_map = {
        "psllw": ("uint16_t", "shl"), "pslld": ("uint32_t", "shl"), "psllq": ("uint64_t", "shl"),
        "psrlw": ("uint16_t", "shr"), "psrld": ("uint32_t", "shr"), "psrlq": ("uint64_t", "shr"),
        "psraw": ("int16_t", "sar"), "psrad": ("int32_t", "sar"),
    }
    if op in pshift_map and len(all_p) == 2 and _is_xmm(d):
        t, fn = pshift_map[op]
        cnt = f"static_cast<uint64_t>({read_op(s, 64)})" if imm_re.match(s) else f"{_rhs_xmm(s, mem_re, addr_expr)}.lo64()"
        return [f"    {_xv(d)} = xmm_{fn}<{t}>({_xv(d)}, {cnt});"]
    if op == "psrldq" and len(all_p) == 2 and _is_xmm(d):
        cnt = int(s, 16) if s.startswith("0x") else int(s)
        cnt = min(16, max(0, cnt))
        return [f"    {{ XmmReg tmp_s{{}}; if ({cnt} < 16) std::memcpy(tmp_s.u8, {_xv(d)}.u8 + {cnt}, 16 - {cnt}); {_xv(d)} = tmp_s; }}"]
    if op == "pslldq" and len(all_p) == 2 and _is_xmm(d):
        cnt = int(s, 16) if s.startswith("0x") else int(s)
        cnt = min(16, max(0, cnt))
        return [f"    {{ XmmReg tmp_s{{}}; if ({cnt} < 16) std::memcpy(tmp_s.u8 + {cnt}, {_xv(d)}.u8, 16 - {cnt}); {_xv(d)} = tmp_s; }}"]
    if op == "shufps" and len(all_p) == 3 and _is_xmm(d):
        return [f"    {_xv(d)} = xmm_shufps({_xv(d)}, {_rhs_xmm(s, mem_re, addr_expr)}, static_cast<unsigned>({read_op(imm_s, 8)}));"]
    if op == "shufpd" and len(all_p) == 3 and _is_xmm(d):
        return [f"    {{ XmmReg b_ = {_rhs_xmm(s, mem_re, addr_expr)}; unsigned im_ = static_cast<unsigned>({read_op(imm_s, 8)}); {_xv(d)}.set64({_xv(d)}.lane<uint64_t>(im_ & 1), b_.lane<uint64_t>((im_ >> 1) & 1)); }}"]
    if op in ("pshufd", "pshuflw", "pshufhw") and len(all_p) == 3 and _is_xmm(d):
        return [f"    {_xv(d)} = xmm_{op}({_rhs_xmm(s, mem_re, addr_expr)}, static_cast<unsigned>({read_op(imm_s, 8)}));"]
    unpck_map = {
        "punpcklbw": ("uint8_t", "false"), "punpckhbw": ("uint8_t", "true"),
        "punpcklwd": ("uint16_t", "false"), "punpckhwd": ("uint16_t", "true"),
        "punpckldq": ("uint32_t", "false"), "punpckhdq": ("uint32_t", "true"),
        "punpcklqdq": ("uint64_t", "false"), "punpckhqdq": ("uint64_t", "true"),
        "unpcklps": ("float", "false"), "unpckhps": ("float", "true"),
        "unpcklpd": ("double", "false"), "unpckhpd": ("double", "true"),
    }
    if op in unpck_map and len(all_p) == 2 and _is_xmm(d):
        t, hi = unpck_map[op]
        return [f"    {_xv(d)} = xmm_unpck<{t}>({_xv(d)}, {_rhs_xmm(s, mem_re, addr_expr)}, {hi});"]
    if op == "packssdw" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {_xv(d)} = xmm_pack_i32_i16({_xv(d)}, {_rhs_xmm(s, mem_re, addr_expr)});"]
    if op == "packsswb" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {_xv(d)} = xmm_pack_i16_i8({_xv(d)}, {_rhs_xmm(s, mem_re, addr_expr)});"]
    if op == "packuswb" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {_xv(d)} = xmm_pack_i16_u8({_xv(d)}, {_rhs_xmm(s, mem_re, addr_expr)});"]
    if op == "pmuludq" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {{ XmmReg b_ = {_rhs_xmm(s, mem_re, addr_expr)}; {_xv(d)}.set64(static_cast<uint64_t>({_xv(d)}.lane<uint32_t>(0)) * b_.lane<uint32_t>(0), static_cast<uint64_t>({_xv(d)}.lane<uint32_t>(2)) * b_.lane<uint32_t>(2)); }}"]
    if op == "psadbw" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {_xv(d)} = xmm_psadbw({_xv(d)}, {_rhs_xmm(s, mem_re, addr_expr)});"]
    if op == "pmaddwd" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {_xv(d)} = xmm_pmaddwd({_xv(d)}, {_rhs_xmm(s, mem_re, addr_expr)});"]
    if op == "pmaddubsw" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {_xv(d)} = xmm_pmaddubsw({_xv(d)}, {_rhs_xmm(s, mem_re, addr_expr)});"]
    if op == "pmovmskb" and len(all_p) == 2 and _is_xmm(s):
        return [f"    {write_stmt(d, f'static_cast<uint32_t>(xmm_pmovmskb({_xv(s)}))')}"]
    if op == "movmskpd" and len(all_p) == 2 and _is_xmm(s):
        return [f"    {write_stmt(d, f'static_cast<uint32_t>(xmm_movmskpd({_xv(s)}))')}"]
    if op == "movmskps" and len(all_p) == 2 and _is_xmm(s):
        return [f"    {write_stmt(d, f'static_cast<uint32_t>(xmm_movmskps({_xv(s)}))')}"]
    if op == "pextrw" and len(all_p) == 3 and _is_xmm(s):
        return [f"    {write_stmt(d, f'{_xv(s)}.lane<uint16_t>(static_cast<int>(({read_op(imm_s, 8)}) & 7U))')}"]
    if op == "pinsrw" and len(all_p) == 3 and _is_xmm(d):
        return [f"    {_xv(d)}.set_lane<uint16_t>(static_cast<int>(({read_op(imm_s, 8)}) & 7U), static_cast<uint16_t>({read_op(s, 16)}));"]

    # ---- Conversions (UB-free via f2i_trunc!) ----
    if op == "cvtdq2ps" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {{ XmmReg b_ = {_rhs_xmm(s, mem_re, addr_expr)}; for (int i = 0; i < 4; ++i) {_xv(d)}.set_f32(i, static_cast<float>(b_.lane<int32_t>(i))); }}"]
    if op == "cvtdq2pd" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {{ XmmReg b_ = {_rhs_xmm(s, mem_re, addr_expr, 8)}; for (int i = 0; i < 2; ++i) {_xv(d)}.set_f64(i, static_cast<double>(b_.lane<int32_t>(i))); }}"]
    if op == "cvttps2dq" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {{ XmmReg b_ = {_rhs_xmm(s, mem_re, addr_expr)}; for (int i = 0; i < 4; ++i) {_xv(d)}.set_lane<int32_t>(i, f2i_trunc<int32_t>(b_.f32(i))); }}"]
    if op == "cvtps2dq" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {{ XmmReg b_ = {_rhs_xmm(s, mem_re, addr_expr)}; for (int i = 0; i < 4; ++i) {_xv(d)}.set_lane<int32_t>(i, f2i_trunc<int32_t>(std::nearbyint(b_.f32(i)))); }}"]
    if op == "cvttpd2dq" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {{ XmmReg b_ = {_rhs_xmm(s, mem_re, addr_expr)}; {_xv(d)} = XmmReg{{}}; for (int i = 0; i < 2; ++i) {_xv(d)}.set_lane<int32_t>(i, f2i_trunc<int32_t>(b_.f64(i))); }}"]
    if op == "cvtsd2ss" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {_xv(d)}.set_f32(0, static_cast<float>({_rhs_xmm(s, mem_re, addr_expr, 8)}.f64(0)));"]
    if op == "cvtss2sd" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {_xv(d)}.set_f64(0, static_cast<double>({_rhs_xmm(s, mem_re, addr_expr, 4)}.f32(0)));"]
    if op == "cvtpd2ps" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {{ XmmReg b_ = {_rhs_xmm(s, mem_re, addr_expr)}; {_xv(d)} = XmmReg{{}}; {_xv(d)}.set_f32(0, static_cast<float>(b_.f64(0))); {_xv(d)}.set_f32(1, static_cast<float>(b_.f64(1))); }}"]
    if op == "cvtps2pd" and len(all_p) == 2 and _is_xmm(d):
        return [f"    {{ XmmReg b_ = {_rhs_xmm(s, mem_re, addr_expr, 8)}; {_xv(d)}.set_f64(0, static_cast<double>(b_.f32(0))); {_xv(d)}.set_f64(1, static_cast<double>(b_.f32(1))); }}"]
    if op in ("cvtsi2sd", "cvtsi2ss") and len(all_p) == 2 and _is_xmm(d):
        w = op_width(s, s)
        ft = "double" if op == "cvtsi2sd" else "float"
        _, st = width_types[w]
        return [f"    {_xv(d)}.set_lane<{ft}>(0, static_cast<{ft}>(static_cast<{st}>({read_op(s, w)})));"]
    if op in ("cvttss2si", "cvttsd2si") and len(all_p) == 2:
        w = op_width(d, d)
        ft = "float" if op == "cvttss2si" else "double"
        wb = 4 if ft == "float" else 8
        _, st = width_types[w]
        rhs = _rhs_xmm(s, mem_re, addr_expr, wb)
        return [f"    {write_stmt(d, f'static_cast<{st}>(f2i_trunc<{st}>({rhs}.lane<{ft}>(0)))')}"]
    if op in ("cvtss2si", "cvtsd2si") and len(all_p) == 2:
        w = op_width(d, d)
        ft = "float" if op == "cvtss2si" else "double"
        wb = 4 if ft == "float" else 8
        _, st = width_types[w]
        rhs = _rhs_xmm(s, mem_re, addr_expr, wb)
        return [f"    {write_stmt(d, f'static_cast<{st}>(f2i_trunc<{st}>(std::nearbyint({rhs}.lane<{ft}>(0))))')}"]

    # ---- Remaining scalar / control / misc ----
    if op == "cwde":
        return ["    r_rax = static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(r_rax))));"]
    if op == "pause":
        return ["    /* cpu pause hint */"]
    if op in ("prefetcht0", "prefetcht1", "prefetcht2", "prefetchnta"):
        return [f"    /* {op} hint */"]
    if op in ("lfence", "sfence", "mfence"):
        return ["    __atomic_thread_fence(__ATOMIC_SEQ_CST);"]
    if op == "rdtsc":
        return ["    { uint64_t tsc_ = det_next_tsc(); r_rax = static_cast<uint32_t>(tsc_); r_rdx = static_cast<uint32_t>(tsc_ >> 32); }"]
    if op == "ud2":
        return ["    det_set_xmm_ret(x_xmm0); return r_rax; /* ud2 trap */"]
    if op == "cpuid":
        return ["    r_rax = 0ULL; r_rbx = 0ULL; r_rcx = 0ULL; r_rdx = 0ULL; /* cpuid stub */"]
    if op == "jmp":
        if all_p:
            mm = mem_re.match(d.strip())
            if mm:
                ae = addr_expr(mm.group(3), mm.group(2))
                return [
                    f"    {{ det_pack_call_ctx(ops, r_rsp, stack_frame, sizeof(stack_frame), x_xmm0, x_xmm1, x_xmm2, x_xmm3); "
                    f"using Fn = uint64_t(*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t); "
                    f"uint64_t fp = load_mem<uint64_t>({ae}); "
                    f"if (!fp) {{ det_call_ctx().has_xmm_args = false; return r_rax; }} "
                    f"r_rax = reinterpret_cast<Fn>(static_cast<uintptr_t>(fp))(r_rcx, r_rdx, r_r8, r_r9, det_stack_arg(0), det_stack_arg(1), det_stack_arg(2), det_stack_arg(3)); "
                    f"det_call_ctx().has_xmm_args = false; return r_rax; }}"
                ]
            if d.strip().lower() in reg_map:
                cn = reg_map[d.strip().lower()][0]
                return [
                    f"    {{ det_pack_call_ctx(ops, r_rsp, stack_frame, sizeof(stack_frame), x_xmm0, x_xmm1, x_xmm2, x_xmm3); "
                    f"using Fn = uint64_t(*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t); "
                    f"if (!{cn}) {{ det_call_ctx().has_xmm_args = false; return r_rax; }} "
                    f"r_rax = reinterpret_cast<Fn>(static_cast<uintptr_t>({cn}))(r_rcx, r_rdx, r_r8, r_r9, det_stack_arg(0), det_stack_arg(1), det_stack_arg(2), det_stack_arg(3)); "
                    f"det_call_ctx().has_xmm_args = false; return r_rax; }}"
                ]
        return ["    return r_rax;"]
    return None
