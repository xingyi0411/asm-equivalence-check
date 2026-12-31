#!/usr/bin/env python3
"""readable_lift -- 0-AI deterministic x86-64 -> source-style idiomatic C++17 lifter.

Pipeline:
  1. cfg_ir.build_cfg(): parse disasm, strip Win64 prologue/epilogue, recover jump tables,
     build basic blocks + dominators + natural back-edges.
  2. expr_fold.BlockFolder: symbolic copy propagation, cmp/test/setcc/cmov folding,
     lea arithmetic, RIP literals/strings, stack-slot promotion, typed field access.
  3. structurer.structure_function(): eliminate gotos into early-return guards, if/else,
     simple loops, and whole-function idioms.
  4. On any unmatched instruction or unstructured CFG, falls back to exact det_lifter.py.
"""
from __future__ import annotations

import dataclasses
import json
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import det_lifter as dl  # noqa: E402
import det_lifter_simd as dlsimd  # noqa: E402
from .cast_min import minimize_function  # noqa: E402
from .cfg_ir import build_cfg  # noqa: E402
from .xmm_lower import lower_function  # noqa: E402
from .structurer import structure_function  # noqa: E402

PATTERNS_JSON = Path(__file__).resolve().parents[2] / "patterns" / "core_idioms.json"

READABLE_RUNTIME_CPP = r"""
template <typename T>
inline uint64_t to_u64(T v) noexcept {
    if constexpr (std::is_pointer_v<T>) {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(v));
    } else {
        return static_cast<uint64_t>(v);
    }
}
template <typename T>
inline T read_field(uint64_t base, uint64_t off) noexcept {
    T v{};
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(base + off)), sizeof(T));
    return v;
}
template <typename T>
inline void write_field(uint64_t base, uint64_t off, T v) noexcept {
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(base + off)), &v, sizeof(T));
}
inline void write_field_zero(uint64_t base, uint64_t off, size_t sz) noexcept {
    std::memset(reinterpret_cast<void*>(static_cast<uintptr_t>(base + off)), 0, sz);
}
template <typename... Args>
inline uint64_t call_fn_ptr(uint64_t fp, Args... args) noexcept {
    if (!fp) return 0ULL;
    using Fn = uint64_t(*)(decltype(to_u64(args))...);
    return reinterpret_cast<Fn>(static_cast<uintptr_t>(fp))(to_u64(args)...);
}
template <typename... T>
inline void set_zero(T&... v) noexcept { ((v = 0), ...); }
inline void consume_xmm_args(XmmReg* x0 = nullptr, XmmReg* x1 = nullptr, XmmReg* x2 = nullptr, XmmReg* x3 = nullptr) noexcept {
    auto& ctx = det_call_ctx();
    if (!ctx.has_xmm_args) return;
    if (x0) *x0 = ctx.xmm[0];
    if (x1) *x1 = ctx.xmm[1];
    if (x2) *x2 = ctx.xmm[2];
    if (x3) *x3 = ctx.xmm[3];
    ctx.has_xmm_args = false;
}
template <typename T, size_t N>
inline void write_table(uint64_t base, uint64_t off, const T (&tbl)[N]) noexcept {
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(base + off)), tbl, sizeof(tbl));
}
template <typename T>
inline T& frame_slot(uint8_t* base, size_t off) noexcept {
    return *reinterpret_cast<T*>(base + off);
}
template <typename T = uint8_t>
struct MsvcVector {
    T* first;
    T* last;
    T* end;
    size_t byte_size() const noexcept { return static_cast<size_t>(reinterpret_cast<const uint8_t*>(last) - reinterpret_cast<const uint8_t*>(first)); }
    size_t size() const noexcept { return static_cast<size_t>(last - first); }
    size_t capacity() const noexcept { return static_cast<size_t>(end - first); }
    bool empty() const noexcept { return first == last; }
};
static_assert(sizeof(MsvcVector<uint8_t>) == 0x18, "MsvcVector");
template <size_t Slot, typename... Args>
inline uint64_t call_vfunc(uint64_t obj, Args... args) noexcept {
    const uint64_t vt = read_field<uint64_t>(obj, 0x0);
    return call_fn_ptr(read_field<uint64_t>(vt, Slot * 8), obj, args...);
}
"""


@dataclass
class ReadableLiftResult:
    rva: str
    fn_name: str
    code: str
    harness_code: str
    is_idiomatic: bool
    matched_rules: list[str]
    ext_calls: list[str]
    used_fallback: bool
    insn_count: int


def load_pattern_catalog() -> dict[str, dict]:
    if not PATTERNS_JSON.is_file():
        return {}
    data = json.loads(PATTERNS_JSON.read_text(encoding="utf-8"))
    return {r["id"]: r for r in data.get("rules", []) if "id" in r}


def _load_type_fields(db_conn: sqlite3.Connection | None) -> dict[int, tuple[str, str]]:
    if db_conn is None:
        return {}
    # Only populate unambiguous unique offsets if the DB has typed evidence.
    try:
        rows = db_conn.execute(
            "SELECT tf.offset, t.name, tf.field_name FROM type_fields tf "
            "JOIN types t ON t.type_id = tf.type_id "
            "GROUP BY tf.offset HAVING COUNT(DISTINCT tf.field_name) = 1"
        ).fetchall()
        return {int(r[0]): (str(r[1]), str(r[2])) for r in rows}
    except sqlite3.Error:
        return {}


def lift_readable_function(
    rva: str,
    fn_name: str,
    disasm: str,
    *,
    obj_path: Path | None = None,
    db_conn: sqlite3.Connection | None = None,
    allow_fallback: bool = True,
    allow_globals: bool = False,
    global_prefix: str = "g_rip_",
    used_globals: dict[str, str] | None = None,
    call_resolver=None,
    sym_resolver=None,
    callee_arity_fn=None,
    xmm_sites=None,
    xmm_sig=None,
    values=None,
    max_entry_args: int = 4,
    gt_symbol: str = "",
    out_blocks: list | None = None,
) -> ReadableLiftResult:
    cfg = build_cfg(rva, fn_name, disasm, obj_path=obj_path)
    cfg.values = values
    type_fields = _load_type_fields(db_conn)
    code, thunk_code, ok, ext_calls = structure_function(
        cfg, type_fields=type_fields,
        allow_globals=allow_globals, global_prefix=global_prefix,
        used_globals=used_globals, call_resolver=call_resolver,
        sym_resolver=sym_resolver, callee_arity_fn=callee_arity_fn, xmm_sites=xmm_sites, xmm_sig=xmm_sig,
        max_entry_args=max_entry_args, gt_symbol=gt_symbol,
        out_blocks=out_blocks,
    )
    if ok:
        return ReadableLiftResult(
            rva=rva, fn_name=fn_name, code=code, harness_code=thunk_code,
            is_idiomatic=True, matched_rules=sorted(cfg.matched_rules),
            ext_calls=ext_calls, used_fallback=False, insn_count=cfg.all_insns_count,
        )
    if not allow_fallback:
        return ReadableLiftResult(
            rva=rva, fn_name=fn_name, code="", harness_code="",
            is_idiomatic=False, matched_rules=sorted(cfg.matched_rules),
            ext_calls=ext_calls, used_fallback=False, insn_count=cfg.all_insns_count,
        )
    fb_code, fb_calls = dl.lift_function(rva, fn_name, disasm, obj_path=obj_path)
    return ReadableLiftResult(
        rva=rva, fn_name=fn_name, code=fb_code, harness_code="",
        is_idiomatic=False, matched_rules=[], ext_calls=fb_calls,
        used_fallback=True, insn_count=cfg.all_insns_count,
    )


def emit_readable_unit(
    rva_names: list[tuple[str, str, str]],
    *,
    obj_map: dict[str, Path] | None = None,
    db_conn: sqlite3.Connection | None = None,
) -> tuple[str, list[ReadableLiftResult]]:
    results: list[ReadableLiftResult] = []
    fns: list[str] = []
    all_calls: list[str] = []
    seen_calls: set[str] = set()
    unit_globals: dict[str, str] = {}
    unit_global_sizes: dict[str, int] = {}

    for rva, name, dis in rva_names:
        op = obj_map.get(rva) if obj_map else None
        res = lift_readable_function(rva, name, dis, obj_path=op, db_conn=db_conn, allow_fallback=False)
        if not res.is_idiomatic:
            fb_code, fb_calls = dl.lift_function(
                rva, name, dis, obj_path=op,
                unit_globals=unit_globals, unit_global_sizes=unit_global_sizes,
            )
            res = ReadableLiftResult(
                rva=rva, fn_name=name, code=fb_code, harness_code="", is_idiomatic=False,
                matched_rules=[], ext_calls=fb_calls, used_fallback=True,
                insn_count=res.insn_count,
            )
        else:
            rset = set(res.matched_rules)
            res = dataclasses.replace(res, code=minimize_function(lower_function(res.code, rset), rset), matched_rules=sorted(rset))
        results.append(res)
        fns.append(res.code + res.harness_code)
        for c in res.ext_calls:
            if c not in seen_calls:
                seen_calls.add(c)
                all_calls.append(c)

    ops_fields = ["    uint64_t tls_base = 0;"]
    ops_fields.extend(
        f"    uint64_t (*{c})(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4) = nullptr;"
        for c in all_calls
    )
    globals_block = "\n".join(unit_globals[k] for k in sorted(unit_globals))
    hdr = f"""// Auto-generated deterministically by asmtoreadblecpp/tools/readable_lift (ZERO LLM calls!)
#pragma once
#include "re_platform/re_trace.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <type_traits>

namespace ssere::det_lift {{
{dlsimd.XMM_RUNTIME_CPP}
{dl.ALU_RUNTIME_CPP}
{READABLE_RUNTIME_CPP}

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
    return hdr, results
