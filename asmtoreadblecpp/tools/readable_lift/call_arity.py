#!/usr/bin/env python3
"""call_arity.py -- Win64 call-site & repo-wide fixed-point arity recovery,
plus C++ class/method/ctor/dtor/lambda/funclet classification. Zero AI.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Callable

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import det_lifter as dl  # noqa: E402
from .cfg_ir import FunctionCFG, MEM_RE  # noqa: E402
from .liveness import compute_gpr_liveness  # noqa: E402

ARG_REGS = ("r_rcx", "r_rdx", "r_r8", "r_r9")
ARG_REG_IDX = {r: i for i, r in enumerate(ARG_REGS, 1)}
READ_ONLY_OPS = frozenset({"cmp", "test", "bt", "ret", "jmp", "call", "nop", "pause"}) | dl.JCC_OPS
KNOWN_EXT_ARITY: dict[str, int] = {
    "abort": 0, "WSACleanup": 0, "WSAGetLastError": 0, "timeGetTime": 0, "__chkstk": 0,
    "acosf": 0, "asinf": 0, "atanf": 0, "atan2f": 0, "cosf": 0, "sinf": 0, "tanf": 0,
    "sqrtf": 0, "floorf": 0, "ceilf": 0, "fmodf": 0, "expf": 0, "logf": 0, "powf": 0,
    "fabsf": 0, "copysignf": 0,
    "malloc": 1, "free": 1, "strlen": 1, "htonl": 1, "ntohl": 1, "htons": 1, "ntohs": 1,
    "closesocket": 1, "inet_ntoa": 1, "gethostbyname": 1, "timeBeginPeriod": 1, "timeEndPeriod": 1,
    "fclose": 1, "ferror": 1, "ftell": 1,
    "calloc": 2, "realloc": 2, "strcmp": 2, "WSAStartup": 2, "__WSAFDIsSet": 2, "listen": 2,
    "shutdown": 2, "fopen": 2, "modff": 2,
    "memcpy": 3, "memmove": 3, "memset": 3, "memcmp": 3, "strncmp": 3, "strtol": 3,
    "socket": 3, "bind": 3, "accept": 3, "connect": 3, "getsockname": 3, "ioctlsocket": 3, "gethostbyaddr": 3,
    "fopen_s": 3, "fseek": 3, "_wassert": 3,
    "fread": 4, "fwrite": 4, "fread_s": 5, "select": 5, "getsockopt": 5, "setsockopt": 5, "WSARecvFrom": 9, "WSASendTo": 9,
}
_MSVC_OWNER_RE = re.compile(r"(?:\?\?[01R]|@\?0\?\?|[?])([A-Za-z_][A-Za-z0-9_]*)(?:@[A-Za-z0-9_]+)?@@")
_CPP_CLASS_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)::[A-Za-z_~]")
_RSP_OUT_RE = re.compile(r"^rsp(?:\s*\+\s*(0x[0-9a-f]+|\d+))?$", re.I)


def lookup_known_ext_arity(sym: str) -> int | None:
    s = sym[6:] if sym.startswith("__imp_") else sym
    return KNOWN_EXT_ARITY.get(s) if s in KNOWN_EXT_ARITY else KNOWN_EXT_ARITY.get(dl._sanitize_ident(s))


def classify_cpp_symbol(sym: str, disasm: str = "") -> tuple[str, str]:
    """Return `(fn_kind, owner_class)` for a symbol and its disassembly."""
    s = sym or ""
    if "<lambda_" in s or "??R<lambda" in s or ("??R" in s and "lambda" in s.lower()):
        m = _MSVC_OWNER_RE.search(s); return "lambda", (m.group(1) if m else "")
    if "?dtor$" in s or "?catch$" in s:
        m = re.search(r"\?\?([A-Za-z_][A-Za-z0-9_]*)@", s); return "funclet", (m.group(1) if m else "")
    if s.startswith("??0"):
        m = re.match(r"\?\?0([A-Za-z_][A-Za-z0-9_]*)", s); return "ctor", (m.group(1) if m else "")
    if s.startswith(("??1", "??_G", "??_E")):
        m = re.match(r"\?\?(?:1|_G|_E)([A-Za-z_][A-Za-z0-9_]*)", s); return "dtor", (m.group(1) if m else "")
    if s.startswith("??R"):
        m = re.match(r"\?\?R([A-Za-z_][A-Za-z0-9_]*)", s); return "lambda", (m.group(1) if m else "")
    if any(tok in s for tok in ("QEAA", "AEAA", "IEAA", "UEAA")):
        m = re.search(r"@([A-Za-z_][A-Za-z0-9_]*)@", s); return "method", (m.group(1) if m else "")
    if "::" in s:
        m = _CPP_CLASS_RE.search(s); return "method", (m.group(1) if m else "")
    if disasm:
        dl_s = disasm.lower()
        if "??_7" in disasm and "[rcx]" in dl_s: return "method", ""
        if re.search(r"mov\s+r[a-z0-9]+,\s+qword ptr \[rcx\]", dl_s) and re.search(r"call\s+qword ptr \[r[a-z0-9]+", dl_s):
            return "method", ""
    return "free_fn", ""


def _written_arg_reg(insn: dict) -> str | None:
    op, parts = insn["op"], insn["parts"]
    if op in READ_ONLY_OPS or not parts: return None
    d = parts[0].strip().lower()
    if d in dl.HI_BYTE_REGS:
        cn = dl.HI_BYTE_REGS[d]; return cn if cn in ARG_REG_IDX else None
    ri = dl.REG_MAP.get(d)
    return ri[0] if (ri and ri[0] in ARG_REG_IDX) else None


def _rsp_disp(op_s: str) -> int | None:
    mm = MEM_RE.match(op_s.strip())
    m = _RSP_OUT_RE.match(mm.group(3).strip()) if mm else None
    if not m: return None
    raw = m.group(1) or "0"
    return int(raw, 16) if "x" in raw.lower() else int(raw)


def _max_valid(valid_regs: set[str], stack_max: int) -> int:
    return stack_max if stack_max >= 5 else max((ARG_REG_IDX[r] for r in valid_regs if r in ARG_REG_IDX), default=0)


def analyze_call_sites(
    cfg: FunctionCFG, callee_arity_fn: Callable[[str], int | None] | None = None, max_entry_args: int = 4,
) -> tuple[dict[tuple[int, int], int], dict[int, int], dict[str, int]]:
    """Forward dataflow computing `(call_arities, tail_arities, post_call_ub)`."""
    blocks = cfg.blocks
    if not blocks: return {}, {}, {}
    entry_regs = set(ARG_REGS[:min(4, max(0, max_entry_args))])
    wide = stored_arg_slots(cfg) >= set(range(0x20, 0x60, 8))   # more than 12 arguments only when all lower slots are used
    out_state: dict[int, tuple[set[str], bool, int]] = {}
    call_arities: dict[tuple[int, int], int] = {}
    tail_arities: dict[int, int] = {}
    post_call_ub: dict[str, int] = {}
    changed, iters = True, 0
    while changed and iters < 8:
        changed, iters = False, iters + 1
        for bb in blocks:
            if bb.bid == 0:
                v_regs, prior_call, smax = set(entry_regs), False, 0
            else:
                ps = [out_state[p] for p in bb.preds if p in out_state]
                if not ps: continue
                v_regs = set().union(*(s[0] for s in ps))
                prior_call, smax = all(s[1] for s in ps), max(s[2] for s in ps)
            for it in bb.insns:
                op, parts, tgt = it["op"], it["parts"], it["target"]
                if op == "call" and tgt in ("__chkstk", "_alloca_probe"):
                    call_arities[(bb.bid, it["addr"])] = 0; continue
                if op == "call" and parts:
                    is_dir = bool(tgt) and (tgt.startswith("__imp_") or not MEM_RE.match(parts[0].strip()))
                    site_v = _max_valid(v_regs, smax); eff = min(site_v, 12)
                    if is_dir:
                        sc = dl._sanitize_ident(tgt)
                        if prior_call:
                            post_call_ub[sc] = min(post_call_ub[sc], site_v) if sc in post_call_ub else site_v
                        kn = (callee_arity_fn(tgt) if callee_arity_fn else None)
                        if kn is None: kn = lookup_known_ext_arity(tgt)
                        if kn is not None: eff = kn
                    call_arities[(bb.bid, it["addr"])] = eff
                    v_regs, prior_call, smax = set(), True, 0; continue
                if parts and op not in READ_ONLY_OPS:
                    d = _rsp_disp(parts[0])
                    if d is not None and 0x20 <= d < (0x80 if wide else 0x60) and (d - 0x20) % 8 == 0:
                        smax = max(smax, 5 + (d - 0x20) // 8)
                wr = _written_arg_reg(it)
                if wr is not None: v_regs.add(wr)
                if op == "xchg" and len(parts) == 2:
                    ri2 = dl.REG_MAP.get(parts[1].strip().lower())
                    if ri2 and ri2[0] in ARG_REG_IDX: v_regs.add(ri2[0])
            if bb.term_kind == "tail" or bb.tail_sym:
                site_v = smax if smax >= 5 else (max_entry_args if (not prior_call and max_entry_args > 4) else _max_valid(v_regs, 0))
                eff = site_v
                if bb.tail_sym and not bb.tail_indirect_global and not bb.tail_reg:
                    kn = (callee_arity_fn(bb.tail_sym) if callee_arity_fn else None)
                    if kn is None: kn = lookup_known_ext_arity(bb.tail_raw_sym or bb.tail_sym)
                    if kn is not None: eff = kn
                tail_arities[bb.bid] = eff
            new_out = (set(v_regs), prior_call, smax)
            if out_state.get(bb.bid) != new_out:
                out_state[bb.bid] = new_out; changed = True
    return call_arities, tail_arities, post_call_ub


def stored_arg_slots(cfg: FunctionCFG) -> frozenset[int]:
    """Outgoing-argument slots ([rsp+0x20], [rsp+0x28], ...) that some block of the function writes."""
    ds: set[int] = set()
    for it in (it for bb in cfg.blocks for it in bb.insns if it["parts"] and it["op"] not in READ_ONLY_OPS):
        if (d := _rsp_disp(it["parts"][0])) is not None:
            ds |= {d, d + 8} if "xmmword" in it["parts"][0].lower() else {d}   # one 16-byte store fills two slots
    return frozenset(d for d in ds if 0x20 <= d < 0x80 and d % 8 == 0)


def variadic_save_area(cfg: FunctionCFG) -> int | None:
    """[rsp + N] of the fifth argument when the function builds a va_list, else None.

    `va_start` spills every register argument from the first unnamed one up to r9 to its home slot and takes the address
    of the first of them; reads through that pointer then run on into the caller's stack arguments.
    """
    base = cfg.entry_stack_arg_base
    if base < 0 or not cfg.blocks:
        return None
    homes = {base + 8 * i: r for i, r in enumerate(("rcx", "rdx", "r8", "r9"), start=1)}
    spilled: set[int] = set()
    for it in cfg.blocks[0].insns:
        if it["op"] == "mov" and len(it["parts"]) == 2 and homes.get(_rsp_disp(it["parts"][0])) == it["parts"][1].strip().lower():
            spilled.add(_rsp_disp(it["parts"][0]))
    taken = {_rsp_disp(it["parts"][1]) for bb in cfg.blocks for it in bb.insns if it["op"] == "lea" and len(it["parts"]) == 2}
    for d in taken & spilled:
        if all(x in spilled for x in range(d, base + 0x28, 8)):
            return base + 0x28
    return None


def variadic_fixed_args(cfg: FunctionCFG) -> int:
    """Number of named parameters of a function that builds a va_list, else 0."""
    if variadic_save_area(cfg) is None: return 0
    taken = {_rsp_disp(it["parts"][1]) for bb in cfg.blocks for it in bb.insns if it["op"] == "lea" and len(it["parts"]) == 2}
    base = cfg.entry_stack_arg_base
    return next((i - 1 for i in range(2, 5) if base + 8 * i in taken), 0)


def write_variadic(code: str, fixed: int, first: int) -> str:
    """The lifted text of such a function with `...` and va_start. `first` is [rsp + N] of the first unnamed argument.
    Unchanged when the text uses the save area for anything else than the va_list."""
    area = {f"local_{first + 8 * k:x}": f"a{fixed + 1 + k}" for k in range(4 - fixed)}
    out = [ln for ln in code.split("\n") if "std::memcpy(_locals + " not in ln or "_va" not in ln]
    out = [ln for ln in out if not (m := re.match(r"\s*(local_\w+) = (?:to_u64\()?(a\d+)\)?;$", ln)) or area.get(m[1]) != m[2]]
    out = [ln for ln in out if not any(re.match(rf"\s*uint64_t& {n} = \*reinterpret_cast", ln) for n in area)]
    t = "\n".join(out)
    for n in area:      # its reference to the frame, alone or in a list of them
        ref = rf"&{n} = frame_slot<\w+>\(_locals, 0x[0-9a-f]+\)"
        t = re.sub(rf"\n[ \t]*(?:\[\[maybe_unused\]\] )?\w+ {ref};", "", t)
        t = re.sub(rf"{ref},\s*|,\s*{ref}(?=;)", "", t)
    t = t.replace(f"&local_{first:x}", "_va")
    t = re.sub(rf"(\bfn_\w+\((?:[^,()]*,){{{fixed - 1}}}[^,()]*),[^()]*\) \{{", rf"\1, ...) {{\n    va_list _va; va_start(_va, a{fixed});", t, count=1)
    left = [*area, *(f"a{i}" for i in range(fixed + 1, 13))]
    return code if "va_start" not in t or any(re.search(rf"\b{n}\b", t) for n in left) else t


def _cfg_stack_arg_max(cfg: FunctionCFG) -> int:
    mx, base = 0, cfg.entry_stack_arg_base
    if base < 0: return 0
    if variadic_save_area(cfg) is not None: return 12
    for bb in cfg.blocks:
        for it in bb.insns:
            for pt in it["parts"]:
                d = _rsp_disp(pt)
                if d is not None and d >= base + 0x28 and (d - base - 0x28) % 8 == 0:
                    idx = 5 + (d - base - 0x28) // 8
                    if 5 <= idx <= 16: mx = max(mx, idx)
    return mx


def infer_repo_arities(
    cfgs_by_key: dict[tuple[str, str], FunctionCFG],
    unit_syms: dict[str, set[str]], sym_owners: dict[str, list[str]],
) -> dict[tuple[str, str], int]:
    """Fixed-point repo-wide arity inference combining caller upper bounds and callee live-ins."""
    caller_ub: dict[tuple[str, str], int] = {}
    for (u_nm, _sc), cfg in cfgs_by_key.items():
        _ca, _ta, pub = analyze_call_sites(cfg, None, max_entry_args=12)
        for c_sc, ub in pub.items():
            targets = [(u_nm, c_sc)] if c_sc in unit_syms.get(u_nm, set()) else [(ow, c_sc) for ow in sym_owners.get(c_sc, ())]
            for tk in targets:
                caller_ub[tk] = min(caller_ub[tk], ub) if tk in caller_ub else ub
    top = {k: max(12, _cfg_stack_arg_max(c)) for k, c in cfgs_by_key.items()}
    open_ended = {k for k, c in cfgs_by_key.items() if variadic_fixed_args(c)}
    for k, c in cfgs_by_key.items():
        if variadic_save_area(c) is not None: caller_ub[k] = 12   # a call with few arguments says nothing about a variadic function
    arity: dict[tuple[str, str], int] = {k: caller_ub.get(k, top[k]) for k in cfgs_by_key}
    for _ in range(4):
        nxt: dict[tuple[str, str], int] = {}
        for key, cfg in cfgs_by_key.items():
            u_nm = key[0]
            def _callee_fn(sym: str, cur_u: str = u_nm) -> int | None:
                kn = lookup_known_ext_arity(sym)
                if kn is not None: return kn
                sc = dl._sanitize_ident(sym)
                if any(k[1] == sc and k in open_ended for k in ((cur_u, sc), (sym_owners.get(sc, [""])[0], sc))): return None    # what each call passes
                if (cur_u, sc) in arity: return arity[(cur_u, sc)]
                return arity[(sym_owners[sc][0], sc)] if (sc in sym_owners and (sym_owners[sc][0], sc) in arity) else None
            ub = caller_ub.get(key, top[key])
            ca, ta, _ = analyze_call_sites(cfg, _callee_fn, max_entry_args=ub)
            li, _lo, _cr = compute_gpr_liveness(cfg, call_arities=ca, tail_arities=ta)
            used = max(max((ARG_REG_IDX[r] for r in li.get(0, set()) if r in ARG_REG_IDX), default=0), _cfg_stack_arg_max(cfg))
            for bid, t_ar in ta.items():
                if (cfg.blocks[bid].tail_sym or cfg.blocks[bid].tail_reg) and t_ar >= 5: used = max(used, t_ar)
            nxt[key] = min(ub, used)
        if nxt == arity: break
        arity = nxt
    return arity
