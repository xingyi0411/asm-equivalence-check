#!/usr/bin/env python3
"""liveness_xmm.py -- Backward Win64 XMM liveness & ABI usage analysis.
Determines entry-live `xmm0..xmm3`, whether `xmm0` is written for return, and whether
`DetCallCtx` XMM arg/ret marshaling is required. Zero AI / Zero API.
"""
from __future__ import annotations

import re

from .cfg_ir import FunctionCFG, MEM_RE
from .expr_fp import FP_XMM_OPS
from .expr_simd import SIMD_VEC_OPS
from .xmm_abi_infer import TAIL, is_tail, site_sig

_XMM_TOK_RE = re.compile(r"\bxmm(?:[0-9]|1[0-5])\b")
XMM_ARG_REGS = ("xmm0", "xmm1", "xmm2", "xmm3")
XMM_ARG_SET = frozenset(XMM_ARG_REGS)
XMM_VOLATILE = frozenset({"xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5"})
XMM_PARTIAL_MOV_OPS = frozenset({"movlps", "movlpd", "movhps", "movhpd", "movlhps", "movhlps"})
XMM_FULL_MOV_OPS = frozenset({"movups", "movaps", "movupd", "movapd", "movdqu", "movdqa"})
ALL_XMM_MEM_OPS = SIMD_VEC_OPS | FP_XMM_OPS | XMM_PARTIAL_MOV_OPS | XMM_FULL_MOV_OPS | frozenset({"movsd", "movss", "movq", "movd"})
_PURE_OVERWRITE_OPS = XMM_FULL_MOV_OPS | frozenset({
    "movd", "movq",
    "cvtdq2ps", "cvtdq2pd", "cvttps2dq", "cvtps2dq", "cvttpd2dq", "cvtpd2ps", "cvtps2pd",
    "sqrtps", "sqrtpd", "rsqrtps", "rcpps",
    "pshufd", "pshuflw", "pshufhw",
})
_CMP_ONLY_OPS = frozenset({"ucomiss", "comiss", "ucomisd", "comisd"})
_XMM_64_OPS = frozenset({"movsd", "movq", "movlps", "movlpd", "movhps", "movhpd", "cvtps2pd", "cvtdq2pd"})
_XMM_32_OPS = frozenset({"movss", "movd"})


def xmm_mem_width(op: str) -> int:
    if op in XMM_FULL_MOV_OPS or op in SIMD_VEC_OPS:
        return 128
    if op in _XMM_64_OPS or op.endswith("sd") or op.endswith("pd"):
        return 64
    if op in _XMM_32_OPS or op.endswith("ss"):
        return 32
    return 128


def _xmms_in(s: str) -> set[str]:
    return set(_XMM_TOK_RE.findall(s.lower()))


def _block_xmm_use_def(bb, sites=None) -> tuple[set[str], set[str], bool]:
    xuse: set[str] = set()
    xdef: set[str] = set()
    writes_xmm0 = False

    def _use(xs: set[str]) -> None:
        xuse.update(xs - xdef)

    for it in bb.insns:
        op, parts = it["op"], it["parts"]
        if op == "call" and it["target"] in ("__chkstk", "_alloca_probe"):
            continue
        if op == "call":
            sig = site_sig(sites, bb.bid, it["addr"])
            _use(set(sig.takes))
            xdef.update(XMM_VOLATILE)
            writes_xmm0 |= sig.returns
            continue
        if not parts:
            continue
        p0 = parts[0].strip().lower()
        p0_is_xmm = bool(_XMM_TOK_RE.fullmatch(p0))
        if op in ("xorps", "xorpd", "pxor") and len(parts) == 2 and p0_is_xmm and p0 == parts[1].strip().lower():
            xdef.add(p0)
            if p0 == "xmm0":
                writes_xmm0 = True
            continue
        is_mem_scalar_zero = op in ("movss", "movsd") and len(parts) == 2 and bool(MEM_RE.match(parts[1].strip()))
        if (op in _PURE_OVERWRITE_OPS or is_mem_scalar_zero) and p0_is_xmm:
            for p in parts[1:]:
                _use(_xmms_in(p))
            xdef.add(p0)
            if p0 == "xmm0":
                writes_xmm0 = True
            continue
        for p in parts:
            if not (op in _CMP_ONLY_OPS and MEM_RE.match(p.strip())):
                _use(_xmms_in(p))
            elif MEM_RE.match(p.strip()):
                _use(_xmms_in(p))
        if p0_is_xmm and op not in _CMP_ONLY_OPS:
            xdef.add(p0)
            if p0 == "xmm0":
                writes_xmm0 = True
    if is_tail(bb):
        _use(set(site_sig(sites, bb.bid, TAIL).takes))
    return xuse, xdef, writes_xmm0


def xmm_liveness(cfg: FunctionCFG, sites=None, returns: bool = False) -> tuple[dict[int, set[str]], dict[int, set[str]], bool]:
    """Return `(live_in, live_out, any_xmm0_write)`; `returns` makes xmm0 live at every `ret`."""
    use_def, wrote = {}, False
    for bb in cfg.blocks:
        u, d, w0 = _block_xmm_use_def(bb, sites)
        use_def[bb.bid] = (u, d)
        wrote |= w0
    live_in: dict[int, set[str]] = {b.bid: set() for b in cfg.blocks}
    live_out: dict[int, set[str]] = {b.bid: set() for b in cfg.blocks}
    changed = True
    while changed:
        changed = False
        for b in reversed(cfg.blocks):
            lo = set().union(*(live_in[s] for s in b.succs)) if b.succs else ({"xmm0"} if returns and not is_tail(b) else set())
            u, d = use_def[b.bid]
            li = u | (lo - d)
            live_out[b.bid] = lo
            if li != live_in[b.bid]:
                live_in[b.bid] = li
                changed = True
    return live_in, live_out, wrote


def calls_with_live_ret(cfg: FunctionCFG, sites=None, returns: bool = False) -> set[tuple[int, int]]:
    """Call sites `(block, address)` whose xmm0 result may be read afterwards."""
    _li, live_out, _w = xmm_liveness(cfg, sites, returns)
    out: set[tuple[int, int]] = set()
    for bb in cfg.blocks:
        for i, it in enumerate(bb.insns):
            if it["op"] != "call" or it["target"] in ("__chkstk", "_alloca_probe"):
                continue
            rest = _Rest(bb, bb.insns[i + 1:])
            u, d, _ = _block_xmm_use_def(rest, sites)
            if "xmm0" in u or ("xmm0" in live_out[bb.bid] and "xmm0" not in d):
                out.add((bb.bid, it["addr"]))
    return out


class _Rest:
    """The tail end of a basic block, with the block's own terminator."""

    def __init__(self, bb, insns: list[dict]) -> None:
        self.insns = insns
        for k in ("bid", "term_kind", "tail_sym", "tail_raw_sym", "tail_reg", "tail_indirect_global"):
            setattr(self, k, getattr(bb, k))


def _writes_memory(it: dict) -> bool:
    op, parts = it["op"], it["parts"]
    if op in ("call", "rep", "xchg") or op.startswith("stos"):
        return True
    return bool(parts) and bool(MEM_RE.match(parts[0].strip())) and op not in _CMP_ONLY_OPS and op not in ("cmp", "test", "bt", "push", "jmp")


def _loads_crossing_stores(cfg: FunctionCFG) -> set[str]:
    """Registers loaded from memory and read again after a store that may overwrite that memory."""
    out: set[str] = set()
    for bb in cfg.blocks:
        stale: dict[str, bool] = {}
        for it in bb.insns:
            parts = [p.strip().lower() for p in it["parts"]]
            loads = len(parts) == 2 and bool(_XMM_TOK_RE.fullmatch(parts[0])) and it["op"] not in _CMP_ONLY_OPS
            for r in _xmms_in(" ".join(parts[1:] if loads else parts)):
                if stale.get(r):
                    out.add(r)
            if loads:
                src = parts[1] if _XMM_TOK_RE.fullmatch(parts[1]) else ""
                if src in stale:
                    stale[parts[0]] = stale[src]
                elif MEM_RE.match(it["parts"][1].strip()):
                    stale[parts[0]] = False
                else:
                    stale.pop(parts[0], None)
            if _writes_memory(it):
                stale = dict.fromkeys(stale, True)
    return out


def _reads_xmm0(cfg: FunctionCFG) -> bool:
    for bb in cfg.blocks:
        for it in bb.insns:
            parts = [p.strip().lower() for p in it["parts"]]
            if len(parts) == 2 and parts[0] == "xmm0" and (it["op"] in _PURE_OVERWRITE_OPS or it["op"] in ("movss", "movsd", "xorps", "xorpd", "pxor")):
                parts = parts[1:] if parts[1] != "xmm0" else []
            if any("xmm0" in _xmms_in(p) for p in parts):
                return True
    return False


def analyze_xmm_abi(cfg: FunctionCFG, sites=None, own=None) -> tuple[set[str], list[str], bool, bool]:
    """Return `(cross_xmms, entry_live_xmms, xmm_abi_active, writes_xmm0_ret)`.

    `sites` gives the signature at each call site and `own` this function's own; without them every call may use xmm0..3.
    """
    xmm_blocks: dict[str, set[int]] = {}
    has_vec_or_fp = False
    has_call_or_tail = any(
        bb.term_kind == "tail" or (it["op"] == "call" and it["target"] not in ("__chkstk", "_alloca_probe"))
        for bb in cfg.blocks for it in bb.insns
    )
    for bb in cfg.blocks:
        for it in bb.insns:
            op, parts = it["op"], it["parts"]
            is_self_zero = op in ("pxor", "xorps", "xorpd") and len(parts) == 2 and parts[0].strip().lower() == parts[1].strip().lower()
            is_vec_fp = (op in SIMD_VEC_OPS or op in FP_XMM_OPS or op in XMM_PARTIAL_MOV_OPS) and not is_self_zero
            if is_vec_fp:
                has_vec_or_fp = True
            for pt in parts:
                for xm in _XMM_TOK_RE.findall(pt.lower()):
                    xmm_blocks.setdefault(xm, set()).add(bb.bid)

    if not xmm_blocks:
        return set(), [], False, False

    live_in, _lo, any_xmm0_write = xmm_liveness(cfg, sites, returns=False)
    entry_live = sorted(live_in.get(0, set()) & (XMM_ARG_SET if own is None else own.takes))
    # Only activate full Win64 XMM call/ret marshaling when function uses FP/vector ops,
    # reads incoming XMM args, or calls/tail-calls while touching XMM registers.
    # A plain load of xmm0 that nothing reads is the return value.
    returns = own.returns if own is not None else (any_xmm0_write and not _reads_xmm0(cfg))
    is_pure_mem_copy_zero = not has_vec_or_fp and not entry_live and not has_call_or_tail and not returns
    xmm_abi = not is_pure_mem_copy_zero
    if xmm_abi:
        cross = set(xmm_blocks) | set(entry_live)
        if has_call_or_tail:
            cross.add("xmm0")
        writes_xmm0_ret = (own.returns if own is not None else any_xmm0_write) and ("xmm0" in cross)
        if entry_live or writes_xmm0_ret or has_call_or_tail:
            cfg.matched_rules.add("ABI-17_WIN64_XMM_CALL_RET_CTX")
        return cross, entry_live, True, writes_xmm0_ret

    cross = {xm for xm, bs in xmm_blocks.items() if len(bs) > 1} | _loads_crossing_stores(cfg)
    return cross, [], False, False
