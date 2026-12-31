#!/usr/bin/env python3
"""liveness.py -- Backward GPR liveness analysis over FunctionCFG blocks.

Computes exact conservative (live_in, live_out) sets over canonical 64-bit GPRs
so readable_lift declares `uint64_t v_<reg>` locals ONLY for registers live across
block boundaries (single-block functions stay pure expression-inlined).
"""
from __future__ import annotations

import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import det_lifter as dl  # noqa: E402
from .cfg_ir import BasicBlock, FunctionCFG, MEM_RE  # noqa: E402

REG_MAP = dl.REG_MAP
ALL_GPRS = frozenset({
    "r_rax", "r_rbx", "r_rcx", "r_rdx", "r_rsi", "r_rdi", "r_rbp",
    "r_r8", "r_r9", "r_r10", "r_r11", "r_r12", "r_r13", "r_r14", "r_r15",
})
CALL_CLOBBERS = frozenset({"r_rax", "r_rcx", "r_rdx", "r_r8", "r_r9", "r_r10", "r_r11"})
CALL_ARG_REGS = frozenset({"r_rcx", "r_rdx", "r_r8", "r_r9"})
MEM_REG_RE = dl.re.compile(r"\b([a-z][a-z0-9]{1,3})\b", dl.re.I)


def _regs_in_operand(op_s: str) -> set[str]:
    sl = op_s.strip().lower()
    if sl in REG_MAP:
        cn = REG_MAP[sl][0]
        return {cn} if cn in ALL_GPRS else set()
    mm = MEM_RE.match(op_s.strip())
    if mm:
        out: set[str] = set()
        for tok in MEM_REG_RE.findall(mm.group(3).lower()):
            if tok in REG_MAP and REG_MAP[tok][0] in ALL_GPRS:
                out.add(REG_MAP[tok][0])
        return out
    return set()


class _OneInsn:
    """A block holding one instruction, for `_block_use_def`."""
    bid, term_kind, switch_idx_reg, tail_sym, tail_reg = -1, "", "", "", ""

    def __init__(self, it: dict) -> None:
        self.insns = [it]


ARG_GPRS = ("r_rcx", "r_rdx", "r_r8", "r_r9")


def insn_gpr_reads(it: dict) -> set[str]:
    """Registers whose value the instruction really needs, call arguments and stack-alignment pushes excluded."""
    op, parts = it["op"], [p.strip().lower() for p in it["parts"]]
    if op == "call":
        return _regs_in_operand(parts[0]) if parts and not it["target"] else set()
    if op == "push" or (op == "sbb" and len(parts) == 2 and parts[0] == parts[1]) or (op == "or" and parts[-1] in ("-1", "-0x1")):
        return set()
    if op in ("mov", "movzx", "movsx", "movsxd", "movabs") and len(parts) == 2 and parts[0] in REG_MAP:
        return _regs_in_operand(parts[1])  # a partial register write does not need the old value
    return _block_use_def(_OneInsn(it), {(-1, it["addr"]): 0}, {-1: 0})[0]


def _block_use_def(
    bb: BasicBlock,
    call_arities: dict[tuple[int, int], int] | None = None,
    tail_arities: dict[int, int] | None = None,
    returns: bool = True,
) -> tuple[set[str], set[str]]:
    """Compute upward-exposed uses and killed defs for one basic block."""
    use: set[str] = set()
    defn: set[str] = set()

    def _add_use(rs: set[str]) -> None:
        use.update(rs - defn)

    for it in bb.insns:
        op, parts = it["op"], it["parts"]
        if op == "call" and it["target"] in ("__chkstk", "_alloca_probe"):
            continue  # stack-probe helper: preserves rcx/rdx/r8/r9/rax and stack args
        if op == "call":
            n_a = call_arities.get((bb.bid, it["addr"]), 4) if call_arities is not None else 4
            _add_use(set(("r_rcx", "r_rdx", "r_r8", "r_r9")[:min(4, max(0, n_a))]))
            if parts and not it["target"]:
                _add_use(_regs_in_operand(parts[0]))
            defn.update(CALL_CLOBBERS)
            continue
        if op == "ret":
            if returns: _add_use({"r_rax"})
            continue
        if op == "xor" and len(parts) == 2 and parts[0].strip().lower() == parts[1].strip().lower():
            ri = REG_MAP.get(parts[0].strip().lower())
            if ri and ri[0] in ALL_GPRS and ri[1] >= 32:
                defn.add(ri[0])
                continue
        if op in ("mov", "movzx", "movsx", "movsxd", "movabs", "lea") and len(parts) == 2:
            _add_use(_regs_in_operand(parts[1]))
            d_s = parts[0].strip().lower()
            ri = REG_MAP.get(d_s)
            if ri and ri[0] in ALL_GPRS and ri[1] >= 32:
                defn.add(ri[0])
            else:
                _add_use(_regs_in_operand(parts[0]))
            continue
        if op in ("cmp", "test") and len(parts) == 2:
            _add_use(_regs_in_operand(parts[0]) | _regs_in_operand(parts[1]))
            continue
        if op in ("add", "sub", "and", "or", "xor", "shl", "sal", "shr", "sar", "rol", "ror", "shld", "shrd", "adc", "sbb", "imul", "inc", "dec", "neg", "not", "bswap", "bts", "btr", "btc"):
            for p in parts:
                if "," in p:
                    for sp in p.split(","):
                        _add_use(_regs_in_operand(sp))
                else:
                    _add_use(_regs_in_operand(p))
            if op in ("mul", "imul") and len(parts) == 1:
                _add_use({"r_rax"}); defn.update({"r_rax", "r_rdx"}); continue
            if parts:
                ri = REG_MAP.get(parts[0].strip().lower())
                if ri and ri[0] in ALL_GPRS and ri[1] >= 32 and op not in ("bts", "btr", "btc"):
                    defn.add(ri[0])
            continue
        if op in ("mul", "div", "idiv"):
            for p in parts: _add_use(_regs_in_operand(p))
            _add_use({"r_rax", "r_rdx"} if op != "mul" else {"r_rax"})
            defn.update({"r_rax", "r_rdx"}); continue
        if op == "xchg" and len(parts) == 2:
            _add_use(_regs_in_operand(parts[0]) | _regs_in_operand(parts[1])); continue
        if op in ("bsf", "bsr", "tzcnt", "lzcnt", "popcnt") and len(parts) == 2:
            _add_use(_regs_in_operand(parts[1]))
            ri = REG_MAP.get(parts[0].strip().lower())
            if ri and ri[0] in ALL_GPRS and ri[1] >= 32: defn.add(ri[0])
            continue
        if op in ("cdqe", "cwde"):
            _add_use({"r_rax"}); defn.add("r_rax"); continue
        if op in ("cdq", "cqo"):
            _add_use({"r_rax"}); defn.add("r_rdx"); continue
        if op in ("movd", "movq", "cvttss2si", "cvttsd2si", "cvtss2si", "cvtsd2si", "movmskps", "movmskpd", "pmovmskb", "pextrw") and parts:
            for p in parts[1:]:
                _add_use(_regs_in_operand(p))
            ri = REG_MAP.get(parts[0].strip().lower())
            if ri and ri[0] in ALL_GPRS and ri[1] >= 32:
                defn.add(ri[0])
            else:
                _add_use(_regs_in_operand(parts[0]))
            continue
        if op in dl.SETCC_OPS and len(parts) == 1:
            ri = REG_MAP.get(parts[0].strip().lower())
            if ri and ri[0] in ALL_GPRS and ri[1] >= 32:
                defn.add(ri[0])
            continue
        if op in dl.CMOV_OPS and len(parts) == 2:
            _add_use(_regs_in_operand(parts[0]) | _regs_in_operand(parts[1]))
            continue
        for p in parts:
            _add_use(_regs_in_operand(p))

    if bb.term_kind == "switch" and bb.switch_idx_reg in REG_MAP:
        cn = REG_MAP[bb.switch_idx_reg][0]
        if cn in ALL_GPRS:
            _add_use({cn})
    if bb.tail_sym or bb.tail_reg:
        n_t = tail_arities.get(bb.bid, 4) if tail_arities is not None else 4
        _add_use(set(("r_rcx", "r_rdx", "r_r8", "r_r9")[:min(4, max(0, n_t))]))
        if bb.tail_reg:
            _add_use(_regs_in_operand(bb.tail_reg))
    return use, defn


def compute_gpr_liveness(
    cfg: FunctionCFG,
    *,
    call_arities: dict[tuple[int, int], int] | None = None,
    tail_arities: dict[int, int] | None = None,
    returns: bool = True,
) -> tuple[dict[int, set[str]], dict[int, set[str]], set[str]]:
    """Return (live_in, live_out, cross_block_regs)."""
    blocks = cfg.blocks
    n = len(blocks)
    if n == 0:
        return {}, {}, set()
    use_def = {b.bid: _block_use_def(b, call_arities, tail_arities, returns) for b in blocks}
    live_in: dict[int, set[str]] = {b.bid: set() for b in blocks}
    live_out: dict[int, set[str]] = {b.bid: set() for b in blocks}

    changed = True
    while changed:
        changed = False
        for b in reversed(blocks):
            lo: set[str] = set()
            for s in b.succs:
                lo.update(live_in[s])
            if b.term_kind == "ret" and returns:
                lo.add("r_rax")
            u, d = use_def[b.bid]
            li = u | (lo - d)
            if lo != live_out[b.bid] or li != live_in[b.bid]:
                live_out[b.bid] = lo
                live_in[b.bid] = li
                changed = True

    cross: set[str] = set()
    for b in blocks:
        if b.bid > 0 and not b.preds:
            continue
        if b.bid > 0:
            cross.update(live_in[b.bid])
        cross.update(use_def[b.bid][1] & live_out[b.bid])
    if cfg.back_edges:
        cross.update(live_in[0])
    return live_in, live_out, cross
