#!/usr/bin/env python3
"""cfg_ir.py -- Parse Win64 x86-64 disassembly into basic blocks, dominators,
post-dominators, back-edges, RIP literal decoders, and frame-elided instruction lists.
"""
from __future__ import annotations

import bisect
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import det_lifter as dl  # noqa: E402
from .cfg_dom import compute_dominators, compute_post_dominators, is_dom, strip_win64_frame  # noqa: E402

REAL_RE, MEM_RE, IMM_RE, JCC_OPS = dl.REAL_RE, dl.MEM_RE, dl.IMM_RE, dl.JCC_OPS


@dataclass
class BasicBlock:
    bid: int
    start_addr: int
    insns: list[dict] = field(default_factory=list)
    succs: list[int] = field(default_factory=list)
    preds: list[int] = field(default_factory=list)
    term_kind: str = "fall"
    cond_op: str = ""
    true_bid: int | None = None
    false_bid: int | None = None
    switch_idx_reg: str = ""
    switch_targets: list[int] = field(default_factory=list)
    switch_dispatch_len: int = 0
    tail_sym: str = ""
    tail_raw_sym: str = ""
    tail_indirect_global: bool = False
    tail_reg: str = ""


@dataclass
class FunctionCFG:
    rva: str
    fn_name: str
    blocks: list[BasicBlock]
    addr_to_bid: dict[int, int]
    idom: dict[int, int]
    ipdom: dict[int, int]
    back_edges: list[tuple[int, int]]
    frame_size: int
    saved_regs: list[str]
    elided_prologue: bool
    data_syms: dict[str, bytes]
    jump_tables: dict[int, tuple[int, int, str, list[int]]]
    all_insns_count: int
    rbp_offset: int | None = None
    entry_stack_arg_base: int = -1
    obj_path: Path | None = None
    matched_rules: set[str] = field(default_factory=set)
    values: object = None  # value_width.Values: what the function returns and which parameters are 32 bits wide


def decode_real_literal(sym: str) -> str | None:
    m = REAL_RE.match(sym)
    if not m:
        return None
    hx = m.group(1)
    is_f32 = len(hx) == 8
    v = struct.unpack(">f" if is_f32 else ">d", bytes.fromhex(hx))[0]
    if v != v:
        return f"std::numeric_limits<{'float' if is_f32 else 'double'}>::quiet_NaN()"
    if v == float("inf") or v == float("-inf"):
        pfx = "-" if v < 0 else ""
        return f"{pfx}std::numeric_limits<{'float' if is_f32 else 'double'}>::infinity()"
    s = repr(float(struct.unpack("<f", struct.pack("<f", v))[0]) if is_f32 else v)
    if "e" not in s and "E" not in s and "." not in s:
        s += ".0"
    return f"{s}f" if is_f32 else s


def decode_cstr_symbol(sym: str, data_syms: dict[str, bytes]) -> str | None:
    raw = data_syms.get(sym)
    if not raw or not sym.startswith(("??_C@_0", "??_C@_1")):
        return None
    wide = sym.startswith("??_C@_1")
    if wide:   # UTF-16; a string with anything outside ASCII is left as data
        raw = bytes(u if (u := int.from_bytes(raw[i:i + 2], "little")) < 0x80 else 0xff for i in range(0, len(raw) - 1, 2))
    nul = raw.find(b"\x00")
    if nul < 0:   # the end is not in this symbol, so the text would be cut off
        return None
    bs = raw[:nul]
    if any((b < 0x20 and b not in (9, 10, 13)) or b > 0x7E for b in bs):
        return None
    esc = bs.decode("ascii").replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return f'{"L" if wide else ""}"{esc}"'


_VOLATILE = frozenset({"r_rax", "r_rcx", "r_rdx", "r_r8", "r_r9", "r_r10", "r_r11"})
_KEEPS_REGS = frozenset({"cmp", "test", "bt", "push", "nop", "ret", "jmp"}) | JCC_OPS
_ONE_DEST = frozenset({"mov", "movzx", "movsx", "movsxd", "movabs", "lea", "add", "sub", "and", "or", "xor", "shl", "sal", "shr", "sar", "rol", "ror",
                       "inc", "dec", "neg", "not", "bswap", "adc", "sbb", "pop"}) | dl.SETCC_OPS | dl.CMOV_OPS


def _import_regs_after(insns: list[dict[str, Any]], regs: dict[str, str], link: bool) -> dict[str, str]:
    """Track which registers hold an imported function's address; with `link`, name the target of calls through them."""
    regs = dict(regs)
    for it in insns:
        op, parts = it["op"], [p.strip().lower() for p in it["parts"]]
        src = dl.REG_MAP.get(parts[-1]) if parts else None
        if op == "call":
            if link and src and src[0] in regs and not it["target"]:
                it["target"] = regs[src[0]]
            regs = {r: s for r, s in regs.items() if r not in _VOLATILE}
        elif op in _KEEPS_REGS or op.startswith("j"):
            continue
        elif op in _ONE_DEST or op.startswith(("mov", "p", "u", "c", "s", "a", "x", "m")) and "xmm" in " ".join(parts):
            dst = dl.REG_MAP.get(parts[0]) if parts else None
            if not dst:
                continue
            held = None
            if op == "mov" and dst[1] == 64 and len(parts) == 2:
                held = it["target"] if (it["target"] or "").startswith("__imp_") and "rip" in parts[1] else (regs.get(src[0]) if src and src[1] == 64 else None)
            regs.pop(dst[0], None)
            if held:
                regs[dst[0]] = held
        else:   # xchg, mul, div, cdq, rep movs, ...: anything may have changed
            regs = {}
    return regs


def link_import_register_calls(blocks: list[BasicBlock]) -> None:
    """Resolve `mov rsi, [__imp_f]` ... `call rsi` when every path to the call loads the same import."""
    out: dict[int, dict[str, str]] = {}

    def _entry(bb: BasicBlock) -> dict[str, str]:
        known = [out[p] for p in bb.preds if p in out]
        if bb.bid == 0 or not known:
            return {}
        return {r: s for r, s in known[0].items() if all(k.get(r) == s for k in known[1:])}
    changed = True
    while changed:   # the sets only shrink once every block was visited, so this ends
        changed = False
        for bb in blocks:
            if (new := _import_regs_after(bb.insns, _entry(bb), False)) != out.get(bb.bid):
                out[bb.bid], changed = new, True
    for bb in blocks:
        _import_regs_after(bb.insns, _entry(bb), True)


def build_cfg(rva: str, fn_name: str, disasm: str, *, obj_path: Path | None = None) -> FunctionCFG:
    raw_insns = dl._parse_insns(disasm)
    valid_addrs = {it["addr"] for it in raw_insns}
    jts_raw = dl._extract_coff_jump_tables(obj_path, raw_insns, valid_addrs)
    data_syms = dl._coff_load_data_symbols(obj_path)
    insns, saved, frame_sz, elided, rbp_off, arg_base, addr_remap = strip_win64_frame(raw_insns)

    # Account for Win64 dynamic stack probe `mov eax, IMM; call __chkstk; sub rsp, rax`.
    for idx_i, it in enumerate(insns):
        if it["op"] == "call" and it["target"] == "__chkstk" and idx_i > 0:
            prev = insns[idx_i - 1]
            if prev["op"] == "mov" and len(prev["parts"]) == 2 and prev["parts"][0].strip().lower() in ("eax", "rax"):
                raw_imm = prev["parts"][1].strip().lower()
                if IMM_RE.match(raw_imm):
                    chk_v = int(raw_imm, 16) if "0x" in raw_imm else int(raw_imm)
                    if 0 < chk_v <= 0x100000:
                        frame_sz = max(frame_sz, chk_v)
                        arg_base += chk_v
                        break

    surv_addrs = [it["addr"] for it in insns]
    surv_set = set(surv_addrs)

    def _remap(addr: int) -> int:
        a = addr_remap.get(addr, addr)
        if a not in surv_set and surv_addrs and surv_addrs[0] <= a <= surv_addrs[-1]:
            pos = bisect.bisect_left(surv_addrs, a)
            if pos < len(surv_addrs):
                return surv_addrs[pos]
        return a

    jt_by_ja = {v[1]: v for v in jts_raw.values()}
    jt_map = {idx: jt_by_ja[it["addr"]] for idx, it in enumerate(insns) if it["addr"] in jt_by_ja}
    addr_to_idx = {it["addr"]: idx for idx, it in enumerate(insns)}
    leaders: set[int] = {0} if insns else set()
    for idx, it in enumerate(insns):
        op, parts, tgt = it["op"], it["parts"], it["target"]
        if idx in jt_map:
            leaders.update(addr_to_idx[_remap(ta)] for ta in jt_map[idx][3] if _remap(ta) in addr_to_idx)
            if idx + 1 < len(insns):
                leaders.add(idx + 1)
        elif (op in JCC_OPS or op == "jmp") and parts and IMM_RE.match(parts[0]):
            if not tgt:
                ta = _remap(int(parts[0], 16))
                if ta in addr_to_idx:
                    leaders.add(addr_to_idx[ta])
            if idx + 1 < len(insns):
                leaders.add(idx + 1)
        elif op in ("ret", "jmp") and idx + 1 < len(insns):
            leaders.add(idx + 1)

    s_leaders = sorted(leaders)
    blocks: list[BasicBlock] = []
    addr_to_bid: dict[int, int] = {}
    for bid, st in enumerate(s_leaders):
        en = s_leaders[bid + 1] if bid + 1 < len(s_leaders) else len(insns)
        bb = BasicBlock(bid=bid, start_addr=insns[st]["addr"], insns=insns[st:en])
        blocks.append(bb)
        for it in bb.insns:
            addr_to_bid[it["addr"]] = bid

    for bid, bb in enumerate(blocks):
        last = bb.insns[-1]
        li = addr_to_idx.get(last["addr"], -1)
        if li in jt_map:
            step, _ja, idx_reg, tgt_addrs = jt_map[li]
            bb.term_kind, bb.switch_idx_reg = "switch", idx_reg
            bb.switch_targets = [addr_to_bid[_remap(t)] for t in tgt_addrs if _remap(t) in addr_to_bid]
            bb.switch_dispatch_len = min(step, len(bb.insns))
            bb.succs = list(dict.fromkeys(bb.switch_targets))
            continue
        op, parts, tgt = last["op"], last["parts"], last["target"]
        if op == "ret":
            bb.term_kind = "ret"
        elif op == "jmp" and parts and IMM_RE.match(parts[0]):
            if tgt:
                bb.term_kind, bb.tail_sym, bb.tail_raw_sym = "tail", dl._sanitize_ident(tgt), tgt
            else:
                ta = _remap(int(parts[0], 16))
                if ta in addr_to_bid:
                    bb.term_kind, bb.true_bid = "jmp", addr_to_bid[ta]
                    bb.succs = [bb.true_bid]
                else:
                    bb.term_kind = "tail"
        elif op == "jmp" and tgt:
            bb.term_kind, bb.tail_raw_sym = "tail", tgt
            bb.tail_sym = dl._sanitize_ident(tgt)
            bb.tail_indirect_global = not tgt.startswith("__imp_")
        elif op == "jmp" and not tgt and len(parts) == 1 and (parts[0].strip().lower() in dl.REG_MAP or MEM_RE.match(parts[0].strip())):
            bb.term_kind, bb.tail_reg = "tail", parts[0].strip()
        elif op in JCC_OPS and parts and IMM_RE.match(parts[0]):
            bb.term_kind, bb.cond_op = "jcc", op
            if tgt:
                bb.tail_sym = dl._sanitize_ident(tgt)
                if bid + 1 < len(blocks):
                    bb.false_bid, bb.succs = bid + 1, [bid + 1]
            else:
                ta = _remap(int(parts[0], 16))
                bb.true_bid = addr_to_bid.get(ta)
                bb.false_bid = bid + 1 if bid + 1 < len(blocks) else None
                bb.succs = [x for x in (bb.true_bid, bb.false_bid) if x is not None]
        elif bid + 1 < len(blocks):
            bb.term_kind, bb.succs = "fall", [bid + 1]

    for b in blocks:
        for s in b.succs:
            if b.bid not in blocks[s].preds:
                blocks[s].preds.append(b.bid)
    # 2-pass cloning of tiny `ret` epilogue blocks (1 insn `ret`, or 2 insns `mov/xor rax,...; ret`)
    # onto jmp/fall predecessors so chained exits (e.g. `mov ecx,-1 -> mov eax,ecx; ret`) become direct returns.
    for _ in range(2):
        tiny_rets = {
            b.bid: b for b in blocks
            if b.term_kind == "ret" and (
                len(b.insns) == 1
                or (len(b.insns) == 2 and b.insns[0]["op"] in ("mov", "xor") and b.insns[0]["parts"]
                    and b.insns[0]["parts"][0].strip().lower() in ("rax", "eax", "ax", "al"))
            )
        }
        changed = False
        for b in blocks:
            if b.bid in tiny_rets or b.term_kind not in ("jmp", "fall") or len(b.succs) != 1:
                continue
            r = tiny_rets.get(b.succs[0])
            if r is not None:
                b.insns.extend(dict(it) for it in r.insns)
                b.term_kind = "ret"
                b.succs = []
                b.true_bid = None
                if b.bid in r.preds:
                    r.preds.remove(b.bid)
                changed = True
        if not changed:
            break
    link_import_register_calls(blocks)
    idom = compute_dominators(blocks)
    ipdom = compute_post_dominators(blocks)
    back_edges = [(b.bid, s) for b in blocks for s in b.succs if is_dom(idom, s, b.bid)]
    matched = ({"ABI-01_PROLOGUE_EPILOGUE_ELIDE"} if elided else set()) | ({"CFG-05_SWITCH_JUMP_TABLE"} if jt_map else set())
    return FunctionCFG(
        rva, fn_name, blocks, addr_to_bid, idom, ipdom, back_edges, frame_sz, saved, elided,
        data_syms, jt_map, len(raw_insns), rbp_offset=rbp_off, entry_stack_arg_base=arg_base,
        obj_path=obj_path, matched_rules=matched,
    )
