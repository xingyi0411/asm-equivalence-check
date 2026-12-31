#!/usr/bin/env python3
"""xmm_abi_infer.py -- Which functions and call sites pass or return values in XMM registers (repo-wide).

Win64 passes argument slot N (0..3) in either a general register or xmmN, never both (except varargs, which copy
the value with movq), and returns either rax or xmm0. That gives firm evidence in optimized code:
  - A register written and then read by nothing but the call was written for the call, so that slot is an integer.
  - rax written and unread at a `ret`, or read by a caller after the call, means an integer return.
  - An argument register read before it is written is an integer parameter.
  - If a function has direct callers, one of them must provide every XMM parameter.
  - Data that was also stored with a 16-byte move is left over from a copy or a memory clear. It is a result only if a
    caller reads it.
  - An argument register that a function never touches is passed on to an unknown function only if the function itself
    reads it as a parameter or a caller writes it.
Without evidence the answer stays "may use XMM", so a kept line may still be unnecessary. Zero AI.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .call_arity import KNOWN_EXT_ARITY, dl
from .cfg_ir import FunctionCFG
from .liveness import ARG_GPRS, insn_gpr_reads

ARGS = ("xmm0", "xmm1", "xmm2", "xmm3")
PROBES = ("__chkstk", "_alloca_probe")
TAIL = -1  # address key of a block's tail call


@dataclass(frozen=True)
class XmmSig:
    takes: frozenset[str]
    returns: bool


UNKNOWN = XmmSig(frozenset(ARGS), True)
NONE = XmmSig(frozenset(), False)
_F1 = XmmSig(frozenset({"xmm0"}), True)
_F2 = XmmSig(frozenset({"xmm0", "xmm1"}), True)
# CRT math functions; every other name in KNOWN_EXT_ARITY has an integer/pointer-only prototype.
_MATH = {**dict.fromkeys(("acosf", "asinf", "atanf", "cosf", "sinf", "tanf", "sqrtf", "floorf", "ceilf", "expf", "logf", "fabsf", "modff"), _F1),
         **dict.fromkeys(("atan2f", "fmodf", "powf", "copysignf"), _F2)}
Sites = dict  # (block id, call address or TAIL) -> XmmSig


def known_ext_xmm(sym: str) -> XmmSig | None:
    s = dl._sanitize_ident(sym[6:] if sym.startswith("__imp_") else sym)
    return _MATH.get(s) or (NONE if s in KNOWN_EXT_ARITY else None)


def site_sig(sites: Sites | None, bid: int, addr: int) -> XmmSig:
    return UNKNOWN if sites is None else sites.get((bid, addr), UNKNOWN)


def is_call(it: dict) -> bool:
    return it["op"] == "call" and it["target"] not in PROBES


def call_target(it: dict) -> str:
    """Direct callee name of a call instruction, or `""` when it goes through a register or memory."""
    tgt = it["target"] or ""
    if not tgt or not it["parts"]:
        return ""
    return tgt if (tgt.startswith("__imp_") or "[" not in it["parts"][0]) else ""


def tail_target(bb) -> str:
    return "" if (bb.tail_reg or bb.tail_indirect_global) else (bb.tail_raw_sym or bb.tail_sym or "")


def is_tail(bb) -> bool:
    return bb.term_kind == "tail" or bool(bb.tail_sym) or bool(bb.tail_reg)


# ---------------------------------------------------------------- facts that need one function only

_MOVES = frozenset({"mov", "movzx", "movsx", "movsxd", "movabs", "lea"}) | dl.SETCC_OPS | dl.CMOV_OPS
_ALU = frozenset({"add", "sub", "and", "or", "xor", "shl", "sal", "shr", "sar", "rol", "ror", "imul", "inc", "dec", "neg", "not", "adc", "sbb", "shld", "shrd"})
_FLAG_READERS = dl.JCC_OPS | dl.SETCC_OPS | dl.CMOV_OPS | {"adc", "sbb"}
_FLAG_WRITERS = _ALU - {"not"} | {"cmp", "test", "bt", "bts", "btr", "btc", "call", "ret"}
# Ops whose register reads are all visible in their operands. Anything else may read any register.
_PLAIN = _MOVES | _ALU | _FLAG_WRITERS | dl.JCC_OPS | {"push", "pop", "jmp", "bswap", "bsf", "bsr", "tzcnt", "lzcnt", "popcnt", "cdqe", "cwde", "cdq", "cqo", "xchg", "pause"}


_XMM_LOADS = frozenset({"movss", "movsd", "movd", "movq", "movups", "movaps", "movupd", "movapd", "movdqu", "movdqa", "cvtdq2ps", "cvtps2pd", "cvtpd2ps", "pshufd"})
_WHOLE_MOVES = frozenset({"movups", "movaps", "movupd", "movapd", "movdqu", "movdqa"})


def _flags_read_after(insns: list[dict], i: int) -> bool:
    for it in insns[i + 1:]:
        if it["op"] in _FLAG_READERS:
            return True
        if it["op"] in _FLAG_WRITERS:
            return False
    return True


def _is_xmm(s: str) -> bool:
    return s.strip().lower().startswith("xmm")


@dataclass
class _State:
    """What is known just before an instruction. `ints`: written, unread registers (on all paths)."""
    ints: frozenset[str] = frozenset()
    xw: frozenset[str] = frozenset()      # XMM args written since the last call (on some path)
    entry: bool = True                    # some path from the function entry has made no call yet
    after: frozenset = frozenset()        # calls whose xmm0 result may still be in xmm0
    ret0: bool = False                    # xmm0 may hold a value written for the return (on some path)
    copied: bool = False                  # xmm0 may hold data that was also stored, so it is a return value only if a caller reads it
    raw0: bool = True                     # on some path xmm0 still is what the caller left in it


@dataclass
class _Site:
    target: str
    ints: frozenset[str]                  # argument slots proven to be integers, as xmm names
    xw: frozenset[str]
    entry: bool
    after: frozenset
    rax_read: bool = False


@dataclass
class _Facts:
    sites: dict[tuple[int, int], _Site] = field(default_factory=dict)
    rets: list[tuple[bool, bool, bool, frozenset]] = field(default_factory=list)  # (rax set for return, xmm0 written, xmm0 copied, calls)
    xmm0_read: set[tuple[int, int]] = field(default_factory=set)  # calls whose xmm0 is read afterwards
    int_params: frozenset[str] = frozenset()
    raw0: bool = False                    # some return leaves xmm0 as it was at the entry


def _merge(xs: list[_State]) -> _State:
    return _State(frozenset.intersection(*(x.ints for x in xs)), frozenset().union(*(x.xw for x in xs)),
                  any(x.entry for x in xs), frozenset().union(*(x.after for x in xs)), any(x.ret0 for x in xs), any(x.copied for x in xs), any(x.raw0 for x in xs))


_SLOT = dict(zip(ARG_GPRS, ARGS))


def _slots(ints: frozenset[str]) -> frozenset[str]:
    return frozenset(_SLOT[r] for r in ints if r in _SLOT)


@dataclass(frozen=True)
class _Op:
    """One decoded instruction."""
    kind: str                             # call, any (may touch every register) or op
    addr: int
    target: str = ""
    reads: frozenset[str] = frozenset()
    kills: frozenset[str] = frozenset()   # registers written
    passes: str = ""                      # register written as a plain value, not as a by-product of setting flags
    xmm: str = ""                         # XMM argument register written
    data: str = ""                        # XMM argument register filled with 16 bytes from memory, which is never an argument
    reads0: bool = False                  # reads xmm0
    copies0: bool = False                 # stores xmm0 with a whole-register move: it carried data, not a result
    copies: str = ""                      # XMM argument register stored with a whole-register move: it carried data, not an argument


def _decode(bb) -> list[_Op]:
    out: list[_Op] = []
    for i, it in enumerate(bb.insns):
        op, parts = it["op"], it["parts"]
        if op == "ret" or (op == "call" and not is_call(it)):
            continue
        reads = frozenset(insn_gpr_reads(it))
        if op == "call":
            out.append(_Op("call", it["addr"], call_target(it), reads))
            continue
        if op not in _PLAIN and not any("xmm" in p.lower() for p in parts):
            out.append(_Op("any", it["addr"]))
            continue
        d = parts[0].strip().lower() if parts else ""
        xmm = d if d in ARGS and op not in ("ucomiss", "comiss", "ucomisd", "comisd", "ptest") else ""
        reg = (dl.REG_MAP.get(d) or ("",))[0] if op not in ("cmp", "test", "bt", "push") else ""
        kills = {reg} if reg else set()
        if op == "xchg":
            kills |= {(dl.REG_MAP.get(p.strip().lower()) or ("",))[0] for p in parts} - {""}
        if op in ("cdq", "cqo"):
            kills.add("r_rdx")
        elif op in ("cdqe", "cwde"):
            kills.add("r_rax")
        value = bool(reg) and (op in _MOVES or (op in _ALU and not _flags_read_after(bb.insns, i)))
        srcs = parts if xmm != "xmm0" or op not in _XMM_LOADS else parts[1:]
        reads0 = any(re.search(r"\bxmm0\b", p.lower()) for p in srcs) and not (op in ("xorps", "pxor", "xorpd") and len(set(parts)) == 1)
        stored = parts[1].strip().lower() if op in _WHOLE_MOVES and len(parts) == 2 and "[" in parts[0] else ""
        copies0 = stored == "xmm0"
        out.append(_Op("op", it["addr"], "", reads, frozenset(kills), reg if value else "", xmm, xmm if op in _WHOLE_MOVES and "[" in parts[1] else "", reads0, copies0, stored if stored in ARGS else ""))
    return out


def _forward(bb, ops: list[_Op], s: _State, facts: _Facts | None) -> _State:
    """Run one block. With `facts`, also record its call sites and returns."""
    ints, xw, entry, after, ret0, copied, raw0 = set(s.ints), set(s.xw), s.entry, s.after, s.ret0, s.copied, s.raw0
    for o in ops:
        if o.kind == "call":
            ints -= o.reads
            k = (bb.bid, o.addr)
            if facts is not None:
                facts.sites[k] = _Site(o.target, _slots(frozenset(ints)), frozenset(xw), entry, after)
            ints, xw, entry, after, ret0, copied, raw0 = set(), set(), False, frozenset({k}), False, False, False
        elif o.kind == "any":
            ints.clear()
        else:
            ints -= o.reads | o.kills
            if o.passes:
                ints.add(o.passes)
            if o.reads0 and facts is not None:
                facts.xmm0_read |= after
            if o.xmm:
                (xw.discard if o.data else xw.add)(o.xmm)
                if o.xmm == "xmm0":
                    after, ret0, copied, raw0 = frozenset(), True, False, False
            xw.discard(o.copies)
            if o.copies0 and ret0:
                ret0, copied = False, True
    if facts is not None:
        if is_tail(bb):
            ints -= {(dl.REG_MAP.get((bb.tail_reg or "").lower()) or ("",))[0]}
            facts.sites[(bb.bid, TAIL)] = _Site(tail_target(bb), _slots(frozenset(ints)), frozenset(xw), entry, after)
        elif not bb.succs:
            facts.rets.append(("r_rax" in ints, ret0, copied, after))
            facts.raw0 |= raw0
    return _State(frozenset(ints), frozenset(xw), entry, after, ret0, copied, raw0)


_VOLATILE = frozenset({"r_rax", "r_rcx", "r_rdx", "r_r8", "r_r9", "r_r10", "r_r11"})


def _backward(bb, ops: list[_Op], live: set[str], facts: _Facts | None) -> set[str]:
    cur = set(live)
    if bb.tail_reg:
        cur = {(dl.REG_MAP.get(bb.tail_reg.lower()) or ("",))[0]}
    for o in reversed(ops):
        if o.kind == "call":
            if facts is not None and (bb.bid, o.addr) in facts.sites:
                facts.sites[(bb.bid, o.addr)].rax_read = "r_rax" in cur
            cur = (cur - _VOLATILE) | o.reads
        elif o.kind == "any":
            cur.clear()  # may write anything: later reads prove nothing about earlier values
        else:
            cur = (cur - o.kills) | o.reads
    return cur


def _scan(cfg: FunctionCFG) -> _Facts:
    blocks = {b.bid: b for b in cfg.blocks}
    ops = {b.bid: _decode(b) for b in cfg.blocks}

    def state_in(bb) -> _State | None:
        ps = [out[p] for p in bb.preds if p in out] + ([_State()] if bb.bid == 0 else [])
        return _merge(ps) if ps else None
    out: dict[int, _State] = {}
    work = [0]
    while work:
        bb = blocks[work.pop(work.index(min(work)))]  # address order visits most blocks after their predecessors
        s = state_in(bb)
        if s is None:
            continue
        n = _forward(bb, ops[bb.bid], s, None)
        if out.get(bb.bid) != n:
            out[bb.bid] = n
            work += [x for x in bb.succs if x not in work]
    facts = _Facts()
    for bb in cfg.blocks:
        s = state_in(bb)
        if s is not None:
            _forward(bb, ops[bb.bid], s, facts)

    # Backward: registers some later instruction (not a call or ret) reads before they are written.
    live: dict[int, set[str]] = {b: set() for b in blocks}
    work = [b.bid for b in reversed(cfg.blocks)]
    while work:
        bb = blocks[work.pop(work.index(max(work)))]
        n = _backward(bb, ops[bb.bid], set().union(*(live[s] for s in bb.succs)), None)
        if n != live[bb.bid]:
            live[bb.bid] = n
            work += [x for x in bb.preds if x not in work]
    for bb in cfg.blocks:
        _backward(bb, ops[bb.bid], set().union(*(live[s] for s in bb.succs)), facts)
    facts.int_params = _slots(frozenset(live.get(0, set())))
    return facts


# ---------------------------------------------------------------- repo-wide inference

Key = tuple[str, str]


def infer_repo_xmm(cfgs: dict[Key, FunctionCFG], sym_owners: dict[str, list[str]]) -> tuple[dict[Key, XmmSig], dict[Key, Sites]]:
    """Return the signature of every function and of every call site inside it."""
    from .liveness_xmm import xmm_liveness
    facts = {k: _scan(c) for k, c in cfgs.items()}

    def resolve(unit: str, sym: str) -> Key | None:
        sc = dl._sanitize_ident(sym) if sym else ""
        if (unit, sc) in cfgs:
            return (unit, sc)
        return (sym_owners[sc][0], sc) if sc in sym_owners and (sym_owners[sc][0], sc) in cfgs else None

    callee = {(k, s): resolve(k[0], f.target) for k, fa in facts.items() for s, f in fa.sites.items()}
    callers: dict[Key, list[tuple[Key, tuple[int, int]]]] = {}
    for ks, tgt in callee.items():
        if tgt is not None:
            callers.setdefault(tgt, []).append(ks)

    # 1. Functions proven to return an integer (or nothing), through tail calls in both directions.
    int_ret = {k: any(r[0] for r in fa.rets) or any(facts[c].sites[s].rax_read for c, s in callers.get(k, ())) for k, fa in facts.items()}
    changed = True
    while changed:
        changed = False
        for (k, s), tgt in callee.items():
            if s[1] == TAIL and tgt is not None and int_ret[k] != int_ret[tgt]:
                int_ret[k] = int_ret[tgt] = changed = True

    # 2. Functions that may return in xmm0: least fixed point.
    returns = dict.fromkeys(cfgs, False)
    # Data that is copied through xmm0 is no result if no known caller uses it.
    ignored = {k for k in cfgs if not any(s[1] == TAIL or s in facts[c].xmm0_read for c, s in callers.get(k, ()))}

    def site_returns(k: Key, s: tuple[int, int]) -> bool:
        f, tgt = facts[k].sites[s], callee[(k, s)]
        if tgt is not None:
            return returns[tgt]
        ext = known_ext_xmm(f.target) if f.target else None
        if ext is not None:
            return ext.returns
        return not f.rax_read and not (s[1] == TAIL and int_ret[k])

    changed = True
    while changed:
        changed = False
        for k, fa in facts.items():
            # The first argument is an integer, so an untouched xmm0 is no value of this function: then it returns nothing there.
            # The same when all known callers ignore what it left in xmm0.
            if returns[k] or int_ret[k] or ("xmm0" in fa.int_params and (fa.raw0 or (callers.get(k) and k in ignored))):
                continue
            if any(xw or (cp and k not in ignored) or any(site_returns(k, c) for c in after) for _i, xw, cp, after in fa.rets) or \
               any(site_returns(k, s) for s in fa.sites if s[1] == TAIL):
                returns[k] = changed = True

    # 3. XMM parameters no evidence rules out: greatest fixed point.
    possible = {k: frozenset(ARGS) - fa.int_params for k, fa in facts.items()}

    # Registers that really hold a parameter at the entry: read there, or written by a caller, also through other callers.
    given = {k: frozenset(xmm_liveness(cfgs[k], dict.fromkeys(facts[k].sites, NONE))[0].get(0, set())) & possible[k] for k in cfgs}
    changed = True
    while changed:
        changed = False
        for k, cs in callers.items():
            g = given[k] | possible[k] & frozenset().union(*(facts[c].sites[s].xw | (given[c] if facts[c].sites[s].entry else frozenset()) for c, s in cs))
            if g != given[k]:
                given[k], changed = g, True

    def provided(k: Key, s: tuple[int, int]) -> frozenset[str]:
        f = facts[k].sites[s]
        # A function that does nothing but jump through a pointer, without setting an argument, passes on whatever it was given.
        forwards = s[1] == TAIL and not f.target and len(facts[k].sites) == 1 and not f.ints and not f.xw and not callers.get(k)     # with known callers `given` tells
        out = set(f.xw) | ((possible[k] if callee[(k, s)] is not None or forwards else given[k] & possible[k]) if f.entry else set())
        if any(site_returns(k, c) for c in f.after):
            out.add("xmm0")
        return frozenset(out) - f.ints
    changed = True
    while changed:
        changed = False
        for k, cs in callers.items():
            p = possible[k] & frozenset().union(*(provided(c, s) for c, s in cs))
            if p != possible[k]:
                possible[k], changed = p, True

    # 4. Parameters actually read, directly or by a callee: least fixed point.
    takes: dict[Key, frozenset[str]] = dict.fromkeys(cfgs, frozenset())

    def sites_of(k: Key) -> Sites:
        out: Sites = {}
        for s, f in facts[k].sites.items():
            tgt = callee[(k, s)]
            ext = known_ext_xmm(f.target) if f.target and tgt is None else None
            out[s] = XmmSig(takes[tgt] & provided(k, s) if tgt is not None else (ext.takes if ext is not None else provided(k, s)), site_returns(k, s))
        return out
    work = list(cfgs)
    while work:
        k = work.pop(0)
        if not possible[k]:
            continue
        t = frozenset(xmm_liveness(cfgs[k], sites_of(k))[0].get(0, set())) & possible[k]
        if t != takes[k]:
            takes[k] = t
            work += [c for c in dict.fromkeys(c for c, _s in callers.get(k, ())) if c not in work]
    return {k: XmmSig(takes[k], returns[k]) for k in cfgs}, {k: sites_of(k) for k in cfgs}
