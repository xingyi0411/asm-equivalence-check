#!/usr/bin/env python3
"""expr_fold.py -- Sound intra-block symbolic expression folder for Win64 x86-64."""
from __future__ import annotations

import re
import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path: sys.path.insert(0, str(_TOOLS_DIR))
import det_lifter as dl  # noqa: E402
from .cfg_ir import MEM_RE, REAL_RE  # noqa: E402
from .expr_fold_ext import EXT_OPS, step_ext  # noqa: E402
from .expr_fp import UCOMI_MODE  # noqa: E402
from .expr_mem import emit_call, eval_addr, global_expr, is_stack_mem_op, read_op, write_op  # noqa: E402

REG_MAP, PTR_WIDTH, WIDTH_TYPES = dl.REG_MAP, dl.PTR_WIDTH, dl.WIDTH_TYPES
JCC_OPS, SETCC_OPS, CMOV_OPS = dl.JCC_OPS, dl.SETCC_OPS, dl.CMOV_OPS
CANON_ARG = {"r_rcx": "a1", "r_rdx": "a2", "r_r8": "a3", "r_r9": "a4"}
CC_SIGNED = {"l": "<", "nge": "<", "le": "<=", "ng": "<=", "g": ">", "nle": ">", "ge": ">=", "nl": ">="}
CC_UNSIGNED = {"b": "<", "c": "<", "nae": "<", "be": "<=", "na": "<=", "a": ">", "nbe": ">", "ae": ">=", "nb": ">=", "nc": ">="}
CC_EQ = {"e": "==", "z": "==", "ne": "!=", "nz": "!="}
_LOCAL_ANY_RE = re.compile(r"\blocal_[0-9a-f]+\b")
INVERT_OP = {"==": "!=", "!=": "==", "<": ">=", "<=": ">", ">": "<=", ">=": "<"}
SUPPORTED_SIMPLE_OPS = {
    "mov", "movzx", "movsx", "movsxd", "movabs", "lea", "xor", "and", "or",
    "add", "sub", "inc", "dec", "neg", "not", "shl", "sal", "shr", "sar",
    "imul", "cmp", "test", "call", "ret", "jmp", "cdqe", "cdq", "cqo",
    "xorps", "xorpd", "movups", "movaps", "movdqu", "movdqa",
} | JCC_OPS | SETCC_OPS | CMOV_OPS | EXT_OPS


def _cc_sfx(op: str) -> str:
    return op[4:] if op.startswith("cmov") else (op[3:] if op.startswith("set") else (op[1:] if op.startswith("j") else op))


def _outer_wrapped(s: str, prefix: str = "(") -> bool:
    if not (s.startswith(prefix) and s.endswith(")")): return False
    d = 0
    for i in range(len(prefix) - 1, len(s)):
        d += 1 if s[i] == "(" else (-1 if s[i] == ")" else 0)
        if d == 0: return i == len(s) - 1
    return False


def negate_cond(expr: str) -> str:
    e = expr.strip()
    if _outer_wrapped(e, "!("): return e[2:-1]
    wrap = _outer_wrapped(e, "(")
    core = e[1:-1].strip() if wrap else e
    d, i, n, ops, bad = 0, 0, len(core), [], False
    while i < n:
        ch = core[i]
        if ch == "(": d += 1; i += 1; continue
        if ch == ")": d -= 1; i += 1; continue
        if d == 0:
            two = core[i:i + 2]
            if two in ("&&", "||"): bad = True; break
            if two in ("<<", ">>"): i += 2; continue
            if two in INVERT_OP and i > 0 and core[i - 1] == " " and i + 2 < n and core[i + 2] == " ": ops.append((i, i + 2, two)); i += 2; continue
            if ch in ("?", "&", "^", "|", ","): bad = True; break
            if ch in ("<", ">") and i > 0 and core[i - 1] == " " and i + 1 < n and core[i + 1] == " ": ops.append((i, i + 1, ch)); i += 1; continue
        i += 1
    if not bad and len(ops) == 1:
        s, t, op = ops[0]
        inv = f"{core[:s]}{INVERT_OP[op]}{core[t:]}"
        return f"({inv})" if wrap else inv
    return f"!({e})"


class BlockFolder:
    """Symbolic expression state for folding one basic block with exact x86-64 widths."""

    def __init__(self, data_syms: dict[str, bytes], matched_rules: set[str],
                 type_fields: dict[int, tuple[str, str]] | None = None,
                 stack_locals: dict[int, str] | None = None,
                 seed_regs: dict[str, str] | None = None, bid: int = 0,
                 *, entry_stack_arg_base: int = -1, rbp_offset: int | None = None,
                 allow_globals: bool = False, global_prefix: str = "g_rip_",
                 used_globals: dict[str, str] | None = None, call_resolver=None,
                 sym_resolver=None, call_arities: dict[tuple[int, int], int] | None = None,
                 slot_bits: dict[int, int] | None = None, need_buf: bool = False) -> None:
        self.data_syms, self.rules, self.bid = data_syms, matched_rules, bid
        self.type_fields = type_fields or {}
        self.stack_locals = stack_locals if stack_locals is not None else {}
        self.regs: dict[str, str] = dict(seed_regs) if seed_regs is not None else dict(CANON_ARG)
        self.dirty_regs: set[str] = set()
        self.last_flags: tuple[str, str, str, int] | None = None
        self.stmts, self.unsupported, self.ext_calls = [], [], []
        self.has_call, self.call_seq, self.tmp_seq = False, 0, 0
        self.zero_xmms, self.xmm_vals, self.cross_xmms = set(), {}, set()
        self.entry_stack_arg_base, self.rbp_offset = entry_stack_arg_base, rbp_offset
        self.allow_globals, self.global_prefix = allow_globals, global_prefix
        self.used_globals = used_globals if used_globals is not None else {}
        self.call_resolver, self.sym_resolver, self.call_arities = call_resolver, sym_resolver, call_arities
        self.out_stack_args = {}
        self.slot_bits: dict[int, int] = slot_bits if slot_bits is not None else {}
        self.need_buf: bool = need_buf

    def _local_rsp(self, disp: int) -> str:
        if self.entry_stack_arg_base >= 0 and disp >= self.entry_stack_arg_base + 0x28 and ((disp - self.entry_stack_arg_base - 0x28) % 8 == 0):
            idx = 5 + (disp - self.entry_stack_arg_base - 0x28) // 8
            if 5 <= idx <= 16:
                self.rules.add("ABI-05_WIN64_STACK_ARGS")
                return f"a{idx}"
        if disp not in self.stack_locals:
            self.stack_locals[disp] = f"local_{disp:x}"; self.rules.add("ABI-03_STACK_LOCAL_PROMOTE")
        return self.stack_locals[disp]

    def _flush_matching(self, pred) -> None:
        for cn in sorted(self.dirty_regs):
            expr = self.regs.get(cn, "")
            if pred(expr):
                self.tmp_seq += 1; tn = f"tmp_b{self.bid}_{self.tmp_seq}"
                self.stmts.append(f"const uint64_t {tn} = to_u64({expr}); (void){tn};"); self.regs[cn] = tn
        for off, expr in self.out_stack_args.items():
            if pred(expr):   # an argument already copied to its slot keeps the value it had then
                self.tmp_seq += 1; tn = f"tmp_b{self.bid}_{self.tmp_seq}"
                self.stmts.append(f"const uint64_t {tn} = {expr}; (void){tn};"); self.out_stack_args[off] = tn
        if self.last_flags is not None and any(pred(x) for x in (self.last_flags[1], self.last_flags[2])):
            kind, lhs, rhs, w = self.last_flags
            if kind in ("test_self", "zs", "arith_cf"):
                self.tmp_seq += 1; tn = f"tmp_b{self.bid}_{self.tmp_seq}"
                self.stmts.append(f"const uint64_t {tn} = to_u64({lhs}); (void){tn};")
                self.last_flags = (kind, tn, rhs, w)
            elif kind in ("cmp", "test", "add_flags"):
                self.tmp_seq += 1; t1 = f"tmp_b{self.bid}_{self.tmp_seq}"
                self.tmp_seq += 1; t2 = f"tmp_b{self.bid}_{self.tmp_seq}"
                self.stmts.append(f"const uint64_t {t1} = to_u64({lhs}); const uint64_t {t2} = to_u64({rhs}); (void){t1}; (void){t2};")
                self.last_flags = (kind, t1, t2, w)

    def _flush_local(self, local_name: str) -> None:
        pat = re.compile(rf"\b{re.escape(local_name)}\b")
        self._flush_matching(lambda s: bool(pat.search(s)))

    def _flush_stack_range(self, disp: int, nbytes: int) -> None:
        if not self.need_buf:
            nm = self.stack_locals.get(disp)
            if nm:
                self._flush_local(nm)
            return
        names = [nm for d2, nm in self.stack_locals.items() if not (d2 + (self.slot_bits.get(d2, 64) // 8) <= disp or disp + nbytes <= d2)]
        pat = re.compile(r"\b(?:" + "|".join(re.escape(x) for x in names) + r")\b") if names else None
        self._flush_matching(lambda s: "read_field<" in s or (pat is not None and bool(pat.search(s))))

    def _eval_addr(self, inner: str, target: str) -> tuple[str, int | None, bool]: return eval_addr(self, inner, target)
    def _read(self, op_s: str, width: int, target: str = "") -> str: return read_op(self, op_s, width, target)
    def _write(self, dst: str, expr: str, width: int, target: str = "") -> None: write_op(self, dst, expr, width, target)
    def _get(self, canon: str) -> str: return self.regs.get(canon, f"v_{canon[2:]}")
    def _flush_loads(self) -> None:
        if self.need_buf:
            self._flush_matching(lambda s: "read_field<" in s or "->" in s or bool(_LOCAL_ANY_RE.search(s)))
        else:
            self._flush_matching(lambda s: "read_field<" in s or "->" in s)

    def _mem_w(self, op_s: str, default_w: int) -> int:
        mm = MEM_RE.match(op_s.strip())
        if mm and mm.group(1) and mm.group(1).lower() in PTR_WIDTH:
            return PTR_WIDTH[mm.group(1).lower()]
        return REG_MAP[op_s.strip().lower()][1] if op_s.strip().lower() in REG_MAP else default_w

    def fold_cond(self, op: str) -> str:
        cc = _cc_sfx(op)
        if not self.last_flags:
            return f"/*flag:{cc}*/ false"
        kind, lhs, rhs, w = self.last_flags
        if kind == "pre_bool":
            return lhs
        if kind in ("ucomi_f32", "ucomi_f64"):
            if cc in UCOMI_MODE:
                return f"xmm_ucomi({lhs}, {rhs}, {UCOMI_MODE[cc]})"
            if cc in ("s", "o", "l", "nge"):
                return "false"
            if cc in ("ns", "no", "ge", "nl"):
                return "true"
            return f"/*flag:{cc}*/ false"
        if kind == "cf_bool":
            return lhs if cc in ("b", "c", "nae") else (f"!({lhs})" if cc in ("ae", "nb", "nc") else f"/*flag:{cc}*/ false")
        if kind == "mul_ovf":
            return lhs if cc in ("o", "b", "c", "nae") else (f"!({lhs})" if cc in ("no", "ae", "nb", "nc") else f"/*flag:{cc}*/ false")
        ut, st = WIDTH_TYPES[w]
        if kind == "arith_cf":  # adc/sbb: `lhs` is the result, `rhs` the saved carry-out (0 or 1)
            z = f"(static_cast<{ut}>({lhs}) == 0)"
            tbl_c = {"b": f"({rhs} != 0)", "ae": f"({rhs} == 0)", "be": f"(({rhs} != 0) || {z})", "a": f"(({rhs} == 0) && !{z})"}
            cu = {"c": "b", "nae": "b", "nb": "ae", "nc": "ae", "na": "be", "nbe": "a"}.get(cc, cc)
            if cu in tbl_c:
                return tbl_c[cu]
        if kind in ("zs", "arith_cf") and cc not in ("e", "z", "ne", "nz", "s", "ns"):
            # inc/dec keep the old carry and shifts set it from the lost bit; neither is `0`, so never guess.
            if kind == "zs" and rhs == "dec" and cc in ("g", "nle", "le", "ng"):
                r = f"static_cast<{st}>({lhs})"
                pos = f"(({r} > 0) && ({r} != static_cast<{st}>({'0x7f' + 'ff' * (w // 8 - 1)})))"
                return pos if cc in ("g", "nle") else f"!({pos})"
            return "/*flag:not-modeled*/ false"  # the hyphen keeps cross-block recovery from filling it in
        if kind in ("test_self", "zs", "arith_cf"):
            tbl = {"e": (ut, "== 0"), "z": (ut, "== 0"), "ne": (ut, "!= 0"), "nz": (ut, "!= 0"), "s": (st, "< 0"), "ns": (st, ">= 0"), "le": (st, "<= 0"), "ng": (st, "<= 0"), "g": (st, "> 0"), "nle": (st, "> 0")}
            if cc in tbl:
                return f"(static_cast<{tbl[cc][0]}>({lhs}) {tbl[cc][1]})"
        if kind == "test" and cc in ("e", "z", "ne", "nz"):
            return f"((static_cast<{ut}>({lhs}) & static_cast<{ut}>({rhs})) {'==' if cc in ('e', 'z') else '!='} 0)"
        if kind == "add_flags":
            lu, ru = f"static_cast<{ut}>({lhs})", f"static_cast<{ut}>({rhs})"
            ls, cf = f"static_cast<{st}>({lhs})", f"({lu} < {ru})"
            of = f"(static_cast<{st}>((~({ru} ^ static_cast<{ut}>({lu} - {ru}))) & ({ru} ^ {lu})) < 0)"
            if cc in ("e", "z"): return f"({lu} == 0)"
            if cc in ("ne", "nz"): return f"({lu} != 0)"
            if cc == "s": return f"({ls} < 0)"
            if cc == "ns": return f"({ls} >= 0)"
            if cc in ("b", "c", "nae"): return cf
            if cc in ("ae", "nb", "nc"): return f"({lu} >= {ru})"
            if cc in ("be", "na"): return f"({cf} || ({lu} == 0))"
            if cc in ("a", "nbe"): return f"(({lu} >= {ru}) && ({lu} != 0))"
            if cc == "o": return of
            if cc == "no": return f"!({of})"
            if cc in ("l", "nge"): return f"(({ls} < 0) != {of})"
            if cc in ("ge", "nl"): return f"(({ls} < 0) == {of})"
            if cc in ("le", "ng"): return f"(({lu} == 0) || (({ls} < 0) != {of}))"
            if cc in ("g", "nle"): return f"(({lu} != 0) && (({ls} < 0) == {of}))"
            return f"/*flag:{cc}*/ false"
        if kind == "cmp" and cc in ("s", "ns", "o", "no"):
            lu, ru = f"static_cast<{ut}>({lhs})", f"static_cast<{ut}>({rhs})"
            diff = f"static_cast<{ut}>({lu} - {ru})"
            if cc in ("s", "ns"): return f"(static_cast<{st}>({diff}) {'<' if cc == 's' else '>='} 0)"
            of = f"(static_cast<{st}>(({lu} ^ {ru}) & ({lu} ^ {diff})) < 0)"
            return of if cc == "o" else f"!({of})"
        if cc in CC_EQ:
            return f"(static_cast<{ut}>({lhs}) {CC_EQ[cc]} static_cast<{ut}>({rhs}))"
        if cc in CC_SIGNED:
            return f"(static_cast<{st}>({lhs}) {CC_SIGNED[cc]} static_cast<{st}>({rhs}))"
        if cc in CC_UNSIGNED:
            return f"(static_cast<{ut}>({lhs}) {CC_UNSIGNED[cc]} static_cast<{ut}>({rhs}))"
        return f"(static_cast<{st}>({lhs}) {'<' if cc == 's' else '>='} 0)" if cc in ("s", "ns") else f"/*flag:{cc}*/ false"

    def step(self, insn: dict) -> None:
        op, parts, tgt = insn["op"], insn["parts"], insn["target"]
        if op not in SUPPORTED_SIMPLE_OPS:
            self.unsupported.append(op)
        elif op in EXT_OPS or (op == "imul" and len(parts) == 2 and "," in parts[1]):
            step_ext(self, insn)
        elif op in ("cmp", "test") and len(parts) == 2:
            w = dl._op_width(parts[0], parts[1])
            l_e, r_e = self._read(parts[0], w, tgt), self._read(parts[1], w, tgt)
            self.last_flags = ("test_self", l_e, r_e, w) if (op == "test" and parts[0].strip().lower() == parts[1].strip().lower()) else (op, l_e, r_e, w)
        elif op == "xor" and len(parts) == 2 and parts[0].strip().lower() == parts[1].strip().lower():
            w = dl._op_width(parts[0], parts[1])
            self.rules.add("ABI-02_ZERO_REG_XOR"); self._write(parts[0], "0", w, tgt); self.last_flags = ("test_self", "0", "0", w)
        elif op in ("mov", "movzx", "movsx", "movsxd", "movabs") and len(parts) == 2:
            w = 64 if op == "movabs" else dl._op_width(parts[0], parts[1])
            if MEM_RE.match(parts[0].strip()) and not is_stack_mem_op(parts[0], self.rbp_offset):
                self._flush_loads()
            if op in ("movsx", "movsxd"):
                sw = self._mem_w(parts[1], 32); val = f"static_cast<uint64_t>(static_cast<int64_t>(static_cast<{WIDTH_TYPES[sw][1]}>({self._read(parts[1], sw, tgt)})))"
            elif op == "movzx":
                sw = self._mem_w(parts[1], 8); val = f"static_cast<uint64_t>(static_cast<{WIDTH_TYPES[sw][0]}>({self._read(parts[1], sw, tgt)}))"
            else:
                val = self._read(parts[1], w, tgt)
            self._write(parts[0], val, w, tgt)
        elif op == "lea" and len(parts) == 2 and (mm := MEM_RE.match(parts[1].strip())):
            addr_e, rsp_d, _ = self._eval_addr(mm.group(3), tgt)
            if REAL_RE.match(tgt or "") and mm.group(3).strip().lower().startswith("rip"):
                addr_e = global_expr(self, tgt) or "rip_sym"   # the address of a pooled constant, not its value
                if addr_e == "rip_sym":
                    self.unsupported.append("rip_global")
            if rsp_d is None:
                self.rules.add("EXPR-03_LEA_ARITHMETIC")
            self._write(parts[0], f"to_u64(&{addr_e})" if rsp_d is not None else addr_e, 64, tgt)
        elif op in ("add", "sub", "and", "or", "xor", "imul") and len(parts) == 2 and "," not in parts[1]:
            w = dl._op_width(parts[0], parts[1]); ut = WIDTH_TYPES[w][0]
            if MEM_RE.match(parts[0].strip()) and not is_stack_mem_op(parts[0], self.rbp_offset):
                self._flush_loads()
            if op in ("and", "or"):
                self.rules.add("EXPR-04_SHIFT_MASK_BITFIELD")
            sym = {"add": "+", "sub": "-", "and": "&", "or": "|", "xor": "^", "imul": "*"}[op]
            lhs_e, rhs_e = self._read(parts[0], w, tgt), self._read(parts[1], w, tgt)
            if op in ("add", "sub") and MEM_RE.match(parts[0].strip()):
                self.tmp_seq += 1; t1 = f"tmp_b{self.bid}_{self.tmp_seq}"
                self.stmts.append(f"const uint64_t {t1} = to_u64({lhs_e}); (void){t1};"); lhs_e = t1
                if not rhs_e.lstrip("-").isdigit():
                    self.tmp_seq += 1; t2 = f"tmp_b{self.bid}_{self.tmp_seq}"
                    self.stmts.append(f"const uint64_t {t2} = to_u64({rhs_e}); (void){t2};"); rhs_e = t2
            res = f"static_cast<{ut}>(static_cast<{ut}>({lhs_e}) {sym} static_cast<{ut}>({rhs_e}))"
            self._write(parts[0], res, w, tgt)
            dst_l = parts[0].strip().lower()
            # After a memory update, `res` would read the new value and apply the operation twice.
            res_now = self._get(REG_MAP[dst_l][0]) if dst_l in REG_MAP else (res if op in ("add", "sub") else self._read(parts[0], w, tgt))
            if op == "sub":
                self.last_flags = ("cmp", lhs_e, rhs_e, w)
            elif op == "add":
                self.last_flags = ("add_flags", res_now, lhs_e, w)
            elif op != "imul":
                self.last_flags = ("test_self", res_now, "0", w)
            else:
                self.last_flags = None
        elif op in ("shl", "sal", "shr", "sar") and len(parts) in (1, 2):
            w = dl._op_width(parts[0], parts[0]); ut, st = WIDTH_TYPES[w]; self.rules.add("EXPR-04_SHIFT_MASK_BITFIELD")
            if MEM_RE.match(parts[0].strip()) and not is_stack_mem_op(parts[0], self.rbp_offset):
                self._flush_loads()
            cnt_src = self._read(parts[1], 8, tgt) if len(parts) == 2 else "1"
            cnt = f"(static_cast<unsigned>({cnt_src}) & {'63U' if w == 64 else '31U'})"
            res = f"static_cast<{ut}>(static_cast<{st if op == 'sar' else ut}>({self._read(parts[0], w, tgt)}) {'<<' if op in ('shl', 'sal') else '>>'} {cnt})"
            self._write(parts[0], res, w, tgt)
            dst_l = parts[0].strip().lower()
            self.last_flags = ("zs", self._get(REG_MAP[dst_l][0]) if dst_l in REG_MAP else self._read(parts[0], w, tgt), "", w)
        elif op in ("inc", "dec", "neg", "not") and len(parts) == 1:
            w = dl._op_width(parts[0], parts[0]); ut = WIDTH_TYPES[w][0]
            if MEM_RE.match(parts[0].strip()) and not is_stack_mem_op(parts[0], self.rbp_offset):
                self._flush_loads()
            a_e = f"static_cast<{ut}>({self._read(parts[0], w, tgt)})"
            old_a = a_e
            if op == "neg" and MEM_RE.match(parts[0].strip()):
                self.tmp_seq += 1; tn = f"tmp_b{self.bid}_{self.tmp_seq}"
                self.stmts.append(f"const uint64_t {tn} = to_u64({a_e}); (void){tn};"); a_e = f"static_cast<{ut}>({tn})"; old_a = tn
            self._write(parts[0], {"inc": f"static_cast<{ut}>({a_e} + 1U)", "dec": f"static_cast<{ut}>({a_e} - 1U)", "neg": f"static_cast<{ut}>(0U - {a_e})", "not": f"static_cast<{ut}>(~{a_e})"}[op], w, tgt)
            if op == "neg":
                self.last_flags = ("cmp", "0", old_a, w)
            elif op != "not":
                self.last_flags = ("zs", self._read(parts[0], w, tgt), op, w)
        elif op in SETCC_OPS and len(parts) == 1:
            self.rules.add("EXPR-01_CMP_SETCC_BOOL"); self._write(parts[0], f"static_cast<uint8_t>({self.fold_cond(op)})", 8, tgt)
        elif op in CMOV_OPS and len(parts) == 2:
            w = dl._op_width(parts[0], parts[1]); self.rules.add("EXPR-02_CMP_CMOV_SELECT")
            self._write(parts[0], f"({self.fold_cond(op)} ? to_u64({self._read(parts[1], w, tgt)}) : to_u64({self._read(parts[0], w, tgt)}))", w, tgt)
        elif op in ("xorps", "xorpd", "movups", "movaps", "movdqu", "movdqa"):
            step_ext(self, insn)
        elif op == "call" and parts:
            ia = insn.get("addr", 0)
            is_mem = bool(MEM_RE.match(parts[0].strip()))
            if tgt and (tgt.startswith("__imp_") or not is_mem):
                emit_call(self, tgt, False, "", ia)
            elif tgt and is_mem:
                emit_call(self, "", True, self._read(parts[0], 64, tgt), ia)
            else:
                emit_call(self, "", True, self._read(parts[0], 64, tgt), ia)
        elif op in ("cdqe", "cdq", "cqo"):
            ra = self._get("r_rax")
            self._write("rax" if op == "cdqe" else "rdx", f"static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>({ra})))" if op == "cdqe" else f"(static_cast<{'int32_t' if op == 'cdq' else 'int64_t'}>({ra}) < 0 ? {'0xffffffffULL' if op == 'cdq' else '~0ULL'} : 0ULL)", 64)
        elif op not in ("ret", "jmp") and op not in JCC_OPS:
            self.unsupported.append(op)
