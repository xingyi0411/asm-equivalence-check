"""Normalization and register/slot canonicalization for x86-64 listings."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

# Matches match_check format ("12: mov rax, rbx") as well as raw objdump/addr prefixes.
_LINE_PREFIX_RE = re.compile(r"^\s*(?:(\d+):\s+|(0x[0-9a-fA-F]+):\s+)?(.*)$")
_INSN_RE = re.compile(r"^([a-z][a-z0-9]*)(?:\s+(.*?))?(?:\s*;\s*(.*))?$", re.I)
_LABEL_RE = re.compile(r"\bL(\d+)\b", re.I)
_STACK_OFF_RE = re.compile(r"\[rsp\s*\+\s*0x[0-9a-fA-F]+\]", re.I)
_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
_COMMUTATIVE_OPS = {"or", "and", "xor", "add", "test"}


@dataclass
class ParsedInsn:
    addr: int | None
    op: str
    norm: str
    shape: str
    target_addr: int | None
    call_target: str
_REG_RE = re.compile(
    r"\b(?:r(?:1[0-5]|[89]|ax|bx|cx|dx|si|di|bp|sp|1[0-5][dwb]|[89][dwb])"
    r"|e(?:ax|bx|cx|dx|si|di|bp|sp)|[abcd][xlh]|[sb]pl|[sd]il)\b",
    re.I,
)
# Map each register to its 64-bit family so renaming preserves family consistency.
_REG_FAMILY: dict[str, str] = {}
for _fam, _aliases in {
    "ax": ("rax", "eax", "ax", "al", "ah"),
    "bx": ("rbx", "ebx", "bx", "bl", "bh"),
    "cx": ("rcx", "ecx", "cx", "cl", "ch"),
    "dx": ("rdx", "edx", "dx", "dl", "dh"),
    "si": ("rsi", "esi", "si", "sil"),
    "di": ("rdi", "edi", "di", "dil"),
    "bp": ("rbp", "ebp", "bp", "bpl"),
    "sp": ("rsp", "esp", "sp", "spl"),
    **{f"r{i}": (f"r{i}", f"r{i}d", f"r{i}w", f"r{i}b") for i in range(8, 16)},
}.items():
    for _a in _aliases:
        _REG_FAMILY[_a] = _fam

# Never rename rsp (stack pointer).
_FIXED_FAMILIES = {"sp"}


def parse_numbered_listing(text: str) -> list[ParsedInsn]:
    """Parse a disassembly listing preserving line/address numbers and jump targets."""
    items: list[ParsedInsn] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith(";"):
            continue
        m_pre = _LINE_PREFIX_RE.match(s)
        addr: int | None = None
        if m_pre:
            if m_pre.group(1):
                addr = int(m_pre.group(1))
            elif m_pre.group(2):
                addr = int(m_pre.group(2), 16)
            body = m_pre.group(3).strip()
        else:
            body = s
        if not body or body.startswith(";"):
            continue
        m = _INSN_RE.match(body)
        if not m:
            continue
        op = m.group(1).lower()
        if op == "nop":
            continue
        args = " ".join((m.group(2) or "").lower().split())
        comment = (m.group(3) or "").strip()
        target_addr: int | None = None
        call_target = ""
        if op == "call" and comment:
            norm = f"call {comment}"
            shape = norm
            call_target = comment
        else:
            if op.startswith("j"):
                m_lbl = _LABEL_RE.search(args)
                if m_lbl:
                    target_addr = int(m_lbl.group(1))
            norm_args = _LABEL_RE.sub("LBL", args)
            norm = f"{op} {norm_args}".strip()
            shape_args = _STACK_OFF_RE.sub("[rsp + SLOT]", norm_args)
            if op.startswith("j"):
                shape_args = _HEX_RE.sub("ADDR", shape_args)
            shape = f"{op} {shape_args}".strip()
        items.append(ParsedInsn(addr, op, norm, shape, target_addr, call_target))
    return items


def parse_listing(text: str) -> tuple[list[str], list[str], list[str]]:
    """Return (norm_lines, shape_lines, opcodes) for a disassembly text."""
    items = parse_numbered_listing(text)
    return (
        [it.norm for it in items],
        [it.shape for it in items],
        [it.op for it in items],
    )


def canonicalize_idioms(lines: list[str]) -> list[str]:
    """General x86-64 single-instruction canonicalizations (zeroing, commutative operands)."""
    out: list[str] = []
    for ln in lines:
        m = _INSN_RE.match(ln)
        if not m:
            out.append(ln)
            continue
        op = m.group(1).lower()
        args = (m.group(2) or "").strip()
        parts = [p.strip() for p in args.split(",")] if args else []
        if op == "xor" and len(parts) == 2 and parts[0] == parts[1]:
            out.append(f"zero {parts[0]}")
            continue
        if op == "mov" and len(parts) == 2 and parts[1] in ("0", "0x0"):
            out.append(f"zero {parts[0]}")
            continue
        if op in _COMMUTATIVE_OPS and len(parts) == 2 and parts[0] > parts[1]:
            out.append(f"{op} {parts[1]}, {parts[0]}")
            continue
        out.append(ln)
    return out


def canonicalize_window(lines: list[str]) -> list[str]:
    """Canonicalize register families & stack slots inside a short instruction window."""
    reg_map: dict[str, str] = {}
    slot_map: dict[str, str] = {}

    def _repl_slot(m: re.Match[str]) -> str:
        key = m.group(0).lower()
        if key not in slot_map:
            slot_map[key] = f"[rsp + S{len(slot_map)}]"
        return slot_map[key]

    def _repl_reg(m: re.Match[str]) -> str:
        tok = m.group(0).lower()
        fam = _REG_FAMILY.get(tok, tok)
        if fam in _FIXED_FAMILIES:
            return tok
        if fam not in reg_map:
            reg_map[fam] = f"R{len(reg_map)}"
        # Keep width hint so 32-bit vs 64-bit ops stay distinct.
        if tok == fam or tok == f"r{fam}":
            w = "64"
        elif tok.startswith("e") or tok.endswith("d"):
            w = "32"
        elif tok.endswith("b") or tok.endswith("l") or tok.endswith("h"):
            w = "8"
        else:
            w = "16"
        return f"{reg_map[fam]}_{w}"

    out: list[str] = []
    for ln in lines:
        ln2 = _STACK_OFF_RE.sub(_repl_slot, ln)
        ln2 = _REG_RE.sub(_repl_reg, ln2)
        out.append(ln2)
    return out


def sha1_lines(lines: list[str]) -> str:
    return hashlib.sha1("\n".join(lines).encode("utf-8")).hexdigest()[:20]


def sha1_bag(lines: list[str]) -> str:
    """Order-independent hash of canonicalized lines (catches pure instruction reordering)."""
    return sha1_lines(sorted(lines))


def _parse_insn_parts(ln: str) -> tuple[str, list[str]]:
    m = _INSN_RE.match(ln.strip())
    if not m:
        return "", []
    op = m.group(1).lower()
    args = (m.group(2) or "").strip()
    parts = [p.strip() for p in re.split(r",(?![^\[]*\])", args)] if args else []
    return op, parts


def _reg_families_in(expr: str) -> set[str]:
    return {_REG_FAMILY.get(m.group(0).lower(), m.group(0).lower()) for m in _REG_RE.finditer(expr)}


# Instructions that read/write flags or cannot be safely reordered across other instructions.
_BARRIER_OPS = {
    "call", "ret", "retn", "jmp", "ud2", "syscall", "sysret", "int", "int3",
    "cpuid", "rdtsc", "rdtscp", "mfence", "lfence", "sfence", "pause",
    "push", "pop", "leave", "enter", "xchg", "cmpxchg", "lock",
}
_FLAG_WRITE_OPS = {
    "add", "sub", "adc", "sbb", "cmp", "test", "and", "or", "xor",
    "inc", "dec", "neg", "shl", "sal", "shr", "sar", "rol", "ror", "rcl", "rcr",
    "imul", "mul", "idiv", "div", "bt", "bts", "btr", "btc", "bsf", "bsr",
    "tzcnt", "lzcnt", "popcnt", "ucomiss", "ucomisd", "comiss", "comisd",
}
_FLAG_READ_OPS = {"adc", "sbb", "rcl", "rcr"}
_PURE_WRITE_DST_OPS = {"mov", "movzx", "movsx", "movsxd", "lea", "xorps", "movd", "movq", "movaps", "movups", "movss", "movsd"}
_NO_WRITE_DST_OPS = {"cmp", "test", "ucomiss", "ucomisd", "comiss", "comisd", "bt"}


def _rw_sets(ln: str) -> tuple[set[str], set[str], bool]:
    """Conservative (reads, writes, is_barrier) for dependency-safe reordering checks."""
    op, parts = _parse_insn_parts(ln)
    if not op:
        return set(), set(), True
    if op in _BARRIER_OPS or op.startswith(("j", "rep", "loop", "lock")):
        return set(), set(), True
    reads: set[str] = set()
    writes: set[str] = set()
    if op in ("div", "idiv"):
        reads |= {"ax", "dx"}
        writes |= {"ax", "dx", "flags"}
    elif op == "mul":
        reads.add("ax")
        writes |= {"ax", "dx", "flags"}
    elif op in ("cqo", "cdq", "cwd"):
        reads.add("ax")
        writes.add("dx")
    elif op in ("cbw", "cwde", "cdqe"):
        reads.add("ax")
        writes.add("ax")
    elif op == "zero" and parts:
        dst = parts[0]
        if "[" in dst:
            reads |= _reg_families_in(dst)
            writes.add("mem")
        else:
            writes |= _reg_families_in(dst)
        return reads, writes, False

    if op.startswith(("set", "cmov")) or op in _FLAG_READ_OPS:
        reads.add("flags")
    if op in _FLAG_WRITE_OPS:
        writes.add("flags")

    for idx, p in enumerate(parts):
        is_mem = "[" in p
        if is_mem:
            reads |= _reg_families_in(p)
            if idx == 0 and op not in _NO_WRITE_DST_OPS and op != "lea":
                writes.add("mem")
            else:
                reads.add("mem")
        else:
            fams = _reg_families_in(p)
            if idx == 0 and op not in _NO_WRITE_DST_OPS:
                writes |= fams
                if op not in _PURE_WRITE_DST_OPS and not op.startswith("set"):
                    reads |= fams
            else:
                reads |= fams
    return reads, writes, False


def _has_dep(rw_a: tuple[set[str], set[str], bool], rw_b: tuple[set[str], set[str], bool]) -> bool:
    ra, wa, ba = rw_a
    rb, wb, bb = rw_b
    if ba or bb:
        return True
    return bool((wa & rb) or (ra & wb) or (wa & wb))


def is_dep_safe_reorder(orig_lines: list[str], cand_lines: list[str]) -> bool:
    """True iff cand_lines is a permutation of orig_lines preserving all RAW/WAR/WAW/barrier edges."""
    if len(orig_lines) != len(cand_lines):
        return False
    orig_id = canonicalize_idioms(orig_lines)
    cand_id = canonicalize_idioms(cand_lines)
    if orig_id == cand_id:
        return True
    if sorted(orig_id) != sorted(cand_id):
        return False
    # Map each cand line to an unused matching index in orig (preserving order for duplicates).
    buckets: dict[str, list[int]] = {}
    for i, ln in enumerate(orig_id):
        buckets.setdefault(ln, []).append(i)
    pos_in_orig: list[int] = []
    for ln in cand_id:
        lst = buckets.get(ln)
        if not lst:
            return False
        pos_in_orig.append(lst.pop(0))
    orig_pos_to_cand = {orig_i: cand_i for cand_i, orig_i in enumerate(pos_in_orig)}
    rws = [_rw_sets(ln) for ln in orig_id]
    n = len(orig_id)
    for i in range(n):
        for j in range(i + 1, n):
            if _has_dep(rws[i], rws[j]) and orig_pos_to_cand[i] > orig_pos_to_cand[j]:
                return False
    return True


def is_safe_canon_match(orig_lines: list[str], cand_lines: list[str]) -> bool:
    """Strict canonical match: exact opcodes & immediates, consistent bijection, no bare register swaps."""
    if len(orig_lines) != len(cand_lines) or not orig_lines:
        return False
    orig_id = canonicalize_idioms(orig_lines)
    cand_id = canonicalize_idioms(cand_lines)
    if orig_id == cand_id:
        return True
    oc = canonicalize_shape(orig_id)
    lc = canonicalize_shape(cand_id)
    if oc != lc:
        return False
    # Verify a single consistent bijection between register families across the slice.
    fwd: dict[str, str] = {}
    rev: dict[str, str] = {}
    has_ret = any(_parse_insn_parts(ln)[0] in ("ret", "retn") for ln in orig_id)
    fixed = {"sp", "ax"} if has_ret else {"sp"}
    for lo, lc_ in zip(orig_id, cand_id):
        fo = [(_REG_FAMILY.get(m.group(0).lower(), m.group(0).lower())) for m in _REG_RE.finditer(lo)]
        fc = [(_REG_FAMILY.get(m.group(0).lower(), m.group(0).lower())) for m in _REG_RE.finditer(lc_)]
        if len(fo) != len(fc):
            return False
        for a, b in zip(fo, fc):
            if (a in fixed or b in fixed) and a != b:
                return False
            if a in fwd and fwd[a] != b:
                return False
            if b in rev and rev[b] != a:
                return False
            fwd[a] = b
            rev[b] = a
    # Reject non-identity renaming on 1-line slices (e.g. `sub rax, rcx` vs `sub rcx, rax`)
    # and reject pure swaps of already-present registers with no local definitions.
    if fwd and any(k != v for k, v in fwd.items()):
        if len(orig_id) < 2:
            return False
        if set(fwd.keys()) == set(fwd.values()):
            # Check if every swapped register is read before written (pure live-in swap).
            seen_def: set[str] = set()
            live_in: set[str] = set()
            for ln in orig_id:
                r, w, _ = _rw_sets(ln)
                live_in |= (r - seen_def)
                seen_def |= w
            swapped = {k for k, v in fwd.items() if k != v}
            if swapped and swapped.issubset(live_in):
                return False
    return True


def canonicalize_shape(lines: list[str]) -> list[str]:
    """Canonicalize register families, stack slots, and branch labels while PRESERVING non-branch immediates."""
    base = canonicalize_window(lines)
    out: list[str] = []
    for ln in base:
        ln2 = _LABEL_RE.sub("LBL", ln)
        if ln2.startswith("j"):
            ln2 = _HEX_RE.sub("ADDR", ln2)
        out.append(ln2)
    return out
