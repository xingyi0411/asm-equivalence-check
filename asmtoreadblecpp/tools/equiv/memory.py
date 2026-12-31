"""Addresses, reads and writes, memory and stack. A part of the class Prover."""
from __future__ import annotations

from equiv import base
from equiv.base import *  # noqa: F403


class Memory:
    def address(self, st: State, text: str, sym: str) -> z3.BitVecRef:
        s = text.lower()
        total = z3.BitVecVal(0, 64)
        if s.startswith("rip"):
            if not sym:
                raise Unproven("address without a name")
            total = z3.BitVec(f"sym {self.names.get(sym, sym)}", 64)
            s = s[3:].strip() or "+ 0x0"
        for sign, tok in re.findall(r"([+-]?)\s*([\w*]+)", s):
            a, _, b = tok.partition("*")
            scale, reg = (int(a, 0), b) if b and a.isdigit() else (int(b, 0) if b else 1, a)
            if reg in dl.REG_MAP:
                v = st.regs[dl.REG_MAP[reg][0]]
                if dl.REG_MAP[reg][1] == 32:
                    v = z3.ZeroExt(32, z3.Extract(31, 0, v))
            elif re.fullmatch(r"0x[0-9a-f]+|\d+", reg):
                v = z3.BitVecVal(int(reg, 0), 64)
            else:
                raise Unproven(f"address {text}")
            total = total - v * scale if sign == "-" else total + v * scale
        return self.known_address(z3.simplify(unshift(z3.simplify(total))))

    def known_address(self, e: z3.BitVecRef) -> z3.BitVecRef:
        """The address in the form in which it was seen first, on either side: 16 * (5 * x) and 80 * x become the same expression."""
        root, off = split_address(e)
        if root is None or root.num_args() == 0 or on_stack(root) or None in (f := self.fingerprint(root)):
            return e
        known = self.roots.setdefault(f, [])
        for r in known:
            if r.eq(root):
                return e
            if self.unsat(self.flat(self.plain(r)) != self.flat(self.plain(root)), ms=PATH_MS):
                return z3.simplify(r + off)
        known.append(root)
        return e

    @staticmethod
    def write(mem: z3.ExprRef, addr: z3.BitVecRef, byte: z3.BitVecRef) -> z3.ExprRef:
        """The memory after a write. Neighbouring writes are kept in the order of their addresses and an overwritten one is dropped,
        so that both sides look the same when only the order of their writes differs."""
        above = []
        while z3.is_app_of(mem, z3.Z3_OP_STORE):
            d = z3.simplify(mem.arg(1) - addr)
            if not z3.is_bv_value(d) or d.as_signed_long() < 0:
                break
            if d.as_long():
                above.append((mem.arg(1), mem.arg(2)))
            mem = mem.arg(0)
            if not d.as_long():
                break
        mem = z3.Store(without(mem, addr), addr, byte)
        for at, b in reversed(above):
            mem = z3.Store(mem, at, b)
        return mem

    def load(self, st: State, addr: z3.BitVecRef, n: int) -> z3.BitVecRef:
        if z3.is_bv_value(addr) and on_stack(addr):
            off = addr.as_long() - BASE
            bs = [st.byte(off + i) for i in range(n)]
        elif on_stack(addr):
            raise Unproven("indexed stack access")
        elif st.linked and maybe_local(addr):
            raise Unproven("access through an address read from a local")
        elif (known := constant_at(addr, n)) is not None:
            return known
        elif self.fixed and (known := self.fixed_at(addr, n)) is not None:
            return known
        elif n == 4 and (t := [x for x in leaves(addr) if x.decl().name().startswith("sym .table")]):
            return self.fn("entry of " + t[0].decl().name().removeprefix("sym "), z3.BitVecSort(32), z3.simplify(addr - t[0]))
        else:
            # Read-only data does not change, so what was written before does not matter there, whatever the index is.
            mem = READ_ONLY if self.fixed and self.in_fixed(addr) else st.mem
            bs = [self.look(mem, z3.simplify(addr + i)) for i in range(n)]
        return z3.simplify(glue(bs))

    def in_fixed(self, addr: z3.BitVecRef) -> bool:
        """Whether the address is read-only data plus an index: C allows no other object to be reached from there."""
        parts = addr.children() if z3.is_app_of(addr, z3.Z3_OP_BADD) else [addr]
        return sum(z3.is_const(x) and x.decl().name().removeprefix("sym ") in self.fixed for x in parts) == 1 and not any(x.decl().name().startswith("sym ") and x.decl().name().removeprefix("sym ") not in self.fixed for x in parts if z3.is_const(x) and not z3.is_bv_value(x))

    def fixed_at(self, addr: z3.BitVecRef, n: int) -> z3.BitVecRef | None:
        root, off = split_address(addr)
        if root is None or not z3.is_const(root):
            return None
        v = self.fixed.get(root.decl().name().removeprefix("sym "))
        return z3.BitVecVal(int.from_bytes(v[off:off + n], "little"), 8 * n) if v is not None and 0 <= off <= len(v) - n else None

    def store(self, st: State, addr: z3.BitVecRef, v: z3.BitVecRef, n: int) -> None:
        v = z3.simplify(v)          # the bytes stay parts of one value, so that a load finds the value again
        bs = [z3.Extract(8 * i + 7, 8 * i, v) if n > 1 and not z3.is_bv_value(v) else z3.simplify(z3.Extract(8 * i + 7, 8 * i, v)) for i in range(n)]
        if z3.is_bv_value(addr) and on_stack(addr):
            off = addr.as_long() - BASE
            for o, k in list(st.units.items()):
                if o < off + n and off < o + k:
                    del st.units[o]
            st.units[off] = n
            st.stack.update({off + i: b for i, b in enumerate(bs)})
            return
        if on_stack(addr):
            raise Unproven("indexed stack access")
        if on_stack(z3.simplify(v)):
            raise Unproven("stack address stored")
        if st.linked and maybe_local(addr):      # storing such a value is fine: it is the same local on both sides
            raise Unproven("access through an address read from a local")
        for i, b in enumerate(bs):
            st.mem = self.write(st.mem, z3.simplify(addr + i), b)
