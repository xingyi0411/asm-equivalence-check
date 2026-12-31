#!/usr/bin/env python3
"""coff_data.py -- Parse COFF .obj .data/.rdata/.bss symbols AND IMAGE_REL_AMD64_ADDR64
pointer relocations so deterministic repo decompilation emits real, initialized C++ globals
(e.g. ENet `callbacks = { malloc, free, abort }`, `crcTable`, `commandSizes`, `timeBase`).
Zero AI / Zero API.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import det_lifter as dl  # noqa: E402

IMAGE_REL_AMD64_ADDR64 = 1


def extract_symbol_relocs(obj_path: Path | None, read_only: bool = False) -> dict[str, list[tuple[int, str]]]:
    """Return {data_sym_name: [(byte_offset_within_sym, target_sym_name), ...]} for ADDR64 relocs."""
    if not obj_path or not obj_path.is_file():
        return {}
    data = obj_path.read_bytes()
    if len(data) < 20:
        return {}
    _mach, nsec, _ts, symoff, nsym, optsz, _chars = struct.unpack_from("<HHIIIHH", data, 0)
    sec_off = 20 + optsz
    secs: list[tuple[str, int, int, int, int]] = []
    for i in range(nsec):
        name, _vsz, _vaddr, rsz, rptr, relptr, _lptr, nrel, _nl, _fl = struct.unpack_from("<8sIIIIIIHHI", data, sec_off + i * 40)
        nm = name.split(b"\x00", 1)[0].decode("ascii", "replace")
        secs.append((nm, rptr, rsz, relptr, nrel))
    str_off = symoff + nsym * 18

    def _read_sym_name(ent: bytes) -> str:
        z, soff = struct.unpack_from("<II", ent, 0)
        if z == 0:
            end = data.find(b"\x00", str_off + soff)
            return data[str_off + soff : (end if end >= 0 else len(data))].decode("ascii", "replace")
        return ent[:8].split(b"\x00", 1)[0].decode("ascii", "replace")

    sym_names: dict[int, str] = {}
    sec_syms: dict[int, list[tuple[int, str]]] = {}
    i = 0
    while i < nsym and symoff + (i + 1) * 18 <= len(data):
        ent = data[symoff + i * 18 : symoff + (i + 1) * 18]
        sn = _read_sym_name(ent)
        val, secn, _st, _sc, naux = struct.unpack_from("<IhHBB", ent, 8)
        sym_names[i] = sn
        if 1 <= secn <= nsec and sn not in (".data", ".rdata", ".bss", ".text"):
            sec_syms.setdefault(secn, []).append((val, sn))
        i += 1 + naux

    out: dict[str, list[tuple[int, str]]] = {}
    for sec_idx, (sec_nm, _rptr, _rsz, relptr, nrel) in enumerate(secs, start=1):
        if not (sec_nm.startswith(".rdata") or (sec_nm.startswith(".data") and not read_only)):
            continue
        if nrel == 0:
            continue
        # Map every offset in this section to the nearest preceding symbol.
        syms_in_sec = sorted(sec_syms.get(sec_idx, []))
        for r in range(nrel):
            va, symi, rtype = struct.unpack_from("<IIH", data, relptr + r * 10)
            if rtype != IMAGE_REL_AMD64_ADDR64:
                continue
            tgt = sym_names.get(symi, "")
            if not tgt:
                continue
            owner = None
            for sval, sname in syms_in_sec:
                if sval <= va:
                    owner = (sname, va - sval)
            if owner:
                out.setdefault(owner[0], []).append((owner[1], tgt))
            out.setdefault(sec_nm, []).append((va, tgt))
    return out


def read_only_symbols(obj_path: Path) -> set[str]:
    """Names of data that lies in a read-only section and holds no addresses."""
    data = obj_path.read_bytes()
    secs, syms, _names = _sections_and_symbols(data)
    out: set[str] = set()
    for k, (name, _rptr, size, relptr, nrel) in enumerate(secs, 1):
        if not name.startswith(".rdata"):
            continue
        addresses = [struct.unpack_from("<I", data, relptr + 10 * r)[0] for r in range(nrel)]
        inside = sorted((val, n) for n, sec, val, _i in syms if sec == k)
        for val, n in inside:
            end = next((v for v, _n in inside if v > val), size)
            if not n.startswith(".") and not any(val <= at < end for at in addresses):
                out.add(n)
    return out


def _sections_and_symbols(data: bytes) -> tuple[list[tuple[str, int, int, int, int]], list[tuple[str, int, int, int]], dict[int, tuple[str, int, int]]]:
    """Sections as (name, place, size, place of relocations, count), symbols as (name, section, value, index), and symbols by index."""
    _mach, nsec, _ts, symoff, nsym, optsz, _chars = struct.unpack_from("<HHIIIHH", data, 0)
    secs = []
    for i in range(nsec):
        name, _vsz, _va, rsz, rptr, relptr, _lptr, nrel, _nl, flags = struct.unpack_from("<8sIIIIIIHHI", data, 20 + optsz + i * 40)
        if flags & 0x01000000 and nrel == 0xFFFF:       # more relocations than the field can hold: the first one has the count
            nrel = struct.unpack_from("<I", data, relptr)[0]
        secs.append((name.split(b"\0", 1)[0].decode("ascii", "replace"), rptr, rsz, relptr, nrel))
    strs, syms, by_index, i = symoff + nsym * 18, [], {}, 0
    while i < nsym:
        ent = data[symoff + i * 18: symoff + (i + 1) * 18]
        z, off = struct.unpack_from("<II", ent, 0)
        n = data[strs + off: data.find(b"\0", strs + off)] if z == 0 else ent[:8].split(b"\0", 1)[0]
        val, sec, _type, _cls, naux = struct.unpack_from("<IhHBB", ent, 8)
        syms.append((n.decode("ascii", "replace"), sec, val, i))
        by_index[i] = (syms[-1][0], sec, val)
        i += 1 + naux
    return secs, syms, by_index


def jump_tables(obj_path: Path) -> dict[tuple[str, int], list[int]]:
    """(function, offset of the address field that names the table) -> offsets of the targets, all from the start of the function.
    A table is a row of 4-byte distances with a relocation each; it ends where the next one starts or the relocations end."""
    data = obj_path.read_bytes()
    secs, syms, by_index = _sections_and_symbols(data)
    relocs = {k + 1: {va: (symi, typ) for va, symi, typ in (struct.unpack_from("<IIH", data, s[3] + r * 10) for r in range(s[4]))} for k, s in enumerate(secs)}
    uses = []
    for k, (name, rptr, _rsz, _relptr, _nrel) in enumerate(secs, 1):
        if name.startswith(".text"):
            for va, (symi, typ) in relocs[k].items():
                _n, sec, val = by_index[symi]
                if typ == 4 and 1 <= sec <= len(secs) and secs[sec - 1][0].startswith(".rdata"):
                    uses.append((k, va, sec, val + struct.unpack_from("<i", data, rptr + va)[0]))
    starts = {(sec, off) for _k, _va, sec, off in uses}
    out: dict[tuple[str, int], list[int]] = {}
    for k, va, sec, off in uses:
        owner = max(((v, n) for n, s, v, _i in syms if s == k and v <= va and not n.startswith(".")), default=None)
        targets, at = [], off
        while owner and (at == off or (sec, at) not in starts) and at in relocs[sec] and relocs[sec][at][1] == 4 and by_index[relocs[sec][at][0]][1] == k:
            targets.append(by_index[relocs[sec][at][0]][2] + struct.unpack_from("<i", data, secs[sec - 1][1] + at)[0] - 4 * ((at - off) // 4 + 1) - owner[0])
            at += 4
        if targets:
            out[owner[1], va - owner[0]] = targets
    return out


def format_unit_global_decl(
    var_name: str,
    sym_name: str,
    obj_path: Path | None,
    *,
    min_size: int = 64,
    fn_resolver=None,
) -> tuple[str, list[str]]:
    """Emit C++17 global byte array declaration + optional runtime pointer patch statements."""
    data_syms = dl._coff_load_data_symbols(obj_path)
    sym_sizes = dl._coff_load_symbol_sizes(obj_path)
    raw = data_syms.get(sym_name, b"")
    need = ((max(len(raw), sym_sizes.get(sym_name, 0), min_size)) + 15) & ~15
    decl = dl._format_byte_init(raw, var_name, need)
    patches: list[str] = []
    relocs = extract_symbol_relocs(obj_path).get(sym_name, [])
    for off, tgt in relocs:
        if off + 8 > need:
            continue
        resolved = fn_resolver(tgt) if fn_resolver is not None else None
        if not resolved:
            print(f"UNRESOLVED_POINTER {var_name}+0x{off:x} -> {tgt}", file=sys.stderr)
        else:
            addend = int.from_bytes(raw[off : off + 8], "little")   # the object file keeps the offset into the target here
            patches.append(
                f"    {{ uint64_t _p = reinterpret_cast<uint64_t>({resolved}){f' + 0x{addend:x}' if addend else ''}; "
                f"std::memcpy({var_name} + 0x{off:x}, &_p, 8); }}"
            )
    return decl, patches
