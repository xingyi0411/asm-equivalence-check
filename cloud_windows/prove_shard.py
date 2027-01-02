#!/usr/bin/env python3
"""Verify one gzipped shard of straight-line ASM windows in parallel with Z3 (`smt_window`)."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "asmtoreadblecpp" / "tools"
sys.path.insert(0, str(TOOLS))


def _check_one(rec: dict) -> dict:
    import equiv.base as eb
    import inspect
    if len(inspect.signature(eb.Sig).parameters) == 2:
        _orig_sig = eb.Sig
        eb.Sig = lambda ret, params, *_a, **_kw: _orig_sig(ret, params)
    from asm_line_equiv.smt_window import prove_window_pair
    ok, reason = prove_window_pair(
        rec["orig"],
        rec["cand"],
        orig_tail=rec.get("orig_tail", ()),
        cand_tail=rec.get("cand_tail", ()),
        orig_prefix=rec.get("orig_prefix", ()),
        cand_prefix=rec.get("cand_prefix", ()),
    )
    out = {
        "on_sha": rec["on_sha"],
        "ln_sha": rec["ln_sha"],
        "ctx_radius": rec["ctx_radius"],
        "ends_ret": rec["ends_ret"],
        "flags_live": rec["flags_live"],
        "source_key": rec["source_key"],
        "ok": bool(ok),
        "reason": str(reason),
    }
    if ok and reason != "smt_unsat_guarded":
        out["orig"] = rec["orig"]
        out["cand"] = rec["cand"]
        out["orig_shape"] = rec["orig_shape"]
        out["cand_shape"] = rec["cand_shape"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("CLOUD_JOBS", "4")))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    with gzip.open(args.shard, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    proven = guarded = failed = 0
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as ex, gzip.open(args.out, "wt", encoding="utf-8", compresslevel=6) as out_fh:
        for res in ex.map(_check_one, rows, chunksize=8):
            if res["ok"]:
                if res["reason"] == "smt_unsat_guarded":
                    guarded += 1
                else:
                    proven += 1
            else:
                failed += 1
            out_fh.write(json.dumps(res, separators=(",", ":")) + "\n")

    summary = {
        "shard": args.shard.name,
        "total": len(rows),
        "proven": proven,
        "guarded": guarded,
        "failed": failed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
