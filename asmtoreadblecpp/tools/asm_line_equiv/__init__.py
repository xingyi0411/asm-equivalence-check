"""asm_line_equiv -- Fast line-by-line + context-window DB assembly equivalence checker.

Separate from the frozen `asm_equiv.py` / `equiv/` Z3 prover.
Reuses existing verified `identical_functions.json`, `proven_pairs.json`,
`c_cpp_migration.json`, and `out/oss_bench/match_check/` outputs as trusted ground truth.
"""
