# Assembly equivalence check

Compares the machine code of five open-source C libraries (xxHash, enet, zlib, lz4, yyjson) with the machine code of C++
that was generated from it, and proves with Z3 that pairs of functions do the same. `asm_equiv.py --self-test` tests the checker.

The libraries belong to their authors; see `licenses/`. The listings and object files here are built from their sources.
