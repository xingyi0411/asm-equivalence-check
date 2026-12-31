// Clean C++17 declarations & helper structs for `xxHash` (0 AI / 0 API).
#pragma once
#include "xxHash_runtime.hpp"
#include "xxHash_recovered_types.hpp"

namespace ssere::repo_xxHash::tu_xxhash_core {
uint64_t XXH128(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
struct Struct_1b4bf2_a1 {
    uint64_t field_0;
    uint64_t field_8;
};
static_assert(offsetof(Struct_1b4bf2_a1, field_0) == 0x0, "Struct_1b4bf2_a1.field_0");
static_assert(offsetof(Struct_1b4bf2_a1, field_8) == 0x8, "Struct_1b4bf2_a1.field_8");
struct Struct_1b4bf2_a2 {
    uint64_t field_0;
    uint64_t field_8;
};
static_assert(offsetof(Struct_1b4bf2_a2, field_0) == 0x0, "Struct_1b4bf2_a2.field_0");
static_assert(offsetof(Struct_1b4bf2_a2, field_8) == 0x8, "Struct_1b4bf2_a2.field_8");
uint64_t XXH128_canonicalFromHash(Struct_1b4bf2_a1* a1, Struct_1b4bf2_a2* a2);
uint32_t XXH128_cmp(uint64_t a1, uint64_t a2);
struct Struct_7a554b_a2 {
    uint64_t field_0;
    uint64_t field_8;
};
static_assert(offsetof(Struct_7a554b_a2, field_0) == 0x0, "Struct_7a554b_a2.field_0");
static_assert(offsetof(Struct_7a554b_a2, field_8) == 0x8, "Struct_7a554b_a2.field_8");
uint64_t XXH128_hashFromCanonical(uint64_t a1, const Struct_7a554b_a2* a2);
uint64_t XXH128_isEqual(uint64_t a1, uint64_t a2);
uint32_t XXH32(uint64_t a1, uint64_t a2, uint32_t a3);
void XXH32_canonicalFromHash(uint32_t* a1, uint32_t a2);
void XXH32_copyState(uint64_t a1, uint64_t a2);
uint64_t XXH32_createState();
uint32_t XXH32_digest(uint64_t a1);
uint32_t XXH32_freeState(uint64_t a1);
uint32_t XXH32_hashFromCanonical(const uint32_t* a1);
uint32_t XXH32_reset(uint64_t a1, uint32_t a2);
uint32_t XXH32_update(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t XXH3_128bits(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t XXH3_128bits_digest(uint64_t a1, uint64_t a2);
uint32_t XXH3_128bits_reset(uint64_t a1);
uint32_t XXH3_128bits_reset_withSecret(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint32_t XXH3_128bits_reset_withSecretandSeed(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint32_t XXH3_128bits_reset_withSeed(uint64_t a1, uint64_t a2);
uint32_t XXH3_128bits_update(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t XXH3_128bits_withSecret(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5);
uint64_t XXH3_128bits_withSecretandSeed(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6);
uint64_t XXH3_128bits_withSeed(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint64_t XXH3_64bits(uint64_t a1, uint64_t a2);
uint64_t XXH3_64bits_digest(uint64_t a1);
uint32_t XXH3_64bits_reset(uint64_t a1);
uint32_t XXH3_64bits_reset_withSecret(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint32_t XXH3_64bits_reset_withSecretandSeed(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint32_t XXH3_64bits_reset_withSeed(uint64_t a1, uint64_t a2);
uint32_t XXH3_64bits_update(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t XXH3_64bits_withSecret(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint64_t XXH3_64bits_withSecretandSeed(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5);
uint64_t XXH3_64bits_withSeed(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t XXH3_copyState(uint64_t a1, uint64_t a2);
uint64_t XXH3_createState();
struct Struct_12da28_a2 {
    uint64_t field_0;
    uint64_t field_8;
    uint64_t field_10;
    uint64_t field_18;
    uint64_t field_20;
    uint64_t field_28;
    uint64_t field_30;
    uint64_t field_38;
};
static_assert(offsetof(Struct_12da28_a2, field_0) == 0x0, "Struct_12da28_a2.field_0");
static_assert(offsetof(Struct_12da28_a2, field_8) == 0x8, "Struct_12da28_a2.field_8");
static_assert(offsetof(Struct_12da28_a2, field_10) == 0x10, "Struct_12da28_a2.field_10");
static_assert(offsetof(Struct_12da28_a2, field_18) == 0x18, "Struct_12da28_a2.field_18");
static_assert(offsetof(Struct_12da28_a2, field_20) == 0x20, "Struct_12da28_a2.field_20");
static_assert(offsetof(Struct_12da28_a2, field_28) == 0x28, "Struct_12da28_a2.field_28");
static_assert(offsetof(Struct_12da28_a2, field_30) == 0x30, "Struct_12da28_a2.field_30");
static_assert(offsetof(Struct_12da28_a2, field_38) == 0x38, "Struct_12da28_a2.field_38");
uint64_t XXH3_finalizeLong_128b(uint64_t a1, const Struct_12da28_a2* a2, uint64_t a3, uint64_t a4, uint64_t a5);
uint32_t XXH3_freeState(uint64_t a1);
uint32_t XXH3_generateSecret(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint64_t XXH3_generateSecret_fromSeed(uint64_t a1, uint64_t a2);
uint64_t XXH3_hashLong_128b_default(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t XXH3_hashLong_128b_withSecret(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5);
uint64_t XXH3_hashLong_128b_withSeed(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint64_t XXH3_hashLong_64b_default(uint64_t a1, uint64_t a2);
uint64_t XXH3_hashLong_64b_withSecret(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint64_t XXH3_hashLong_64b_withSeed(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t XXH3_len_129to240_128b(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5);
uint64_t XXH3_len_129to240_64b(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
void XXH3_update_regular(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t XXH64(uint64_t a1, uint64_t a2, uint64_t a3);
void XXH64_canonicalFromHash(uint64_t* a1, uint64_t a2);
uint64_t XXH64_copyState(uint64_t a1, uint64_t a2);
uint64_t XXH64_createState();
uint64_t XXH64_digest(uint64_t a1);
uint32_t XXH64_freeState(uint64_t a1);
uint64_t XXH64_hashFromCanonical(const uint64_t* a1);
uint32_t XXH64_reset(uint64_t a1, uint64_t a2);
uint32_t XXH64_update(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t XXH_versionNumber();
} // namespace ssere::repo_xxHash::tu_xxhash_core

