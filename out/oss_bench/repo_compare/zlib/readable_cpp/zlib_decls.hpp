// Clean C++17 declarations & helper structs for `zlib` (0 AI / 0 API).
#pragma once
#include "zlib_runtime.hpp"
#include "zlib_recovered_types.hpp"

namespace ssere::repo_zlib::tu_zlib_adler32 {
uint32_t adler32(uint32_t a1, uint64_t a2, uint32_t a3);
uint32_t adler32_combine(uint32_t a1, uint32_t a2, uint32_t a3);
uint32_t adler32_combine64(uint32_t a1, uint32_t a2, uint64_t a3);
uint32_t adler32_simd_built();
uint32_t adler32_z(uint32_t a1, uint64_t a2, uint64_t a3);
} // namespace ssere::repo_zlib::tu_zlib_adler32

namespace ssere::repo_zlib::tu_zlib_compress {
uint32_t compress(uint64_t a1, uint32_t* a2, uint64_t a3, uint32_t a4);
uint32_t compress2(uint64_t a1, uint32_t* a2, uint64_t a3, uint32_t a4, uint32_t a5);
uint32_t compress2_z(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint32_t a5);
uint32_t compressBound(uint64_t a1);
uint64_t compressBound_z(uint64_t a1);
uint32_t compress_z(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
} // namespace ssere::repo_zlib::tu_zlib_compress

namespace ssere::repo_zlib::tu_zlib_crc32 {
uint32_t crc32(uint64_t a1, uint64_t a2, uint32_t a3);
uint32_t crc32_combine(uint32_t a1, uint32_t a2, uint32_t a3);
uint32_t crc32_combine64(uint32_t a1, uint32_t a2, uint64_t a3);
uint32_t crc32_combine_gen(uint32_t a1);
uint32_t crc32_combine_gen64(uint64_t a1);
uint32_t crc32_combine_op(uint32_t a1, uint32_t a2, uint32_t a3);
uint32_t crc32_hw_built();
uint32_t crc32_z(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t get_crc_table();
} // namespace ssere::repo_zlib::tu_zlib_crc32

namespace ssere::repo_zlib::tu_zlib_deflate {
uint64_t deflate(uint64_t a1, uint32_t a2, uint64_t a3, uint64_t a4);
uint32_t deflateBound(uint64_t a1, uint32_t a2);
uint64_t deflateBound_z(uint64_t a1, uint64_t a2);
uint32_t deflateCopy(uint64_t a1, uint64_t a2);
uint32_t deflateEnd(uint64_t a1);
uint32_t deflateGetDictionary(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t deflateInit2_(uint64_t a1, uint32_t a2, uint32_t a3, uint32_t a4, uint32_t a5, uint32_t a6, uint64_t a7, uint32_t a8);
uint32_t deflateInit_(uint64_t a1, uint32_t a2, uint64_t a3, uint32_t a4);
uint32_t deflateParams(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t deflatePending(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t deflatePrime(uint64_t a1, uint32_t a2, uint32_t a3);
uint32_t deflateReset(uint64_t a1);
uint32_t deflateResetKeep(uint64_t a1);
uint32_t deflateSetDictionary(uint64_t a1, uint64_t a2, uint32_t a3);
uint32_t deflateSetHeader(uint64_t a1, uint64_t a2);
uint32_t deflateTune(uint64_t a1, uint32_t a2, uint32_t a3, uint32_t a4, uint32_t a5);
uint32_t deflateUsed(uint64_t a1, uint64_t a2);
uint32_t deflate_fast(uint64_t a1, uint64_t a2);
uint32_t deflate_huff(uint64_t a1, uint64_t a2);
uint32_t deflate_rle(uint64_t a1, uint64_t a2);
uint32_t deflate_slow(uint64_t a1, uint64_t a2);
uint32_t deflate_stored(uint64_t a1, uint64_t a2, uint64_t /*a3*/, uint64_t a4);
uint64_t fill_window(uint64_t a1);
uint64_t flush_pending(uint64_t a1);
uint32_t longest_match(uint64_t a1, uint64_t a2);
uint32_t slide_hash(uint64_t a1);
} // namespace ssere::repo_zlib::tu_zlib_deflate

namespace ssere::repo_zlib::tu_zlib_gzclose {
uint32_t gzclose(uint64_t a1);
} // namespace ssere::repo_zlib::tu_zlib_gzclose

namespace ssere::repo_zlib::tu_zlib_gzlib {
uint64_t __local_stdio_printf_options();
uint64_t gz_error(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t gz_intmax();
uint64_t gz_open(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t gzbuffer(uint64_t a1, uint32_t a2);
void gzclearerr(uint64_t a1);
uint64_t gzdopen(uint32_t a1, uint64_t a2);
uint32_t gzeof(uint64_t a1);
uint64_t gzerror(uint64_t a1, uint64_t a2);
uint32_t gzoffset(uint64_t a1, uint64_t /*a2*/, uint64_t /*a3*/, uint64_t a4);
uint64_t gzoffset64(uint64_t a1, uint64_t /*a2*/, uint64_t /*a3*/, uint64_t a4);
uint64_t gzopen(uint64_t a1, uint64_t a2);
uint64_t gzopen64(uint64_t a1, uint64_t a2);
uint64_t gzopen_w(uint64_t a1, uint64_t a2);
uint32_t gzrewind(uint64_t a1, uint64_t /*a2*/, uint64_t /*a3*/, uint64_t a4);
uint32_t gzseek(uint64_t a1, uint32_t a2, uint32_t a3);
uint64_t gzseek64(uint64_t a1, uint64_t a2, uint32_t a3);
uint32_t gztell(uint64_t a1);
uint64_t gztell64(uint64_t a1);
uint32_t snprintf(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7, uint64_t a8, uint64_t a9, uint64_t a10, uint64_t a11, uint64_t a12);
} // namespace ssere::repo_zlib::tu_zlib_gzlib

namespace ssere::repo_zlib::tu_zlib_gzread {
uint32_t gz_decomp(uint64_t a1);
uint32_t gz_fetch(uint64_t a1);
uint32_t gz_load(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint32_t gz_look(uint64_t a1);
uint64_t gz_read(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t gz_skip(uint64_t a1);
uint32_t gzclose_r(uint64_t a1);
uint64_t gzdirect(uint64_t a1);
uint64_t gzfread(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint32_t gzgetc(uint64_t a1, uint64_t /*a2*/, uint64_t /*a3*/, uint64_t a4);
uint32_t gzgetc_(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint64_t gzgets(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint32_t gzread(uint64_t a1, uint64_t a2, uint32_t a3, uint64_t a4);
uint32_t gzungetc(uint32_t a1, uint64_t a2);
} // namespace ssere::repo_zlib::tu_zlib_gzread

namespace ssere::repo_zlib::tu_zlib_gzwrite {
uint64_t __local_stdio_printf_options();
uint32_t gz_comp(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint32_t gz_init(uint64_t a1);
uint64_t gz_vacate(uint64_t a1);
uint64_t gz_write(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t gz_zero(uint64_t a1);
uint32_t gzclose_w(uint64_t a1);
uint32_t gzflush(uint64_t a1, uint32_t a2);
uint64_t gzfwrite(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint32_t gzprintf(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7, uint64_t a8, uint64_t a9, uint64_t a10, uint64_t a11, uint64_t a12);
uint32_t gzputc(uint64_t a1, uint32_t a2);
uint32_t gzputs(uint64_t a1, uint64_t a2);
uint32_t gzsetparams(uint64_t a1, uint32_t a2, uint32_t a3);
uint32_t gzvprintf(uint64_t a1, uint64_t a2, uint64_t a3);
uint32_t gzwrite(uint64_t a1, uint64_t a2, uint32_t a3);
} // namespace ssere::repo_zlib::tu_zlib_gzwrite

namespace ssere::repo_zlib::tu_zlib_infback {
uint32_t inflateBack(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5);
uint32_t inflateBackEnd(uint64_t a1, uint64_t /*a2*/, uint64_t /*a3*/, uint64_t a4);
uint32_t inflateBackInit_(uint64_t a1, uint32_t a2, uint64_t a3, uint64_t a4, uint32_t a5);
} // namespace ssere::repo_zlib::tu_zlib_infback

namespace ssere::repo_zlib::tu_zlib_inffast {
uint64_t copy_back(uint64_t a1, uint32_t a2, uint32_t a3);
uint32_t inflate_fast(uint64_t a1, uint64_t a2);
} // namespace ssere::repo_zlib::tu_zlib_inffast

namespace ssere::repo_zlib::tu_zlib_inflate {
uint32_t inflate(uint64_t a1, uint32_t a2);
uint64_t inflateCodesUsed(uint64_t a1);
uint32_t inflateCopy(uint64_t a1, uint64_t a2);
uint32_t inflateEnd(uint64_t a1);
uint32_t inflateGetDictionary(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint32_t inflateGetHeader(uint64_t a1, uint64_t a2);
uint32_t inflateInit2_(uint64_t a1, uint32_t a2, uint64_t a3, uint64_t a4);
uint32_t inflateInit_(uint64_t a1, uint64_t a2, uint32_t a3);
uint32_t inflateMark(uint64_t a1);
uint32_t inflatePrime(uint64_t a1, uint32_t a2, uint32_t a3);
uint32_t inflateReset(uint64_t a1);
uint32_t inflateReset2(uint64_t a1, uint32_t a2, uint64_t /*a3*/, uint64_t a4);
uint32_t inflateResetKeep(uint64_t a1);
uint32_t inflateSetDictionary(uint64_t a1, uint64_t a2, uint32_t a3);
uint32_t inflateSync(uint64_t a1);
uint64_t inflateSyncPoint(uint64_t a1);
uint32_t inflateUndermine(uint64_t a1);
uint32_t inflateValidate(uint64_t a1, uint32_t a2);
uint32_t updatewindow(uint64_t a1, uint64_t a2, uint32_t a3);
} // namespace ssere::repo_zlib::tu_zlib_inflate

namespace ssere::repo_zlib::tu_zlib_inftrees {
struct Struct_568e40_a1 {
    uint8_t pad_0[0x70];
    uint64_t field_70;
    uint64_t field_78;
    uint64_t field_80;
};
static_assert(offsetof(Struct_568e40_a1, field_70) == 0x70, "Struct_568e40_a1.field_70");
static_assert(offsetof(Struct_568e40_a1, field_78) == 0x78, "Struct_568e40_a1.field_78");
static_assert(offsetof(Struct_568e40_a1, field_80) == 0x80, "Struct_568e40_a1.field_80");
uint64_t inflate_fixed(Struct_568e40_a1* a1);
uint32_t inflate_table(uint32_t a1, uint64_t a2, uint32_t a3, uint64_t a4, uint64_t a5, uint64_t a6);
} // namespace ssere::repo_zlib::tu_zlib_inftrees

namespace ssere::repo_zlib::tu_zlib_trees {
uint64_t _tr_align(uint64_t a1);
uint32_t _tr_flush_bits(uint64_t a1);
uint64_t _tr_flush_block(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint64_t _tr_init(uint64_t a1);
uint64_t _tr_stored_block(uint64_t a1, uint64_t a2, uint32_t a3, uint32_t a4);
uint64_t _tr_tally(uint64_t a1, uint32_t a2, uint32_t a3);
uint64_t build_tree(uint64_t a1, uint64_t a2);
uint64_t compress_block(uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t init_block(uint64_t a1);
void send_tree(uint64_t a1, uint64_t a2, uint64_t a3);
} // namespace ssere::repo_zlib::tu_zlib_trees

namespace ssere::repo_zlib::tu_zlib_uncompr {
uint32_t uncompress(uint64_t a1, uint32_t* a2, uint64_t a3, uint32_t a4);
uint32_t uncompress2(uint64_t a1, uint32_t* a2, uint64_t a3, uint32_t* a4);
uint32_t uncompress2_z(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
uint32_t uncompress_z(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
} // namespace ssere::repo_zlib::tu_zlib_uncompr

namespace ssere::repo_zlib::tu_zlib_zutil {
uint64_t zError(uint32_t a1);
uint64_t zcalloc(uint64_t /*a1*/, uint64_t a2, uint64_t a3);
void zcfree(uint64_t /*a1*/, uint64_t a2);
uint32_t zlibCompileFlags();
uint64_t zlibVersion();
} // namespace ssere::repo_zlib::tu_zlib_zutil

