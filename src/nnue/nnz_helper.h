/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef NNZ_HELPER_H_INCLUDED
#define NNZ_HELPER_H_INCLUDED

#include <array>
#include <utility>

#include "../bitboard.h"
#include "../memory.h"
#include "nnue_common.h"
#include "simd.h"

namespace Stockfish::Eval::NNUE {

template<usize Dimensions>
struct NNZInfo {

#if defined(USE_AVX512)
    unsigned count = 0;
    // indices of non-zero chunks
    u16 nnz[Dimensions / 4];

    #ifdef USE_AVX512ICL
    alignas(64) static constexpr auto Indices = []() {
        std::array<std::array<u16, 32>, 2> indices{};
        for (int i = 0; i < 2; ++i)
        {
            indices[i] = {0, 1, 2,  3,  16, 17, 18, 19, 4,  5,  6,  7,  20, 21, 22, 23,
                          8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31};
            for (u16& m : indices[i])
                m += u16(i * Dimensions / 8);
        }
        return indices;
    }();
    #else
    alignas(64) static constexpr auto Indices = []() {
        std::array<std::array<u32, 16>, 2> indices{};
        for (int i = 0; i < 2; ++i)
        {
            indices[i] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
            for (u32& m : indices[i])
                m += i * Dimensions / 8;
        }
        return indices;
    }();
    #endif

    struct NNZCursor {
        NNZInfo& info;
        __m512i  indices;
        unsigned count;

        NNZCursor(NNZInfo& info_, bool perspective, unsigned count_) :
            info(info_),
            count(count_) {
            indices = _mm512_load_si512(&Indices[perspective]);
        }

        void record2(SIMD::vec_t neurons1, SIMD::vec_t neurons2) {
    #if defined(USE_AVX512ICL)
            const __m512i increment = _mm512_set1_epi16(32);

            // Get a bitmask and gather non zero indices
            const __m512i   inputV01 = _mm512_packs_epi32(neurons1, neurons2);
            const __mmask32 nnzMask  = _mm512_test_epi16_mask(inputV01, inputV01);

            // Avoid _mm512_mask_compressstoreu_epi16() as it's 256 uOps on Zen4
            __m512i nnzIndices = _mm512_maskz_compress_epi16(nnzMask, indices);
            _mm512_storeu_si512(info.nnz + count, nnzIndices);

            count += popcount(nnzMask);
            indices = _mm512_add_epi16(indices, increment);
    #else
            const __m512i increment = _mm512_set1_epi32(16);

            for (auto neurons : {neurons1, neurons2})
            {
                // Get a bitmask and gather non zero indices
                const __mmask16 nnzMask = _mm512_test_epi32_mask(neurons, neurons);
                const __m512i   nnzV    = _mm512_maskz_compress_epi32(nnzMask, indices);
                _mm512_mask_cvtepi32_storeu_epi16(info.nnz + count, 0xFFFF, nnzV);

                count += popcount(nnzMask);
                indices = _mm512_add_epi32(indices, increment);
            }
    #endif
        }

        ~NNZCursor() { info.count = count; }
    };

    NNZCursor make_cursor(bool perspective) { return {*this, perspective, count}; }
#elif defined(USE_RVV)
    usize count = 0;
    u16   nnz[Dimensions];  // indices of non-zero chunks
#else
    // Each 8-bit chunk
    alignas(8) u8 bitset[(Dimensions + 31) / 32];

    #if defined(USE_SUMS_OF_FOUR)
    static_assert(Dimensions == 1024);

    // The positions of the bits of a byte
    alignas(64) static constexpr auto BitPositions = []() {
        std::array<u64, 256> positions{};
        for (usize bits = 0; bits < 256; ++bits)
            for (usize bit = 0, n = 0; bit < 8; ++bit)
                if (bits >> bit & 1)
                    positions[bits] |= u64(bit) << (8 * n++);
        return positions;
    }();

    // The indices of the nonzero blocks, one byte each. The last group of four is filled up with a
    // block of zeros, and up to eight bytes behind the end of the list are overwritten.
    u8  blocks[Dimensions / 4 + 8];
    u8* blocksEnd;
    #endif

    struct NNZCursor {
        u8* out;

    #if defined(USE_SUMS_OF_FOUR)
        NNZInfo& info;
        u8*      list;
        u64      base = 0;

        // Always from the first output to the last
        NNZCursor(NNZInfo& info_, bool) :
            out(info_.bitset),
            info(info_),
            list(info_.blocks) {}

        ~NNZCursor() {
            // If there is no block of zeros, the last group is full
            u64 empty = 0;
            for (usize i = 0; i < sizeof(bitset); i += 8)
                if (const u64 zeros = ~load_as<u64>(info.bitset + i))
                {
                    empty = 8 * i + u64(lsb(zeros));
                    break;
                }
            const u64 fill = empty * 0x0101010101010101ULL;
            std::memcpy(list, &fill, sizeof(fill));
            info.blocksEnd = list;
        }

        void record2(SIMD::vec_t neurons1, SIMD::vec_t neurons2) {
            using namespace SIMD;

            for (const auto neurons : {neurons1, neurons2})
            {
                const unsigned bits      = vec_nnz(neurons);
                const u64      positions = BitPositions[bits] + base;

                *out++ = u8(bits);
                std::memcpy(list, &positions, sizeof(positions));
                list += popcount(bits);
                base += 0x0808080808080808ULL;
            }
        }
    #else
        NNZCursor(NNZInfo& info, bool perspective) {
            out = info.bitset + perspective * Dimensions / 64;
        }

        #if (USE_NEON >= 8)
        // Eight vectors at a time: a chunk is zero if the largest of its bytes is
        void record8(const SIMD::vec_t (&neurons)[8]) {
            alignas(16) static constexpr u8 Bits[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                                        1, 2, 4, 8, 16, 32, 64, 128};

            const auto larger_ones = [&](int i) {
                return vpmaxq_u8(vreinterpretq_u8_s16(neurons[i]),
                                 vreinterpretq_u8_s16(neurons[i + 1]));
            };
            const auto bits_of = [&](int i) {
                const uint8x16_t largest = vpmaxq_u8(larger_ones(i), larger_ones(i + 2));
                return vandq_u8(vtstq_u8(largest, largest), vld1q_u8(Bits));
            };

            uint8x16_t bits = vpaddq_u8(bits_of(0), bits_of(4));
            bits            = vpaddq_u8(bits, bits);
            bits            = vpaddq_u8(bits, bits);
            vst1q_lane_u32(reinterpret_cast<u32*>(out), vreinterpretq_u32_u8(bits), 0);
            out += 4;
        }
        #elif (defined(USE_SSSE3) || defined(USE_LSX) || defined(USE_LASX))
        void record2(SIMD::vec_t neurons1, SIMD::vec_t neurons2) {
            using namespace SIMD;

            #if defined(__wasm__)
            __m128i packed = _mm_packus_epi32(neurons1, neurons2);
            packed         = _mm_packs_epi16(packed, packed);
            *out++         = ~_mm_movemask_epi8(_mm_cmpeq_epi8(packed, _mm_setzero_si128()));
            #else
            auto m1 = vec_nnz(neurons1);
            auto m2 = vec_nnz(neurons2);

            if (sizeof(neurons1) == 16)
            {
                *out++ = m1 + (m2 << 4);
            }
            else
            {
                usize bytes = sizeof(neurons1) / 32;
                memcpy(out, &m1, bytes);
                out += bytes;
                memcpy(out, &m2, bytes);
                out += bytes;
            }
            #endif
        }
        #elif defined(VECTOR)
        void record2(SIMD::vec_t, SIMD::vec_t) {}
        #endif
    #endif
    };

    NNZCursor make_cursor(bool perspective) { return {*this, perspective}; }
#endif
};
}  // namespace Stockfish::Eval::NNUE

#endif
