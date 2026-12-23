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

// Constants used in NNUE evaluation function

#ifndef NNUE_COMMON_H_INCLUDED
#define NNUE_COMMON_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <type_traits>

#include "../misc.h"
#include "../types.h"

#if defined(USE_AVX2)
    #include <immintrin.h>

#elif defined(USE_SSE41)
    #include <smmintrin.h>

#elif defined(USE_SSSE3)
    #include <tmmintrin.h>

#elif defined(USE_SSE2)
    #include <emmintrin.h>

#elif defined(USE_LASX)
    #include <lasxintrin.h>
    #include <lsxintrin.h>

#elif defined(USE_LSX)
    #include <lsxintrin.h>

#elif defined(USE_NEON)
    #include <arm_neon.h>
#endif

namespace Stockfish::Eval::NNUE {

using BiasType         = i16;
using ThreatWeightType = i8;
using WeightType       = i8;
using IndexType        = u32;

// Version of the evaluation file
constexpr u32 Version = 0x6A448AFAu;

// Constant used in evaluation value calculation
constexpr int WeightScaleBits = 6;
constexpr int FtMaxVal        = 255;
constexpr int HiddenOneVal    = 128;

// Size of cache line (in bytes)
constexpr usize CacheLineSize = 64;

// clang-format off
// Orient a square according to perspective
// Reflect kings on files a..d, so that it lands on e..h
alignas(CacheLineSize) inline constexpr u8 OrientTBL[SQUARE_NB] = {
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
    SQ_H1, SQ_H1, SQ_H1, SQ_H1, SQ_A1, SQ_A1, SQ_A1, SQ_A1,
};
// clang-format on


constexpr usize MaxSimdWidth = 32;

// Type of input feature after conversion
using TransformedFeatureType = u8;

// Round n up to be a multiple of base
template<typename IntType>
constexpr IntType ceil_to_multiple(IntType n, IntType base) {
    return (n + base - 1) / base * base;
}


// Utility to read an integer (signed or unsigned, any size)
// from a stream in little-endian order. We swap the byte order after the read if
// necessary to return a result with the byte ordering of the compiling machine.
template<typename IntType>
inline IntType read_little_endian(std::istream& stream) {
    IntType result;

    if (IsLittleEndian)
        stream.read(reinterpret_cast<char*>(&result), sizeof(IntType));
    else
    {
        u8                            u[sizeof(IntType)];
        std::make_unsigned_t<IntType> v = 0;

        stream.read(reinterpret_cast<char*>(u), sizeof(IntType));
        for (usize i = 0; i < sizeof(IntType); ++i)
            v = (v << 8) | u[sizeof(IntType) - i - 1];

        std::memcpy(&result, &v, sizeof(IntType));
    }

    return result;
}


// Read integers in bulk from a little-endian stream.
// This reads N integers from stream s and puts them in array out.
template<typename IntType>
inline void read_little_endian(std::istream& stream, IntType* out, usize count) {
    if (IsLittleEndian)
        stream.read(reinterpret_cast<char*>(out), sizeof(IntType) * count);
    else
        for (usize i = 0; i < count; ++i)
            out[i] = read_little_endian<IntType>(stream);
}


// The rows of weights that an update of an accumulator subtracts and adds. Both lists begin in the
// middle and grow outwards, so that in the end they lie side by side, whatever their sizes are.
struct RowLists {
    static constexpr int   MaxRows = 32 + 256;  // of each kind
    static constexpr usize RowSize = 1024;

    const i8** removed = rows + MaxRows;  // the row listed last
    const i8** added   = rows + MaxRows;  // behind the row listed last
    const i8*  rows[2 * MaxRows + 8];

    static const i8* row(const i8* weights, usize index) { return weights + index * RowSize; }

#if defined(USE_AVX512ICL)
    // Lists the chosen ones of eight rows. Whole vectors are stored: what is written beyond the
    // ends of the lists does no harm.
    void list(const i8* weights, __m128i numbers, u32 remove, u32 add) {
        static_assert(RowSize == 1 << 10);
        const auto store = [&](const i8** at, __m128i chosen) {
            _mm512_storeu_si512(
              at, _mm512_add_epi64(_mm512_set1_epi64(i64(weights)),
                                   _mm512_slli_epi64(_mm512_cvtepu16_epi64(chosen), 10)));
        };

        const int n = _mm_popcnt_u32(remove);
        store(removed - 8,
              _mm_maskz_expand_epi16(__mmask8(0xFF << (8 - n)),
                                     _mm_maskz_compress_epi16(__mmask8(remove), numbers)));
        removed -= n;

        store(added, _mm_maskz_compress_epi16(__mmask8(add), numbers));
        added += _mm_popcnt_u32(add);
    }
#endif

    // An update walks all of its rows side by side, and what it waits for are their first lines
    static void fetch([[maybe_unused]] const i8* row) {
#if defined(USE_AVX2)
        prefetch(row);
        prefetch(row + CacheLineSize);
#endif
    }

    // So these are fetched as soon as a row is known. With AVX-512 this is done right before the
    // update. ARM is faster with less: the changed threats and pawn pairs, into the second level.
    // So are x86 CPUs without AVX2: a prefetch of a line that is there already takes Ivy Bridge
    // 43 cycles.
    template<bool Changed = false>
    static const i8* fetched_row(const i8* weights, usize index) {
        const i8* r = row(weights, index);
#if defined(USE_AVX2) && !defined(USE_AVX512)
        fetch(r);
#else
        if constexpr (Changed)
            prefetch<PrefetchRw::READ, PrefetchLoc::LOW>(r);
#endif
        return r;
    }

    // Lists the rows of threats and pawn pairs that the other side has listed outside of [begin, end),
    // as this one sees them: each is another one of the same block of four. Four at a time, from the
    // inside outwards, where what is written beyond the ends does no harm.
    void list_turned(const RowLists&  other,
                     const i8* const* begin,
                     const i8* const* end,
                     bool             sameHalf) {
        const std::uintptr_t change = (sameHalf ? 1 : 3) * RowSize;
        const auto           turn   = [&](const i8** to, const i8* const* from) {
            UNROLLED_FOR (int i = 0; i < 4; ++i)
                to[i] =
                  reinterpret_cast<const i8*>(reinterpret_cast<std::uintptr_t>(from[i]) ^ change);
        };

        const i8** const first = removed;
        const i8** const last  = added;
        removed -= begin - other.removed;
        added += other.added - end;

        for (int k = 0; first - k > removed; k += 4)
            turn(first - k - 4, begin - k - 4);
        for (int k = 0; last + k < added; k += 4)
            turn(last + k, end + k);
    }
};

}  // namespace Stockfish::Eval::NNUE

#endif  // #ifndef NNUE_COMMON_H_INCLUDED
