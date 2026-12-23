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

#include "nnue_accumulator.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <new>
#include <type_traits>  // IWYU pragma: keep
#include <utility>      // IWYU pragma: keep

#include "../bitboard.h"
#include "../misc.h"
#include "../position.h"
#include "../types.h"
#include "nnue_architecture.h"
#include "nnue_common.h"
#include "nnue_feature_transformer.h"  // IWYU pragma: keep
#include "simd.h"

namespace Stockfish::Eval::NNUE {

using namespace SIMD;

namespace {

void update_accumulator_incremental(Color                     perspective,
                                    const FeatureTransformer& featureTransformer,
                                    const Square              ksq,
                                    int                       psqBlock,
                                    AccumulatorState&         target_state,
                                    const AccumulatorState&   computed);

void update_accumulator_incremental_both(const FeatureTransformer& featureTransformer,
                                         const Square (&ksq)[COLOR_NB],
                                         const int (&psqBlock)[COLOR_NB],
                                         AccumulatorState&       target_state,
                                         const AccumulatorState& computed);

bool taken_at_once(const Dirties& first, Dirties& second);

void update_accumulator_by_two(Color                     perspective,
                               const FeatureTransformer& featureTransformer,
                               const Square              ksq,
                               int                       psqBlock,
                               AccumulatorState&         target_state,
                               const AccumulatorState&   between,
                               const AccumulatorState&   computed);

void update_accumulator_by_two_both(const FeatureTransformer& featureTransformer,
                                    const Square (&ksq)[COLOR_NB],
                                    const int (&psqBlock)[COLOR_NB],
                                    AccumulatorState&       target_state,
                                    const AccumulatorState& between,
                                    const AccumulatorState& computed);

void update_accumulator_refresh_cache(Color                     perspective,
                                      const FeatureTransformer& featureTransformer,
                                      const Position&           pos,
                                      AccumulatorState&         accumulatorState,
                                      AccumulatorCaches&        cache);

}

const AccumulatorState& AccumulatorStack::latest() const noexcept { return accumulators[size - 1]; }

AccumulatorState& AccumulatorStack::mut_latest() noexcept { return accumulators[size - 1]; }

// Forgets all that was computed, for a new network
void AccumulatorStack::clear() noexcept {
    for (auto& state : accumulators)
        state.computedKey.fill(0);
    reset();
}

void AccumulatorStack::reset() noexcept {
    accumulators[0].dirtyPiece     = {};
    accumulators[0].threatsPending = false;
    new (&accumulators[0].dirtyThreats) DirtyThreats;
    new (&accumulators[0].dirtyPawnPairs) DirtyPawnPairs;

    // No move leads to the root, any key will do that is not the one of a side to be computed
    accumulators[0].key = 1;
    accumulators[0].computedKey.fill(0);
    size = 1;
}

Dirties& AccumulatorStack::push(const Position& pos) noexcept {
    assert(size < MaxSize);
    auto& st       = accumulators[size];
    st.blockBefore = PSQFeatureSet::block_state(pos);
#ifndef USE_AVX512ICL
    new (&st.dirtyThreats) DirtyThreats;
#endif
    new (&st.dirtyPawnPairs) DirtyPawnPairs;
    size++;
    return st;
}

void AccumulatorStack::pop() noexcept {
    assert(size > 1);
    size--;
}

void AccumulatorStack::evaluate(const Position&           pos,
                                const FeatureTransformer& featureTransformer,
                                // Silence spurious warning on GCC 10
                                [[maybe_unused]] AccumulatorCaches& cache) noexcept {
    const usize last_white = find_last_usable_accumulator(WHITE, pos);
    const usize last_black = find_last_usable_accumulator(BLACK, pos);

    if (accumulators[last_white].computed(WHITE) && accumulators[last_black].computed(BLACK))
        forward_update_incremental_both(pos, featureTransformer, last_white, last_black);
    else
    {
        evaluate_side(WHITE, pos, featureTransformer, cache, last_white);
        evaluate_side(BLACK, pos, featureTransformer, cache, last_black);
    }
}

void AccumulatorStack::evaluate_side(Color                     perspective,
                                     const Position&           pos,
                                     const FeatureTransformer& featureTransformer,
                                     AccumulatorCaches&        cache,
                                     usize                     last_usable_accum) noexcept {

    if (accumulators[last_usable_accum].computed(perspective)
        || try_hybrid_update(perspective, pos, featureTransformer, cache, last_usable_accum))
        forward_update_incremental(perspective, pos, featureTransformer, last_usable_accum);

    else
    {
        update_accumulator_refresh_cache(perspective, featureTransformer, pos, mut_latest(), cache);
        backward_update_incremental(perspective, pos, featureTransformer, last_usable_accum);
    }
}

// Find the earliest usable accumulator, this can either be a computed accumulator or the accumulator
// state just after a change that requires full refresh.
usize AccumulatorStack::find_last_usable_accumulator(Color           perspective,
                                                     const Position& pos) const noexcept {
    return find_last_usable_accumulator(perspective, PSQFeatureSet::block(pos, perspective),
                                        size - 1);
}

usize AccumulatorStack::find_last_usable_accumulator(Color perspective,
                                                     int   psqBlock,
                                                     usize idx) const noexcept {

    // All traversed states must use the same block.
    for (usize curr_idx = idx; curr_idx > 0; curr_idx--)
    {
        if (accumulators[curr_idx].computed(perspective))
            return curr_idx;

        const auto& dirtyPiece = accumulators[curr_idx].dirtyPiece;
        const int   before     = accumulators[curr_idx].blockBefore[perspective];

        // Threat feature set refreshes require a king move across the center, i.e.,
        // a subset of halfka refreshes
        if (PSQFeatureSet::requires_refresh(dirtyPiece, perspective, before, psqBlock))
            return curr_idx;
    }

    return 0;
}

void AccumulatorStack::forward_update_incremental(Color                     perspective,
                                                  const Position&           pos,
                                                  const FeatureTransformer& featureTransformer,
                                                  const usize               begin) noexcept {

    forward_update_incremental(perspective, pos.square<KING>(perspective),
                               PSQFeatureSet::block(pos, perspective), featureTransformer, begin,
                               size);

    assert(latest().computed(perspective));
}

void AccumulatorStack::forward_update_incremental(Color                     perspective,
                                                  Square                    ksq,
                                                  int                       psqBlock,
                                                  const FeatureTransformer& featureTransformer,
                                                  const usize               begin,
                                                  const usize               end) noexcept {

    assert(begin < accumulators.size());
    assert(end <= size);
    assert(accumulators[begin].computed(perspective));

    for (usize next = begin + 1; next < end; next++)
    {
        ensure_dirty_threats(accumulators[next]);

        if (next + 1 < end && taken_at_once(accumulators[next], accumulators[next + 1]))
        {
            update_accumulator_by_two(perspective, featureTransformer, ksq, psqBlock,
                                      accumulators[next + 1], accumulators[next],
                                      accumulators[next - 1]);
            ++next;
        }
        else
            update_accumulator_incremental(perspective, featureTransformer, ksq, psqBlock,
                                           accumulators[next], accumulators[next - 1]);
    }
}

void AccumulatorStack::backward_update_incremental(Color                     perspective,
                                                   const Position&           pos,
                                                   const FeatureTransformer& featureTransformer,
                                                   const usize               end) noexcept {

    assert(end < accumulators.size());
    assert(end < size);
    assert(latest().computed(perspective));

    const Square ksq      = pos.square<KING>(perspective);
    const int    psqBlock = PSQFeatureSet::block(pos, perspective);

    for (i64 next = i64(size) - 2; next >= i64(end); next--)
    {
        ensure_dirty_threats(accumulators[next + 1]);
        update_accumulator_incremental(perspective, featureTransformer, ksq, psqBlock,
                                       accumulators[next], accumulators[next + 1]);
    }

    assert(accumulators[end].computed(perspective));
}

void AccumulatorStack::forward_update_incremental_both(const Position&           pos,
                                                       const FeatureTransformer& featureTransformer,
                                                       usize                     white_begin,
                                                       usize black_begin) noexcept {

    assert(white_begin < size);
    assert(black_begin < size);
    assert(accumulators[white_begin].computed(WHITE));
    assert(accumulators[black_begin].computed(BLACK));

    const Square ksq[COLOR_NB]      = {pos.square<KING>(WHITE), pos.square<KING>(BLACK)};
    const int    psqBlock[COLOR_NB] = {PSQFeatureSet::block(pos, WHITE),
                                       PSQFeatureSet::block(pos, BLACK)};
    const usize  shared_begin       = std::max(white_begin, black_begin);

    for (usize next = std::min(white_begin, black_begin) + 1; next < size; ++next)
        ensure_dirty_threats(accumulators[next]);

    // Catch up the lagging perspective, then traverse the common suffix once.
    for (usize next = white_begin + 1; next <= shared_begin; ++next)
        update_accumulator_incremental(WHITE, featureTransformer, ksq[WHITE], psqBlock[WHITE],
                                       accumulators[next], accumulators[next - 1]);
    for (usize next = black_begin + 1; next <= shared_begin; ++next)
        update_accumulator_incremental(BLACK, featureTransformer, ksq[BLACK], psqBlock[BLACK],
                                       accumulators[next], accumulators[next - 1]);

    for (usize next = shared_begin + 1; next < size; ++next)
        if (next + 1 < size && taken_at_once(accumulators[next], accumulators[next + 1]))
        {
            update_accumulator_by_two_both(featureTransformer, ksq, psqBlock,
                                           accumulators[next + 1], accumulators[next],
                                           accumulators[next - 1]);
            ++next;
        }
        else
            update_accumulator_incremental_both(featureTransformer, ksq, psqBlock,
                                                accumulators[next], accumulators[next - 1]);

    assert(latest().computed(WHITE));
    assert(latest().computed(BLACK));
}

namespace {

constexpr IndexType Dimensions = FeatureTransformer::OutputDimensions;

#ifdef USE_RVV

struct Tiling {
    static constexpr int NumRegs = 1;
};

using Tile = vint16m8_t;

sf_always_inline Tile load_tile(IndexType j, const i16* data) {
    usize vl = __riscv_vsetvl_e16m8(Dimensions - j);
    return __riscv_vle16_v_i16m8(data + j, vl);
}

sf_always_inline void store_tile(IndexType j, i16* dest, Tile acc) {
    usize vl = __riscv_vsetvl_e16m8(Dimensions - j);
    __riscv_vse16_v_i16m8(dest + j, acc, vl);
}

sf_always_inline void increment_index(IndexType& j) { j += __riscv_vsetvl_e16m8(Dimensions - j); }

template<int sign>
sf_always_inline Tile apply_feature_single(IndexType j, Tile acc, const i8* data) {
    static_assert(sign == +1 || sign == -1);
    usize     vl         = __riscv_vsetvl_e16m8(Dimensions - j);
    vint8m4_t weight_vec = __riscv_vle8_v_i8m4(data, vl);
    if constexpr (sign == +1)
        acc = __riscv_vwadd_wv_i16m8(acc, weight_vec, vl);
    else
        acc = __riscv_vwsub_wv_i16m8(acc, weight_vec, vl);
    return acc;
}

#else  // VECTOR or non VECTOR

    #ifdef VECTOR

using Tiling = SIMDTiling<Dimensions, Dimensions>;

    #else

// Group adjacent weights so the compiler can vectorize across accumulator lanes.
struct Tiling {
    static constexpr int NumRegs    = Is64Bit ? 32 : 16;
    static constexpr int TileHeight = NumRegs;
    static_assert(Dimensions % TileHeight == 0);
};

using vec_t    = i16;
using vec_i8_t = i8;

        #define vec_add_16(a, b) ((a) + (b))
        #define vec_sub_16(a, b) ((a) - (b))
        #define vec_convert_8_16(a) (i16(a))

    #endif

struct Tile {
    #if defined(__GNUC__) && defined(USE_SSE2)
    // Hold the registers in the 16-bit lane type the additions use. With vec_t, GCC sees two
    // values per register and carries both through the loops, using extra moves and spills.
    typedef u16 Lanes __attribute__((vector_size(sizeof(vec_t))));

    struct Ref {
        Lanes& lanes;
        operator vec_t() const { return vec_t(lanes); }
        void operator=(vec_t v) { lanes = Lanes(v); }
    };

    Lanes inner[Tiling::NumRegs];
    Ref   operator[](int i) { return {inner[i]}; }
    #else
    vec_t inner[Tiling::NumRegs];
    auto& operator[](int i) { return inner[i]; }
    #endif
};

sf_always_inline Tile load_tile(IndexType j, const i16* data) {
    Tile  acc;
    auto* column = reinterpret_cast<const vec_t*>(&data[j]);
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; ++k)
        acc[k] = column[k];
    return acc;
}

sf_always_inline void store_tile(IndexType j, i16* dest, Tile acc) {
    auto* column = reinterpret_cast<vec_t*>(&dest[j]);
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; ++k)
        column[k] = acc[k];
}

sf_always_inline void increment_index(IndexType& j) { j += Tiling::TileHeight; }

// The tile loops below walk all changed weight rows together, one tile at a time,
// and the hardware prefetcher doesn't keep up with that many rows. Prefetch the
// next tile of a row while its current tile is being added. Behind the last tile of
// a row lies another row, and lines of it in the cache would only be in the way.
// Rows of only two tiles (AVX-512) get no lead time from this and are faster without
// it, and so are AMD Zen 1/2, which only get builds without pext.
[[maybe_unused]] sf_always_inline IndexType next_tile(IndexType j) {
    return std::min(j + Tiling::TileHeight, Dimensions - Tiling::TileHeight);
}

    #if defined(USE_PEXT)
constexpr bool PrefetchTiles = Dimensions / Tiling::TileHeight > 2;
    #else
constexpr bool PrefetchTiles = false;
    #endif

[[maybe_unused]] sf_always_inline void prefetch_tile([[maybe_unused]] const i8* tile) {
    if constexpr (PrefetchTiles)
        for (IndexType k = 0; k < Tiling::TileHeight; k += CacheLineSize)
            prefetch(tile + k);
}

    #if !defined(USE_PAIRED_WIDENING_ADD) && !defined(USE_EVEN_ODD_WIDENING)
template<int sign>
sf_always_inline Tile apply_feature_single([[maybe_unused]] IndexType j, Tile acc, const i8* data) {
    static_assert(sign == +1 || sign == -1);
    [[maybe_unused]] auto* column = reinterpret_cast<const vec_i8_t*>(data);
        #ifdef USE_NEON
            #ifdef __GNUC__
    // One address for the whole tile instead of an index for each vector, so that the
    // weights can be loaded two vectors at a time
    asm("" : "+r"(column));
            #endif
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; k += 2)
    {
        vec_i8_t weights = column[k / 2];
            #ifdef __GNUC__
        // Both halves are used, and GCC would load the lower one a second time
        asm("" : "+w"(weights));
            #endif
        if constexpr (sign == +1)
        {
            acc[k]     = vaddw_s8(acc[k], vget_low_s8(weights));
            acc[k + 1] = vaddw_high_s8(acc[k + 1], weights);
        }
        else
        {
            acc[k]     = vsubw_s8(acc[k], vget_low_s8(weights));
            acc[k + 1] = vsubw_high_s8(acc[k + 1], weights);
        }
    }
        #elif defined(USE_LSX) && !defined(USE_LASX)
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; k += 2)
    {
        if constexpr (sign == +1)
        {
            const __m128i weight = __lsx_vld(reinterpret_cast<const void*>(&column[k]), 0);
            acc[k]               = vec_add_16(acc[k], __lsx_vsllwil_h_b(weight, 0));
            acc[k + 1]           = vec_add_16(acc[k + 1], __lsx_vexth_h_b(weight));
        }
        else
        {
            const __m128i weight = __lsx_vld(reinterpret_cast<const void*>(&column[k]), 0);
            acc[k]               = vec_sub_16(acc[k], __lsx_vsllwil_h_b(weight, 0));
            acc[k + 1]           = vec_sub_16(acc[k + 1], __lsx_vexth_h_b(weight));
        }
    }
        #elif defined(USE_SSE2) && !defined(__wasm__) && !defined(__VSX__)
    static_assert(Tiling::NumRegs % 2 == 0);
    prefetch_tile(data - j + next_tile(j));
    const vec_t zero = vec_zero();
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; k += 2)
    {
        // Plain SSE2: one compare gives the sign bytes for both halves
        const vec_t weight = vec_load(reinterpret_cast<const vec_t*>(data) + k / 2);
        const vec_t signs  = _mm_cmpgt_epi8(zero, weight);
        const vec_t lo     = vec_unpacklo_8(weight, signs);
        const vec_t hi     = vec_unpackhi_8(weight, signs);
        if constexpr (sign == +1)
        {
            acc[k]     = vec_add_16(acc[k], lo);
            acc[k + 1] = vec_add_16(acc[k + 1], hi);
        }
        else
        {
            acc[k]     = vec_sub_16(acc[k], lo);
            acc[k + 1] = vec_sub_16(acc[k + 1], hi);
        }
    }
        #else
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; ++k)
        if constexpr (sign == +1)
            acc[k] = vec_add_16(acc[k], vec_convert_8_16(column[k]));
        else
            acc[k] = vec_sub_16(acc[k], vec_convert_8_16(column[k]));
        #endif
    return acc;
}
    #endif

#endif

// Upper limit of the rows to subtract or to add at a time
constexpr int MaxRows = PSQFeatureSet::MaxActiveDimensions + ThreatFeatureSet::MaxActiveDimensions;

static_assert(RowLists::MaxRows == MaxRows && RowLists::RowSize == Dimensions);

#ifdef USE_AVX512ICL

// Writes the addresses of some rows of weights, returns the end of the list. Takes a pointer and
// not the list, as GCC 11 mixes up the bounds of lists of different size (LTO).
sf_always_inline const i8**
append_rows(const i8** rows, const u16* indices, int size, const i8* weights) {
    // Eight at a time, at least once: what is written behind the end does no harm
    static_assert(Dimensions == 1024);
    const __m512i base = _mm512_set1_epi64(i64(weights));
    ROLLED_FOR (int i = 0; i == 0 || i < size; i += 8)
    {
        const __m128i idx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(indices + i));
        _mm512_storeu_si512(
          rows + i, _mm512_add_epi64(base, _mm512_slli_epi64(_mm512_cvtepu16_epi64(idx), 10)));
    }
    return rows + size;
}

#endif

#if defined(USE_PAIRED_WIDENING_ADD)

// The signs of a row and the next one of a list, one byte each and both of them twice, as 32 bits
// can be spread over a vector by the load alone. The signs of a list are read here, beginning at
// MaxRows less the number of rows to subtract.
alignas(CacheLineSize) constexpr auto RowSigns = [] {
    std::array<i32, 2 * MaxRows + 1> signs{};
    for (int i = 0; i < int(signs.size()); ++i)
        signs[i] = i + 1 < MaxRows ? -1 : i < MaxRows ? 0x01FF01FF : 0x01010101;
    return signs;
}();

// Makes the number of rows even
alignas(CacheLineSize) constexpr auto ZeroRow = [] {
    std::array<i8, Dimensions> row{};
    for (auto& weight : row)
        weight = -128;
    return row;
}();

// One vector of a tile of weights. Each is used twice, and GCC would rather load it twice as well,
// which makes the loads the bottleneck. A volatile load is done once, but GCC adds up its address
// with an instruction of its own, up to eight for a pair of rows. A load can do that itself.
template<int K>
sf_always_inline vec_t load_weights(const i8* row, usize j) {
    #if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && !defined(USE_AVX512)
    vec_t       weights;
    const auto& whole = *reinterpret_cast<const i8(*)[Dimensions]>(row);  // what the load may read
        #if defined(USE_AVX2)
    asm("vmovdqa %c3(%1,%2), %0"
        : "=x"(weights)
        : "r"(row), "r"(j), "i"(K * sizeof(vec_t)), "m"(whole));
        #else
    asm("movdqa %c3(%1,%2), %0"
        : "=x"(weights)
        : "r"(row), "r"(j), "i"(K * sizeof(vec_t)), "m"(whole));
        #endif
    return weights;
    #else
    return reinterpret_cast<const volatile vec_t*>(row + j)[K];
    #endif
}

// Adds two rows with their signs, one unpack and one maddubs for each half. The weights are
// stored with an offset of 128, as maddubs wants one unsigned operand.
template<int... K>
sf_always_inline Tile apply_row_pair(Tile      acc,
                                     const i8* row0,
                                     const i8* row1,
                                     usize     j,
                                     vec_t     signs,
                                     std::integer_sequence<int, K...>) {
    static_assert(2 * sizeof...(K) == Tiling::NumRegs);
    const auto apply = [&](auto k) {
        const vec_t w0 = load_weights<k>(row0, j);
        const vec_t w1 = load_weights<k>(row1, j);
        acc[2 * k]     = vec_add_16(acc[2 * k], vec_maddubs_16(vec_unpacklo_8(w0, w1), signs));
        acc[2 * k + 1] = vec_add_16(acc[2 * k + 1], vec_maddubs_16(vec_unpackhi_8(w0, w1), signs));
    };
    (apply(std::integral_constant<int, K>{}), ...);
    return acc;
}

// One tile of an update. While row i is added, prefetch_ahead(i) fetches what is needed later.
template<typename Fetch>
sf_always_inline void add_rows(IndexType        j,
                               const i16*       from,
                               i16*             to,
                               const i8* const* rows,
                               const i32*       signs,
                               int              count,
                               vec_t            offset,
                               const Fetch&     prefetch_ahead) {
    Tile acc = load_tile(j, from);
    UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; ++k)
        acc[k] = vec_add_16(acc[k], offset);

    const usize tile = j;

    ROLLED_FOR (int i = 0; i < count; i += 2)
    {
        prefetch_ahead(i);
        prefetch_ahead(i + 1);
        acc = apply_row_pair(acc, rows[i], rows[i + 1], tile, vec_broadcast_32(signs[i]),
                             std::make_integer_sequence<int, Tiling::NumRegs / 2>{});
    }

    store_tile(j, to, acc);
}

#endif

// All changes of accumulators go through this one function: its code is large, and there is
// nothing to gain from copies for the different kinds of updates that push each other and the
// rest of the search out of the instruction cache.
sf_never_inline void update_accumulator(const i16*                       from,
                                        i16*                             to,
                                        RowLists&                        lists,
                                        [[maybe_unused]] const RowLists* next = nullptr) {
    // First the rows to subtract, then those to add
    const i8** rows    = lists.removed;
    const int  removed = int(&lists.rows[MaxRows] - rows);
    int        count   = int(lists.added - rows);

#if defined(USE_PAIRED_WIDENING_ADD)
    rows[count] = ZeroRow.data();
    count += count & 1;

    const i32*  signs  = &RowSigns[MaxRows - removed];
    const vec_t offset = vec_set_16(i16(128 * (2 * removed - count)));

    #if defined(USE_AVX512)
    // Two large tiles: there is nothing to fetch on the way, and a second copy of the loop costs
    // more than the last tile could bring for the next update
    ROLLED_FOR (int i = 0; i < count; ++i)
        RowLists::fetch(rows[i]);

    ROLLED_FOR (IndexType j = 0; j < Dimensions; increment_index(j))
        add_rows(j, from, to, rows, signs, count, offset, [](int) {});
    #else
    constexpr IndexType LastTile = Dimensions - Tiling::TileHeight;
    ROLLED_FOR (IndexType j = 0; j < LastTile; increment_index(j))
        add_rows(j, from, to, rows, signs, count, offset,
                 [&](int i) { prefetch_tile(rows[i] + next_tile(j)); });

    // The last tile fetches the first lines of the rows of the next update
    if (next)
        add_rows(LastTile, from, to, rows, signs, count, offset,
                 [&](int i) { RowLists::fetch(next->removed[i]); });
    else
        add_rows(LastTile, from, to, rows, signs, count, offset, [](int) {});
    #endif
#elif defined(USE_EVEN_ODD_WIDENING)
    // Every row to subtract goes with one to add, what is left over is multiplied by its sign
    const int   pairs    = std::min(removed, count - removed);
    const int   rest     = count - 2 * pairs;
    const i8**  restRows = &rows[removed > pairs ? pairs : removed + pairs];
    const vec_t sign     = vec_set_8(removed > pairs ? -1 : +1);

    const auto weights = [](const i8* row, IndexType k) {
        return vec_load(reinterpret_cast<const vec_t*>(row) + k / 2);
    };

    ROLLED_FOR (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        Tile acc = load_tile(j, from);

        ROLLED_FOR (int i = 0; i < pairs; ++i)
        {
            const i8 *removedRow = rows[i] + j, *addedRow = rows[removed + i] + j;
            UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; k += 2)
            {
                const vec_t w0 = weights(removedRow, k), w1 = weights(addedRow, k);
                acc[k]     = vec_add_16(acc[k], vec_subw_even(w1, w0));
                acc[k + 1] = vec_add_16(acc[k + 1], vec_subw_odd(w1, w0));
            }
        }

        ROLLED_FOR (int i = 0; i < rest; ++i)
        {
            const i8* row = restRows[i] + j;
            UNROLLED_FOR (IndexType k = 0; k < Tiling::NumRegs; k += 2)
            {
                const vec_t w = weights(row, k);
                acc[k]        = vec_maddw_even(acc[k], w, sign);
                acc[k + 1]    = vec_maddw_odd(acc[k + 1], w, sign);
            }
        }

        store_tile(j, to, acc);
    }
#else
    ROLLED_FOR (IndexType j = 0; j < Dimensions; increment_index(j))
    {
        Tile acc = load_tile(j, from);

        for (int i = 0; i < removed; ++i)
            acc = apply_feature_single<-1>(j, acc, rows[i] + j);
        for (int i = removed; i < count; ++i)
            acc = apply_feature_single<+1>(j, acc, rows[i] + j);

        store_tile(j, to, acc);
    }
#endif
}

// acc += added - removed
void exchange_psq(i16* acc, const i16* removed, const i16* added) {
#if defined(VECTOR)
    ROLLED_FOR (IndexType j = 0; j < Dimensions; j += sizeof(vec_t) / sizeof(i16))
    {
        auto* column = reinterpret_cast<vec_t*>(acc + j);
        *column      = vec_add_16(*column, vec_sub_16(*reinterpret_cast<const vec_t*>(added + j),
                                                      *reinterpret_cast<const vec_t*>(removed + j)));
    }
#else
    for (IndexType j = 0; j < Dimensions; ++j)
        acc[j] = i16(acc[j] + added[j] - removed[j]);
#endif
}

// The target state is the one after the computed state or the one before it
void update_accumulator_incremental(Color                     perspective,
                                    const FeatureTransformer& featureTransformer,
                                    const Square              ksq,
                                    int                       psqBlock,
                                    AccumulatorState&         target_state,
                                    const AccumulatorState&   computed) {

    assert(computed.computed(perspective));
    assert(!target_state.computed(perspective));

    // The size must be enough to contain the largest possible update.
    // That might depend on the feature set and generally relies on the
    // feature set's update cost calculation to be correct and never allow
    // updates with more added/removed features than MaxActiveDimensions.
    const bool              forward = &target_state > &computed;
    const AccumulatorState& later   = forward ? target_state : computed;

    const auto* threatPpWeights = &featureTransformer.threatAndPpWeights[0];
    RowLists    lists;

    PSQFeatureSet::list_changed_rows(perspective, ksq, later.dirtyPiece,
                                     featureTransformer.psq_weights(psqBlock), lists, !forward);
    ThreatFeatureSet::list_changed_rows(perspective, ksq, later.dirtyThreats, threatPpWeights,
                                        lists, !forward);
    PairFeatureSet::list_changed_rows(perspective, ksq, later.dirtyPawnPairs, threatPpWeights,
                                      lists, !forward);

    update_accumulator(computed.accumulation[perspective].data(),
                       target_state.accumulation[perspective].data(), lists);

    target_state.set_computed(perspective);
}

// First the side of the player who moved: most of the threats that change are those of his own
// pieces, and the first row of a block is the one for the side of the attacker
void update_accumulator_incremental_both(const FeatureTransformer& featureTransformer,
                                         const Square (&ksq)[COLOR_NB],
                                         const int (&psqBlock)[COLOR_NB],
                                         AccumulatorState&       target_state,
                                         const AccumulatorState& computed) {

    assert(computed.computed(WHITE));
    assert(computed.computed(BLACK));
    assert(!target_state.computed(WHITE));
    assert(!target_state.computed(BLACK));

    const Color first  = color_of(target_state.dirtyPiece.pc);
    const Color second = ~first;

    const auto* threatPpWeights = &featureTransformer.threatAndPpWeights[0];
    RowLists    lists[2];

    // The rows of the pieces of both sides first: they are the ones that are seldom in the caches,
    // and have the longest way
    for (const Color c : {first, second})
        PSQFeatureSet::list_changed_rows(c, ksq[c], target_state.dirtyPiece,
                                         featureTransformer.psq_weights(psqBlock[c]),
                                         lists[c == second], false);

    const auto removed = lists[0].removed, added = lists[0].added;
    ThreatFeatureSet::list_changed_rows(first, ksq[first], target_state.dirtyThreats,
                                        threatPpWeights, lists[0], false);
    PairFeatureSet::list_changed_rows(first, ksq[first], target_state.dirtyPawnPairs,
                                      threatPpWeights, lists[0], false);

    // The same threats and pawn pairs as the other side sees them
    lists[1].list_turned(lists[0], removed, added, OrientTBL[ksq[WHITE]] == OrientTBL[ksq[BLACK]]);
    *lists[1].added = *lists[1].removed;  // one more is fetched if their number is odd

    update_accumulator(computed.accumulation[first].data(), target_state.accumulation[first].data(),
                       lists[0], &lists[1]);
    update_accumulator(computed.accumulation[second].data(),
                       target_state.accumulation[second].data(), lists[1]);
    target_state.set_computed(first);
    target_state.set_computed(second);
}

// Whether the second move takes the piece that was moved by the first. All that came with this piece
// on its new square goes with it again, and the accumulation in between is seldom asked for later
// on (it is made then), so both moves are one update.
bool taken_at_once(const Dirties& first, Dirties& second) {
    if (first.dirtyPiece.to == SQ_NONE || first.dirtyPiece.to != second.dirtyPiece.remove_sq)
        return false;

    ensure_dirty_threats(second);

    // Room for both lists and for the whole vectors that are stored
#ifdef USE_AVX512ICL
    return first.dirtyThreats.count + second.dirtyThreats.count <= 64;
#else
    return first.dirtyThreats.list.size() + second.dirtyThreats.list.size() <= 80;
#endif
}

// All that two such moves change
struct TwoMoves {
    DirtyPiece     first, second;
    DirtyPawnPairs pawnPairs;
    DirtyThreats   threats;

    TwoMoves(const Dirties& one, const Dirties& two) :
        first(one.dirtyPiece),
        second(two.dirtyPiece) {
        const Piece  pc = first.pc;
        const Square to = first.to;

        first.to         = SQ_NONE;
        second.remove_sq = SQ_NONE;

        for (Color c : {WHITE, BLACK})
        {
            pawnPairs.before[c] = one.dirtyPawnPairs.before[c];
            pawnPairs.after[c]  = two.dirtyPawnPairs.after[c];
        }

        // Neither the threats of the piece on its new square nor those against it
#ifdef USE_AVX512ICL
        int        n      = 0;
        const auto append = [&](const DirtyThreats& list, int begin, int end) {
            const __m512i from   = _mm512_loadu_si512(list.from.data() + begin);
            const __m512i dest   = _mm512_loadu_si512(list.to.data() + begin);
            const __m512i pieces = _mm512_loadu_si512(list.pieces.data() + begin);

            // The bits in which square or piece are others
            const auto other = [&](__m512i squares, int shift) {
                return _mm512_ternarylogic_epi32(
                  _mm512_xor_si512(squares, _mm512_set1_epi8(char(to))),
                  _mm512_xor_si512(pieces, _mm512_set1_epi8(char(pc << shift))),
                  _mm512_set1_epi8(char(0xF << shift)), 0xF8);  // a | (b & c)
            };
            const __mmask64 all  = _bzhi_u64(~u64(0), end - begin);
            const __mmask64 left = _mm512_mask_test_epi8_mask(all, other(from, 4), other(from, 4))
                                 & _mm512_mask_test_epi8_mask(all, other(dest, 0), other(dest, 0));

            _mm512_storeu_si512(threats.from.data() + n, _mm512_maskz_compress_epi8(left, from));
            _mm512_storeu_si512(threats.to.data() + n, _mm512_maskz_compress_epi8(left, dest));
            _mm512_storeu_si512(threats.pieces.data() + n,
                                _mm512_maskz_compress_epi8(left, pieces));
            n += popcount(left);
        };
        append(one.dirtyThreats, 0, one.dirtyThreats.removed);
        append(two.dirtyThreats, 0, two.dirtyThreats.removed);
        threats.removed = n;
        append(one.dirtyThreats, one.dirtyThreats.removed, one.dirtyThreats.count);
        append(two.dirtyThreats, two.dirtyThreats.removed, two.dirtyThreats.count);
        threats.count = n;
        assert(n <= 64);
#else
        const auto raw = [](Piece attacker, Piece victim, Square from, Square dest) {
            return DirtyThreat(attacker, victim, from, dest, false).raw();
        };
        const u32 attacks     = raw(pc, NO_PIECE, to, SQ_A1);
        const u32 attacked    = raw(NO_PIECE, pc, SQ_A1, to);
        const u32 anyAttacks  = raw(Piece(15), NO_PIECE, SQ_H8, SQ_A1);
        const u32 anyAttacked = raw(NO_PIECE, Piece(15), SQ_A1, SQ_H8);

        for (const auto* list : {&one.dirtyThreats.list, &two.dirtyThreats.list})
            for (const auto& threat : *list)
                threats.list.push_back_if(threat, (threat.raw() & anyAttacks) != attacks
                                                    && (threat.raw() & anyAttacked) != attacked);
#endif
    }

    void list_rows_of_pieces(Color        perspective,
                             const Square ksq,
                             const i8*    weights,
                             RowLists&    lists) const {
        PSQFeatureSet::list_changed_rows(perspective, ksq, first, weights, lists, false);
        PSQFeatureSet::list_changed_rows(perspective, ksq, second, weights, lists, false);
    }

    void
    list_other_rows(Color perspective, const Square ksq, const i8* weights, RowLists& lists) const {
        ThreatFeatureSet::list_changed_rows(perspective, ksq, threats, weights, lists, false);
        PairFeatureSet::list_changed_rows(perspective, ksq, pawnPairs, weights, lists, false);
    }
};

// Functions of their own, so that the many updates of a single move pay nothing for these
sf_never_inline void update_accumulator_by_two(Color                     perspective,
                                               const FeatureTransformer& featureTransformer,
                                               const Square              ksq,
                                               int                       psqBlock,
                                               AccumulatorState&         target_state,
                                               const AccumulatorState&   between,
                                               const AccumulatorState&   computed) {
    const TwoMoves moves(between, target_state);
    RowLists       lists;

    moves.list_rows_of_pieces(perspective, ksq, featureTransformer.psq_weights(psqBlock), lists);
    moves.list_other_rows(perspective, ksq, &featureTransformer.threatAndPpWeights[0], lists);
    update_accumulator(computed.accumulation[perspective].data(),
                       target_state.accumulation[perspective].data(), lists);
    target_state.set_computed(perspective);
}

sf_never_inline void update_accumulator_by_two_both(const FeatureTransformer& featureTransformer,
                                                    const Square (&ksq)[COLOR_NB],
                                                    const int (&psqBlock)[COLOR_NB],
                                                    AccumulatorState&       target_state,
                                                    const AccumulatorState& between,
                                                    const AccumulatorState& computed) {
    const TwoMoves moves(between, target_state);
    const Color    first  = color_of(target_state.dirtyPiece.pc);
    const Color    second = ~first;
    RowLists       lists[2];

    // In the same order as for a single move
    for (const Color c : {first, second})
        moves.list_rows_of_pieces(c, ksq[c], featureTransformer.psq_weights(psqBlock[c]),
                                  lists[c == second]);

    const auto removed = lists[0].removed, added = lists[0].added;
    moves.list_other_rows(first, ksq[first], &featureTransformer.threatAndPpWeights[0], lists[0]);
    lists[1].list_turned(lists[0], removed, added, OrientTBL[ksq[WHITE]] == OrientTBL[ksq[BLACK]]);
    *lists[1].added = *lists[1].removed;

    update_accumulator(computed.accumulation[first].data(), target_state.accumulation[first].data(),
                       lists[0], &lists[1]);
    update_accumulator(computed.accumulation[second].data(),
                       target_state.accumulation[second].data(), lists[1]);
    target_state.set_computed(first);
    target_state.set_computed(second);
}

Bitboard get_changed_pieces(const std::array<Piece, SQUARE_NB>& oldPieces,
                            const std::array<Piece, SQUARE_NB>& newPieces) {
#if defined(USE_AVX2)
    static_assert(sizeof(Piece) == 1);
    Bitboard sameBB = 0;

    for (int i = 0; i < 64; i += 32)
    {
        const __m256i old_v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&oldPieces[i]));
        const __m256i new_v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&newPieces[i]));
        const __m256i cmpEqual  = _mm256_cmpeq_epi8(old_v, new_v);
        const u32     equalMask = _mm256_movemask_epi8(cmpEqual);
        sameBB |= static_cast<Bitboard>(equalMask) << i;
    }
    return ~sameBB;
#elif defined(USE_LASX)
    static_assert(sizeof(Piece) == 1);

    Bitboard changed = 0;

    for (int i = 0; i < 64; i += 32)
    {
        const __m256i old_v = __lasx_xvld(reinterpret_cast<const void*>(&oldPieces[i]), 0);
        const __m256i new_v = __lasx_xvld(reinterpret_cast<const void*>(&newPieces[i]), 0);
        const __m256i diff  = __lasx_xvxor_v(old_v, new_v);
        const __m256i mask  = __lasx_xvmsknz_b(diff);
        const auto    lo    = __lasx_xvpickve2gr_d(mask, 0);
        const auto    hi    = __lasx_xvpickve2gr_d(mask, 2);

        changed |= (static_cast<Bitboard>(lo) | (static_cast<Bitboard>(hi) << 16)) << i;
    }

    return changed;
#elif defined(USE_LSX)
    static_assert(sizeof(Piece) == 1);

    Bitboard changed = 0;

    for (int i = 0; i < 64; i += 16)
    {
        const __m128i old_v = __lsx_vld(reinterpret_cast<const void*>(&oldPieces[i]), 0);
        const __m128i new_v = __lsx_vld(reinterpret_cast<const void*>(&newPieces[i]), 0);
        const __m128i diff  = __lsx_vxor_v(old_v, new_v);
        const __m128i mask  = __lsx_vmsknz_b(diff);

        changed |= static_cast<Bitboard>(__lsx_vpickve2gr_d(mask, 0)) << i;
    }

    return changed;
#elif defined(USE_NEON)
    uint8x16x4_t old_v = vld4q_u8(reinterpret_cast<const u8*>(oldPieces.data()));
    uint8x16x4_t new_v = vld4q_u8(reinterpret_cast<const u8*>(newPieces.data()));
    auto         cmp   = [=](const int i) { return vceqq_u8(old_v.val[i], new_v.val[i]); };

    uint8x16_t cmp0_1 = vsriq_n_u8(cmp(1), cmp(0), 1);
    uint8x16_t cmp2_3 = vsriq_n_u8(cmp(3), cmp(2), 1);
    uint8x16_t merged = vsriq_n_u8(cmp2_3, cmp0_1, 2);
    merged            = vsriq_n_u8(merged, merged, 4);
    uint8x8_t sameBB  = vshrn_n_u16(vreinterpretq_u16_u8(merged), 4);

    return ~vget_lane_u64(vreinterpret_u64_u8(sameBB), 0);
#elif defined(USE_SSE2)
    Bitboard sameBB = 0;

    for (int i = 0; i < 64; i += 16)
    {
        const __m128i old_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&oldPieces[i]));
        const __m128i new_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&newPieces[i]));
        const __m128i same  = _mm_cmpeq_epi8(old_v, new_v);

        sameBB |= static_cast<Bitboard>(_mm_movemask_epi8(same)) << i;
    }

    return ~sameBB;
#elif defined(USE_RVV)

    #define IMPL(mx, bx) \
        return __riscv_vmv_x_s_u64m1_u64(__riscv_vreinterpret_v_u8m1_u64m1( \
          __riscv_vreinterpret_v_b##bx##_u8m1(__riscv_vmsne_vv_i8m##mx##_b##bx( \
            __riscv_vle8_v_i8m##mx(reinterpret_cast<const i8*>(oldPieces.data()), 64), \
            __riscv_vle8_v_i8m##mx(reinterpret_cast<const i8*>(newPieces.data()), 64), 64))))


    usize vl = __riscv_vsetvlmax_e8m1();
    if (vl >= 64)
        IMPL(1, 8);
    else if (vl == 32)
        IMPL(2, 4);
    else
        IMPL(4, 2);

    #undef IMPL

#else
    Bitboard changed = 0;

    for (Square sq = SQUARE_ZERO; sq < SQUARE_NB; ++sq)
        changed |= static_cast<Bitboard>(oldPieces[sq] != newPieces[sq]) << sq;

    return changed;
#endif
}

// Brings an entry of the cache up to date with a board
void update_cache_entry(AccumulatorCaches::Entry&           entry,
                        Color                               perspective,
                        Square                              ksq,
                        const std::array<Piece, SQUARE_NB>& pieces,
                        Bitboard                            pieceBB,
                        const WeightType*                   weights) {
    const Bitboard changedBB = get_changed_pieces(entry.pieces, pieces);
    const Bitboard removedBB = changedBB & entry.pieceBB;
    const Bitboard addedBB   = changedBB & pieceBB;

    if (!changedBB)
        return;

    i16* acc = entry.accumulation.data();

    RowLists lists;

#if defined(USE_AVX512ICL)
    PSQFeatureSet::IndexList removed, added;

    PSQFeatureSet::write_indices(entry.pieces, pieces, removedBB, addedBB, perspective, ksq,
                                 removed, added);
    lists.removed -= removed.size();
    append_rows(lists.removed, removed.begin(), removed.ssize(), weights);
    lists.added = append_rows(lists.added, added.begin(), added.ssize(), weights);
#else
    const auto row = [&](Square sq, Piece pc) {
        return RowLists::fetched_row(weights, PSQFeatureSet::make_index(perspective, sq, pc, ksq));
    };

    for (Bitboard r = removedBB; r;)
    {
        const Square sq  = pop_lsb(r);
        *--lists.removed = row(sq, entry.pieces[sq]);
    }

    for (Bitboard a = addedBB; a;)
    {
        const Square sq = pop_lsb(a);
        *lists.added++  = row(sq, pieces[sq]);
    }
#endif

    update_accumulator(acc, acc, lists);

    entry.pieces  = pieces;
    entry.pieceBB = pieceBB;
}

void undo_dirty_piece(const DirtyPiece&             dirtyPiece,
                      std::array<Piece, SQUARE_NB>& pieces,
                      Bitboard&                     pieceBB) {
    if (dirtyPiece.to != SQ_NONE)
    {
        pieces[dirtyPiece.to] = NO_PIECE;
        pieceBB &= ~square_bb(dirtyPiece.to);
    }

    if (dirtyPiece.add_sq != SQ_NONE)
    {
        pieces[dirtyPiece.add_sq] = NO_PIECE;
        pieceBB &= ~square_bb(dirtyPiece.add_sq);
    }

    if (dirtyPiece.remove_sq != SQ_NONE)
    {
        pieces[dirtyPiece.remove_sq] = dirtyPiece.remove_pc;
        pieceBB |= square_bb(dirtyPiece.remove_sq);
    }

    pieces[dirtyPiece.from] = dirtyPiece.pc;
    pieceBB |= square_bb(dirtyPiece.from);
}

// HalfKA data comes from the Finny table entry, while the threats are built
// from the active threat features
void update_accumulator_refresh_cache(Color                     perspective,
                                      const FeatureTransformer& featureTransformer,
                                      const Position&           pos,
                                      AccumulatorState&         accumulator,
                                      AccumulatorCaches&        cache) {

    const int    psqBlock   = PSQFeatureSet::block(pos, perspective);
    const Square ksq        = pos.square<KING>(perspective);
    auto&        entry      = cache[psqBlock][ksq][perspective];
    const auto*  psqWeights = featureTransformer.psq_weights(psqBlock);
    const auto*  thrWeights = &featureTransformer.threatAndPpWeights[0];

    update_cache_entry(entry, perspective, ksq, pos.piece_array(), pos.pieces(), psqWeights);

    accumulator.set_computed(perspective);

    RowLists lists;
    ThreatFeatureSet::list_active_rows(perspective, pos, thrWeights, lists);
    PairFeatureSet::list_active_rows(perspective, pos, thrWeights, lists);
    update_accumulator(entry.accumulation.data(), accumulator.accumulation[perspective].data(),
                       lists);
}

}

// Updates accumulator for a king move or a block change, and also updates the
// accumulator cache for the old and new king position and block.
bool AccumulatorStack::try_hybrid_update(Color                     perspective,
                                         const Position&           pos,
                                         const FeatureTransformer& featureTransformer,
                                         AccumulatorCaches&        cache,
                                         usize                     idx) noexcept {

    constexpr int MIN_PC_COUNT_HYBRID = 15;

    if (idx == 0 || pos.count<ALL_PIECES>() < MIN_PC_COUNT_HYBRID)
        return false;

    auto&       target     = accumulators[idx];
    const auto& dirtyPiece = target.dirtyPiece;

    const Square ksq      = pos.square<KING>(perspective);
    const int    psqBlock = PSQFeatureSet::block(pos, perspective);
    const Square oldKsq   = dirtyPiece.pc == make_piece(perspective, KING) ? dirtyPiece.from : ksq;
    const int    oldBlock = target.blockBefore[perspective];

    if (((int(oldKsq) ^ int(ksq)) & FILE_E) || (oldKsq == ksq && oldBlock == psqBlock))
        return false;

    if (!accumulators[idx - 1].computed(perspective))
    {
        const usize begin = find_last_usable_accumulator(perspective, oldBlock, idx - 1);

        if (!accumulators[begin].computed(perspective))
            return false;

        forward_update_incremental(perspective, oldKsq, oldBlock, featureTransformer, begin, idx);
    }

    auto     pieces  = pos.piece_array();
    Bitboard pieceBB = pos.pieces();

    for (usize i = size - 1; i > idx; --i)
        undo_dirty_piece(accumulators[i].dirtyPiece, pieces, pieceBB);

    assert(accumulators[idx - 1].computed(perspective));
    assert(!target.computed(perspective));

    auto     previousPieces  = pieces;  // copies 64 bytes!
    Bitboard previousPieceBB = pieceBB;
    undo_dirty_piece(dirtyPiece, previousPieces, previousPieceBB);

    auto&       oldEntry      = cache[oldBlock][oldKsq][perspective];
    auto&       newEntry      = cache[psqBlock][ksq][perspective];
    const auto* oldPsqWeights = featureTransformer.psq_weights(oldBlock);
    const auto* psqWeights    = featureTransformer.psq_weights(psqBlock);

    update_cache_entry(oldEntry, perspective, oldKsq, previousPieces, previousPieceBB,
                       oldPsqWeights);
    update_cache_entry(newEntry, perspective, ksq, pieces, pieceBB, psqWeights);

    ensure_dirty_threats(target);

    // Adding the changed threats and pp features to the old accumulator gives (most of) the
    // threats and pp weights that we need
    auto&       toAcc        = target.accumulation[perspective];
    const auto* threatPpBase = &featureTransformer.threatAndPpWeights[0];

    RowLists lists;
    ThreatFeatureSet::list_changed_rows(perspective, ksq, target.dirtyThreats, threatPpBase, lists,
                                        false);
    PairFeatureSet::list_changed_rows(perspective, ksq, target.dirtyPawnPairs, threatPpBase, lists,
                                      false);
    update_accumulator(accumulators[idx - 1].accumulation[perspective].data(), toAcc.data(), lists);

    // But it has a whole bunch of psq weights for the wrong king bucket or block, which we
    // need to replace, with the help of the cached psq accumulations of both
    exchange_psq(toAcc.data(), oldEntry.accumulation.data(), newEntry.accumulation.data());

    target.set_computed(perspective);

    return true;
}

}
