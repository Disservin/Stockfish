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

#include "pp_3wide.h"

#include <algorithm>
#include <cassert>
#include <cstdint>

#include "../../bitboard.h"
#include "../../misc.h"
#include "../../position.h"
#include "../../types.h"
#include "../nnue_common.h"

namespace Stockfish::Eval::NNUE::Features {

static constexpr IndexType make_pawn_id(Color color, Square square) {
    assert(square >= SQ_A2 && square <= SQ_H7);
    return 48 * int(color) + square - SQ_A2;
}

static constexpr IndexType pp_idx(IndexType a, IndexType b) {
    const IndexType hi = std::max(a, b);
    const IndexType lo = std::min(a, b);
    return hi * (hi - 1) / 2 + lo + PP_3Wide::IndexBase;
}

#ifdef USE_AVX512ICL
static inline __m256i pp_idx_epi16(__m256i a, __m256i b) {
    const __m256i hi   = _mm256_max_epu16(a, b);
    const __m256i lo   = _mm256_min_epu16(a, b);
    const __m256i prod = _mm256_mullo_epi16(hi, _mm256_sub_epi16(hi, _mm256_set1_epi16(1)));
    return _mm256_add_epi16(_mm256_add_epi16(_mm256_srli_epi16(prod, 1), lo),
                            _mm256_set1_epi16(i16(PP_3Wide::IndexBase)));
}
#endif

#ifdef USE_AVX512ICL

template<usize N>
static void append_indices_impl(Color perspective,
                                const Square (&ksq)[N],
                                Bitboard updated,
                                Bitboard pawnsW,
                                Bitboard pawnsB,
                                PP_3Wide::IndexList* const (&out)[N],
                                const ThreatWeightType*,
                                IndexType) {
    static_assert(N == 1 || N == 2);

    if (!updated)
        return;

    u8 orientation[N];
    for (usize i = 0; i < N; ++i)
        orientation[i] = OrientTBL[ksq[i]] ^ u8(56 * (perspective ^ i));

    __m512i ids[N];
    for (usize i = 0; i < N; ++i)
    {
        const Bitboard enemy    = (perspective ^ i) == WHITE ? pawnsB : pawnsW;
        const __m512i  adjusted = _mm512_sub_epi8(
          _mm512_xor_si512(AllSquares, _mm512_set1_epi8(orientation[i])), _mm512_set1_epi8(8));
        ids[i] = _mm512_mask_add_epi8(adjusted, enemy, adjusted, _mm512_set1_epi8(48));
    }

    // Enumerate changed pawns and their partners once for all requested perspectives.
    const Bitboard unchanged = (pawnsW | pawnsB) & ~updated;
    for (Bitboard u = updated; u;)
    {
        const Square   a        = pop_lsb(u);
        const Bitboard partners = pawn_pair_bb(a) & (unchanged | u);
        if (!partners)
            continue;

        const int n = popcount(partners);
        assert(n <= 16);

        for (usize i = 0; i < N; ++i)
        {
            const Bitboard enemy = (perspective ^ i) == WHITE ? pawnsB : pawnsW;
            const u16      aId   = u16(((u8(a) ^ orientation[i]) - 8) + ((enemy & a) ? 48 : 0));
            const __m256i  pids  = _mm256_cvtepu8_epi16(
              _mm512_castsi512_si128(_mm512_maskz_compress_epi8(partners, ids[i])));
            const __m256i feats = pp_idx_epi16(_mm256_set1_epi16(aId), pids);
            // Position::set material limits bound refresh lists to 232 entries:
            // 80 + 8 * (16 - P) + 2 * P + P * (P - 1) / 2, for P <= 16 pawns.
            // Updates have at most 96 threats + 120 pairs. Both fit in 256 entries
            // including the 15 extra lanes written by an unmasked store.
            _mm256_storeu_epi16(out[i]->make_space(n), feats);
        }
    }
}

template<usize N>
static void append_changed_indices_impl(Color perspective,
                                        const Square (&ksq)[N],
                                        const PP_3Wide::DiffType& diff,
                                        PP_3Wide::IndexList* const (&removed)[N],
                                        PP_3Wide::IndexList* const (&added)[N],
                                        const ThreatWeightType* prefetchBase,
                                        IndexType               prefetchStride) {
    const Bitboard whiteBefore = diff.before[WHITE];
    const Bitboard blackBefore = diff.before[BLACK];
    const Bitboard whiteAfter  = diff.after[WHITE];
    const Bitboard blackAfter  = diff.after[BLACK];

    if (whiteBefore == whiteAfter && blackBefore == blackAfter)
        return;

    append_indices_impl<N>(perspective, ksq,
                           (whiteAfter & ~whiteBefore) | (blackAfter & ~blackBefore), whiteAfter,
                           blackAfter, added, prefetchBase, prefetchStride);
    append_indices_impl<N>(perspective, ksq,
                           (whiteBefore & ~whiteAfter) | (blackBefore & ~blackAfter), whiteBefore,
                           blackBefore, removed, prefetchBase, prefetchStride);
}

void PP_3Wide::append_active_indices(Color perspective, const Position& pos, IndexList& active) {
    const Bitboard white = pos.pieces(WHITE, PAWN);
    const Bitboard black = pos.pieces(BLACK, PAWN);
    append_indices_impl<1>(perspective, {pos.square<KING>(perspective)}, white | black, white,
                           black, {&active}, nullptr, 0);
}

void PP_3Wide::append_changed_indices(Color                   perspective,
                                      Square                  ksq,
                                      const DiffType&         diff,
                                      IndexList&              removed,
                                      IndexList&              added,
                                      const ThreatWeightType* prefetchBase,
                                      IndexType               prefetchStride) {
    append_changed_indices_impl<1>(perspective, {ksq}, diff, {&removed}, {&added}, prefetchBase,
                                   prefetchStride);
}

void PP_3Wide::append_changed_indices_both(Square                  white_ksq,
                                           Square                  black_ksq,
                                           const DiffType&         diff,
                                           IndexList&              white_removed,
                                           IndexList&              white_added,
                                           IndexList&              black_removed,
                                           IndexList&              black_added,
                                           const ThreatWeightType* prefetchBase,
                                           IndexType               prefetchStride) {
    append_changed_indices_impl<2>(WHITE, {white_ksq, black_ksq}, diff,
                                   {&white_removed, &black_removed}, {&white_added, &black_added},
                                   prefetchBase, prefetchStride);
}

#else

namespace {

// Calls push(perspective number, index) for the pairs of the updated pawns with each other and with
// the unchanged ones. The changed pawns and their partners are enumerated once for all perspectives.
template<int N, typename Push>
sf_always_inline void for_each_pair(Color perspective,
                                    const Square (&ksq)[N],
                                    Bitboard updated,
                                    Bitboard pawnsW,
                                    Bitboard pawnsB,
                                    Push     push) {
    static_assert(N == 1 || N == 2);

    u8 orientation[N];
    for (int i = 0; i < N; ++i)
        orientation[i] = OrientTBL[ksq[i]] ^ u8(56 * (perspective ^ i));

    const Bitboard unchanged = (pawnsW | pawnsB) & ~updated;
    for (Bitboard u = updated; u;)
    {
        const Square   a        = pop_lsb(u);
        const Bitboard partners = pawn_pair_bb(a) & (unchanged | u);
        const Color    aCol     = (pawnsB & a) ? BLACK : WHITE;

        IndexType aId[N];
        for (int i = 0; i < N; ++i)
            aId[i] = make_pawn_id(Color(aCol ^ perspective ^ i), Square(u8(a) ^ orientation[i]));

        const auto pairs = [&](Bitboard others, Color color) {
            while (others)
            {
                const Square to = pop_lsb(others);
                for (int i = 0; i < N; ++i)
                    push(i, pp_idx(aId[i], make_pawn_id(Color(color ^ perspective ^ i),
                                                        Square(u8(to) ^ orientation[i]))));
            }
        };

        pairs(pawnsB & partners, BLACK);
        pairs(pawnsW & partners, WHITE);
    }
}

template<int N>
sf_always_inline void list_changed_rows_impl(Color perspective,
                                             const Square (&ksq)[N],
                                             const PP_3Wide::DiffType& diff,
                                             const ThreatWeightType*   weights,
                                             RowLists* const (&lists)[N],
                                             bool takeBack) {
    const auto& before = takeBack ? diff.after : diff.before;
    const auto& after  = takeBack ? diff.before : diff.after;

    if (before[WHITE] == after[WHITE] && before[BLACK] == after[BLACK])
        return;

    const auto row = [&](IndexType index) {
        const i8* r = RowLists::row(weights, index);
        prefetch<PrefetchRw::READ, PrefetchLoc::LOW>(r);
        return r;
    };

    for_each_pair<N>(
      perspective, ksq, (after[WHITE] & ~before[WHITE]) | (after[BLACK] & ~before[BLACK]),
      after[WHITE], after[BLACK], [&](int i, IndexType index) { *lists[i]->added++ = row(index); });
    for_each_pair<N>(perspective, ksq,
                     (before[WHITE] & ~after[WHITE]) | (before[BLACK] & ~after[BLACK]),
                     before[WHITE], before[BLACK],
                     [&](int i, IndexType index) { *--lists[i]->removed = row(index); });
}

}  // namespace

void PP_3Wide::list_active_rows(Color                   perspective,
                                const Position&         pos,
                                const ThreatWeightType* weights,
                                RowLists&               lists) {
    const Bitboard white = pos.pieces(WHITE, PAWN);
    const Bitboard black = pos.pieces(BLACK, PAWN);

    for_each_pair<1>(perspective, {pos.square<KING>(perspective)}, white | black, white, black,
                     [&](int, IndexType index) { *lists.added++ = RowLists::row(weights, index); });
}

void PP_3Wide::list_changed_rows(Color                   perspective,
                                 Square                  ksq,
                                 const DiffType&         diff,
                                 const ThreatWeightType* weights,
                                 RowLists&               lists,
                                 bool                    takeBack) {
    list_changed_rows_impl<1>(perspective, {ksq}, diff, weights, {&lists}, takeBack);
}

void PP_3Wide::list_changed_rows_both(Square                  white_ksq,
                                      Square                  black_ksq,
                                      const DiffType&         diff,
                                      const ThreatWeightType* weights,
                                      RowLists&               white_lists,
                                      RowLists&               black_lists) {
    list_changed_rows_impl<2>(WHITE, {white_ksq, black_ksq}, diff, weights,
                              {&white_lists, &black_lists}, false);
}

#endif

}  // namespace Stockfish::Eval::NNUE::Features
