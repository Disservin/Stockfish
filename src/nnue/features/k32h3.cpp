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

//Definition of input features K32H3 of NNUE evaluation function

#include "k32h3.h"

#include <array>

#if defined(USE_AVX512ICL)
    #include "../../bitboard.h"
#endif
#include "../../misc.h"
#include "../../position.h"
#include "../../types.h"
#include "../nnue_common.h"

namespace Stockfish::Eval::NNUE::Features {

#if defined(USE_AVX512ICL)
void K32H3::write_indices(const std::array<Piece, SQUARE_NB>& oldPieces,
                          const std::array<Piece, SQUARE_NB>& newPieces,
                          Bitboard                            removedBB,
                          Bitboard                            addedBB,
                          Color                               perspective,
                          Square                              ksq,
                          IndexList&                          removed,
                          IndexList&                          added) {

    auto* write_removed = removed.make_space(popcount(removedBB));
    auto* write_added   = added.make_space(popcount(addedBB));

    const __m512i vecOldPieces = _mm512_loadu_si512(oldPieces.data());
    const __m512i vecNewPieces = _mm512_loadu_si512(newPieces.data());

    // PieceSquareIndex and KingBuckets are multiples of 64, while s and orient use only the low
    // six bits. Therefore no carry crosses bit 6, and
    // (s ^ orient) + psi[pc] + kingBucket == s ^ (psi[pc] + kingBucket + orient),
    // allowing the orientation to be folded into the per-piece lookup offset.
    const u16     flip       = 56 * perspective;
    const u16     orient     = u16(OrientTBL[ksq]) ^ flip;
    const u16     kingBucket = u16(KingBuckets[int(ksq) ^ flip]);
    const __m512i psi =
      _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) PieceSquareIndex[perspective]));
    const __m512i psi_plus_offset =
      _mm512_add_epi16(psi, _mm512_set1_epi16(u16(kingBucket + orient)));

    __m512i removed_squares = _mm512_maskz_compress_epi8(removedBB, AllSquares);
    __m512i added_squares   = _mm512_maskz_compress_epi8(addedBB, AllSquares);
    __m512i removed_pieces  = _mm512_maskz_compress_epi8(removedBB, vecOldPieces);
    __m512i added_pieces    = _mm512_maskz_compress_epi8(addedBB, vecNewPieces);

    removed_squares = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(removed_squares));
    added_squares   = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(added_squares));
    removed_pieces  = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(removed_pieces));
    added_pieces    = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(added_pieces));

    const __m512i removed_indices =
      _mm512_xor_si512(removed_squares, _mm512_permutexvar_epi16(removed_pieces, psi_plus_offset));
    const __m512i added_indices =
      _mm512_xor_si512(added_squares, _mm512_permutexvar_epi16(added_pieces, psi_plus_offset));

    _mm512_storeu_si512(write_removed, removed_indices);
    _mm512_storeu_si512(write_added, added_indices);
}
#endif

// The offsets of all pieces for a given perspective and king position

const std::array<u16, PIECE_NB>& K32H3::piece_offsets(Color perspective, Square ksq) {
    alignas(64) static constexpr auto offsets = [] {
        std::array<std::array<u16, PIECE_NB>, COLOR_NB * SQUARE_NB> table{};
        for (int c = 0; c < COLOR_NB; ++c)
            for (int sq = 0; sq < SQUARE_NB; ++sq)
            {
                const u16 flip       = 56 * c;
                const u16 orient     = u16(OrientTBL[sq]) ^ flip;
                const u16 kingBucket = u16(KingBuckets[sq ^ flip]);
                for (int pieceIndex = 0; pieceIndex < PIECE_NB; ++pieceIndex)
                    table[c * SQUARE_NB + sq][pieceIndex] =
                      PieceSquareIndex[c][pieceIndex] + kingBucket + orient;
            }
        return table;
    }();

    return offsets[perspective * SQUARE_NB + ksq];
}

// Index of a feature within its block for a given king position and another piece on
// some square

IndexType K32H3::make_index(Color perspective, Square s, Piece pc, Square ksq) {
    return IndexType(s) ^ piece_offsets(perspective, ksq)[pc];
}

#ifdef USE_AVX512ICL
// All changed indices of one or both perspectives, from one vector: no branches on the kind of the
// move. The lists are read back as vectors right away, and a vector cannot be loaded from single
// indices that are still in the store queue.
template<int N>
sf_always_inline void append_changed_indices_vector(const u16* const (&offsets)[N],
                                                    const DirtyPiece& diff,
                                                    K32H3::IndexList* const (&removed)[N],
                                                    K32H3::IndexList* const (&added)[N]) {
    static_assert(sizeof(DirtyPiece) == 7 && offsetof(DirtyPiece, from) == 1
                  && offsetof(DirtyPiece, to) == 2 && offsetof(DirtyPiece, remove_sq) == 3
                  && offsetof(DirtyPiece, add_sq) == 4 && offsetof(DirtyPiece, remove_pc) == 5
                  && offsetof(DirtyPiece, add_pc) == 6 && SQ_NONE == 64);

    // Lanes: from, remove_sq, to, add_sq
    const __m128i dirty   = _mm_maskz_loadu_epi8(0x7F, &diff);
    const __m128i squares = _mm_shuffle_epi8(dirty, _mm_set_epi64x(-1, i64(0xFF04FF02FF03FF01)));
    const __m128i pieces  = _mm_shuffle_epi8(dirty, _mm_set_epi64x(-1, i64(0xFF06FF00FF05FF00)));

    const u32 valid       = _mm_testn_epi16_mask(squares, _mm_set1_epi16(SQ_NONE));
    const int removeCount = popcount(valid & 0x3);
    const int addCount    = popcount(valid & 0xC);

    for (int i = 0; i < N; ++i)
    {
        const __m256i table   = _mm256_load_si256(reinterpret_cast<const __m256i*>(offsets[i]));
        const __m256i offset  = _mm256_permutexvar_epi16(_mm256_castsi128_si256(pieces), table);
        const __m128i indices = _mm_xor_si128(squares, _mm256_castsi256_si128(offset));

        _mm_storeu_si128(reinterpret_cast<__m128i*>(removed[i]->make_space(removeCount)), indices);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(added[i]->make_space(addCount)),
                         _mm_maskz_compress_epi16(__mmask8(valid & 0xC), indices));
    }
}

// Get a list of indices for recently changed features

void K32H3::append_changed_indices(
  Color perspective, Square ksq, const DiffType& diff, IndexList& removed, IndexList& added) {
    append_changed_indices_vector<1>({piece_offsets(perspective, ksq).data()}, diff, {&removed},
                                     {&added});
}

void K32H3::append_changed_indices_both(Square          white_ksq,
                                        Square          black_ksq,
                                        const DiffType& diff,
                                        IndexList&      white_removed,
                                        IndexList&      white_added,
                                        IndexList&      black_removed,
                                        IndexList&      black_added) {
    append_changed_indices_vector<2>(
      {piece_offsets(WHITE, white_ksq).data(), piece_offsets(BLACK, black_ksq).data()}, diff,
      {&white_removed, &black_removed}, {&white_added, &black_added});
}

#else

void K32H3::list_changed_rows(Color             perspective,
                              Square            ksq,
                              const DiffType&   diff,
                              const WeightType* weights,
                              RowLists&         lists,
                              bool              takeBack) {
    const auto row = [&](Square s, Piece pc) {
        return RowLists::row(weights, make_index(perspective, s, pc, ksq));
    };

    if (takeBack)
    {
        *lists.added++ = row(diff.from, diff.pc);
        if (diff.to != SQ_NONE)
            *--lists.removed = row(diff.to, diff.pc);
        if (diff.remove_sq != SQ_NONE)
            *lists.added++ = row(diff.remove_sq, diff.remove_pc);
        if (diff.add_sq != SQ_NONE)
            *--lists.removed = row(diff.add_sq, diff.add_pc);
        return;
    }

    *--lists.removed = row(diff.from, diff.pc);
    if (diff.to != SQ_NONE)
        *lists.added++ = row(diff.to, diff.pc);
    if (diff.remove_sq != SQ_NONE)
        *--lists.removed = row(diff.remove_sq, diff.remove_pc);
    if (diff.add_sq != SQ_NONE)
        *lists.added++ = row(diff.add_sq, diff.add_pc);
}

#endif

int K32H3::block(const Position& pos, Color perspective) { return pos.net_block(perspective); }

K32H3::BlockState K32H3::block_state(const Position& pos) { return pos.net_blocks(); }

bool K32H3::requires_refresh(const DiffType& diff,
                             Color           perspective,
                             int             blockBefore,
                             int             blockAfter) {
    return diff.pc == make_piece(perspective, KING) || blockBefore != blockAfter;
}

}  // namespace Stockfish::Eval::NNUE::Features
