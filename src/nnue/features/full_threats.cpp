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

//Definition of input features FullThreats of NNUE evaluation function

#include "full_threats.h"

#include <array>
#include <cstdint>
#include <initializer_list>

#if defined(USE_AVX512ICL)
    #include <immintrin.h>
#endif

#include "../../attacks.h"
#include "../../bitboard.h"
#include "../../misc.h"
#include "../../position.h"
#include "../../types.h"
#include "../nnue_common.h"

namespace Stockfish::Eval::NNUE::Features {

struct alignas(64) ThreatLUTs {
    // [attacker][attacked][from < to]
    std::array<std::array<std::array<u32, 2>, PIECE_NB>, PIECE_NB> lut1{};
    // [pt][from][to]
    std::array<std::array<std::array<u16, SQUARE_NB>, SQUARE_NB>, PIECE_TYPE_NB> lut2{};
};

constexpr std::array<Piece, 12> AllPieces = {
  W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
  B_PAWN, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
};

constexpr auto init_threat_luts() {
    ThreatLUTs                     tables{};
    std::array<u16, PIECE_TYPE_NB> offsets{};

    for (PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING})
    {
        u16 offset = 0;
        for (Square from = SQ_A1; from <= SQ_H8; ++from)
        {
            // Pawns attack downward for lower targets, upward for higher ones
            const Bitboard below = Attacks::attacks_bb(pt, from, BLACK);
            const Bitboard above = Attacks::attacks_bb(pt, from, WHITE);
            auto&          row   = tables.lut2[pt][from];

            for (Square to = SQ_A1; to <= SQ_H8; ++to)
                row[to] =
                  offset + constexpr_popcount(((1ULL << to) - 1) & (to < from ? below : above));

            if (pt != PAWN || (from >= SQ_A2 && from <= SQ_H7))
                offset += constexpr_popcount(above);
        }

        offsets[pt] = offset;
    }

    IndexType cumulativeOffset = 0;
    for (Piece attacker : AllPieces)
    {
        const PieceType attackerType          = type_of(attacker);
        const IndexType cumulativePieceOffset = offsets[attackerType];
        const IndexType validTargets          = numValidTargets[attacker];

        for (Piece attacked : AllPieces)
        {
            bool      enemy        = (attacker ^ attacked) == 8;
            PieceType attackedType = type_of(attacked);

            int  map           = FullThreats::map[attackerType - 1][attackedType - 1];
            bool semi_excluded = attackerType == attackedType && (enemy || attackerType != PAWN);
            IndexType feature =
              cumulativeOffset
              + (color_of(attacked) * (validTargets / 2) + map) * cumulativePieceOffset;

            bool excluded                      = map < 0;
            tables.lut1[attacker][attacked][0] = excluded ? FullThreats::Dimensions : feature;
            tables.lut1[attacker][attacked][1] =
              excluded || semi_excluded ? FullThreats::Dimensions : feature;
        }

        cumulativeOffset += validTargets * cumulativePieceOffset;
    }

    return tables;
}

constexpr ThreatLUTs threat_luts = init_threat_luts();

#if defined(USE_AVX512ICL)

// Index of a feature for a given king position and another piece on some square
sf_always_inline IndexType FullThreats::make_index(
  Color perspective, Piece attacker, Square from, Square to, Piece attacked, Square ksq) {
    const u8 orientation   = OrientTBL[ksq] ^ (56 * perspective);
    unsigned from_oriented = u8(from) ^ orientation;
    unsigned to_oriented   = u8(to) ^ orientation;

    const u8 swap              = 8 * perspective;
    unsigned attacker_oriented = attacker ^ swap;
    unsigned attacked_oriented = attacked ^ swap;

    return threat_luts.lut1[attacker_oriented][attacked_oriented][from_oriented < to_oriented]
         + threat_luts.lut2[type_of(attacker)][from_oriented][to_oriented];
}

// Get a list of indices for active features in ascending order

void FullThreats::append_active_indices(Color perspective, const Position& pos, IndexList& active) {
    const Square   ksq                = pos.square<KING>(perspective);
    const Bitboard occupied           = pos.pieces();
    const Bitboard pawnTargets        = pos.pieces(KNIGHT, ROOK);
    const Bitboard minorSliderTargets = pos.pieces(PAWN, KNIGHT, BISHOP, ROOK);
    const Bitboard queenTargets       = pos.pieces(PAWN, KNIGHT, BISHOP, ROOK, QUEEN);

    auto process_pawn_attacks = [&](Color c, Direction attkDir) {
        const Bitboard cPawns  = pos.pieces(c, PAWN);
        Bitboard       attacks = shift(cPawns, attkDir) & pawnTargets;
        while (attacks)
        {
            Square    to       = pop_lsb(attacks);
            Square    from     = to - attkDir;
            Piece     attacked = pos.piece_on(to);
            Piece     attacker = make_piece(c, PAWN);
            IndexType index    = make_index(perspective, attacker, from, to, attacked, ksq);
            active.push_back_if_lt(index, Dimensions);
        }
    };

    process_pawn_attacks(WHITE, NORTH_EAST);
    process_pawn_attacks(WHITE, NORTH_WEST);

    process_pawn_attacks(BLACK, SOUTH_WEST);
    process_pawn_attacks(BLACK, SOUTH_EAST);

    for (Color c : {WHITE, BLACK})
    {
        for (PieceType pt = KNIGHT; pt < KING; ++pt)
        {
            Piece    attacker = make_piece(c, pt);
            Bitboard bb       = pos.pieces(c, pt);
            Bitboard targets  = pt == KNIGHT || pt == QUEEN ? queenTargets : minorSliderTargets;
            while (bb)
            {
                Square   from    = pop_lsb(bb);
                Bitboard attacks = Attacks::attacks_bb(pt, from, occupied) & targets;
                while (attacks)
                {
                    Square    to       = pop_lsb(attacks);
                    Piece     attacked = pos.piece_on(to);
                    IndexType index    = make_index(perspective, attacker, from, to, attacked, ksq);
                    active.push_back_if_lt(index, Dimensions);
                }
            }
        }
    }
}

// Get a list of indices for recently changed features

// The AVX-512 version works the indices out instead of reading them from the (64 KB) tables,
// which the rows of weights push out of the caches between two updates. The index of a target
// within the block of its piece is
//     slope * from + rest[from] + (number of attacked squares below the target),
// where the last term has a closed form for sliders and is a popcount of 8 jumps for knights.
struct alignas(64) ThreatVectorTables {
    // Byte order of the vectors: dirties 0-7 for the first perspective, 0-7 for the second one,
    // 8-15 for the first, 8-15 for the second, so that unpacklo / unpackhi separate them.
    std::array<u8, 64>  squares{}, pieces{};
    std::array<u8, 64>  knightValid{};  // [from]: which of the 8 jumps stay on the board
    std::array<u8, 64>  knightBelow{};  // [(to - from) % 64]: the jumps to lower squares than this
    std::array<u8, 64>  restKnight{}, restBishop{}, restPawn{};
    std::array<u8, 128> slot{};  // [attacker type][attacked], bit 7: excluded
    std::array<u8, 16>  isRook{}, isBishop{}, isKnight{}, isPawn{};
    std::array<u16, 16> scale{};  // [attacker]: factor of slot | slope << 8
    std::array<u16, 16> base{};   // [attacker]
    bool                ok = true;
};

constexpr ThreatVectorTables init_threat_vector_tables() {
    ThreatVectorTables t{};

    for (int i = 0; i < 32; ++i)
    {
        const int dirty   = (i & 7) + (i & 16) / 2;
        t.squares[i]      = u8(4 * dirty);
        t.squares[i + 32] = u8(4 * dirty + 1);
        t.pieces[i]       = u8(4 * dirty + 2);
    }

    constexpr int jumps[8] = {-17, -15, -10, -6, 6, 10, 15, 17};
    for (int j = 0; j < 8; ++j)
        t.knightBelow[jumps[j] & 63] = u8((1 << j) - 1);
    for (Square from = SQ_A1; from <= SQ_H8; ++from)
        for (int j = 0; j < 8; ++j)
        {
            const int to = int(from) + jumps[j];
            if (to >= 0 && to < 64 && (Attacks::attacks_bb(KNIGHT, from) >> to & 1))
                t.knightValid[from] |= u8(1 << j);
        }

    // Smaller numbers than the offsets themselves, so that they fit in bytes
    constexpr int Bias                 = 40;
    constexpr int slope[PIECE_TYPE_NB] = {0, 2, 5, 9, 14, 23, 0, 0};
    constexpr int step[PIECE_TYPE_NB]  = {0, 1, 4, 5, 8, 13, 0, 0};
    constexpr int fine[PIECE_TYPE_NB]  = {0, 84, 84, 112, 112, 112, 0, 0};

    for (Square from = SQ_A1; from <= SQ_H8; ++from)
    {
        auto rest = [&](PieceType pt) {
            return int(threat_luts.lut2[pt][from][0]) - slope[pt] * int(from) + Bias;
        };
        t.restPawn[from]   = u8(rest(PAWN));
        t.restKnight[from] = u8(rest(KNIGHT));
        t.restBishop[from] = u8(rest(BISHOP));

        t.ok &= rest(BISHOP) >= 0 && rest(BISHOP) + 27 < 256;
        t.ok &= rest(KNIGHT) >= 0 && rest(KNIGHT) + 8 < 256;
        t.ok &= from < SQ_A2 || from > SQ_H7 || (rest(PAWN) >= 0 && rest(PAWN) + 2 < 256);
        t.ok &= rest(ROOK) == Bias && rest(QUEEN) == rest(BISHOP);
    }

    for (PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN})
    {
        t.isRook[pt] = t.isRook[pt + 8] = pt == ROOK || pt == QUEEN ? 0xFF : 0;
        t.isBishop[pt] = t.isBishop[pt + 8] = pt == BISHOP || pt == QUEEN ? 0xFF : 0;
        t.isKnight[pt] = t.isKnight[pt + 8] = pt == KNIGHT ? 0xFF : 0;
        t.isPawn[pt] = t.isPawn[pt + 8] = pt == PAWN ? 0xFF : 0;

        const int size = step[pt] * fine[pt];
        for (Color c : {WHITE, BLACK})
        {
            const Piece attacker = make_piece(c, pt);
            const auto& first    = threat_luts.lut1[attacker];
            // The first block of the attacker is a target of number 0 of White, always a pawn
            // or (for pawns) a knight
            const IndexType start = first[pt == PAWN ? W_KNIGHT : W_PAWN][0];
            // Rooks have no part that carries the bias
            t.base[attacker]  = u16(start - (pt == ROOK ? 0 : Bias));
            t.scale[attacker] = u16(fine[pt] | slope[pt] << 8);

            for (Piece attacked : AllPieces)
            {
                const bool excluded = first[attacked][0] >= FullThreats::Dimensions;
                const int  slot     = excluded ? 0 : int(first[attacked][0] - start) / size;
                t.ok &= excluded || int(first[attacked][0] - start) == slot * size;
                t.ok &= slot * step[pt] < 128;
                const u8 entry = excluded ? 0x80 : u8(slot * step[pt]);
                t.ok &= c == WHITE || t.slot[pt * 16 + attacked] == entry;
                t.slot[pt * 16 + attacked] = entry;
            }
        }
    }

    return t;
}

constexpr ThreatVectorTables vector_tables = init_threat_vector_tables();
static_assert(vector_tables.ok);

template<int N>
sf_always_inline void append_changed_indices_vector(const u32 (&orient)[N],
                                                    __m256i             pairSwap,
                                                    const DirtyThreats& diff,
                                                    FullThreats::IndexList* const (&removed)[N],
                                                    FullThreats::IndexList* const (&added)[N]) {
    const auto& t = vector_tables;

    const auto load = [](const auto& a) { return _mm512_load_si512(a.data()); };
    const auto lut  = [](const auto& a, __m256i idx) {
        return _mm256_shuffle_epi8(
          _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(a.data()))),
          idx);
    };
    const auto lut64 = [&](const auto& a, __m256i idx) {
        return _mm512_castsi512_si256(
          _mm512_permutexvar_epi8(_mm512_castsi256_si512(idx), load(a)));
    };

    const __m256i first = _mm256_set1_epi8(char(orient[0]));
    const __m256i flip =
      N == 1 ? first : _mm256_unpacklo_epi64(first, _mm256_set1_epi8(char(orient[N - 1])));
    const __m256i ones  = _mm256_set1_epi8(-1);
    const __m256i one   = _mm256_set1_epi8(1);
    const __m256i seven = _mm256_set1_epi8(7);

    const auto* dirties = reinterpret_cast<const u32*>(diff.list.begin());
    const int   count   = diff.list.ssize();

    for (int i = 0; i < count; i += 16)
    {
        const __m512i raw     = _mm512_loadu_si512(dirties + i);
        const __m512i squares = _mm512_permutexvar_epi8(load(t.squares), raw);
        const __m256i pieces  = _mm256_xor_si256(
          _mm512_castsi512_si256(_mm512_permutexvar_epi8(load(t.pieces), raw)), pairSwap);

        const __m256i from = _mm256_xor_si256(_mm512_castsi512_si256(squares), flip);
        const __m256i to   = _mm256_xor_si256(_mm512_extracti64x4_epi64(squares, 1), flip);

        const __m256i fromFile = _mm256_and_si256(from, seven);
        const __m256i toFile   = _mm256_and_si256(to, seven);
        const __m256i fromRank = _mm256_and_si256(_mm256_srli_epi16(from, 3), seven);
        const __m256i toRank   = _mm256_and_si256(_mm256_srli_epi16(to, 3), seven);
        const __m256i attacker =
          _mm256_and_si256(_mm256_srli_epi16(pieces, 4), _mm256_set1_epi8(15));

        const __m256i right    = _mm256_cmpgt_epi8(toFile, fromFile);
        const __m256i sameRank = _mm256_cmpeq_epi8(toRank, fromRank);
        const __m256i up       = _mm256_sub_epi8(toRank, fromRank);
        const __m256i down     = _mm256_sub_epi8(fromRank, toRank);

        // Rook moves below the target. Same rank: the squares of the file below this rank and
        // those to the left. Other ranks: the file, and the whole rank if it is above that.
        const __m256i rank = _mm256_add_epi8(toFile, right);
        const __m256i file = _mm256_sub_epi8(
          _mm256_and_si256(_mm256_cmpgt_epi8(toRank, fromRank), _mm256_set1_epi8(6)), right);
        const __m256i rooks = _mm256_add_epi8(
          toRank, _mm256_ternarylogic_epi32(sameRank, rank, file, 0xCA));  // sameRank ? rank : file

        // Bishop moves below the target: on the ranks below the piece, plus or minus those on the
        // ranks between, plus the one to the left on the target's own rank
        const __m256i leftLen  = fromFile;
        const __m256i rightLen = _mm256_xor_si256(fromFile, seven);
        const auto    within   = [&](__m256i ranks) {
            return _mm256_add_epi8(_mm256_min_epu8(ranks, leftLen),
                                        _mm256_min_epu8(ranks, rightLen));
        };
        const __m256i between = _mm256_min_epu8(down, _mm256_add_epi8(up, ones));
        const __m256i noLeft  = _mm256_ternarylogic_epi32(
          _mm256_cmpgt_epi8(fromFile, toFile), _mm256_cmpgt_epi8(_mm256_abs_epi8(up), fromFile),
          sameRank, 0x01);  // -1 if there is one: none of the three
        const __m256i bishops = _mm256_sub_epi8(
          _mm256_add_epi8(within(fromRank), _mm256_sign_epi8(within(between), up)), noLeft);

        const __m256i knights = _mm256_popcnt_epi8(_mm256_and_si256(
          lut64(t.knightValid, from), lut64(t.knightBelow, _mm256_sub_epi8(to, from))));
        const __m256i pawns   = _mm256_and_si256(_mm256_min_epu8(fromFile, one), right);

        const __m256i bishopPart = _mm256_and_si256(
          _mm256_add_epi8(bishops, lut64(t.restBishop, from)), lut(t.isBishop, attacker));
        __m256i small =
          _mm256_ternarylogic_epi32(bishopPart, _mm256_add_epi8(knights, lut64(t.restKnight, from)),
                                    lut(t.isKnight, attacker), 0xF8);  // a | (b & c)
        small = _mm256_ternarylogic_epi32(small, _mm256_add_epi8(pawns, lut64(t.restPawn, from)),
                                          lut(t.isPawn, attacker), 0xF8);
        small = _mm256_add_epi8(small, _mm256_and_si256(rooks, lut(t.isRook, attacker)));

        const __m256i slot = _mm512_castsi512_si256(
          _mm512_permutex2var_epi8(_mm512_load_si512(t.slot.data()), _mm512_castsi256_si512(pieces),
                                   _mm512_load_si512(t.slot.data() + 64)));

        // Pieces of the same type attack each other: only the threat downwards is a feature
        const __mmask32 excluded =
          _mm256_movepi8_mask(slot)
          | _mm256_mask_testn_epi8_mask(_mm256_cmpgt_epi8_mask(to, from),
                                        _mm256_xor_si256(attacker, pieces), seven);

        const __m256i scale = _mm256_load_si256(reinterpret_cast<const __m256i*>(t.scale.data()));
        const __m256i base  = _mm256_load_si256(reinterpret_cast<const __m256i*>(t.base.data()));

        const auto combine = [&](__m256i piece_small, __m256i slot_from) {
            // vpermw reads only the low 4 bits of each index
            return _mm256_add_epi16(
              _mm256_add_epi16(_mm256_srli_epi16(piece_small, 8),
                               _mm256_permutexvar_epi16(piece_small, base)),
              _mm256_maddubs_epi16(slot_from, _mm256_permutexvar_epi16(piece_small, scale)));
        };

        const u32 lanes  = count - i >= 16 ? 0xFFFF : (1U << (count - i)) - 1;
        const u32 add    = _mm512_movepi32_mask(raw);
        const u32 useful = ~u32(excluded);

        const auto append = [&](int side, __m256i indices, u32 valid) {
            const u32 a = valid & add, r = valid & ~add;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(added[side]->make_space(popcount(a))),
                                _mm256_maskz_compress_epi16(__mmask16(a), indices));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(removed[side]->make_space(popcount(r))),
                                _mm256_maskz_compress_epi16(__mmask16(r), indices));
        };

        append(0, combine(_mm256_unpacklo_epi8(attacker, small), _mm256_unpacklo_epi8(slot, from)),
               _pext_u32(useful, 0x00FF00FF) & lanes);
        if constexpr (N == 2)
            append(1,
                   combine(_mm256_unpackhi_epi8(attacker, small), _mm256_unpackhi_epi8(slot, from)),
                   _pext_u32(useful, 0xFF00FF00) & lanes);
    }
}

void FullThreats::append_changed_indices(Color           perspective,
                                         Square          ksq,
                                         const DiffType& diff,
                                         IndexList&      removed,
                                         IndexList&      added,
                                         const ThreatWeightType*,
                                         IndexType) {
    append_changed_indices_vector<1>({u32(OrientTBL[ksq] ^ (56 * perspective))},
                                     _mm256_set1_epi8(char(0x88 * perspective)), diff, {&removed},
                                     {&added});
}

void FullThreats::append_changed_indices_both(Square          white_ksq,
                                              Square          black_ksq,
                                              const DiffType& diff,
                                              IndexList&      white_removed,
                                              IndexList&      white_added,
                                              IndexList&      black_removed,
                                              IndexList&      black_added,
                                              const ThreatWeightType*,
                                              IndexType) {
    append_changed_indices_vector<2>(
      {u32(OrientTBL[white_ksq]), u32(OrientTBL[black_ksq] ^ 56)},
      _mm256_broadcastsi128_si256(_mm_set_epi64x(i64(0x8888888888888888ULL), 0)), diff,
      {&white_removed, &black_removed}, {&white_added, &black_added});
}

#else

namespace {

// Number of a feature = that of the first one for the two pieces + that of the squares within the
// block of the attacking piece. Both parts are stored times 4, and what is left over says whether
// there is such a feature: not if the sum has bit 1 set. Two pieces of the same type threaten each
// other, and of these two threats only the one downwards is a feature.
struct alignas(64) RowTables {
    std::array<u32, PIECE_NB * PIECE_NB> pieces{};  // [attacked][attacker]
    std::array<u16, PIECE_TYPE_NB * SQUARE_NB * SQUARE_NB>
      squares{};  // [attacker's type][from][to]
};

constexpr RowTables row_tables = [] {
    RowTables t{};

    for (Piece attacker : AllPieces)
        for (Piece attacked : AllPieces)
        {
            const auto& first  = threat_luts.lut1[attacker][attacked];  // [from < to]
            const bool  none   = first[0] == FullThreats::Dimensions;
            const bool  mutual = first[0] != first[1];

            t.pieces[attacked * PIECE_NB + attacker] = none ? 2 : 4 * first[0] + mutual;
        }

    for (int pt = PAWN; pt <= QUEEN; ++pt)
        for (int from = 0; from < SQUARE_NB; ++from)
            for (int to = 0; to < SQUARE_NB; ++to)
                t.squares[(pt * SQUARE_NB + from) * SQUARE_NB + to] =
                  u16(4 * threat_luts.lut2[pt][from][to] + (from < to));

    return t;
}();

// What to change in a record so that it shows the board as a perspective sees it: the squares are
// turned and mirrored, the pieces of the opponent are the black ones.
u32 view_of(Color perspective, Square ksq) {
    const u32 orientation = OrientTBL[ksq] ^ (56 * perspective);

    return (orientation << DirtyThreat::PcSqOffset)
         | (orientation << DirtyThreat::ThreatenedSqOffset)
         | (8 * perspective << DirtyThreat::PcOffset)
         | (8 * perspective << DirtyThreat::ThreatenedPcOffset);
}

// Four times the number of the feature, with bit 1 set if there is no such feature
u32 row_number(u32 threat) {
    static_assert(DirtyThreat::ThreatenedSqOffset == 0 && DirtyThreat::PcSqOffset == 6
                  && DirtyThreat::PcOffset == 12 && DirtyThreat::ThreatenedPcOffset == 16);

    return row_tables.squares[threat & 0x7fff] + row_tables.pieces[u8(threat >> 12)];
}

// No branches but the loop itself: what is listed where is a surprise
template<int N>
sf_always_inline void list_changed_rows_impl(const u32 (&views)[N],
                                             const DirtyThreatList&  list,
                                             const ThreatWeightType* weights,
                                             RowLists* const (&lists)[N],
                                             bool takeBack) {
    const i8 **removed[N], **added[N];
    for (int i = 0; i < N; ++i)
        removed[i] = lists[i]->removed, added[i] = lists[i]->added;

    for (const auto& dirty : list)
    {
        const u32   raw = dirty.raw();
        const usize add = (raw >> 31) ^ u32(takeBack);

        UNROLLED_FOR (int i = 0; i < N; ++i)
        {
            const u32 number = row_number(raw ^ views[i]);

            const i8* row = RowLists::row(weights, number / 4);
            prefetch<PrefetchRw::READ, PrefetchLoc::LOW>(row);

            const usize valid = ~number >> 1 & 1;
            removed[i][-1]    = row;
            *added[i]         = row;
            added[i] += valid & add;
            removed[i] -= valid & ~add;
        }
    }

    for (int i = 0; i < N; ++i)
        lists[i]->removed = removed[i], lists[i]->added = added[i];
}

}  // namespace

void FullThreats::list_active_rows(Color                   perspective,
                                   const Position&         pos,
                                   const ThreatWeightType* weights,
                                   RowLists&               lists) {
    const u32      view     = view_of(perspective, pos.square<KING>(perspective));
    const Bitboard occupied = pos.pieces();
    const i8**     added    = lists.added;

    const auto list = [&](Square from, Square to) {
        const DirtyThreat threat(pos.piece_on(from), pos.piece_on(to), from, to, false);
        const u32         number = row_number(threat.raw() ^ view);

        *added = RowLists::row(weights, number / 4);
        added += ~number >> 1 & 1;
    };

    const auto list_pawns = [&](Color c, Direction direction) {
        Bitboard attacks = shift(pos.pieces(c, PAWN), direction) & pos.pieces(KNIGHT, ROOK);
        while (attacks)
        {
            const Square to = pop_lsb(attacks);
            list(to - direction, to);
        }
    };

    list_pawns(WHITE, NORTH_EAST);
    list_pawns(WHITE, NORTH_WEST);
    list_pawns(BLACK, SOUTH_WEST);
    list_pawns(BLACK, SOUTH_EAST);

    const Bitboard minorSliderTargets = pos.pieces(PAWN, KNIGHT, BISHOP, ROOK);

    for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN})
    {
        const Bitboard targets =
          minorSliderTargets | (pt == KNIGHT || pt == QUEEN ? pos.pieces(QUEEN) : 0);

        for (Bitboard attackers = pos.pieces(pt); attackers;)
        {
            const Square from = pop_lsb(attackers);
            for (Bitboard attacks = Attacks::attacks_bb(pt, from, occupied) & targets; attacks;)
                list(from, pop_lsb(attacks));
        }
    }

    lists.added = added;
}

void FullThreats::list_changed_rows(Color                   perspective,
                                    Square                  ksq,
                                    const DiffType&         diff,
                                    const ThreatWeightType* weights,
                                    RowLists&               lists,
                                    bool                    takeBack) {
    list_changed_rows_impl<1>({view_of(perspective, ksq)}, diff.list, weights, {&lists}, takeBack);
}

void FullThreats::list_changed_rows_both(Square                  white_ksq,
                                         Square                  black_ksq,
                                         const DiffType&         diff,
                                         const ThreatWeightType* weights,
                                         RowLists&               white_lists,
                                         RowLists&               black_lists) {
    list_changed_rows_impl<2>({view_of(WHITE, white_ksq), view_of(BLACK, black_ksq)}, diff.list,
                              weights, {&white_lists, &black_lists}, false);
}

#endif

}  // namespace Stockfish::Eval::NNUE::Features
