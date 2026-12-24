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
    // [pt][from]: threats of such a piece on the squares of the files a to d before this one
    std::array<std::array<u16, SQUARE_NB>, PIECE_TYPE_NB> before{};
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
        u16 offset = 0, before = 0;
        for (Square from = SQ_A1; from <= SQ_H8; ++from)
        {
            // Pawns attack downward for lower targets, upward for higher ones
            const Bitboard below = Attacks::attacks_bb(pt, from, BLACK);
            const Bitboard above = Attacks::attacks_bb(pt, from, WHITE);
            auto&          row   = tables.lut2[pt][from];

            for (Square to = SQ_A1; to <= SQ_H8; ++to)
                row[to] =
                  offset + constexpr_popcount(((1ULL << to) - 1) & (to < from ? below : above));

            tables.before[pt][from] = before;

            if (pt != PAWN || (from >= SQ_A2 && from <= SQ_H7))
            {
                offset += constexpr_popcount(above);
                before += file_of(from) < FILE_E ? constexpr_popcount(above) : 0;
            }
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

// Number of a feature for White with her king on the files e to h, Dimensions or more if there is
// no such feature. Two pieces of the same type threaten each other, and of these two threats only
// the one downwards is a feature.
static IndexType feature_index(Piece attacker, Square from, Square to, Piece attacked) {
    return threat_luts.lut1[attacker][attacked][from < to]
         + threat_luts.lut2[type_of(attacker)][from][to];
}

// Number of the row for the same threat, see the header
static IndexType row_index(Piece attacker, Square from, Square to, Piece attacked) {
    const Color     us     = color_of(attacker);
    const PieceType pt     = type_of(attacker);
    const int       mirror = file_of(from) >= FILE_E;
    const int       turn   = (56 * us) ^ (7 * mirror);
    const int       f = int(from) ^ turn, t = int(to) ^ turn;

    // Half of the features of two pieces have the attacker on the files a to d
    const IndexType first  = threat_luts.lut1[attacker ^ (8 * us)][attacked ^ (8 * us)][0] / 2;
    const auto&     row    = threat_luts.lut2[pt][f];
    const IndexType threat = first + threat_luts.before[pt][f] + row[t] - row[0];

    return 4 * threat + 2 * (mirror ^ (threat & 1)) + us;
}

std::vector<u16> FullThreats::features_of_rows() {
    std::vector<u16> features(Dimensions);

    for (Piece attacker : AllPieces)
        for (Piece attacked : AllPieces)
        {
            const PieceType pt = type_of(attacker);
            if (map[pt - 1][type_of(attacked) - 1] < 0)
                continue;

            for (Square from = pt == PAWN ? SQ_A2 : SQ_A1; from <= (pt == PAWN ? SQ_H7 : SQ_H8);
                 ++from)
                for (Bitboard b = Attacks::attacks_bb(pt, from, color_of(attacker)); b;)
                {
                    const Square    to      = pop_lsb(b);
                    const IndexType feature = feature_index(attacker, from, to, attacked);

                    features[row_index(attacker, from, to, attacked)] = u16(
                      feature < Dimensions ? feature : feature_index(attacked, to, from, attacker));
                }
        }

    return features;
}

namespace {

// Number of a row = that of the first one for the two pieces + that of the squares among those of
// the attacking piece. Both parts are stored times 4, and what is left over says whether there is
// such a row: not if the sum has bit 1 set. Two pieces of the same type threaten each other, and
// one of these two threats stands for both: that of the white piece or, if they have the same
// color, the one downwards.
struct alignas(64) RowTables {
    std::array<u32, PIECE_NB * PIECE_NB> pieces{};  // [attacked][attacker]
    // [type of the attacker][from][to], squares as the side of the attacker sees them
    std::array<u16, PIECE_TYPE_NB * SQUARE_NB * SQUARE_NB> squares{};
};

constexpr RowTables row_tables = [] {
    RowTables t{};

    for (Piece attacker : AllPieces)
        for (Piece attacked : AllPieces)
        {
            const Color us     = color_of(attacker);
            const auto& first  = threat_luts.lut1[attacker ^ (8 * us)][attacked ^ (8 * us)];
            const bool  mutual = first[0] != first[1];
            const bool  enemy  = color_of(attacked) != us;
            const bool  none =
              first[0] == FullThreats::Dimensions || (mutual && enemy && us == BLACK);

            t.pieces[attacked * PIECE_NB + attacker] =
              none ? 2 : 4 * (2 * first[0] + us) + (mutual && !enemy);
        }

    for (PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN})
        for (int from = 0; from < SQUARE_NB; ++from)
        {
            const int       mirror  = (from & 7) >= FILE_E;
            const auto&     row     = threat_luts.lut2[pt][from ^ (7 * mirror)];
            const IndexType first   = threat_luts.before[pt][from ^ (7 * mirror)] - row[0];
            u16* const      squares = &t.squares[(pt * SQUARE_NB + from) * SQUARE_NB];

            for (int to = 0; to < SQUARE_NB; ++to)
            {
                // The number of the first threat of two pieces is even
                const IndexType threat = first + row[to ^ (7 * mirror)];

                squares[to] = u16(4 * (4 * threat + 2 * (mirror ^ (threat & 1))) + (from < to));
            }
        }

    return t;
}();

// Four times the number of the row for White, with bit 1 set if there is no such row.
// The bits of a threat, from the lowest: 6 to, 6 from, 4 attacker, 4 attacked.
u32 row_number(u32 threat) {
    const u32 turn = (threat >> 15 & 1) * (56 << 6 | 56);  // black attackers

    return row_tables.squares[(threat ^ turn) & 0x7fff] + row_tables.pieces[u8(threat >> 12)];
}

// What to change in a threat if the king of the perspective stands on the files a to d
u32 mirror_of(Square ksq) { return OrientTBL[ksq] * (1 << 6 | 1); }

}  // namespace

void FullThreats::list_active_rows(Color                   perspective,
                                   const Position&         pos,
                                   const ThreatWeightType* weights,
                                   RowLists&               lists) {
    const u32      mirror   = mirror_of(pos.square<KING>(perspective));
    const Bitboard occupied = pos.pieces();
    const i8**     added    = lists.added;

    const auto list = [&](Square from, Square to) {
        const u32 threat =
          u32(pos.piece_on(to)) << 16 | u32(pos.piece_on(from)) << 12 | u32(from) << 6 | u32(to);
        const u32 number = row_number(threat ^ mirror);

        *added = RowLists::fetched_row(weights, number / 4 ^ perspective);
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

#if defined(USE_AVX512ICL)

// The AVX-512 version works the numbers out instead of reading them from the (64 KB) tables,
// which the rows of weights push out of the caches between two updates. The number of a target
// among those of its piece is
//     slope * n + rest[from] + (number of attacked squares below the target),
// if the piece stands on the n-th square of the files a to d. The last term has a closed form for
// sliders and is a popcount of 8 jumps for knights.
struct alignas(64) ThreatVectorTables {
    std::array<u8, 64>  knightValid{};  // [from]: which of the 8 jumps stay on the board
    std::array<u8, 64>  knightBelow{};  // [(to - from) % 64]: the jumps to lower squares than this
    std::array<u8, 64>  restKnight{}, restBishop{}, restPawn{};
    std::array<u8, 128> slot{};  // [attacker type][attacked], bit 7: excluded
    std::array<u8, 16>  isRook{}, isBishop{}, isKnight{}, isPawn{};
    std::array<u16, 16> scale{};  // [attacker type]: factor of slot | slope << 8
    std::array<u16, 16> base{};   // [attacker type]
    bool                ok = true;
};

constexpr ThreatVectorTables init_threat_vector_tables() {
    ThreatVectorTables t{};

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
    constexpr int fine[PIECE_TYPE_NB]  = {0, 42, 42, 56, 56, 56, 0, 0};

    for (Square from = SQ_A1; from <= SQ_H8; ++from)
    {
        if (file_of(from) >= FILE_E)
            continue;

        const int n = 4 * rank_of(from) + file_of(from);

        auto rest = [&](PieceType pt) {
            return int(threat_luts.before[pt][from]) - slope[pt] * n + Bias;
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
        t.isRook[pt]   = pt == ROOK || pt == QUEEN ? 0xFF : 0;
        t.isBishop[pt] = pt == BISHOP || pt == QUEEN ? 0xFF : 0;
        t.isKnight[pt] = pt == KNIGHT ? 0xFF : 0;
        t.isPawn[pt]   = pt == PAWN ? 0xFF : 0;

        const int   size  = step[pt] * fine[pt];  // half the features of two pieces
        const auto& first = threat_luts.lut1[make_piece(WHITE, pt)];
        // The first target of number 0 is always a pawn of the same side or (for pawns) a knight
        const IndexType start = first[pt == PAWN ? W_KNIGHT : W_PAWN][0];
        // Rooks have no part that carries the bias
        t.base[pt]  = u16(start / 2 - (pt == ROOK ? 0 : Bias));
        t.scale[pt] = u16(fine[pt] | slope[pt] << 8);

        for (Piece attacked : AllPieces)
        {
            const bool excluded = first[attacked][0] >= FullThreats::Dimensions;
            const int  slot     = excluded ? 0 : int(first[attacked][0] - start) / (2 * size);
            t.ok &= excluded || int(first[attacked][0] - start) == slot * 2 * size;
            t.ok &= slot * step[pt] < 128;
            t.slot[pt * 16 + attacked] = excluded ? 0x80 : u8(slot * step[pt]);
        }
    }

    return t;
}

constexpr ThreatVectorTables vector_tables = init_threat_vector_tables();
static_assert(vector_tables.ok);

void FullThreats::list_changed_rows(Color                   perspective,
                                    Square                  ksq,
                                    const DiffType&         diff,
                                    const ThreatWeightType* weights,
                                    RowLists&               lists,
                                    bool                    takeBack) {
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

    const __m256i mirror = _mm256_set1_epi8(char(OrientTBL[ksq]));
    const __m256i ones   = _mm256_set1_epi8(-1);
    const __m256i one    = _mm256_set1_epi8(1);
    const __m256i seven  = _mm256_set1_epi8(7);

    for (int i = 0; i < diff.count; i += 16)
    {
        const auto load16 = [&](const auto& a) {
            return _mm_load_si128(reinterpret_cast<const __m128i*>(a.data() + i));
        };
        const __m128i squareA = _mm_xor_si128(load16(diff.from), _mm256_castsi256_si128(mirror));
        const __m128i squareB = _mm_xor_si128(load16(diff.to), _mm256_castsi256_si128(mirror));
        const __m128i ab      = load16(diff.pieces);
        const __m128i ba = _mm_gf2p8affine_epi64_epi8(ab, _mm_set1_epi64x(0x1020408001020408), 0);

        // Pieces of the same type attack each other: the threat to the lower square counts
        const __mmask16 turned = _mm_mask_cmpgt_epi8_mask(
          _mm_testn_epi8_mask(_mm_xor_si128(ab, ba), _mm256_castsi256_si128(seven)), squareB,
          squareA);

        // Order of the bytes: threats 0-7 twice, 8-15 twice, so that unpacklo makes one vector of
        // 16 numbers of 16 bits out of two of these
        const auto twice = [&](__m128i a, __m128i b) {
            return _mm256_permute4x64_epi64(
              _mm256_castsi128_si256(_mm_mask_blend_epi8(turned, a, b)), 0b01010000);
        };
        const __m256i fromSq = twice(squareA, squareB);
        const __m256i toSq   = twice(squareB, squareA);
        const __m256i both   = twice(ab, ba);

        // Everything as the side of the attacker sees it, with the attacker on the files a to d:
        // his file ^ 7 on the others
        const __m256i black = _mm256_cmpgt_epi8(_mm256_setzero_si256(), both);
        const __m256i files = _mm256_shuffle_epi8(_mm256_set1_epi64x(0x0707070700000000), fromSq);
        const __m256i turn  = _mm256_ternarylogic_epi32(files, black, _mm256_set1_epi8(56), 0xF8);
        const __m256i from  = _mm256_xor_si256(fromSq, turn);
        const __m256i to    = _mm256_xor_si256(toSq, turn);
        const __m256i pieces =
          _mm256_ternarylogic_epi32(both, black, _mm256_set1_epi8(char(0x88)), 0x78);

        const __m256i fromFile = _mm256_and_si256(from, seven);
        const __m256i toFile   = _mm256_and_si256(to, seven);
        const __m256i fromRank = _mm256_and_si256(_mm256_srli_epi16(from, 3), seven);
        const __m256i toRank   = _mm256_and_si256(_mm256_srli_epi16(to, 3), seven);
        const __m256i attacker = _mm256_and_si256(_mm256_srli_epi16(pieces, 4), seven);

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

        const __mmask32 excluded = _mm256_movepi8_mask(slot);

        const __m256i scale = _mm256_load_si256(reinterpret_cast<const __m256i*>(t.scale.data()));
        const __m256i base  = _mm256_load_si256(reinterpret_cast<const __m256i*>(t.base.data()));

        // Number of the attacker's square on the files a to d
        const __m256i n = _mm256_sub_epi8(from, _mm256_slli_epi16(fromRank, 2));

        // vpermw reads only the low 4 bits of each index
        const __m256i pieceSmall = _mm256_unpacklo_epi8(attacker, small);
        const __m256i slotFrom   = _mm256_unpacklo_epi8(slot, n);
        const __m256i threat     = _mm256_add_epi16(
          _mm256_add_epi16(_mm256_srli_epi16(pieceSmall, 8),
                               _mm256_permutexvar_epi16(pieceSmall, base)),
          _mm256_maddubs_epi16(slotFrom, _mm256_permutexvar_epi16(pieceSmall, scale)));

        // The two lowest bits say which one of the four rows of a threat it is. All in all
        //     4 * threat + (3 & (half ^ 2 * threat)), and ^ 1 for Black
        const __m256i half = _mm256_ternarylogic_epi32(files, black, one, 0xD8);  // c ? b : a
        const __m256i two  = _mm256_add_epi16(threat, threat);
        const __m256i which =
          _mm256_ternarylogic_epi32(_mm256_unpacklo_epi8(half, half), two, _mm256_set1_epi16(3),
                                    0x28);  // (a ^ b) & c
        const __m256i rows = _mm256_ternarylogic_epi32(_mm256_add_epi16(two, two), which,
                                                       _mm256_set1_epi16(i16(perspective)), 0x96);

        const u32 lanes = _bzhi_u32(0xFFFF, diff.count - i);
        const u32 gone  = _bzhi_u32(lanes, std::max(diff.removed - i, 0));
        const u32 valid = _pext_u32(~u32(excluded), 0x00FF00FF);

        const u32 remove = valid & (takeBack ? lanes ^ gone : gone);
        const u32 add    = valid & (takeBack ? gone : lanes ^ gone);

        lists.list(weights, _mm256_castsi256_si128(rows), remove & 0xFF, add & 0xFF);
        lists.list(weights, _mm256_extracti128_si256(rows, 1), remove >> 8, add >> 8);
    }
}

#else

// No branches but the loop itself: what is listed where is a surprise
void FullThreats::list_changed_rows(Color                   perspective,
                                    Square                  ksq,
                                    const DiffType&         diff,
                                    const ThreatWeightType* weights,
                                    RowLists&               lists,
                                    bool                    takeBack) {
    const u32  mirror  = mirror_of(ksq);
    const i8** removed = lists.removed;
    const i8** added   = lists.added;

    for (const auto& dirty : diff.list)
    {
        const u32   raw    = dirty.raw();
        const usize add    = (raw >> 31) ^ u32(takeBack);
        const u32   number = row_number(raw ^ mirror);
        const i8*   row    = RowLists::fetched_row<true>(weights, number / 4 ^ perspective);

        const usize valid = ~number >> 1 & 1;
        removed[-1]       = row;
        *added            = row;
        added += valid & add;
        removed -= valid & ~add;
    }

    lists.removed = removed;
    lists.added   = added;
}

#endif

}  // namespace Stockfish::Eval::NNUE::Features
