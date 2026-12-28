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

#ifndef GEOMETRY_H_INCLUDED
#define GEOMETRY_H_INCLUDED

#include <array>
#include <tuple>

#include "types.h"

namespace Stockfish {
namespace Geometry {

constexpr auto Permuations = []() constexpr {
    constexpr std::array<std::tuple<i8, i8>, 64> offsets{{
      {2, -1},  {1, 0},   {2, 0},   {3, 0},   {4, 0},   {5, 0},   {6, 0},   {7, 0},    // N
      {2, 1},   {1, 1},   {2, 2},   {3, 3},   {4, 4},   {5, 5},   {6, 6},   {7, 7},    // NE
      {1, 2},   {0, 1},   {0, 2},   {0, 3},   {0, 4},   {0, 5},   {0, 6},   {0, 7},    // E
      {-1, 2},  {-1, 1},  {-2, 2},  {-3, 3},  {-4, 4},  {-5, 5},  {-6, 6},  {-7, 7},   // SE
      {-2, 1},  {-1, 0},  {-2, 0},  {-3, 0},  {-4, 0},  {-5, 0},  {-6, 0},  {-7, 0},   // S
      {-2, -1}, {-1, -1}, {-2, -2}, {-3, -3}, {-4, -4}, {-5, -5}, {-6, -6}, {-7, -7},  // SW
      {-1, -2}, {0, -1},  {0, -2},  {0, -3},  {0, -4},  {0, -5},  {0, -6},  {0, -7},   // W
      {1, -2},  {1, -1},  {2, -2},  {3, -3},  {4, -4},  {5, -5},  {6, -6},  {7, -7},   // NW
    }};

    std::array<std::array<Square, SQUARE_NB>, SQUARE_NB> permutations{};
    for (Square focus = SQ_A1; focus <= SQ_H8; ++focus)
    {
        for (int i = 0; i < 64; ++i)
        {
            const auto rank = static_cast<Rank>(rank_of(focus) + std::get<0>(offsets[i]));
            const auto file = static_cast<File>(file_of(focus) + std::get<1>(offsets[i]));
            permutations[focus][i] =
              (rank >= RANK_NB || file >= FILE_NB) ? SQ_NONE : make_square(file, rank);
        }
    }
    return permutations;
}();

enum PieceBit : u8 {
    PBIT_WHITE_PAWN = 0b00000001,
    PBIT_BLACK_PAWN = 0b00000010,
    PBIT_PAWN       = 0b00000011,
    PBIT_KNIGHT     = 0b00000100,
    PBIT_BISHOP     = 0b00001000,
    PBIT_ROOK       = 0b00010000,
    PBIT_QUEEN      = 0b00100000,
    PBIT_KING       = 0b01000000,
    PBIT_NONE       = 0b10000000,
};

constexpr PieceBit operator|(PieceBit a, PieceBit b) {
    return static_cast<PieceBit>(static_cast<u8>(a) | static_cast<u8>(b));
}

constexpr auto PieceToPieceBit = [] {
    std::array<PieceBit, 16> lut{};
    lut[W_PAWN]   = PBIT_WHITE_PAWN;
    lut[B_PAWN]   = PBIT_BLACK_PAWN;
    lut[W_KNIGHT] = PBIT_KNIGHT;
    lut[B_KNIGHT] = PBIT_KNIGHT;
    lut[W_BISHOP] = PBIT_BISHOP;
    lut[B_BISHOP] = PBIT_BISHOP;
    lut[W_ROOK]   = PBIT_ROOK;
    lut[B_ROOK]   = PBIT_ROOK;
    lut[W_QUEEN]  = PBIT_QUEEN;
    lut[B_QUEEN]  = PBIT_QUEEN;
    lut[W_KING]   = PBIT_KING;
    lut[B_KING]   = PBIT_KING;
    return lut;
}();

constexpr auto IncomingThreatsMask = [] {
    // PBIT_KING removed due to no king threats
    constexpr auto ORTH      = PBIT_QUEEN | PBIT_ROOK;
    constexpr auto DIAG      = PBIT_QUEEN | PBIT_BISHOP;
    constexpr auto ORTH_NEAR = PBIT_QUEEN | PBIT_ROOK;
    constexpr auto WHTE_PAWN = PBIT_QUEEN | PBIT_BISHOP | PBIT_WHITE_PAWN;
    constexpr auto BLCK_PAWN = PBIT_QUEEN | PBIT_BISHOP | PBIT_BLACK_PAWN;

    return std::array<PieceBit, 64>{
      PBIT_KNIGHT, ORTH_NEAR, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // N
      PBIT_KNIGHT, BLCK_PAWN, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // NE
      PBIT_KNIGHT, ORTH_NEAR, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // E
      PBIT_KNIGHT, WHTE_PAWN, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // SE
      PBIT_KNIGHT, ORTH_NEAR, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // S
      PBIT_KNIGHT, WHTE_PAWN, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // SW
      PBIT_KNIGHT, ORTH_NEAR, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // W
      PBIT_KNIGHT, BLCK_PAWN, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // NW
    };
}();

constexpr auto OutgoingThreatsMask = [] {
    std::array<u64, 16> mask{};
    mask[W_PAWN]   = 0b00000010'00000000'00000000'00000000'00000000'00000000'00000010'00000000;
    mask[B_PAWN]   = 0b00000000'00000000'00000010'00000000'00000010'00000000'00000000'00000000;
    mask[W_KNIGHT] = 0b00000001'00000001'00000001'00000001'00000001'00000001'00000001'00000001;
    mask[B_KNIGHT] = 0b00000001'00000001'00000001'00000001'00000001'00000001'00000001'00000001;
    mask[W_BISHOP] = 0b11111110'00000000'11111110'00000000'11111110'00000000'11111110'00000000;
    mask[B_BISHOP] = 0b11111110'00000000'11111110'00000000'11111110'00000000'11111110'00000000;
    mask[W_ROOK]   = 0b00000000'11111110'00000000'11111110'00000000'11111110'00000000'11111110;
    mask[B_ROOK]   = 0b00000000'11111110'00000000'11111110'00000000'11111110'00000000'11111110;
    mask[W_QUEEN]  = 0b11111110'11111110'11111110'11111110'11111110'11111110'11111110'11111110;
    mask[B_QUEEN]  = 0b11111110'11111110'11111110'11111110'11111110'11111110'11111110'11111110;
    mask[W_KING]   = 0;  // excluded
    mask[B_KING]   = 0;  // excluded
    return mask;
}();

constexpr auto SliderMask = [] {
    // PBIT_KING removed due to no king threats
    constexpr auto ORTH = PBIT_QUEEN | PBIT_ROOK;
    constexpr auto DIAG = PBIT_QUEEN | PBIT_BISHOP;

    return std::array<PieceBit, 64>{
      PBIT_NONE, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // N
      PBIT_NONE, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // NE
      PBIT_NONE, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // E
      PBIT_NONE, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // SE
      PBIT_NONE, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // S
      PBIT_NONE, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // SW
      PBIT_NONE, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // W
      PBIT_NONE, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // NW
    };
}();

constexpr auto OutgoingInclusions = [] {
    // Indexed by attacker
    std::array<PieceBit, 16> lut{};
    lut[W_PAWN]   = PBIT_KNIGHT | PBIT_ROOK;
    lut[B_PAWN]   = PBIT_KNIGHT | PBIT_ROOK;
    lut[W_KNIGHT] = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[B_KNIGHT] = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[W_BISHOP] = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK;
    lut[B_BISHOP] = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK;
    lut[W_ROOK]   = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK;
    lut[B_ROOK]   = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK;
    lut[W_QUEEN]  = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[B_QUEEN]  = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[W_KING]   = PBIT_NONE;
    lut[B_KING]   = PBIT_NONE;
    return lut;
}();

constexpr auto IncomingInclusions = [] {
    // Indexed by victim
    std::array<PieceBit, 16> lut{};
    lut[W_PAWN]   = PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[B_PAWN]   = PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[W_KNIGHT] = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[B_KNIGHT] = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[W_BISHOP] = PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[B_BISHOP] = PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[W_ROOK]   = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[B_ROOK]   = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    lut[W_QUEEN]  = PBIT_KNIGHT | PBIT_QUEEN;
    lut[B_QUEEN]  = PBIT_KNIGHT | PBIT_QUEEN;
    lut[W_KING]   = PBIT_NONE;
    lut[B_KING]   = PBIT_NONE;
    return lut;
}();

#ifdef USE_AVX512ICL

// Bits for the pieces around a square. A pawn attacks no further than to the next square, so the
// bits for its attacks, and the one of its victims, are kept for that square only.
constexpr u8 ANY_PAWN    = 0x40;
constexpr u8 PAWN_VICTIM = 0x80;  // knights and rooks

constexpr auto PieceBits = [] {
    std::array<u8, 16> bits{};
    for (Color c : {WHITE, BLACK})
        for (PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN})
            bits[make_piece(c, pt)] = u8(PieceToPieceBit[make_piece(c, pt)])
                                    | (pt == PAWN ? ANY_PAWN : 0)
                                    | (pt == KNIGHT || pt == ROOK ? PAWN_VICTIM : 0);
    return bits;
}();

constexpr u64 NextSquare = 0xFF00;
constexpr u64 AnySquare  = 0x0101010101010101ULL * u8(~(PBIT_PAWN | PAWN_VICTIM));

// What stands around a square: 16 places, by turns one a knight's move away and the first piece on
// a line, clockwise from the north. If there is none, the bits are 0.
struct Surroundings {
    __m512i raySquares;
    __m128i squares, bits;

    Surroundings(__m512i board, Square s) {
        raySquares           = _mm512_loadu_epi8(Permuations[s].data());
        const __m512i pieces = _mm512_permutex2var_epi8(board, raySquares, _mm512_setzero_si512());
        const __m512i lut    = _mm512_broadcast_i32x4(_mm_loadu_epi8(PieceBits.data()));
        const __m512i all    = _mm512_and_si512(_mm512_shuffle_epi8(lut, pieces),
                                                _mm512_set1_epi64(AnySquare | NextSquare));

        // The ends of the lines are taken for pieces, so that 16 bits are set
        const u64 o       = _mm512_test_epi8_mask(pieces, pieces) | 0x8181818181818181ULL;
        const u64 closest = o & ~(o - 0x0303030303030303ULL);

        squares = _mm512_castsi512_si128(_mm512_maskz_compress_epi8(closest, raySquares));
        bits    = _mm512_castsi512_si128(_mm512_maskz_compress_epi8(closest, all));
    }

    // Number of the line that leads to a square, 8 if there is none
    usize line_to(Square s) const {
        const u64 at = _mm512_cmpeq_epi8_mask(raySquares, _mm512_set1_epi8(char(s)));
        return _tzcnt_u64(at & ~0x0101010101010101ULL) / 8;
    }
};

// Of two pieces of different types only one can threaten the other, as the threats of bishops and
// rooks against queens are not counted. If they are of the same type, one threat stands for both.
// So there is at most one threat for each of the 16 places.
struct alignas(32) ContactBits {
    std::array<u8, 16> any{};       // threat in whatever direction
    std::array<u8, 16> outgoing{};  // threat of the piece in the middle
};

// Number 0 is used for the threats of sliders through the square in the middle: the bits of the
// sliders on four lines, and of the queen
constexpr auto Contacts = [] {
    std::array<ContactBits, 16> contacts{};
    for (Color c : {WHITE, BLACK})
        for (PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN})
            for (int i = 0; i < 16; ++i)
            {
                const Piece pc     = make_piece(c, pt);
                const int   square = 8 * (i / 2) + i % 2;

                if (OutgoingThreatsMask[pc] >> square & 1)
                    contacts[pc].outgoing[i] =
                      pt == PAWN ? PAWN_VICTIM : (OutgoingInclusions[pc] & ~PBIT_PAWN) | ANY_PAWN;

                contacts[pc].any[i] =
                  contacts[pc].outgoing[i]
                  | (IncomingInclusions[pc] & ~PieceToPieceBit[pc] & IncomingThreatsMask[square]);
            }
    for (int i = 0; i < 4; ++i)
    {
        contacts[0].any[i]      = SliderMask[8 * i + 1];
        contacts[0].outgoing[i] = PBIT_QUEEN;
    }
    return contacts;
}();

#endif

}
}

#endif
