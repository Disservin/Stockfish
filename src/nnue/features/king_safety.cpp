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

#include "king_safety.h"

#include "../../attacks.h"
#include "../../bitboard.h"
#include "../../position.h"
#include "../../types.h"

namespace Stockfish::Eval::NNUE::Features {

namespace {

// Squares of the zone of a king on each square, for each color of the king
constexpr auto ZoneBB = []() {
    std::array<std::array<Bitboard, SQUARE_NB>, COLOR_NB> zones{};
    for (Color c : {WHITE, BLACK})
        for (int s = 0; s < SQUARE_NB; ++s)
        {
            const int f = s & 7, r = s >> 3, fwd = c == WHITE ? 1 : -1;
            for (int dy = -1; dy <= 2; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                {
                    const int ff = f + dx, rr = r + dy * fwd;
                    if (ff >= 0 && ff < 8 && rr >= 0 && rr < 8)
                        zones[c][s] |= Bitboard(1) << (rr * 8 + ff);
                }
        }
    return zones;
}();

}  // namespace

void KingSafety::compute_state(const Position& pos, State& state) {

    const Bitboard occupied = pos.pieces();
    const Square   ksq[COLOR_NB] = {pos.square<KING>(WHITE), pos.square<KING>(BLACK)};
    const Bitboard zones = ZoneBB[WHITE][ksq[WHITE]] | ZoneBB[BLACK][ksq[BLACK]];

    // Attacks on the zones by each color and piece type, pawn to queen
    Bitboard attacks[COLOR_NB][5];

    for (Color c : {WHITE, BLACK})
    {
        attacks[c][0] = c == WHITE ? pawn_attacks_bb<WHITE>(pos.pieces(WHITE, PAWN))
                                   : pawn_attacks_bb<BLACK>(pos.pieces(BLACK, PAWN));

        for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN})
        {
            Bitboard b = 0;
            for (Bitboard pcs = pos.pieces(c, pt); pcs;)
            {
                const Square s = pop_lsb(pcs);
                if (Attacks::attacks_bb(pt, s) & zones)
                    b |= Attacks::attacks_bb(pt, s, occupied);
            }
            attacks[c][pt - PAWN] = b;
        }
    }

    for (Color c : {WHITE, BLACK})
    {
        const Color    them     = ~c;
        const Bitboard defended = attacks[c][0] | attacks[c][1] | attacks[c][2] | attacks[c][3]
                                | attacks[c][4];
        const int      kf = file_of(ksq[c]), kr = rank_of(ksq[c]);
        const int      fwd    = c == WHITE ? 1 : -1;
        const bool     mirror = kf < FILE_E;

        for (int dy = -1; dy <= 2; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int slot = (dy + 1) * 3 + (mirror ? 1 - dx : dx + 1);
                const int f = kf + dx, r = kr + dy * fwd;

                if (f < 0 || f > 7 || r < 0 || r > 7)
                {
                    state[c][slot] = 0;
                    continue;
                }

                const Bitboard sq = square_bb(make_square(File(f), Rank(r)));
                int            st = 0;
                for (int i = 0; i < 5; ++i)
                    st |= bool(attacks[them][i] & sq) << i;
                st |= bool(defended & sq) << 5;

                state[c][slot] = u8(st);
            }
    }
}

void KingSafety::append_active_indices(Color perspective, const Position& pos, IndexList& active) {
    State state;
    compute_state(pos, state);

    for (Color king : {WHITE, BLACK})
        for (int slot = 0; slot < int(NumSlots); ++slot)
            if (state[king][slot])
                active.push_back(make_index(perspective, king, slot, state[king][slot]));
}

}  // namespace Stockfish::Eval::NNUE::Features
