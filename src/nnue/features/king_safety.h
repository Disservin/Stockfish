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

#ifndef NNUE_FEATURES_KING_SAFETY_INCLUDED
#define NNUE_FEATURES_KING_SAFETY_INCLUDED

#include <array>

#include "../../misc.h"
#include "../../types.h"
#include "../nnue_common.h"

namespace Stockfish {
class Position;
}

namespace Stockfish::Eval::NNUE::Features {

// Feature King_Safety: the attack state of each square in the zone of each king.
//
// The zone of a king is the 3x4 box of squares from one rank behind it to two ranks in front
// of it (forward as seen by that king's owner), one file to either side. Its 12 slots are
// numbered slot = (dy + 1) * 3 + (dx + 1), with dy in -1..2 forward, and dx in -1..1 mirrored
// so that +1 points towards the h-file for a king on files e-h and towards the a-file for a
// king on files a-d. Slots off the board are never active.
//
// The state of a zone square is a 6-bit mask: bits 0-4 are set when an enemy pawn, knight,
// bishop, rook or queen attacks it (normal attacks with the full board as occupancy), bit 5
// when a friendly piece other than the king attacks it. A slot is active when its state is
// nonzero. The feature index for a perspective is
//   ((king != perspective) * 12 + slot) * 64 + state,
// so the features don't otherwise depend on the perspective, and at most 24 are active.
//
// The attack state depends on sliders anywhere on the board, so the block isn't updated
// incrementally with the move. Instead its accumulator is kept separately and brought up to
// date from the board at evaluation time, by diffing against the last evaluated position
// (see AccumulatorStack::evaluate_king_safety()).
class KingSafety {
   public:
    // Hash value embedded in the evaluation file
    static constexpr u32 HashValue = 0x6b5a4e17u;

    static constexpr IndexType NumSlots  = 12;
    static constexpr IndexType NumStates = 64;

    // Number of feature dimensions
    static constexpr IndexType Dimensions = COLOR_NB * NumSlots * NumStates;

    // Maximum number of simultaneously active features
    static constexpr IndexType MaxActiveDimensions = COLOR_NB * NumSlots;

    using IndexList = ValueList<u16, MaxActiveDimensions>;

    // Zone states of the position, indexed by the color of the king and the slot. It doesn't
    // depend on the perspective.
    using State = std::array<std::array<u8, NumSlots>, COLOR_NB>;

    static constexpr IndexType make_index(Color perspective, Color king, int slot, int state) {
        return (IndexType(king != perspective) * NumSlots + slot) * NumStates + state;
    }

    static void compute_state(const Position& pos, State& state);

    // Get a list of indices for active features, computed from the board
    static void append_active_indices(Color perspective, const Position& pos, IndexList& active);
};

}  // namespace Stockfish::Eval::NNUE::Features

#endif  // #ifndef NNUE_FEATURES_KING_SAFETY_INCLUDED
