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

#ifndef MOVEPICK_H_INCLUDED
#define MOVEPICK_H_INCLUDED

#include <array>

#include "history.h"
#include "misc.h"
#include "movegen.h"
#include "types.h"

namespace Stockfish {

class Position;

namespace Search {
struct Stack;
}

enum Stages : i8;

// The MovePicker class is used to pick one legal move at a time from the
// current position. The most important method is next_move(), which emits one
// new legal move on every call, until there are no moves left, when
// Move::none() is returned. In order to improve the efficiency of the alpha-beta
// algorithm, MovePicker attempts to return the moves which are most likely to get
// a cut-off first.
class MovePicker {

   public:
    MovePicker(const MovePicker&)            = delete;
    MovePicker& operator=(const MovePicker&) = delete;
    MovePicker(const Position&,
               Move,
               Depth,
               const ButterflyHistory*,
               const LowPlyHistory*,
               const CapturePieceToHistory*,
               const SharedHistories*,
               const Search::Stack*);
    MovePicker(const Position&, Move, int, const CapturePieceToHistory*);
    Move next_move();
    void skip_quiet_moves(bool skip);
    bool from_the_back() const;  // the last move was a losing capture or a poor quiet move
#if defined(USE_NEON)
    Move peek() const;
#endif

   private:
    // Whatever works with vectors is not inlined: next_move() would have to align its stack at
    // every call, and lose a register for that
    template<GenType T>
    void                       generate_and_score();
    void                       generate_quiets();
    void                       finish_quiets(int best);
    const PieceToHistory&      continuation_history(int i) const;
    std::array<const char*, 6> history_rows(Piece pc) const;
    void                       prefetch_history_rows() const;
    template<int Block>
    int largest_key_below(int key) const;
    template<int Block>
    Move next_in_order();
    Move next_capture();
    Move next_quiet();
    template<typename Pred>
    Move select(Pred);
    Move best_quiet(int score);
    Move good_capture();
    Move probcut_capture();
    // Quiet moves with at least this score are given out in descending order
    int  limit_in_order() const { return -3560 * depth; }
    void close_gaps();
    u64  larger_keys(int first, int key) const;
    template<bool>
    Move next_rest();

    const Position&              pos;
    const ButterflyHistory*      mainHistory;
    const LowPlyHistory*         lowPlyHistory;
    const CapturePieceToHistory* captureHistory;
    const SharedHistories*       sharedHistory;
    const Search::Stack*         ss;
    Move                         ttMove;
    Stages                       stage;
    Stages                       first_stage;
    int                          threshold;
    Depth                        depth      = 0;
    bool                         skipQuiets = false;

    // The list of moves is not sorted. Every move has a key, and the next one is looked for in
    // blocks of this size, enough for one register of 512 bits.
    static constexpr int KeyBlock = 16;

    // Quiet moves are looked through in larger blocks where the registers are large enough for it.
    // Nearly always there is only one of them, so that the processor does not have to guess at
    // every look where the list ends.
#ifdef USE_AVX2
    static constexpr int QuietBlock = 3 * KeyBlock;
#else
    static constexpr int QuietBlock = KeyBlock;
#endif

    int  count;            // moves in the list
    int  nextKey;          // of the best move that is not out yet
    int  rest, restBegin;  // quiet moves with a score below the limit, the next and the first one
    int  badCount = 0, badNext = 0;
    int  keys[MAX_MOVES + QuietBlock];
    Move moves[MAX_MOVES];
    Move badCaptures[MAX_MOVES];
};

}  // namespace Stockfish

#endif  // #ifndef MOVEPICK_H_INCLUDED
