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

#ifndef TBPROBE_H_INCLUDED
#define TBPROBE_H_INCLUDED

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace Stockfish {
class OptionsMap;
class Position;
namespace Search {
struct RootMove;
}

class Tablebases {
   public:
    // Only FAIL invalidates the score. DTZ recovery can leave CHANGE_STM
    // or the last child's status even when it found a valid distance.
    enum Status {
        CHANGE_STM = -1,
        FAIL,
        OK,
        ZEROING_BEST_MOVE
    };
    struct Result {
        int           score     = 0;
        Status        status    = FAIL;
        bool          fileError = false;  // A registered file could not be mapped or decoded.
        static Result invalid_file() { return {0, FAIL, true}; }
        explicit      operator bool() const { return status != FAIL; }
    };
    struct Config {
        bool rootInTB    = false;
        bool useRule50   = false;
        int  probeDepth  = 0;
        int  cardinality = 0;

        // Set when DTZ ranks a decisive root and the search does not probe: WDL is
        // then only used to skip moves of the winning side that throw away the win.
        int  pruneCardinality = 0;
        bool rootSideWins     = false;
    };
    struct Inventory {
        int wdl = 0, dtz = 0, cardinality = 0;
    };

    Tablebases();
    ~Tablebases();

    // Reinitialize only while all users of this instance are idle.
    Inventory init(const std::string& path);
    Inventory inventory() const { return files; }
    // Scores are relative to the mover with a fresh fifty-move clock.
    // WDL is ±2 for a win/loss, ±1 for a cursed win/blessed loss (drawn
    // under the fifty-move rule), and zero for a draw.
    Result probe_wdl(Position&) const;
    // Signed plies to a capture, pawn move or mate. Cursed wins and blessed
    // losses add 100 to the magnitude. A mated side also returns -1.
    Result probe_dtz(Position&) const;
    Config rank_root_moves(const OptionsMap&,
                           Position&,
                           std::vector<Search::RootMove>&,
                           bool                         exact     = false,
                           const std::function<bool()>& cancelled = {}) const;

   private:
    struct Catalog;
    std::unique_ptr<Catalog> catalog;
    Inventory                files;
    Result                   distance(Position&, bool allowRecovery) const;
    Result                   correct(Position&, bool includePawns) const;
};
}
#endif
