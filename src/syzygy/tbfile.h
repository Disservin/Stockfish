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

#ifndef TBFILE_H_INCLUDED
#define TBFILE_H_INCLUDED
#ifndef NO_TABLEBASES
    #include <array>
    #include <atomic>
    #include <filesystem>
    #include <memory>
    #include <mutex>

    #include "../types.h"
    #include "tbprobe.h"

namespace Stockfish::Syzygy {
using Material = std::array<int, PIECE_NB>;

class File {
   public:
    File();
    ~File();
    std::filesystem::path path;
    // A nonzero outcome selects DTZ and its corresponding distance map.
    Tablebases::Result
    read(const Position&, const Material&, bool symmetric, bool reverse, int outcome) const;

   private:
    struct Data;
    // Maps and parses the file on first use. Returns null if that failed.
    const Data*                   load(const Material&, bool symmetric, bool dtz) const;
    mutable std::unique_ptr<Data> data;
    mutable std::mutex            mutex;
    mutable std::atomic<bool>     ready{false};
};
}
#endif
#endif
