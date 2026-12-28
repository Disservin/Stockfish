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

#ifndef TT_H_INCLUDED
#define TT_H_INCLUDED

#include <cassert>
#include <tuple>

#include "misc.h"
#include "memory.h"
#include "types.h"

namespace Stockfish {

class ThreadPool;
struct Cluster;

// There is only one global hash table for the engine and all its threads.
// For chess in particular, we even allow racy updates between threads to and
// from the TT, as taking the time to synchronize access would cost thinking
// time and thus Elo. As a hash table, collisions are possible and may cause
// chess playing issues (bizarre blunders, faulty mate reports, etc). Fixing
// these also loses Elo; however such risk decreases with larger TT size.
//
// We clearly separate TTData, a local copy of an entry, from TTWriter, which
// writes to the global table.


// An entry has 8 bytes, from the lowest bit on:
//
// depth       8 bit
// generation  5 bit
// bound type  2 bit
// pv node     1 bit
// move       16 bit
// value      16 bit
// evaluation 16 bit
//
// The depth is stored with an offset of DEPTH_NONE, so that zero means that there is no entry.
constexpr int GENERATION_BITS = 5;
constexpr int GENERATION_MASK = (1 << GENERATION_BITS) - 1;

constexpr int GENERATION_SHIFT = 8;
constexpr int BOUND_SHIFT      = GENERATION_SHIFT + GENERATION_BITS;
constexpr int PV_SHIFT         = BOUND_SHIFT + 2;
constexpr int MOVE_SHIFT       = 16;
constexpr int VALUE_SHIFT      = 32;
constexpr int EVAL_SHIFT       = 48;
constexpr u64 MOVE_MASK        = 0xFFFFULL << MOVE_SHIFT;


// A copy of the data already in an entry (possibly collided). The key is read and
// written on its own, so that it may belong to another entry.
struct TTData {
    Move  move;
    Value value, eval;
    Depth depth;
    Bound bound;
    bool  is_pv;

    TTData() = delete;

    // clang-format off
    TTData(Move m, Value v, Value ev, Depth d, Bound b, bool pv) :
        move(m),
        value(v),
        eval(ev),
        depth(d),
        bound(b),
        is_pv(pv) {}
    // clang-format on
};


// This is used to make racy, non-atomic writes to the global TT. Writes are
// not "guaranteed": for chess reasons, we may decide the new data is less
// important than the old.
struct TTWriter {
   public:
    void write(Key k, Value v, bool pv, Bound b, Depth d, Move m, Value ev, u8 generation8) const {
        assert(d > DEPTH_NONE);
        assert(d - DEPTH_NONE < 256);
        assert(generation8 <= GENERATION_MASK);  // TT::new_search() plays nice

        const u32 low = u32(d - DEPTH_NONE) | u32(generation8) << GENERATION_SHIFT
                      | u32(b) << BOUND_SHIFT | u32(pv) << PV_SHIFT | u32(m.raw()) << MOVE_SHIFT;
        const u32 high = u32(u16(v)) | u32(ev) << (EVAL_SHIFT - VALUE_SHIFT);
        write(cluster, index, k, u64(high) << VALUE_SHIFT | low);
    }

    // Decrements the stored depth by the penalty
    void penalize(int penalty) const { penalize(cluster, index, penalty); }

   private:
    friend class TranspositionTable;

    // The members are handed over by value. If a function got the address of a TTWriter, the compiler
    // would have to keep it in memory, and with it all that TranspositionTable::probe() returns.
    static void write(Cluster* cluster, usize index, Key k, u64 data);
    static void penalize(Cluster* cluster, usize index, int penalty);

    Cluster* cluster;
    usize    index;
    TTWriter(Cluster* cl, usize idx) :
        cluster(cl),
        index(idx) {}
};


class TranspositionTable {

   public:
    ~TranspositionTable() { aligned_large_pages_free(table); }

    // Set TT size in MiB
    void resize(usize mbSize, ThreadPool& threads);

    // returns TT size in MiB
    usize size();

    // Re-initialize memory, multithreaded
    void clear(ThreadPool& threads);

    // Must be called at the beginning of each root search to track entry aging
    void new_search();

    // The current age, used when writing new data to the TT
    u8 generation() const;

    // Approximate what fraction of entries (permille) have been written to
    // during this root search.
    int hashfull(int maxAge = 0) const;

    // `probe(key)` is the primary method: given a board position, we lookup
    //  its entry in the table, and return a tuple of:
    //   1) whether the entry already had data on this position
    //   2) a copy of the prior data, if any (may be self-inconsistent due to races)
    //   3) a writer object to the entry
    std::tuple<bool, TTData, TTWriter> probe(const Key key) const;

    // The hash function; its only external use is memory prefetching
    Cluster* get_cluster(const Key key) const;

   private:
    friend struct TTEntry;

    usize    clusterCount;
    Cluster* table = nullptr;

    u8 generation8 = 0;
};

}  // namespace Stockfish

#endif  // #ifndef TT_H_INCLUDED
