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

#include "tt.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

#include "bitboard.h"
#include "memory.h"
#include "misc.h"
#include "syzygy/tbprobe.h"
#include "thread.h"

namespace Stockfish {


// A transposition table entry, see tt.h for what is where in it. It is read and written in one go.
struct TTEntry {

    static constexpr int   stored_depth(u64 e) { return u8(e); }
    static constexpr int   generation(u64 e) { return (e >> GENERATION_SHIFT) & GENERATION_MASK; }
    static constexpr Bound bound(u64 e) { return Bound((e >> BOUND_SHIFT) & 3); }
    static constexpr bool  is_pv(u64 e) { return (e >> PV_SHIFT) & 1; }
    static constexpr Value value(u64 e) { return i16(e >> VALUE_SHIFT); }

    // Extract data from the TT entry. We have to convert TT internal bitfields
    // to external types.
    static TTData read(u64 e) {
        return TTData{Move(u16(e >> MOVE_SHIFT)),   value(e), Value(i64(e) >> EVAL_SHIFT),
                      DEPTH_NONE + stored_depth(e), bound(e), is_pv(e)};
    }

    // Returns the age of an entry. We count generations like clocks count hours,
    // i.e. we require 0 - 1 == 31. Unsigned subtraction guarantees the required
    // borrowing.
    static constexpr int relative_age(u64 e, int curr_generation) {
        return unsigned(curr_generation - generation(e)) & GENERATION_MASK;
    }

    RelaxedAtomic<u64> data;
};

// A TranspositionTable is an array of Cluster, of size clusterCount. Each
// cluster consists of ClusterSize number of TTEntry. Each non-empty TTEntry
// contains information on exactly one position. The size of a Cluster should
// divide the size of a cache line for best performance, as the cacheline is
// prefetched when possible.

static constexpr int ClusterSize = 3;
static constexpr int KeyBits     = 21;
static constexpr u64 KeyMask     = (1ULL << KeyBits) - 1;

struct Cluster {
    // keys contains the low 21 bits of the Zobrist keys of the 3 TT entries in this cluster,
    // packed together into 63 bits of an u64
    RelaxedAtomic<u64> keys;
    TTEntry            entry[ClusterSize];
};

static_assert(sizeof(Cluster) == 32, "Suboptimal Cluster size");

// Populates the TTEntry and its key with a new node's data, possibly overwriting
// an old position. The update can be racy.
void TTWriter::write(Cluster* cluster, usize index, Key k, u64 data) {

    const int shift   = KeyBits * int(index);
    const u64 keys    = cluster->keys;
    const u64 keyDiff = ((keys >> shift) ^ k) & KeyMask;
    auto&     entry   = cluster->entry[index].data;

    if (keyDiff)
    {
        cluster->keys = keys ^ (keyDiff << shift);
        entry         = data;
        return;
    }

    const u64 old = entry;

    // Preserve the old ttmove if we don't have a new one
    if (!(data & MOVE_MASK))
        data |= old & MOVE_MASK;

    // Overwrite less valuable entries (cheapest checks first)
    const int depth8 = TTEntry::stored_depth(old);
    if (TTEntry::bound(data) == BOUND_EXACT
        || TTEntry::stored_depth(data) + 2 * TTEntry::is_pv(data) > depth8 - 4
        || TTEntry::relative_age(old, TTEntry::generation(data)))
    {
        entry = data;
        return;
    }

    // Only the move is new
    u64 kept = (old & ~MOVE_MASK) | (data & MOVE_MASK);

    // Secondary aging. Important for elementary mate finding.
    // (*Scaler) Secondary aging on entries relevant to singular extensions
    // generally scales poorly and requires VVLTC verification.
    if (depth8 + DEPTH_NONE >= 5 && TTEntry::bound(old) != BOUND_EXACT)
    {
        const Value v = TTEntry::value(old);

        // Guard against racy underflows, default to "unoccupied"
        if (std::abs(v) < VALUE_INFINITE && is_decisive(v))
            --kept;
    }

    if (kept != old)
        entry = kept;
}

// Flag a TTEntry as useless (decrementing the stored depth by the given penalty)
void TTWriter::penalize(Cluster* cluster, usize index, int penalty) {
    auto&     entry = cluster->entry[index].data;
    const u64 old   = entry;
    // Guard against racy underflows, default to "unoccupied"
    entry = old - std::min(TTEntry::stored_depth(old), penalty);
}


// Sets the size of the transposition table, measured in megabytes.
// Transposition table consists of clusters and each cluster consists
// of ClusterSize number of TTEntry.
void TranspositionTable::resize(usize mbSize, ThreadPool& threads) {
    aligned_large_pages_free(table);

    clusterCount  = mbSize * 1024 * 1024 / sizeof(Cluster);
    usize ttBytes = clusterCount * sizeof(Cluster);

    // Request 1GB pages if we'd get at least eight per NUMA node, to avoid
    // memory oversubscription
    bool hugePageHint = ttBytes >= threads.numa_nodes() * HugePageSize * 8;

    table = static_cast<Cluster*>(aligned_large_pages_alloc_with_hint(ttBytes, hugePageHint));

    if (!table)
    {
        std::cerr << "Failed to allocate " << mbSize << "MB for transposition table." << std::endl;
        exit(EXIT_FAILURE);
    }

    clear(threads);
}

// Returns the size of the transposition table, measured in megabytes
usize TranspositionTable::size() {
    assert(clusterCount * sizeof(Cluster) % (1024 * 1024) == 0);
    return clusterCount * sizeof(Cluster) / (1024 * 1024);
}

// Initializes the entire transposition table to zero, in a multi-threaded way
void TranspositionTable::clear(ThreadPool& threads) {
    generation8             = 0;
    const usize threadCount = threads.num_threads();

    std::vector<usize> threadToNuma = threads.get_bound_thread_to_numa_node();

    std::vector<usize> order(threadCount);
    std::iota(order.begin(), order.end(), 0);

    // To promote good NUMA distribution (esp. with huge pages), we permute
    // threads so that all threads in a NUMA node clear a contiguous region.
    if (threadToNuma.size() == threadCount)
        std::stable_sort(order.begin(), order.end(), [&threadToNuma](usize t1, usize t2) {
            return threadToNuma.at(t1) < threadToNuma.at(t2);
        });

    for (usize i = 0; i < threadCount; ++i)
    {
        threads.run_on_thread(order[i], [this, i, threadCount]() {
            // Each thread will zero its part of the hash table
            const usize stride = clusterCount / threadCount;
            const usize start  = stride * i;
            const usize len    = i + 1 != threadCount ? stride : clusterCount - start;

            std::memset(static_cast<void*>(&table[start]), 0, len * sizeof(Cluster));
        });
    }

    for (usize i = 0; i < threadCount; ++i)
        threads.wait_on_thread(i);
}


// Returns an approximation of the hashtable occupation during a search.
// The hash is x permill full, as per UCI protocol. Only counts entries
// which are younger than maxAge.
int TranspositionTable::hashfull(int maxAge) const {
    int cnt = 0;
    for (int i = 0; i < 1000; ++i)
        for (int j = 0; j < ClusterSize; ++j)
        {
            const u64 e = table[i].entry[j].data;
            cnt += TTEntry::stored_depth(e) && TTEntry::relative_age(e, generation8) <= maxAge;
        }

    return cnt / ClusterSize;
}


// Must be called at the beginning of each root search to track entry aging
void TranspositionTable::new_search() {
    ++generation8;
    // Don't overflow into the other bits of an entry
    generation8 &= GENERATION_MASK;
}


// The current age, used when writing new data to the TT
u8 TranspositionTable::generation() const { return generation8; }


// Looks up the current position in the transposition table. Calling probe(key)
// returns true if the key is found (which may be a collision) and has non-null
// data. Otherwise, it returns false and a pointer to an empty or least valuable
// TTEntry to be replaced later. The value of an entry is its depth minus 8 times
// its relative age.
std::tuple<bool, TTData, TTWriter> TranspositionTable::probe(const Key key) const {

    Cluster* const cluster = get_cluster(key);
    auto&          tte     = cluster->entry;
    const u64      key21   = key & KeyMask;  // Use the low 21 bits as key inside the cluster

    constexpr u64 KeyLsb  = 1ULL | (1ULL << KeyBits) | (1ULL << 2 * KeyBits);
    constexpr u64 KeyMsb  = KeyLsb << (KeyBits - 1);
    const u64     keys    = cluster->keys;
    const u64     keyXors = keys ^ (KeyLsb * key21);
    // This bit twiddling trick will produce a one in the last (=most significant) bit of
    // the first 21bit block matching key21. The bits before that first matching block will
    // be all zeros, but after the first matching block there could be garbage.
    const u64 matches = (keyXors - KeyLsb) & ~keyXors & KeyMsb;

    if (matches)
    {
        static_assert(KeyBits == 21, "Index computation below assumes KeyBits == 21");
        const usize i = (usize(lsb(matches)) >> 4) - 1;
        // This gap is the main place for read races.
        // Once the entry is read, that copy is final.
        const u64 e = tte[i].data;
        if (TTEntry::stored_depth(e))
            return {true, TTEntry::read(e), TTWriter(cluster, i)};

        return {false, TTData{Move::none(), VALUE_NONE, VALUE_NONE, DEPTH_NONE, BOUND_NONE, false},
                TTWriter(cluster, i)};
    }

    // Find an entry to be replaced according to the replacement strategy
    const auto worth = [&](usize i) {
        const u64 e = tte[i].data;
        return TTEntry::stored_depth(e) - 8 * TTEntry::relative_age(e, generation8);
    };

    usize replace      = 0;
    int   replaceValue = worth(0);
    for (usize i = 1; i < ClusterSize; ++i)
    {
        const int value = worth(i);
        if (replaceValue > value)
        {
            replace      = i;
            replaceValue = value;
        }
    }

    return {false, TTData{Move::none(), VALUE_NONE, VALUE_NONE, DEPTH_NONE, BOUND_NONE, false},
            TTWriter(cluster, replace)};
}


// The hash function; its only external use is memory prefetching
Cluster* TranspositionTable::get_cluster(const Key key) const {
    return &table[mul_hi64(key, clusterCount)];
}

}  // namespace Stockfish
