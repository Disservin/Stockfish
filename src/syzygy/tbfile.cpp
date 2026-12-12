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

#include "tbfile.h"
#ifndef NO_TABLEBASES
    #include "../position.h"

    #include <algorithm>
    #include <limits>
    #include <numeric>
    #include <vector>
    #ifdef _WIN32
        #ifndef NOMINMAX
            #define NOMINMAX
        #endif
        #include <windows.h>
    #else
        #include <sys/mman.h>
        #include <fcntl.h>
        #include <unistd.h>
    #endif

namespace Stockfish::Syzygy {
namespace {
struct Mapping {
    Mapping()                          = default;
    Mapping(const Mapping&)            = delete;
    Mapping& operator=(const Mapping&) = delete;

    const u8* bytes = nullptr;
    usize     size  = 0;

    bool open(const std::filesystem::path& path) {
        std::error_code ec;
        auto            length = std::filesystem::file_size(path, ec);
        if (ec || length % 64 != 16 || length > std::numeric_limits<usize>::max())
            return false;
        size = usize(length);
    #ifdef _WIN32
        HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (file == INVALID_HANDLE_VALUE)
            return false;
        HANDLE view = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(file);
        if (!view)
            return false;
        bytes = static_cast<const u8*>(MapViewOfFile(view, FILE_MAP_READ, 0, 0, size));
        CloseHandle(view);
    #else
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            return false;
        void* view = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (view == MAP_FAILED)
            return false;
        #ifdef MADV_RANDOM
        // Unrelated probes rarely use adjacent blocks of a large table.
        madvise(view, size, MADV_RANDOM);
        #endif
        bytes = static_cast<const u8*>(view);
    #endif
        return bytes != nullptr;
    }
    ~Mapping() {
        if (bytes)
    #ifdef _WIN32
            UnmapViewOfFile(bytes);
    #else
            munmap(const_cast<u8*>(bytes), size);
    #endif
    }
};

unsigned little(const u8* p, int width) {
    unsigned v = 0;
    for (int i = 0; i < width; ++i)
        v |= unsigned(p[i]) << (8 * i);
    return v;
}

// The compressed stream is big-endian and may be unaligned.
u32 read_be32(const u8* p) {
    return (u32(p[0]) << 24) | (u32(p[1]) << 16) | (u32(p[2]) << 8) | p[3];
}

// All arrays are slices of the mapping. Check the product before advancing.
struct Cursor {
    const Mapping& file;
    usize          offset = 0;
    bool           valid  = true;
    const u8*      take(u64 count, u64 width = 1) {
        if (!valid || count > (file.size - offset) / width)
        {
            valid = false;
            return nullptr;
        }
        auto p = file.bytes + offset;
        offset += usize(count * width);
        return p;
    }
    unsigned get(int width = 1) {
        const u8* p = take(width);
        return p ? little(p, width) : 0;
    }
    void align(usize n) { take((-offset) & (n - 1)); }
};

constexpr int x(int s) { return s % 8; }
constexpr int y(int s) { return s / 8; }
constexpr int edge(int s) { return std::min(x(s), 7 - x(s)); }
// The highest number selects the leader and counts the squares left
// for its companions. A2 leaves 47. A3 rules out both A2 and H2, leaving 45.
constexpr int pawn_number(int s) { return 47 - 12 * edge(s) - 2 * (y(s) - 1) - (x(s) >= 4); }
// The first pawnless square folds into A1-D1-D4, with diagonal squares last.
constexpr int anchors[] = {1, 2, 3, 10, 11, 19, 0, 9, 18, 27};

// When the first king is on the diagonal, reflection still identifies
// pairs on opposite sides of it. The 21 pairs with both kings on the
// diagonal follow the other 441 in the file's numbering.
constexpr auto king_pairs() {
    std::array<std::array<int, 64>, 64> pairs{};
    int                                 ordinary = 0, deferred = 441;
    for (int a : anchors)
        for (int b = 0; b < 64; ++b)
        {
            int dx = x(a) - x(b), dy = y(a) - y(b);
            if (dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1)
                continue;
            if (x(a) == y(a) && y(b) > x(b))
                continue;
            pairs[a][b] = x(a) == y(a) && x(b) == y(b) ? deferred++ : ordinary++;
        }
    return pairs;
}

constexpr auto combinations() {
    std::array<std::array<u64, 8>, 65> c{};
    for (int n = 0; n <= 64; ++n)
    {
        c[n][0] = 1;
        for (int k = 1; k <= std::min(n, 7); ++k)
            c[n][k] = c[n - 1][k - 1] + c[n - 1][k];
    }
    return c;
}
constexpr auto Choose = combinations();
constexpr auto Pair   = king_pairs();

// Rank 8 is the sentinel for the total number of placements in each section.
constexpr auto PawnOffset = [] {
    std::array<std::array<u32, 64>, 6> offsets{};
    for (int k = 1; k <= 5; ++k)
        for (int file = 0; file < 4; ++file)
            for (int s = 8 + file; s < 56; s += 8)
                offsets[k][s + 8] = offsets[k][s] + u32(Choose[pawn_number(s)][k - 1]);
    return offsets;
}();

struct Geometry {
    u8 anchor, triangle, transpose, reflection, pawn;
};

constexpr auto Squares = [] {
    std::array<Geometry, 64> table{};
    int                      triangle = 0;
    for (int s = 0; s < 64; ++s)
    {
        if (x(s) > y(s))
            table[s].triangle = u8(triangle++);
        table[s].transpose  = u8(8 * x(s) + y(s));
        table[s].reflection = u8((x(s) >= 4 ? 7 : 0) | (y(s) >= 4 ? 56 : 0));
        if (y(s) > 0 && y(s) < 7)
            table[s].pawn = u8(pawn_number(s));
    }
    for (int i = 0; i < 10; ++i)
        table[anchors[i]].anchor = u8(i);
    return table;
}();

// The first square off the diagonal fixes the reflection. The four ranges
// have 6×63×62, 4×28×62, 4×7×28 and 4×7×6 entries respectively.
// Unlike the king-pair index, these ranges include adjacent kings.
int triple(int a, int b, int c) {
    int u = a < b, v = (a < c) + (b < c);
    if (x(a) != y(a))
        return (63 * Squares[a].anchor + b - u) * 62 + c - v;
    if (x(b) != y(b))
        return (378 + 28 * y(a) + Squares[b].triangle) * 62 + c - v;
    int ab = 7 * y(a) + y(b) - u;
    if (x(c) != y(c))
        return 30380 + ab * 28 + Squares[c].triangle;
    return 31164 + ab * 6 + y(c) - v;
}

struct Group {
    int begin, end;
    u64 radix, stride;
};

struct Placement {
    Piece              pieces[7];
    std::vector<Group> groups;
    u64                positions = 1;
    bool               opposing  = false;

    bool
    parse(const u8* descriptor, int shift, const Material& counts, int men, Piece pawn, int file) {
        auto nibble        = [&](int i) { return (descriptor[i] >> shift) & 15; };
        opposing           = counts[W_PAWN] && counts[B_PAWN];
        Material remaining = counts;
        for (int i = 0; i < men; ++i)
        {
            pieces[i] = Piece(nibble(1 + opposing + i));
            if (--remaining[pieces[i]] < 0)
                return false;
        }
        // The generator chooses piece order for compression. Only the leading
        // group can mix piece types. For example, KNNvK groups the kings
        // together, while KPPvKP typically starts with P, PP, K, K.
        if (pawn != NO_PIECE)
        {
            if (pieces[0] != pawn || (opposing && pieces[counts[pawn]] != ~pawn))
                return false;
        }
        else
        {
            int singles = std::count(counts.begin(), counts.end(), 1);
            int k       = singles > 2 ? 3 : 2;
            for (int i = 0; i < k; ++i)
                if (counts[pieces[i]] != 1)
                    return false;
            groups.push_back({0, k, k == 3 ? 31332u : 462u, 0});
        }

        for (int i = groups.empty() ? 0 : groups.front().end; i < men;)
        {
            int k = counts[pieces[i]];
            if (i + k > men || !std::all_of(pieces + i, pieces + i + k, [&](Piece p) {
                    return p == pieces[i];
                }))
                return false;
            u64 radix = i == 0 ? PawnOffset[k][56 + file]
                               : Choose[(opposing && groups.size() == 1 ? 48 : 64) - i][k];
            groups.push_back({i, i + k, radix, 0});
            i += k;
        }
        // Placement order determines which squares are still free. Significance
        // slots independently determine how fast each group varies in the index.
        int first = nibble(0), second = opposing ? nibble(1) : -1;
        int n = int(groups.size());
        if (first >= n || second >= n || first == second)
            return false;
        // Every radix counts placements of disjoint men, so N <= 64^7.
        int next = 1 + opposing;
        for (int slot = 0; slot < n; ++slot)
        {
            Group& g = groups[slot == first ? 0 : slot == second ? 1 : next++];
            g.stride = positions;
            positions *= g.radix;
        }
        return true;
    }

    u64 index(const Position& pos, bool flip, int leader) const {
        int      squares[7];
        int      n        = groups.back().end;
        int      k        = groups.front().end;
        int      rankMask = flip ? 56 : 0;
        Bitboard used     = 0;
        // The section lookup already located the leading pawn.
        if (leader >= 0)
        {
            squares[0] = leader;
            used       = square_bb(Square(leader ^ rankMask));
        }
        for (int i = leader >= 0 ? 1 : 0; i < n; ++i)
        {
            Piece    pc        = flip ? ~pieces[i] : pieces[i];
            Bitboard available = pos.pieces(color_of(pc), type_of(pc)) & ~used;
            if (!available)
                return positions;
            Square sq = lsb(available);
            used |= square_bb(sq);
            squares[i] = int(sq) ^ rankMask;
        }
        int mask = Squares[squares[0]].reflection;
        if (leader >= 0)
            mask &= 7;
        for (int i = 0; i < n; ++i)
            squares[i] ^= mask;
        if (leader < 0)
            for (int i = 0; i < k; ++i)
            {
                int s = squares[i];
                if (s == Squares[s].transpose)
                    continue;
                if (s > Squares[s].transpose)
                    for (int j = 0; j < n; ++j)
                        squares[j] = Squares[squares[j]].transpose;
                break;
            }

        u64      index    = 0;
        Bitboard occupied = 0;
        for (const auto& g : groups)
        {
            u64 rank = 0;
            if (!g.begin && leader < 0)
                rank = k == 2 ? Pair[squares[0]][squares[1]]
                              : triple(squares[0], squares[1], squares[2]);
            else
            {
                int ordinals[5], count = 0;
                if (!g.begin)
                    rank = PawnOffset[k][squares[0]];
                for (int i = std::max(1, g.begin); i < g.end; ++i)
                {
                    int s       = squares[i];
                    int ordinal = !g.begin ? Squares[s].pawn
                                           : s - 8 * (opposing && g.begin == k)
                                               - popcount(occupied & (square_bb(Square(s)) - 1));
                    // Insert into the sorted prefix. Most groups contain just one man.
                    int j = count++;
                    while (j && ordinals[j - 1] > ordinal)
                    {
                        ordinals[j] = ordinals[j - 1];
                        --j;
                    }
                    ordinals[j] = ordinal;
                }
                // Identical pieces are interchangeable. In KRRvK the two rooks
                // occupy one of C(62, 2) pairs after removing the kings' squares.
                // For sorted ordinals a < b the pair's rank is C(a, 1) + C(b, 2).
                for (int i = 0; i < count; ++i)
                    rank += Choose[ordinals[i]][i + 1];
            }
            for (int i = g.begin; i < g.end; ++i)
                occupied |= square_bb(Square(squares[i]));
            if (rank >= g.radix)
                return positions;
            index += rank * g.stride;
        }
        return index;
    }
};

// Recursive pairing repeatedly replaces a frequent adjacent pair with a
// new symbol. Its children expand to consecutive runs, so their sizes
// let us skip whole runs without reconstructing the original stream.
// https://web.archive.org/web/20201106232444/http://www.larsson.dogma.net/dcc99.pdf
struct Symbol {
    u16 left, right;
    i16 size = 0;
};
struct Code {
    unsigned length, first;
    u64      base;

    u64 symbol(u64 window) const { return first + ((window - base) >> (64 - length)); }
};
struct DistanceMap {
    unsigned  count;
    const u8* values;
};

// Blocks in one record share a dictionary and a fixed byte size, but
// cover different numbers of positions. For example, a 32-byte block
// of one-bit codes can represent up to 32 × 8 × 256 = 65536 positions.
struct Record {
    Placement           placement;
    unsigned            flags = 0, constant = 0, spanBits = 0;
    u64                 blockBytes = 0, span = 1, blocks = 0, lengthCount = 0;
    std::vector<Symbol> symbols;
    std::vector<Code>   codes;
    DistanceMap         maps[4]{};
    const u8 *          sparse = nullptr, *lengths = nullptr, *payload = nullptr;

    // At most ten one-bit codes, each representing up to 256 positions.
    static constexpr unsigned PrefixBits = 10;
    struct Skip {
        u16 positions: 12;
        u16 bits: 4;
    };
    std::vector<Skip> skips;

    const Code& code_for(u64 window) const {
        const Code* code = codes.data();
        while (window < code->base)
            ++code;  // The longest code has base zero.
        return *code;
    }

    // Count complete symbols in a short prefix. When the target lies beyond
    // their expansions we can consume them together without walking the tree.
    void build_skips() {
        skips.resize(1 << PrefixBits);
        for (usize i = 0; i < skips.size(); ++i)
        {
            u64   window = u64(i) << (64 - PrefixBits);
            Skip& skip   = skips[i];
            while (skip.bits < PrefixBits)
            {
                const Code& code = code_for(window);
                if (skip.bits + code.length > PrefixBits)
                    break;
                u64 id = code.symbol(window);
                if (id >= symbols.size())
                    break;
                skip.positions += symbols[id].size;
                skip.bits += code.length;
                window <<= code.length;
            }
        }
    }

    // Negative size marks the active path, so a back edge rejects the dictionary.
    bool expand(unsigned id, int depth = 0) {
        if (id >= symbols.size() || depth >= 256)
            return false;
        Symbol& node = symbols[id];
        if (node.size)
            return node.size > 0;
        node.size = -1;
        if (node.right == 4095)
            node.size = 1;
        else
        {
            if (!expand(node.left, depth + 1) || !expand(node.right, depth + 1))
                return false;
            node.size = symbols[node.left].size + symbols[node.right].size;
        }
        return node.size <= 256;
    }

    bool header(Cursor& in) {
        flags = in.get();
        if (flags & 128)
        {
            constant = in.get();
            return in.valid;
        }
        unsigned b = in.get(), s = in.get(), padding = in.get();
        blocks      = in.get(4);
        lengthCount = blocks + padding;
        unsigned hi = in.get(), lo = in.get();
        if (!blocks || b >= 64 || s >= 64 || !lo || lo > hi || hi >= 64)
            return false;
        blockBytes = u64(1) << b;
        spanBits   = s;
        span       = u64(1) << s;
        for (unsigned l = lo; l <= hi; ++l)
            codes.push_back({l, in.get(2), 0});
        // Syzygy assigns longer Huffman codes the lower numeric values.
        // Once left-aligned, the bases decrease with length. Equal bases
        // skip unused lengths. Codes of one length are consecutive.
        for (int i = int(codes.size()) - 2; i >= 0; --i)
        {
            Code&       code = codes[i];
            const Code& next = codes[i + 1];
            if (code.first < next.first)
                return false;
            code.base = (next.base + code.first - next.first) / 2;
            if (2 * code.base < next.base)
                return false;
        }
        // An unused leading length can have a threshold beyond every code.
        while (codes.front().base == (u64(1) << codes.front().length))
            codes.erase(codes.begin());
        for (auto& code : codes)
        {
            if (code.base >= (u64(1) << code.length))
                return false;
            code.base <<= 64 - code.length;
        }
        unsigned count = in.get(2);
        if (!count || count > 4096)
            return false;
        symbols.reserve(count);
        for (unsigned i = 0; i < count; ++i)
        {
            unsigned pair = in.get(3);
            symbols.push_back({u16(pair & 4095), u16(pair >> 12)});
        }
        in.align(2);
        for (unsigned i = 0; i < count; ++i)
            if (!expand(i))
                return false;
        build_skips();
        return in.valid;
    }

    void read_maps(Cursor& in) {
        if (!(flags & 2))
            return;
        int width = flags & 16 ? 2 : 1;
        in.align(width);
        for (auto& map : maps)
        {
            map.count  = in.get(width);
            map.values = in.take(map.count, width);
        }
    }

    int decode(u64 index) const {
        if (index >= placement.positions)
            return -1;
        // Entry k points to position k * span + span / 2. Starting at the
        // midpoint bounds the walk in either direction. The final midpoint
        // can land in padding, which has lengths but no compressed data.
        auto entry  = sparse + 6 * (index >> spanBits);
        u64  block  = little(entry, 4);
        i64  offset = i64(index & (span - 1)) - i64(span / 2) + little(entry + 4, 2);
        auto count  = [&] { return little(lengths + 2 * block, 2) + 1; };
        if (block >= lengthCount)
            return -1;
        while (offset < 0)
        {
            if (!block)
                return -1;
            --block;
            offset += count();
        }
        while (offset >= count())
        {
            offset -= count();
            if (++block >= lengthCount)
                return -1;
        }
        if (block >= blocks)
            return -1;

        const u8*      p         = payload + block * blockBytes;
        const u8*      end       = p + blockBytes;
        u64            bits      = 0;
        unsigned       available = 0;
        const unsigned longest   = codes.back().length;
        for (;;)
        {
            // Append a whole word when it fits. Never read into the next block.
            if (available <= 32 && end - p >= 4)
            {
                bits |= u64(read_be32(p)) << (32 - available);
                available += 32;
                p += 4;
            }

            const Skip skip = skips[bits >> (64 - PrefixBits)];
            if (skip.bits && skip.bits <= available && offset >= skip.positions)
            {
                bits <<= skip.bits;
                available -= skip.bits;
                offset -= skip.positions;
                continue;
            }

            u64 window = bits;
            if (available < longest && p < end)
            {
                // Short blocks and codes longer than 32 bits need a partial refill.
                while (available <= 56 && p < end)
                {
                    bits |= u64(*p++) << (56 - available);
                    available += 8;
                }
                window = bits;
                // A 58..63-bit code can straddle nine bytes. Peek at the last
                // byte and consume it only if the selected code needs it.
                if (available < longest && p < end)
                    window |= *p >> (available - 56);
            }
            const Code& code = code_for(window);
            u64         id   = code.symbol(window);
            if (id >= symbols.size())
                return -1;
            if (code.length > available)
            {
                if (p == end)
                    return -1;
                available = available + 8 - code.length;
                bits      = u64(*p++) << (64 - available);
            }
            else
            {
                bits <<= code.length;
                available -= code.length;
            }
            if (offset >= symbols[id].size)
            {
                offset -= symbols[id].size;
                continue;
            }
            while (symbols[id].right != 4095)
            {
                const auto& node     = symbols[id];
                int         leftSize = symbols[node.left].size;
                if (offset < leftSize)
                    id = node.left;
                else
                {
                    offset -= leftSize;
                    id = node.right;
                }
            }
            return symbols[id].left;
        }
    }
};
}

struct File::Data {
    Mapping             mapping;
    Piece               pawn  = NO_PIECE;
    int                 sides = 1;
    std::vector<Record> records;

    bool
    parse(const std::filesystem::path& filename, const Material& counts, bool symmetric, bool dtz) {
        if (!mapping.open(filename))
            return false;
        Cursor in{mapping};
        bool   pawns = counts[W_PAWN] || counts[B_PAWN];
        if (in.get(4) != (dtz ? 0xa50c66d7u : 0x5d23e871u)
            || (in.get() & 3) != unsigned(!symmetric + 2 * pawns))
            return false;
        int men      = std::accumulate(counts.begin(), counts.end(), 0);
        int slots    = 1 + (counts[W_PAWN] && counts[B_PAWN]);
        sides        = (!dtz && !symmetric) ? 2 : 1;
        int sections = pawns ? 4 : 1;
        records.resize(sections * sides);
        for (int f = 0; f < sections; ++f)
        {
            auto desc = in.take(men + slots);
            if (!desc)
                return false;
            if (!f && pawns)
            {
                pawn = Piece(desc[slots] & 15);
                if (type_of(pawn) != PAWN || !counts[pawn])
                    return false;
            }
            for (int side = 0; side < sides; ++side)
                if (!records[f * sides + side].placement.parse(desc, 4 * side, counts, men, pawn,
                                                               f))
                    return false;
        }
        in.align(2);
        for (auto& r : records)
            if (!r.header(in))
                return false;
        if (dtz)
        {
            for (auto& r : records)
                r.read_maps(in);
            in.align(2);
        }
        for (auto& r : records)
            if (r.blocks)
                r.sparse = in.take(1 + (r.placement.positions - 1) / r.span, 6);
        for (auto& r : records)
            r.lengths = in.take(r.lengthCount, 2);
        for (auto& r : records)
            if (r.blocks)
            {
                in.align(64);
                r.payload = in.take(r.blocks, r.blockBytes);
            }
        return in.valid;
    }
};

File::File()  = default;
File::~File() = default;

Tablebases::Result File::read(
  const Position& pos, const Material& counts, bool symmetric, bool reverse, int outcome) const {
    if (path.empty())
        return {};
    // Acquire pairs with the release below so readers see the complete
    // mapping and index. A published null pointer caches a failed load.
    if (!ready.load(std::memory_order_acquire))
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!ready.load(std::memory_order_relaxed))
        {
            data = std::make_unique<Data>();
            if (!data->parse(path, counts, symmetric, outcome != 0))
                data.reset();
            ready.store(true, std::memory_order_release);
        }
    }
    if (!data)
        return Tablebases::Result::invalid_file();
    int turn   = int(pos.side_to_move()) ^ int(reverse);
    int leader = -1;
    if (data->pawn != NO_PIECE)
    {
        Color color = color_of(reverse ? ~data->pawn : data->pawn);
        for (Bitboard pawns = pos.pieces(color, PAWN); pawns;)
        {
            int s = int(pop_lsb(pawns)) ^ (reverse ? 56 : 0);
            if (leader < 0 || Squares[s].pawn > Squares[leader].pawn)
                leader = s;
        }
        if (leader < 0)
            return Tablebases::Result::invalid_file();
    }
    int           section = leader < 0 ? 0 : edge(leader);
    const Record& r       = data->records[section * data->sides + (data->sides == 2 ? turn : 0)];
    if (outcome && (!symmetric || leader >= 0) && int(r.flags & 1) != turn)
        return {0, Tablebases::CHANGE_STM};

    // A constant still belongs to a particular section and turn, and its
    // literal may need the same DTZ mapping as a compressed value.
    int value =
      (r.flags & 128) ? int(r.constant) : r.decode(r.placement.index(pos, reverse, leader));
    if (value < 0)
        return Tablebases::Result::invalid_file();
    if (!outcome)
    {
        if (value > 4)
            return Tablebases::Result::invalid_file();
        return {value - 2, Tablebases::OK};
    }
    if (r.flags & 2)
    {
        // The generator numbers distances by decreasing frequency separately
        // for wins, losses, cursed wins and blessed losses, in that order.
        const auto& map = r.maps[(std::abs(outcome) == 1 ? 2 : 0) + (outcome < 0)];
        if (unsigned(value) >= map.count)
            return Tablebases::Result::invalid_file();
        int width = r.flags & 16 ? 2 : 1;
        value     = little(map.values + value * width, width);
    }
    if (std::abs(outcome) == 1 || !(r.flags & (outcome > 0 ? 4 : 8)))
        value *= 2;
    value += std::abs(outcome) == 1 ? 101 : 1;
    return {outcome > 0 ? value : -value, Tablebases::OK};
}
}
#endif
