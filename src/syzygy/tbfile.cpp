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

constexpr u32 WdlMagic = 0x5d23e871;
constexpr u32 DtzMagic = 0xa50c66d7;

// Layout bits in the byte after the signature.
constexpr unsigned BothSides = 1;  // WDL stores separate records for each side to move
constexpr unsigned HasPawns  = 2;  // Pawn files have one section per leading pawn file

enum RecordFlag : unsigned {
    BlackToMove  = 1,    // Side to move of a one-sided DTZ record
    MappedValues = 2,    // DTZ values index per-outcome distance maps
    WinPlies     = 4,    // Win distances are stored in plies instead of moves
    LossPlies    = 8,    // Loss distances are stored in plies instead of moves
    WideMap      = 16,   // Distance map entries are 16 bits instead of 8
    SingleValue  = 128,  // Every position in the record has the same value
};

// The data is padded to 64 bytes and followed by a 16-byte checksum.
constexpr int Alignment = 64, ChecksumBytes = 16;

// Dictionary entries pack two 12-bit symbol ids into three bytes.
constexpr int      SymbolBits = 12;
constexpr unsigned SymbolMask = (1 << SymbolBits) - 1;
constexpr unsigned MaxSymbols = 1 << SymbolBits;
// A right child of all ones marks a literal value stored in the left child.
constexpr unsigned Literal      = SymbolMask;
constexpr int      MaxExpansion = 256;

// Each sparse index entry holds a 32-bit block number and a 16-bit offset.
constexpr int SparseEntryBytes = 6;

constexpr int FlipRanks = SQ_A8, FlipFiles = 7;

constexpr int Rule50Plies = 100;

struct Mapping {
    Mapping()                          = default;
    Mapping(const Mapping&)            = delete;
    Mapping& operator=(const Mapping&) = delete;

    const u8* bytes = nullptr;
    usize     size  = 0;

    bool open(const std::filesystem::path& path) {
        std::error_code ec;
        auto            length = std::filesystem::file_size(path, ec);
        if (ec || length % Alignment != ChecksumBytes || length > std::numeric_limits<usize>::max())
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

constexpr int  x(int s) { return s % 8; }
constexpr int  y(int s) { return s / 8; }
constexpr int  edge(int s) { return std::min(x(s), 7 - x(s)); }
constexpr bool on_diagonal(int s) { return x(s) == y(s); }
// The highest number selects the leader and counts the squares left
// for its companions. A2 leaves 47. A3 rules out both A2 and H2, leaving 45.
constexpr int pawn_number(int s) { return 47 - 12 * edge(s) - 2 * (y(s) - 1) - (x(s) >= 4); }
// The first pawnless square folds into A1-D1-D4, with diagonal squares last.
constexpr int anchors[] = {1, 2, 3, 10, 11, 19, 0, 9, 18, 27};

// Two kings have 462 placements up to symmetry. When the first king is on
// the diagonal, reflection still identifies pairs on opposite sides of it.
// The 21 pairs with both kings on the diagonal follow the other 441 in the
// file's numbering.
constexpr int KingPairs = 462, DiagonalKingPairs = 21;

constexpr auto king_pairs() {
    std::array<std::array<int, 64>, 64> pairs{};
    int                                 ordinary = 0, deferred = KingPairs - DiagonalKingPairs;
    for (int a : anchors)
        for (int b = 0; b < 64; ++b)
        {
            int  dx = x(a) - x(b), dy = y(a) - y(b);
            bool adjacent = dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1;
            if (adjacent || (on_diagonal(a) && y(b) > x(b)))
                continue;
            if (on_diagonal(a) && on_diagonal(b))
                pairs[a][b] = deferred++;
            else
                pairs[a][b] = ordinary++;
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
        table[s].transpose = u8(8 * x(s) + y(s));
        if (x(s) >= 4)
            table[s].reflection |= FlipFiles;
        if (y(s) >= 4)
            table[s].reflection |= FlipRanks;
        if (y(s) > 0 && y(s) < 7)
            table[s].pawn = u8(pawn_number(s));
    }
    for (int i = 0; i < 10; ++i)
        table[anchors[i]].anchor = u8(i);
    return table;
}();

// The first square off the diagonal selects one of four consecutive ranges.
// Unlike the king-pair index, these ranges include adjacent kings.
constexpr int FirstOff    = 0;
constexpr int SecondOff   = FirstOff + 6 * 63 * 62;
constexpr int ThirdOff    = SecondOff + 4 * 28 * 62;
constexpr int AllOn       = ThirdOff + 4 * 7 * 28;
constexpr int UniqueTrios = AllOn + 4 * 7 * 6;

int triple(int a, int b, int c) {
    // Later men skip the squares taken by earlier ones.
    int bSkip = a < b, cSkip = (a < c) + (b < c);
    if (!on_diagonal(a))
        return FirstOff + (63 * Squares[a].anchor + b - bSkip) * 62 + c - cSkip;
    if (!on_diagonal(b))
        return SecondOff + (28 * y(a) + Squares[b].triangle) * 62 + c - cSkip;
    int ab = 7 * y(a) + y(b) - bSkip;
    if (!on_diagonal(c))
        return ThirdOff + ab * 28 + Squares[c].triangle;
    return AllOn + ab * 6 + y(c) - cSkip;
}

// Inserts value into the sorted array a[0..count). Most groups hold one man.
void insert_sorted(int a[], int count, int value) {
    int j = count;
    while (j && a[j - 1] > value)
    {
        a[j] = a[j - 1];
        --j;
    }
    a[j] = value;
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
        auto nibble = [&](int i) { return (descriptor[i] >> shift) & 15; };
        opposing    = counts[W_PAWN] && counts[B_PAWN];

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
            bool leadsWithPawn   = pieces[0] == pawn;
            bool opposingFollows = !opposing || pieces[counts[pawn]] == ~pawn;
            if (!leadsWithPawn || !opposingFollows)
                return false;
        }
        else
        {
            // Three unique men lead together when available, otherwise the kings.
            int singles = int(std::count(counts.begin(), counts.end(), 1));
            int k       = singles > 2 ? 3 : 2;
            for (int i = 0; i < k; ++i)
                if (counts[pieces[i]] != 1)
                    return false;
            groups.push_back({0, k, u64(k == 3 ? UniqueTrios : KingPairs), 0});
        }

        int begin = groups.empty() ? 0 : groups.front().end;
        while (begin < men)
        {
            int k = counts[pieces[begin]];
            if (begin + k > men
                || std::count(pieces + begin, pieces + begin + k, pieces[begin]) != k)
                return false;
            groups.push_back({begin, begin + k, group_radix(begin, k, file), 0});
            begin += k;
        }

        // Placement order determines which squares are still free. Significance
        // slots independently determine how fast each group varies in the index.
        int n      = int(groups.size());
        int first  = nibble(0);
        int second = opposing ? nibble(1) : -1;
        if (first >= n || second >= n || first == second)
            return false;

        // Every radix counts placements of disjoint men, so N <= 64^7.
        int next = 1 + opposing;
        for (int slot = 0; slot < n; ++slot)
        {
            int g;
            if (slot == first)
                g = 0;
            else if (slot == second)
                g = 1;
            else
                g = next++;
            groups[g].stride = positions;
            positions *= groups[g].radix;
        }
        return true;
    }

    // Placements for k identical men once all earlier groups are placed.
    u64 group_radix(int begin, int k, int file) const {
        if (begin == 0)  // Leading pawns
            return PawnOffset[k][SQ_A8 + file];
        // Opposing pawns cannot use the first or last rank.
        bool opposingPawns = opposing && groups.size() == 1;
        int  free          = (opposingPawns ? 48 : 64) - begin;
        return Choose[free][k];
    }

    u64 index(const Position& pos, bool flip, int leader) const {
        int  squares[7];
        bool pawns = leader >= 0;
        if (!locate(pos, flip, leader, squares))
            return positions;
        canonicalize(squares, pawns);

        u64      index    = 0;
        Bitboard occupied = 0;
        for (const auto& g : groups)
        {
            u64 rank = group_rank(g, squares, occupied, pawns);
            if (rank >= g.radix)
                return positions;
            index += rank * g.stride;
            for (int i = g.begin; i < g.end; ++i)
                occupied |= square_bb(Square(squares[i]));
        }
        return index;
    }

   private:
    int men() const { return groups.back().end; }
    int leading_men() const { return groups.front().end; }

    // Squares in descriptor order. The section lookup already found the leader.
    bool locate(const Position& pos, bool flip, int leader, int squares[]) const {
        int      mask = flip ? FlipRanks : 0;
        int      i    = 0;
        Bitboard used = 0;
        if (leader >= 0)
        {
            squares[i++] = leader;
            used         = square_bb(Square(leader ^ mask));
        }
        for (; i < men(); ++i)
        {
            Piece    pc        = flip ? ~pieces[i] : pieces[i];
            Bitboard available = pos.pieces(color_of(pc), type_of(pc)) & ~used;
            if (!available)
                return false;
            Square sq = lsb(available);
            used |= square_bb(sq);
            squares[i] = int(sq) ^ mask;
        }
        return true;
    }

    // Maps to the symmetric position the generator stored. Pawn tables only
    // mirror files; pawnless tables also mirror ranks and the A1-H8 diagonal.
    void canonicalize(int squares[], bool pawns) const {
        int mask = Squares[squares[0]].reflection;
        if (pawns)
            mask &= FlipFiles;
        for (int i = 0; i < men(); ++i)
            squares[i] ^= mask;

        if (pawns || !above_diagonal(squares))
            return;
        for (int i = 0; i < men(); ++i)
            squares[i] = Squares[squares[i]].transpose;
    }

    bool above_diagonal(const int squares[]) const {
        for (int i = 0; i < leading_men(); ++i)
            if (!on_diagonal(squares[i]))
                return squares[i] > Squares[squares[i]].transpose;
        return false;
    }

    u64 group_rank(const Group& g, const int squares[], Bitboard occupied, bool pawns) const {
        int k = leading_men();
        if (g.begin == 0 && !pawns)
            return k == 2 ? Pair[squares[0]][squares[1]]
                          : triple(squares[0], squares[1], squares[2]);

        u64 rank  = 0;
        int first = g.begin;
        if (g.begin == 0)
        {
            rank  = PawnOffset[k][squares[0]];
            first = 1;
        }
        // Opposing pawns are numbered without the first rank.
        int rankSkip = opposing && g.begin == k ? 8 : 0;

        int ordinals[5], count = 0;
        for (int i = first; i < g.end; ++i)
        {
            int s = squares[i];
            int ordinal;
            if (g.begin == 0)
                ordinal = Squares[s].pawn;
            else
                ordinal = s - rankSkip - popcount(occupied & (square_bb(Square(s)) - 1));
            insert_sorted(ordinals, count++, ordinal);
        }
        // Identical pieces are interchangeable. In KRRvK the two rooks
        // occupy one of C(62, 2) pairs after removing the kings' squares.
        // For sorted ordinals a < b the pair's rank is C(a, 1) + C(b, 2).
        for (int i = 0; i < count; ++i)
            rank += Choose[ordinals[i]][i + 1];
        return rank;
    }
};

// Recursive pairing repeatedly replaces a frequent adjacent pair with a
// new symbol. Its children expand to consecutive runs, so their sizes
// let us skip whole runs without reconstructing the original stream.
// https://web.archive.org/web/20201106232444/http://www.larsson.dogma.net/dcc99.pdf
struct Symbol {
    u16 left, right;
    i16 size = 0;

    bool literal() const { return right == Literal; }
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

    int map_width() const { return (flags & WideMap) ? 2 : 1; }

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
        if (id >= symbols.size() || depth >= MaxExpansion)
            return false;
        Symbol& node = symbols[id];
        if (node.size)
            return node.size > 0;
        if (node.literal())
        {
            node.size = 1;
            return true;
        }
        node.size = -1;
        if (!expand(node.left, depth + 1) || !expand(node.right, depth + 1))
            return false;
        node.size = symbols[node.left].size + symbols[node.right].size;
        return node.size <= MaxExpansion;
    }

    bool header(Cursor& in) {
        flags = in.get();
        if (flags & SingleValue)
        {
            constant = in.get();
            return in.valid;
        }
        unsigned blockBits = in.get(), sparseBits = in.get(), padding = in.get();
        blocks           = in.get(4);
        lengthCount      = blocks + padding;
        unsigned longest = in.get(), shortest = in.get();
        if (!blocks || blockBits >= 64 || sparseBits >= 64)
            return false;
        if (!shortest || shortest > longest || longest >= 64)
            return false;
        blockBytes = u64(1) << blockBits;
        spanBits   = sparseBits;
        span       = u64(1) << sparseBits;
        return read_codes(in, shortest, longest) && read_symbols(in);
    }

    bool read_codes(Cursor& in, unsigned shortest, unsigned longest) {
        for (unsigned l = shortest; l <= longest; ++l)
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
        return true;
    }

    bool read_symbols(Cursor& in) {
        unsigned count = in.get(2);
        if (!count || count > MaxSymbols)
            return false;
        symbols.reserve(count);
        for (unsigned i = 0; i < count; ++i)
        {
            unsigned pair = in.get(3);
            symbols.push_back({u16(pair & SymbolMask), u16(pair >> SymbolBits)});
        }
        in.align(2);
        for (unsigned i = 0; i < count; ++i)
            if (!expand(i))
                return false;
        build_skips();
        return in.valid;
    }

    void read_maps(Cursor& in) {
        if (!(flags & MappedValues))
            return;
        int width = map_width();
        in.align(width);
        for (auto& map : maps)
        {
            map.count  = in.get(width);
            map.values = in.take(map.count, width);
        }
    }

    // Converts a stored DTZ value into signed plies for the WDL outcome.
    // Returns zero when the value lies outside the distance map.
    int distance(int value, int outcome) const {
        bool cursed = std::abs(outcome) == 1;
        if (flags & MappedValues)
        {
            // The generator numbers distances by decreasing frequency separately
            // for wins, losses, cursed wins and blessed losses, in that order.
            const auto& map = maps[(cursed ? 2 : 0) + (outcome < 0)];
            if (unsigned(value) >= map.count)
                return 0;
            int width = map_width();
            value     = little(map.values + value * width, width);
        }
        // Stored in moves unless flagged as plies. Cursed results always use moves.
        unsigned pliesFlag = outcome > 0 ? WinPlies : LossPlies;
        if (cursed || !(flags & pliesFlag))
            value *= 2;
        value += cursed ? Rule50Plies + 1 : 1;
        return outcome > 0 ? value : -value;
    }

    // Returns the stored value at the index, or -1 when the data is invalid.
    int decode(u64 index) const {
        if (flags & SingleValue)
            return int(constant);
        if (index >= placement.positions)
            return -1;

        u64 block;
        i64 offset;
        if (!find_block(index, block, offset))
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
            return expand_at(unsigned(id), int(offset));
        }
    }

   private:
    // Finds the block holding the index and the position's offset inside it.
    // Entry k points to position k * span + span / 2. Starting at the
    // midpoint bounds the walk in either direction. The final midpoint
    // can land in padding, which has lengths but no compressed data.
    bool find_block(u64 index, u64& block, i64& offset) const {
        auto entry = sparse + SparseEntryBytes * (index >> spanBits);
        auto size  = [&] { return i64(little(lengths + 2 * block, 2)) + 1; };
        block      = little(entry, 4);
        offset     = i64(index & (span - 1)) - i64(span / 2) + little(entry + 4, 2);
        if (block >= lengthCount)
            return false;
        while (offset < 0)
        {
            if (!block)
                return false;
            --block;
            offset += size();
        }
        while (offset >= size())
        {
            offset -= size();
            if (++block >= lengthCount)
                return false;
        }
        return block < blocks;
    }

    // Walks down the pair tree to the literal at the offset.
    int expand_at(unsigned id, int offset) const {
        while (!symbols[id].literal())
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

        unsigned layout = (symmetric ? 0 : BothSides) | (pawns ? HasPawns : 0);
        if (in.get(4) != (dtz ? DtzMagic : WdlMagic) || (in.get() & 3) != layout)
            return false;

        int men      = std::accumulate(counts.begin(), counts.end(), 0);
        int slots    = 1 + (counts[W_PAWN] && counts[B_PAWN]);
        int sections = pawns ? 4 : 1;
        sides        = (!dtz && !symmetric) ? 2 : 1;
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
            {
                Placement& placement = records[f * sides + side].placement;
                if (!placement.parse(desc, 4 * side, counts, men, pawn, f))
                    return false;
            }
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
                r.sparse = in.take(1 + (r.placement.positions - 1) / r.span, SparseEntryBytes);
        for (auto& r : records)
            r.lengths = in.take(r.lengthCount, 2);
        for (auto& r : records)
            if (r.blocks)
            {
                in.align(Alignment);
                r.payload = in.take(r.blocks, r.blockBytes);
            }
        return in.valid;
    }

    // The leading pawn has the highest pawn number among the pawns of its
    // color. Returns -1 when the table or position has no such pawn.
    int leading_pawn(const Position& pos, bool reverse) const {
        if (pawn == NO_PIECE)
            return -1;
        int   leader = -1;
        Color color  = color_of(reverse ? ~pawn : pawn);
        for (Bitboard b = pos.pieces(color, PAWN); b;)
        {
            int s = int(pop_lsb(b)) ^ (reverse ? FlipRanks : 0);
            if (leader < 0 || Squares[s].pawn > Squares[leader].pawn)
                leader = s;
        }
        return leader;
    }
};

File::File()  = default;
File::~File() = default;

const File::Data* File::load(const Material& counts, bool symmetric, bool dtz) const {
    // Acquire pairs with the release below so readers see the complete
    // mapping and index. A published null pointer caches a failed load.
    if (ready.load(std::memory_order_acquire))
        return data.get();

    std::lock_guard<std::mutex> lock(mutex);
    if (!ready.load(std::memory_order_relaxed))
    {
        data = std::make_unique<Data>();
        if (!data->parse(path, counts, symmetric, dtz))
            data.reset();
        ready.store(true, std::memory_order_release);
    }
    return data.get();
}

Tablebases::Result File::read(
  const Position& pos, const Material& counts, bool symmetric, bool reverse, int outcome) const {
    using Result = Tablebases::Result;
    if (path.empty())
        return {};
    const Data* d = load(counts, symmetric, outcome != 0);
    if (!d)
        return Result::invalid_file();

    int leader = d->leading_pawn(pos, reverse);
    if (d->pawn != NO_PIECE && leader < 0)
        return Result::invalid_file();

    int           turn    = int(pos.side_to_move()) ^ int(reverse);
    int           section = leader < 0 ? 0 : edge(leader);
    int           side    = d->sides == 2 ? turn : 0;
    const Record& r       = d->records[section * d->sides + side];

    bool dtz = outcome != 0;
    if (dtz && (!symmetric || leader >= 0) && int(r.flags & BlackToMove) != turn)
        return {0, Tablebases::CHANGE_STM};

    // A constant still belongs to a particular section and turn, and its
    // literal may need the same DTZ mapping as a compressed value.
    u64 index = (r.flags & SingleValue) ? 0 : r.placement.index(pos, reverse, leader);
    int value = r.decode(index);
    if (value < 0)
        return Result::invalid_file();

    if (!dtz)
    {
        // Stored WDL values 0..4 stand for scores -2..2.
        if (value > 4)
            return Result::invalid_file();
        return {value - 2, Tablebases::OK};
    }

    int plies = r.distance(value, outcome);
    if (!plies)
        return Result::invalid_file();
    return {plies, Tablebases::OK};
}
}
#endif
