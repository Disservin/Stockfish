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

#include "movepick.h"

#include <algorithm>  // IWYU pragma: keep
#include <array>
#include <cassert>
#include <initializer_list>
#include <limits>

#ifdef USE_AVX2
    #include <immintrin.h>
#elif defined(USE_NEON)
    #include <arm_neon.h>
#endif

#include "attacks.h"
#include "bitboard.h"
#include "misc.h"
#include "position.h"
#include "search.h"
// IWYU pragma: no_include "syzygy/tbprobe.h"

namespace Stockfish {

enum Stages : i8 {
    TT,
    INIT_FIRST_STAGE,

    GOOD_CAPTURE,
    GOOD_QUIET,
    GOOD_REST,
    BAD_CAPTURE,
    BAD_QUIET,
    BAD_REST,

    QSEARCH,

    EVASION,

    PROBCUT,
};

namespace {

// Weights of the order of quiet moves, used by both versions of the scoring below
constexpr int LesserWeight = 20;  // times the piece: attacked by a lesser piece
constexpr int CheckBonus   = 16384;

constexpr int GoodQuietThreshold = -14000;
constexpr int NoScore            = -(1 << 22);  // below all others
constexpr int CaptureBonus       = 1 << 20;     // puts captures before all other evasions

// The key of a move is KeyScale * score - number of the move in the list. The moves are given
// out by descending keys, so by descending scores and in their old order if these are equal.
constexpr int KeyShift = 8;
constexpr int KeyScale = 1 << KeyShift;
constexpr int NoKey    = std::numeric_limits<int>::min();
constexpr int FirstKey = 1 << 30;  // above all others
static_assert(KeyScale >= MAX_MOVES);

constexpr int score_of(int key) { return (key + KeyScale - 1) >> KeyShift; }

#ifdef USE_AVX2
// Adds the vector to each eight of so many numbers. Returns the largest sums, taken as unsigned.
template<int Size>
sf_always_inline __m256i largest_sum(const int* numbers, __m256i v) {

    const auto sum = [&](int i) {
        return _mm256_add_epi32(v,
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(numbers + i)));
    };

    __m256i largest = _mm256_max_epu32(sum(0), sum(8));
    UNROLLED_FOR (int i = 16; i < Size; i += 16)
        largest = _mm256_max_epu32(largest, _mm256_max_epu32(sum(i), sum(i + 8)));
    return largest;
}
#endif

// Fold the move-ordering weights into the lookup tables at compile time.
template<int Scale>
constexpr auto ScaledPieceValue = [] {
    std::array<int, PIECE_NB> values{};
    for (int i = 0; i < PIECE_NB; ++i)
        values[i] = Scale * PieceValue[i];
    return values;
}();

#ifdef USE_AVX512ICL
// The sums 2 * pawnHistory + continuation histories, one row of 64 squares for each piece type,
// in the order in which the unpack instructions leave them
struct alignas(64) QuietSums {
    int rows[PIECE_TYPE_NB * SQUARE_NB];

    // Place of a square in its row
    static constexpr auto Slots = [] {
        std::array<u8, SQUARE_NB> slots{};
        for (int s = 0; s < SQUARE_NB; ++s)
            slots[s] = u8((s & 35) | ((s & 4) << 2) | ((s & 24) >> 1));
        return slots;
    }();

    sf_always_inline void sum(PieceType pt, const std::array<const char*, 6>& row) {

        const auto load = [&](int r, int i) { return _mm512_loadu_si512(row[r] + 64 * i); };

        const __m512i twoOne = _mm512_set1_epi32(0x00010002);
        const __m512i oneOne = _mm512_set1_epi16(1);

        UNROLLED_FOR (int i = 0; i < 2; ++i)
        {
            const __m512i vp = load(0, i), v0 = load(1, i), v1 = load(2, i);
            const __m512i v2 = load(3, i), v3 = load(4, i), v5 = load(5, i);

            __m512i lo = _mm512_madd_epi16(_mm512_unpacklo_epi16(vp, v0), twoOne);
            __m512i hi = _mm512_madd_epi16(_mm512_unpackhi_epi16(vp, v0), twoOne);
            lo         = _mm512_dpwssd_epi32(lo, _mm512_unpacklo_epi16(v1, v2), oneOne);
            hi         = _mm512_dpwssd_epi32(hi, _mm512_unpackhi_epi16(v1, v2), oneOne);
            lo         = _mm512_dpwssd_epi32(lo, _mm512_unpacklo_epi16(v3, v5), oneOne);
            hi         = _mm512_dpwssd_epi32(hi, _mm512_unpackhi_epi16(v3, v5), oneOne);

            _mm512_store_si512(&rows[SQUARE_NB * pt + 32 * i], lo);
            _mm512_store_si512(&rows[SQUARE_NB * pt + 32 * i + 16], hi);
        }
    }
};

// Turns masks[0..7] round: byte s of the result has bit 7 - i if square s is in masks[i]
sf_always_inline __m512i masks_by_square(__m512i masks) {
    static constexpr auto ByRank = [] {
        std::array<u8, 64> index{};
        for (int i = 0; i < 64; ++i)
            index[i] = u8(8 * (i % 8) + i / 8);
        return index;
    }();

    const __m512i ranks = _mm512_permutexvar_epi8(_mm512_loadu_si512(ByRank.data()), masks);
    return _mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi64(0x8040201008040201), ranks, 0);
}

// The values at 16 places of a table. To load them one by one takes fewer operations than a gather
// instruction on AMD, and Intel's processors before Sapphire Rapids gather slowly since their
// microcode closes the leak called Downfall.
template<typename T>
sf_always_inline __m512i look_up(const T* table, __m512i places) {
    alignas(64) u32 p[16];
    _mm512_store_si512(p, places);

    const auto at = [&](int i) { return table[p[i]]; };

    if constexpr (sizeof(T) == 4)
        return _mm512_setr_epi32(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7), at(8),
                                 at(9), at(10), at(11), at(12), at(13), at(14), at(15));
    else
        return _mm512_cvtepi16_epi32(_mm256_setr_epi16(at(0), at(1), at(2), at(3), at(4), at(5),
                                                       at(6), at(7), at(8), at(9), at(10), at(11),
                                                       at(12), at(13), at(14), at(15)));
}

// A table with one entry per piece, the same for both colors
template<typename F>
constexpr auto by_piece(F f) {
    std::array<int, PIECE_NB> table{};
    for (int pc = 0; pc < PIECE_NB; ++pc)
        table[pc] = f(pc & 7);
    return table;
}

constexpr int mask_bit(int pt) { return 1 << (7 - pt); }

alignas(64) constexpr auto RowStart = by_piece([](int pt) { return SQUARE_NB * pt; });
template<int Weight>
alignas(64) constexpr auto PieceWeight = by_piece([](int pt) {
    return pt <= QUEEN ? Weight * PieceValue[pt] : 0;
});
alignas(64) constexpr auto CheckBit    = by_piece([](int pt) {
    return pt >= PAWN && pt <= QUEEN ? mask_bit(pt) : 0;
});
alignas(64) constexpr auto LesserBits  = by_piece([](int pt) {
    return pt == KNIGHT || pt == BISHOP ? mask_bit(PAWN)
          : pt == ROOK                   ? mask_bit(PAWN) | mask_bit(KNIGHT) | mask_bit(BISHOP)
          : pt == QUEEN ? mask_bit(PAWN) | mask_bit(KNIGHT) | mask_bit(BISHOP) | mask_bit(ROOK)
                        : 0;
});
#else
// The sums 2 * pawnHistory + continuation histories for the moves of one side. A type of piece and
// a square make a cell, so that one number leads to the right place in all six tables.
struct QuietSums {
    static constexpr usize cell(PieceType pt, Square s) { return SQUARE_NB * usize(pt) + s; }

    // One row is added after the other. On x86, GCC would load several values first, run out of
    // registers and then read all six addresses from the stack again for every move.
    sf_always_inline int operator[](usize c) const {
        int        sum = 2 * ph[c];
        const auto add = [&sum](int value) {
            sum += value;
    #if defined(__GNUC__) && defined(USE_SSE2)
            asm("" : "+r"(sum));
    #endif
        };
        add(c0[c]);
        add(c1[c]);
        add(c2[c]);
        add(c3[c]);
        add(c5[c]);
        return sum;
    }

    const StatsEntry<i16, 8192, true>* ph;
    const StatsEntry<i16, 30000, true>*c0, *c1, *c2, *c3, *c5;
};
#endif

}  // namespace


// Constructors of the MovePicker class. As arguments, we pass information
// to decide which class of moves to emit, to help sorting the (presumably)
// good moves first, and how important move ordering is at the current node.

// MovePicker constructor for the main search and for the quiescence search
MovePicker::MovePicker(const Position&              p,
                       Move                         ttm,
                       Depth                        d,
                       const ButterflyHistory*      mh,
                       const LowPlyHistory*         lph,
                       const CapturePieceToHistory* cph,
                       const SharedHistories*       sh,
                       const Search::Stack*         stack) :
    pos(p),
    mainHistory(mh),
    lowPlyHistory(lph),
    captureHistory(cph),
    sharedHistory(sh),
    ss(stack),
    ttMove(ttm),
    depth(d) {

    first_stage = pos.checkers() ? EVASION : depth > 0 ? GOOD_CAPTURE : QSEARCH;

    stage = ttm && pos.legal(ttm) ? TT : INIT_FIRST_STAGE;
}

// MovePicker constructor for ProbCut: we generate captures with Static Exchange
// Evaluation (SEE) greater than or equal to the given threshold.
MovePicker::MovePicker(const Position& p, Move ttm, int th, const CapturePieceToHistory* cph) :
    pos(p),
    captureHistory(cph),
    ttMove(ttm),
    threshold(th) {

    assert(!pos.checkers());

    first_stage = PROBCUT;
    stage       = ttm && pos.capture_stage(ttm) && pos.legal(ttm) ? TT : INIT_FIRST_STAGE;
}

// The continuation history of the move that was made i plies before this position
inline const PieceToHistory& MovePicker::continuation_history(int i) const {
    return *(ss - i)->continuationHistory;
}

// The six rows of 64 squares in the histories that count for the quiet moves of a piece
std::array<const char*, 6> MovePicker::history_rows(Piece pc) const {

    const auto address = [](const auto& row) {
        static_assert(sizeof(row) == 2 * SQUARE_NB);
        return reinterpret_cast<const char*>(&row);
    };

    return {address(sharedHistory->pawn_entry(pos)[pc]), address(continuation_history(1)[pc]),
            address(continuation_history(2)[pc]),        address(continuation_history(3)[pc]),
            address(continuation_history(4)[pc]),        address(continuation_history(6)[pc])};
}

// The scores of the quiet moves need these rows for every type of piece we have, all at once,
// and most of them have to come from far away: they do not fit into the caches, or another thread
// has written there. Always inline, because GCC 12 and 13 drop every call of a function that does
// nothing but prefetch. Not on x86 CPUs without AVX2: on Ivy Bridge a prefetch of a line that is
// in the cache already takes 43 cycles.
sf_always_inline void MovePicker::prefetch_history_rows() const {

#if !defined(USE_SSE2) || defined(USE_AVX2)
    const Color us   = pos.side_to_move();
    const auto  rows = history_rows(make_piece(us, KING));

    ROLLED_FOR (PieceType pt = PAWN; pt <= KING; ++pt)
    {
        // For a type that we do not have, the rows of the king once more: whether it is there is
        // asked for both sides in turn, and a jump would often be foretold wrongly.
        const isize there = -isize(bool(pos.pieces(us, pt)));
        const isize back  = there & (2 * SQUARE_NB * (pt - KING));

        UNROLLED_FOR (int k = 0; k < int(rows.size()); ++k)
        {
            prefetch(rows[k] + back);
            prefetch(rows[k] + back + 64);
        }
    }
#endif
}

// Generates captures or evasions and assigns a numerical value to each move, used for ordering.
// Captures are ordered by Most Valuable Victim (MVV), preferring captures with a good history.
template<GenType Type>
sf_never_inline void MovePicker::generate_and_score() {

    static_assert(Type == CAPTURES || Type == EVASIONS, "Wrong type");

    // The quiet moves come next, if no capture is good enough
    if (Type == CAPTURES && first_stage == GOOD_CAPTURE && !skipQuiets)
        prefetch_history_rows();

    const int n = count = int(generate<Type>(pos, moves) - moves);

    [[maybe_unused]] const Bitboard threats = n ? pos.threats_by(ALL_PIECES) : 0;

    const auto* mainHist = Type == EVASIONS ? &(*mainHistory)[pos.side_to_move()] : nullptr;
    const auto* ch0      = Type == EVASIONS ? &continuation_history(1) : nullptr;

    // The largest key is found on the way. To read the keys back in blocks right after they have
    // been written one by one would have to wait for all these writes.
    int best = NoKey;

    for (int i = 0; i < n; ++i)
    {
        const Move   m             = moves[i];
        const Square to            = m.to_sq();
        const Piece  capturedPiece = pos.piece_on(to);

        int value;
        if constexpr (Type == CAPTURES)
            value =
              capture_entry(*captureHistory, pos, m, threats) + ScaledPieceValue<7>[capturedPiece];

        else if (pos.capture_stage(m))
            value = PieceValue[capturedPiece] + CaptureBonus;
        else
            value = (*mainHist)[m.raw()] + (*ch0)[pos.moved_piece(m)][to];

        keys[i] = KeyScale * value - i;
        best    = std::max(best, keys[i]);
    }

    // The keys are read in blocks
    for (int i = 0; i < KeyBlock; ++i)
        keys[n + i] = NoKey;

    nextKey = best;
}

#ifdef USE_AVX512ICL
// Generates all quiet moves and scores them, 16 at a time
sf_never_inline void MovePicker::generate_quiets() {

    const Color us = pos.side_to_move();

    // The six [piece][to] tables are summed up row by row for every type of piece there is.
    // This touches each cache line once and lets the CPU load all of them at the same time.
    QuietSums sums;
    for (PieceType pt = PAWN; pt <= KING; ++pt)
        if (pos.pieces(us, pt))
            sums.sum(pt, history_rows(make_piece(us, pt)));

    const int n = count = int(generate<QUIETS>(pos, moves) - moves);

    const auto table = [](const auto& t) { return _mm512_load_si512(t.data()); };

    // One byte for every square. Threats: bit 7 for all pieces, the next ones for each type.
    const i16*    mainHist = reinterpret_cast<const i16*>(&(*mainHistory)[us]);
    const __m512i board    = _mm512_loadu_si512(pos.piece_array().data());
    const __m512i threats  = masks_by_square(_mm512_loadu_si512(pos.all_threats()));
    const __m512i slots    = _mm512_loadu_si512(QuietSums::Slots.data());
    const __m512i checks   = masks_by_square(_mm512_loadu_si512(pos.all_check_squares()));

    const __m512i lanes = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(AllSquares));
    const __m512i noKey = _mm512_set1_epi32(NoKey);
    __m512i       best  = noKey;

    // The keys are read in whole blocks
    const auto fill = [&](int first) {
        UNROLLED_FOR (int i = 0; i < QuietBlock; i += 16)
            _mm512_storeu_si512(keys + first + i, noKey);
    };
    fill(0);
    if (n >= QuietBlock)
        fill(n);

    for (int i = 0; i < n; i += 16)
    {
        const u16     valid = u16(_bzhi_u32(0xFFFF, std::min(n - i, 16)));
        const __m512i m     = _mm512_maskz_cvtepu16_epi32(
          valid, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(moves + i)));

        // Byte lookups use the lowest six bits of an index, those of 16 numbers the lowest four
        const auto byte = [](__m512i index, __m512i bytes) {
            return _mm512_maskz_permutexvar_epi8(0x1111111111111111, index, bytes);
        };

        const __m512i from        = _mm512_srli_epi32(m, Move::FromSqShift);
        const __m512i pc          = byte(from, board);
        const __m512i threatsTo   = byte(m, threats);
        const __m512i threatsFrom = byte(from, threats);

        const __m512i cell =
          _mm512_ternarylogic_epi32(_mm512_permutexvar_epi32(pc, table(RowStart)),
                                    _mm512_permutexvar_epi8(m, slots), _mm512_set1_epi32(63), 0xF8);

        // histories
        const __m512i main = look_up(mainHist, m);

        __m512i value = _mm512_add_epi32(look_up(sums.rows, cell), _mm512_slli_epi32(main, 1));

        // penalty for moving to a square threatened by a lesser piece
        // or bonus for escaping an attack by a lesser piece.
        const __m512i lesser = _mm512_permutexvar_epi32(pc, table(LesserBits));
        const __m512i weight = _mm512_permutexvar_epi32(pc, table(PieceWeight<LesserWeight>));
        const u16     into   = _mm512_test_epi32_mask(threatsTo, lesser);
        const u16     outOf  = _mm512_test_epi32_mask(threatsFrom, lesser);
        value                = _mm512_mask_sub_epi32(value, into, value, weight);
        value                = _mm512_mask_add_epi32(value, outOf, value, weight);

        // bonus for checks that do not lose material
        const u32 giving =
          valid
          & _mm512_test_epi32_mask(byte(m, checks), _mm512_permutexvar_epi32(pc, table(CheckBit)));
        if (giving)
        {
            u32 good = 0;
            for (u32 b = giving; b; b &= b - 1)
            {
                const int k = lsb(b);
                good |= u32(pos.see_ge(moves[i + k], -75)) << k;
            }
            value = _mm512_mask_add_epi32(value, u16(good), value, _mm512_set1_epi32(CheckBonus));
        }

        const __m512i number = _mm512_add_epi32(lanes, _mm512_set1_epi32(i));
        const __m512i key =
          _mm512_mask_sub_epi32(noKey, valid, _mm512_slli_epi32(value, KeyShift), number);
        _mm512_storeu_si512(keys + i, key);
        best = _mm512_max_epi32(best, key);
    }

    finish_quiets(_mm512_reduce_max_epi32(best));
}
#else
// Generates all quiet moves in the order of generate<QUIETS>() and scores them where they are
// made: what depends only on the piece and on the square it leaves is added up once, and what
// concerns only a few moves is added to these afterwards.
sf_never_inline void MovePicker::generate_quiets() {

    pos.ensure_check_info();

    const Color     us       = pos.side_to_move();
    const Square    ksq      = pos.square<KING>(us);
    const Bitboard  occupied = pos.pieces();
    const Bitboard  pinned   = pos.blockers_for_king(us);
    const Bitboard* threats  = pos.all_threats();
    const Bitboard  attacked = threats[ALL_PIECES];
    const auto&     mainHist = (*mainHistory)[us];

    Bitboard threatByLesser[KING + 1];
    threatByLesser[PAWN]   = 0;
    threatByLesser[KNIGHT] = threatByLesser[BISHOP] = threats[PAWN];
    threatByLesser[ROOK]  = threats[KNIGHT] | threats[BISHOP] | threatByLesser[KNIGHT];
    threatByLesser[QUEEN] = threats[ROOK] | threatByLesser[ROOK];
    threatByLesser[KING]  = 0;

    // The first cells of our pieces
    const Piece     none = make_piece(us, NO_PIECE_TYPE);
    const QuietSums sums{
      &sharedHistory->pawn_entry(pos)[none][SQ_A1], &continuation_history(1)[none][SQ_A1],
      &continuation_history(2)[none][SQ_A1],        &continuation_history(3)[none][SQ_A1],
      &continuation_history(4)[none][SQ_A1],        &continuation_history(6)[none][SQ_A1]};

    // Bonus for a piece that is attacked by a lesser one
    const auto standing = [&](PieceType pt, Square from) {
        return ScaledPieceValue<LesserWeight>[pt] * bool(threatByLesser[pt] & from);
    };

    // Bonus for a check that does not lose material
    const auto check = [&](Move m) { return pos.see_ge(m, -75) ? CheckBonus : 0; };

    // Number of the targets below a square
    const auto below = [](Bitboard targets, Square to) {
        return popcount(targets & (square_bb(to) - 1));
    };

    usize n    = 0;
    int   best = NoKey;  // largest key before what is taken off afterwards

    // The keys are read in whole blocks
    for (int i = 0; i < QuietBlock; ++i)
        keys[i] = NoKey;

    // Pawns
    const auto     push     = [&](Bitboard b) { return us == WHITE ? b << 8 : b >> 8; };
    const int      up       = pawn_push(us);
    const Bitboard pawns    = pos.pieces(us, PAWN) & (~pinned | file_bb(ksq));
    const Bitboard checks   = pos.check_squares(PAWN);
    const Bitboard lastRank = us == WHITE ? Rank8BB : Rank1BB;
    const Bitboard single   = push(pawns) & ~occupied;
    const Bitboard twice    = push(single & (us == WHITE ? Rank3BB : Rank6BB)) & ~occupied;

    for (int step = up; step != 3 * up; step += up)
    {
        const Bitboard targets = step == up ? single & ~lastRank : twice;
        const int      first   = int(n);

        // A pawn move is 64 * (to - step) + to
        for (Bitboard b = targets; b; ++n)
        {
            const Square to    = pop_lsb(b);
            const usize  m     = 65 * usize(to) - 64 * step;
            const int    value = sums[sums.cell(PAWN, to)] + 2 * mainHist[m];

            moves[n] = Move(u16(m));
            keys[n]  = KeyScale * value - int(n);
            best     = std::max(best, keys[n]);
        }

        for (Bitboard b = targets & checks; b;)
        {
            const Square to    = pop_lsb(b);
            const int    value = check(Move(Square(to - step), to));

            int& key = keys[first + below(targets, to)];
            key += KeyScale * value;
            best = std::max(best, key);
        }
    }

    for (Bitboard b = single & lastRank; b;)
    {
        const Square to = pop_lsb(b), from = Square(to - up);
        const int    value = standing(PAWN, from) + sums[sums.cell(PAWN, to)];

        for (PieceType pt : {ROOK, BISHOP, KNIGHT})
        {
            const Move m = Move::make<PROMOTION>(from, to, pt);

            moves[n] = m;
            keys[n]  = KeyScale * (value + 2 * mainHist[m.raw()]) - int(n);
            best     = std::max(best, keys[n]);
            ++n;
        }
    }

    // Pieces. The pinned ones come after the others of their kind, pinned knights cannot move.
    for (PieceType pt = KNIGHT; pt <= KING; ++pt)
    {
        Bitboard free = pos.pieces(us, pt) & ~pinned;
        Bitboard tied = pt != KNIGHT ? pos.pieces(us, pt) & pinned : 0;

        if (!(free | tied))
            continue;

        const Bitboard lesser  = threatByLesser[pt];
        const int      penalty = ScaledPieceValue<LesserWeight>[pt];

        do
        {
            const Square from    = pop_lsb(free ? free : tied);
            Bitboard     targets = ~occupied
    #ifdef USE_AVX2
                             & Attacks::piece_attacks_bb(make_piece(us, pt), from, occupied);
    #else
                             & Attacks::attacks_bb(pt, from, occupied);
    #endif
            if (pinned & from)
                targets &= Attacks::line_bb(ksq, from);
            if (pt == KING)
                targets &= ~attacked;

            const int first = int(n);

            // What the piece brings along to a square, without and with a lesser piece attacking it
            const int base    = standing(pt, from);
            const int start[] = {base, base - penalty};

            // A move is its cell and a number that depends on the piece only
            const usize origin = usize(Move(from, SQ_A1).raw()) - sums.cell(pt, SQ_A1);

            for (Bitboard b = targets; b; ++n)
            {
                const usize cell = sums.cell(pt, pop_lsb(b));
                const usize m    = origin + cell;
                const int   value =
                  sums[cell] + 2 * mainHist[m] + start[lesser >> (cell % SQUARE_NB) & 1];

                moves[n] = Move(u16(m));
                keys[n]  = KeyScale * value - int(n);
                best     = std::max(best, keys[n]);
            }

            for (Bitboard b = targets & pos.check_squares(pt); b;)
            {
                const Square to  = pop_lsb(b);
                int&         key = keys[first + below(targets, to)];
                key += KeyScale * check(Move(from, to));
                best = std::max(best, key);
            }
        } while (free | tied);
    }

    if (pos.can_castle(us & ANY_CASTLING))
        for (CastlingRights cr : {us & KING_SIDE, us & QUEEN_SIDE})
        {
            if (!pos.can_castle(cr) || pos.castling_impeded(cr))
                continue;

            const Square rookSquare = pos.castling_rook_square(cr);
            const Square to         = relative_square(us, rookSquare > ksq ? SQ_G1 : SQ_C1);

            if (!(Attacks::between_bb(ksq, to) & attacked) && !(pinned & rookSquare))
            {
                const Move m = Move::make<CASTLING>(ksq, rookSquare);
                const int  value =
                  standing(KING, ksq) + sums[sums.cell(KING, rookSquare)] + 2 * mainHist[m.raw()];

                moves[n] = m;
                keys[n]  = KeyScale * value - int(n);
                best     = std::max(best, keys[n]);
                ++n;
            }
        }

    count = int(n);

    if (count >= QuietBlock)
        for (int i = 0; i < QuietBlock; ++i)
            keys[n + i] = NoKey;

    finish_quiets(best);
}
#endif

// The part of the scores that only the plies near the root have, and the first move, if the given
// key is not that of the first move already
void MovePicker::finish_quiets(int best) {

    const int ply = ss->ply;
    if (ply < LOW_PLY_HISTORY_SIZE)
        for (int i = 0; i < count; ++i)
            keys[i] += KeyScale * (8 * (*lowPlyHistory)[ply][moves[i].raw()] / (1 + ply));

    if (ply < LOW_PLY_HISTORY_SIZE || (best != NoKey && keys[-best & (KeyScale - 1)] != best))
        best = largest_key_below<QuietBlock>(FirstKey);

    nextKey = best;
}

// Returns the largest key of the list below the given one. Often only a few of the moves are ever
// asked for, so this costs less than to sort them.
template<int Block>
sf_always_inline int MovePicker::largest_key_below(int key) const {

    // Taken as unsigned numbers, the differences to smaller keys are larger than those to others

#if defined(USE_AVX2)
    // NoKey needs no test: its difference is larger than those to keys that are not smaller, and it
    // is always among the keys that are read, behind the last move.
    const __m256i minusKey = _mm256_set1_epi32(-key);

    __m256i largest = largest_sum<Block>(keys, minusKey);
    for (int first = Block; first <= count; first += Block)
        largest = _mm256_max_epu32(largest, largest_sum<Block>(keys + first, minusKey));

    __m128i best =
      _mm_max_epu32(_mm256_castsi256_si128(largest), _mm256_extracti128_si256(largest, 1));
    best = _mm_max_epu32(best, _mm_unpackhi_epi64(best, best));
    best = _mm_max_epu32(best, _mm_srli_epi64(best, 32));

    return int(u32(_mm_cvtsi128_si32(best)) + u32(key));
#else
    u32 best = 0;

    #if defined(USE_NEON) && USE_NEON >= 8
    // Four maxima side by side: with a single one every step would have to wait for the one before,
    // which takes two cycles on these processors
    static_assert(KeyBlock == 16);
    const uint32x4_t below      = vdupq_n_u32(u32(key));
    uint32x4_t       largest[4] = {vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0)};

    ROLLED_FOR (int i = 0; i < count; i += KeyBlock)
        UNROLLED_FOR (int k = 0; k < 4; ++k)
        {
            const uint32x4_t next = vreinterpretq_u32_s32(vld1q_s32(&keys[i + 4 * k]));

            largest[k] = vmaxq_u32(largest[k], vsubq_u32(next, below));
        }

    best =
      vmaxvq_u32(vmaxq_u32(vmaxq_u32(largest[0], largest[1]), vmaxq_u32(largest[2], largest[3])));
    #else
    // The first block is read in any case
    int first = 0;
    do
        for (int i = 0; i < Block; ++i)
            best = std::max(best, u32(keys[first + i]) - u32(key));
    while ((first += Block) < count);
    #endif

    return best >> 31 ? int(best + u32(key)) : NoKey;
#endif
}

// Takes the next move out of the list and looks for the one after it right away: that is done
// beside the search of the move.
template<int Block>
sf_always_inline Move MovePicker::next_in_order() {

    const Move move = moves[-nextKey & (KeyScale - 1)];
    nextKey         = largest_key_below<Block>(nextKey);
    return move;
}

// The same for the captures, which are taken out in next_move() itself, and for the quiet moves
sf_never_inline Move MovePicker::next_capture() { return next_in_order<KeyBlock>(); }
sf_never_inline Move MovePicker::next_quiet() { return next_in_order<QuietBlock>(); }

// Returns the best quiet move that is not out yet if its score is above the given one and high
// enough for this depth, but never the TT move.
sf_never_inline Move MovePicker::best_quiet(int score) {

    const int limit = KeyScale * std::max(score, limit_in_order() - 1);
    if (nextKey <= limit)
        return Move::none();

    if (const Move move = next_in_order<QuietBlock>(); move != ttMove)
        return move;

    // Rare enough for a call, and the keys need not stay in registers for it
    return nextKey > limit ? next_quiet() : Move::none();
}

// Closes the gaps in the list when all quiet moves with a score of at least the limit are out:
// each one is filled with the first of the moves that are left.
void MovePicker::close_gaps() {

    restBegin = 0;
    for (int first = 0; first < count; first += 64)
        for (u64 b = larger_keys(first, nextKey); b; ++restBegin)
        {
            const int gap = first + int(pop_lsb(b));

            keys[gap]  = keys[restBegin];
            moves[gap] = moves[restBegin];
        }
    rest = restBegin;
}

// One bit for each of up to 64 moves that has a larger key than the given one
u64 MovePicker::larger_keys(int first, int key) const {

    const int n    = std::min(count - first, 64);
    u64       bits = 0;

#if defined(USE_AVX2)
    for (int i = 0; i < n; i += 8)
    {
        const __m256i block =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(keys + first + i));
        const __m256i larger = _mm256_cmpgt_epi32(block, _mm256_set1_epi32(key));
        bits |= u64(_mm256_movemask_ps(_mm256_castsi256_ps(larger))) << i;
    }
#else
    for (int i = 0; i < n; ++i)
        bits |= u64(keys[first + i] > key) << i;
#endif
    return bits;
}

// Returns the next one of the other quiet moves, either those above the threshold for good quiet
// moves or those below, in no special order.
template<bool Good>
Move MovePicker::next_rest() {

    while (rest < count)
    {
        const int i = rest++;
        if ((keys[i] > KeyScale * GoodQuietThreshold) == Good && moves[i] != ttMove)
            return moves[i];
    }
    return Move::none();
}

// Returns the best capture or evasion satisfying a predicate function.
// This never returns the TT move, as it was emitted before.
template<typename Pred>
Move MovePicker::select(Pred filter) {

    while (nextKey != NoKey)
    {
        const int  score = score_of(nextKey);
        const Move move  = next_capture();

        if (move != ttMove && filter(move, score))
            return move;
    }

    return Move::none();
}

// Returns the best capture that does not lose too much and sets the others aside. Like the next one
// a function of its own, so that next_move() has to save one register only.
sf_never_inline Move MovePicker::good_capture() {
    return select([&](Move m, int score) {
        if (pos.see_ge(m, divide<18>(-score)))
            return true;
        badCaptures[badCount++] = m;
        return false;
    });
}

sf_never_inline Move MovePicker::probcut_capture() {
    return select([&](Move m, int) { return pos.see_ge(m, threshold); });
}

#if defined(USE_NEON)
// The move that will be given out next if nothing changes, only to fetch data for it. There is no
// list yet while the move of the transposition table is searched.
Move MovePicker::peek() const {

    if (stage == INIT_FIRST_STAGE || (skipQuiets && stage != GOOD_CAPTURE))
        return Move::none();

    const int i = stage == GOOD_REST || stage == BAD_REST ? rest
                : nextKey == NoKey                        ? count
                                                          : -nextKey & (KeyScale - 1);
    return i < count ? moves[i] : Move::none();
}
#endif

// This is the most important method of the MovePicker class. We emit one
// new legal move on every call until there are no more moves left,
// picking the move with the highest score from a list of generated moves.
Move MovePicker::next_move() {

dispatch:
    switch (stage)
    {

    case TT :
        stage = INIT_FIRST_STAGE;
        return ttMove;

    case INIT_FIRST_STAGE :
        if (first_stage == EVASION)
            generate_and_score<EVASIONS>();
        else
            generate_and_score<CAPTURES>();

        stage = first_stage;
        if (first_stage != GOOD_CAPTURE)
            goto dispatch;
        [[fallthrough]];

    case GOOD_CAPTURE :
        if (const Move move = good_capture())
            return move;

        if (!skipQuiets)
            generate_quiets();

        stage = GOOD_QUIET;
        [[fallthrough]];

    case GOOD_QUIET :
        if (!skipQuiets)
        {
            if (const Move move = best_quiet(GoodQuietThreshold))
                return move;

            if (limit_in_order() > GoodQuietThreshold)
                close_gaps();
        }

        stage = GOOD_REST;
        [[fallthrough]];

    case GOOD_REST :
        if (!skipQuiets && limit_in_order() > GoodQuietThreshold)
            if (const Move move = next_rest<true>())
                return move;

        stage = BAD_CAPTURE;
        [[fallthrough]];

    case BAD_CAPTURE :
        if (badNext < badCount)
            return badCaptures[badNext++];

        stage = BAD_QUIET;
        [[fallthrough]];

    case BAD_QUIET :
        if (!skipQuiets)
        {
            if (limit_in_order() <= GoodQuietThreshold)
            {
                if (const Move move = best_quiet(NoScore))
                    return move;

                close_gaps();
            }
            rest = restBegin;
        }

        stage = BAD_REST;
        [[fallthrough]];

    case BAD_REST :
        return skipQuiets ? Move::none() : next_rest<false>();

    case QSEARCH :
    case EVASION :
        return select([](Move, int) { return true; });

    case PROBCUT :
        return probcut_capture();

    default :
        assert(false);
        sf_unreachable();
    }
}

bool MovePicker::from_the_back() const { return stage >= BAD_CAPTURE && stage <= BAD_REST; }

void MovePicker::skip_quiet_moves(bool skip) { skipQuiets |= skip; }

}  // namespace Stockfish
