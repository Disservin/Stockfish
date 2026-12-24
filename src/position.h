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

#ifndef POSITION_H_INCLUDED
#define POSITION_H_INCLUDED

#include <array>
#include <cassert>
#include <cstddef>
#include <iosfwd>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>

#include "attacks.h"
#include "bitboard.h"
#include "misc.h"
#include "types.h"

namespace Stockfish {

struct SharedHistories;

// StateInfo struct stores information needed to restore a Position object to
// its previous state when we retract a move. Whenever a move is made on the
// board (by calling Position::do_move), a StateInfo object must be passed.

struct alignas(64) StateInfo {

    // First cache line: copied when making a move
    Key    materialKey;
    Key    pawnKey;
    Key    nonPawnKey[COLOR_NB];
    Value  nonPawnMaterial[COLOR_NB];
    int    rule50;
    u16    repWindow;
    u8     castlingRights;
    Square epSquare;

    // Layer stack of the network by side to move and piece-square block by perspective.
    // Only captures and promotions change them.
    std::array<u8, COLOR_NB> netStack;
    std::array<u8, COLOR_NB> netBlock;

    // Recomputed by every move, but read together with the fields above
    Piece capturedPiece;
    i16   repetition;

    // The placements either side has left since the last irreversible move, one bit each
    u64 leftPlacements;

    // Not copied when making a move (will be recomputed anyhow). A null move keeps the
    // fields up to and including minorPieceKey.
    alignas(64) Key key;
    Bitboard checkersBB;
    Key      minorPieceKey;
    Move     move;  // The move that led here, not set by a null move
    alignas(8) Bitboard blockersForKing[COLOR_NB];
    Bitboard pinners[COLOR_NB];
    Bitboard checkSquares[PIECE_TYPE_NB];
    Bitboard threats[PIECE_TYPE_NB];
};

static_assert(sizeof(StateInfo) == 256 && offsetof(StateInfo, checkSquares) == 128);

// This error should be used whenever a position is suspected to be unsupported
// by the engine. In particular positions that may cause hard errors like segmentation fault.
struct PositionSetError: std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Position class stores information regarding the board representation as
// pieces, side to move, hash keys, castling info, etc. Important methods are
// do_move() and undo_move(), used by the search to update node info when
// traversing the search tree.
class Position {
   public:
    Position()                           = default;
    Position(const Position&)            = delete;
    Position& operator=(const Position&) = delete;

    // FEN string input/output
    std::optional<PositionSetError> set(const std::string& fenStr, bool isChess960);
    std::optional<PositionSetError> set(const std::string& code, Color c);
    std::string                     fen() const;

    // Position representation
    Bitboard pieces() const;  // All pieces
    template<typename... PieceTypes>
    Bitboard pieces(PieceTypes... pts) const;
    Bitboard pieces(Color c) const;
    template<typename... PieceTypes>
    Bitboard                            pieces(Color c, PieceTypes... pts) const;
    Piece                               piece_on(Square s) const;
    const std::array<Piece, SQUARE_NB>& piece_array() const;
    Square                              ep_square() const;
    bool                                empty(Square s) const;
    template<PieceType Pt>
    int count(Color c) const;
    template<PieceType Pt>
    int count() const;
    template<PieceType Pt>
    Square square(Color c) const;

    // Castling
    bool   can_castle(CastlingRights cr) const;
    bool   castling_impeded(CastlingRights cr) const;
    Square castling_rook_square(CastlingRights cr) const;

    // Checking
    void            ensure_check_info() const;
    Bitboard        checkers() const;
    Bitboard        blockers_for_king(Color c) const;
    Bitboard        check_squares(PieceType pt) const;
    const Bitboard* all_check_squares() const;
    Bitboard        pinners(Color c) const;

    // Attacks to/from a given square
    Bitboard        attackers_to(Square s) const;
    Bitboard        attackers_to(Square s, Bitboard occupied) const;
    void            update_slider_blockers(Color c) const;
    Bitboard        xattacks_by(PieceType pt, Color c, Bitboard occupied) const;
    Bitboard        threats_by(PieceType pt) const;
    const Bitboard* all_threats() const;

    // Properties of moves
    bool  legal(Move m) const;
    bool  capture(Move m) const;
    bool  capture_stage(Move m) const;
    bool  gives_check(Move m) const;
    Piece moved_piece(Move m) const;
    Piece captured_piece() const;

    // Doing and undoing moves
    void do_move(Move m);
    void do_move(Move                   m,
                 bool                   givesCheck,
                 Dirties&               dirties,
                 const SharedHistories* moveHistories = nullptr,
                 const SharedHistories* corrections   = nullptr);
    void undo_move(Move m);
    void do_null_move();
    void undo_null_move();

    // Static Exchange Evaluation
    bool see_ge(Move m, int threshold = 0) const;

    // Accessing hash keys
    Key key() const;
    Key prefetch_key(Move m) const;
    Key key_after(Move m);
    Key material_key() const;
    int net_stack() const;
    int net_block(Color perspective) const;

    const std::array<u8, COLOR_NB>& net_blocks() const;
    Key                             pawn_key() const;
    Key                             minor_piece_key() const;
    Key                             non_pawn_key(Color c) const;

    // Other properties of the position
    Color side_to_move() const;
    int   game_ply() const;
    bool  is_chess960() const;
    bool  is_draw(int ply) const;
    bool  is_repetition(int ply) const;
    bool  may_repeat() const;
    bool  upcoming_repetition(int ply) const;
    bool  has_repeated() const;
    int   rule50_count() const;
    Value non_pawn_material(Color c) const;
    Value non_pawn_material() const;
    int   rep_window() const;
    bool  dtz_is_dtm() const;  // Pawnless && (3-men || 4-men-minors-only)

    // Position consistency check, for debugging
    bool                            pos_is_ok() const;
    bool                            material_key_is_ok() const;
    std::optional<PositionSetError> flip();

    void copy_state_infos(const Position& other);

    void put_piece(Piece pc, Square s, DirtyThreats* const dts = nullptr);
    void remove_piece(Square s, DirtyThreats* const dts = nullptr);
    void swap_piece(Square s, Piece pc, DirtyThreats* const dts = nullptr);

   private:
    // Initialization helpers (used while setting up a position)
    void set_castling_right(Color c, Square rfrom);
    Key  compute_material_key() const;
    void set_state() const;
    void set_material_info() const;
    void clear_extra_bitboards() const;
    void compute_check_info() const;
    void compute_threats() const;

    // Other helpers
    bool exchange_ge(Square from, Square to, int swap) const;
    bool play_exchange(Square from, Square to, int swap) const;
    bool gives_special_check(Move m) const;
    bool same_placement(int plies, Square s1 = SQ_A1, Square s2 = SQ_A1) const;
    template<bool PutPiece, bool ComputeRay = true, class NoRaysContaining = std::nullptr_t>
    void update_piece_threats(Piece               pc,
                              Square              s,
                              DirtyThreats* const dts,
                              NoRaysContaining    noRaysContaining = nullptr) const;
    void move_piece(Square from, Square to, DirtyThreats* const dts = nullptr);
    template<bool Do>
    void do_castling(Color               us,
                     Square              from,
                     Square&             to,
                     Square&             rfrom,
                     Square&             rto,
                     DirtyThreats* const dts = nullptr,
                     DirtyPiece* const   dp  = nullptr);
    template<bool AfterMove = false>
    static Key           adjust_key50(Key k, int rule50);
    static constexpr u64 placement_bit(Key nonPawnKey) { return u64(1) << (nonPawnKey >> 58); }

    // Data members. What every node needs lies in the first four cache lines.
    alignas(64) std::array<Piece, SQUARE_NB> board;
    std::array<Bitboard, PIECE_TYPE_NB> byTypeBB;
    std::array<Bitboard, COLOR_NB>      byColorBB;

    StateInfo* st;
    int        gamePly;
    u32        stateIdx;
    Color      sideToMove;
    bool       chess960;
    u8         pieceCount[PIECE_NB];
    Square     castlingRookSquare[CASTLING_RIGHT_NB];
    u8         castlingRightsMask[SQUARE_NB];
    Bitboard   castlingPath[CASTLING_RIGHT_NB];
    Dirties    scratchDirties;
    StateInfo  stateInfos[MAX_HIST];
};

std::ostream& operator<<(std::ostream& os, const Position& pos);

#ifdef USE_AVX512ICL
void compute_dirty_threats(Dirties& dirties);
#endif

// Makes sure that the list of dirty threats is there
inline void ensure_dirty_threats([[maybe_unused]] Dirties& dirties) {
#ifdef USE_AVX512ICL
    if (dirties.threatsPending)
        compute_dirty_threats(dirties);
#endif
}

inline Color Position::side_to_move() const { return sideToMove; }

inline Piece Position::piece_on(Square s) const {
    assert(is_ok(s));
    return board[s];
}

inline const std::array<Piece, SQUARE_NB>& Position::piece_array() const { return board; }

inline bool Position::empty(Square s) const { return piece_on(s) == NO_PIECE; }

inline Piece Position::moved_piece(Move m) const { return piece_on(m.from_sq()); }

inline Bitboard Position::pieces() const { return byTypeBB[ALL_PIECES]; }

template<typename... PieceTypes>
inline Bitboard Position::pieces(PieceTypes... pts) const {
    return (byTypeBB[pts] | ...);
}

inline Bitboard Position::pieces(Color c) const { return byColorBB[c]; }

template<typename... PieceTypes>
inline Bitboard Position::pieces(Color c, PieceTypes... pts) const {
    return pieces(c) & pieces(pts...);
}

template<PieceType Pt>
inline int Position::count(Color c) const {
    return pieceCount[make_piece(c, Pt)];
}

template<PieceType Pt>
inline int Position::count() const {
    return count<Pt>(WHITE) + count<Pt>(BLACK);
}

template<PieceType Pt>
inline Square Position::square(Color c) const {
    assert(count<Pt>(c) == 1);
    return lsb(pieces(c, Pt));
}

inline Square Position::ep_square() const { return st->epSquare; }

inline bool Position::can_castle(CastlingRights cr) const { return st->castlingRights & cr; }

inline bool Position::castling_impeded(CastlingRights cr) const {
    assert(cr == WHITE_OO || cr == WHITE_OOO || cr == BLACK_OO || cr == BLACK_OOO);
    return pieces() & castlingPath[cr];
}

inline Square Position::castling_rook_square(CastlingRights cr) const {
    assert(cr == WHITE_OO || cr == WHITE_OOO || cr == BLACK_OO || cr == BLACK_OOO);
    return castlingRookSquare[cr];
}

inline Bitboard Position::attackers_to(Square s) const { return attackers_to(s, pieces()); }

// includes X-ray attacks through the king of color ~c
inline Bitboard Position::xattacks_by(PieceType pt, Color c, Bitboard occupied) const {

    if (pt == PAWN)
        return c == WHITE ? pawn_attacks_bb<WHITE>(pieces(WHITE, PAWN))
                          : pawn_attacks_bb<BLACK>(pieces(BLACK, PAWN));
    else
    {
        Bitboard threats   = 0;
        Bitboard attackers = pieces(c, pt);
        while (attackers)
            threats |= Attacks::attacks_bb(pt, pop_lsb(attackers), occupied);
        return threats;
    }
}

inline Bitboard Position::threats_by(PieceType pt) const {
    if (!st->threats[ALL_PIECES])
        compute_threats();
    return st->threats[pt];
}

inline Bitboard Position::checkers() const { return st->checkersBB; }

// Blockers, pinners and check squares are computed on demand: most nodes return
// before they look at a move. generate() and legal() do it, and one of them comes
// before every other use. A knight on the king square always attacks something,
// so an empty set marks a position where nothing is computed yet.
inline void Position::ensure_check_info() const {
    if (!st->checkSquares[KNIGHT])
        compute_check_info();
}

// The threats have the same kind of mark in threats[ALL_PIECES]
inline void Position::clear_extra_bitboards() const {
    st->checkSquares[KNIGHT] = 0;
    st->threats[ALL_PIECES]  = 0;
}

inline Bitboard Position::blockers_for_king(Color c) const {
    assert(st->checkSquares[KNIGHT]);
    return st->blockersForKing[c];
}

inline Bitboard Position::pinners(Color c) const {
    assert(st->checkSquares[KNIGHT]);
    return st->pinners[c];
}

inline Bitboard Position::check_squares(PieceType pt) const {
    assert(st->checkSquares[KNIGHT]);
    return st->checkSquares[pt];
}

// The arrays behind check_squares() and threats_by(), indexed by piece type
inline const Bitboard* Position::all_check_squares() const {
    assert(st->checkSquares[KNIGHT]);
    return st->checkSquares;
}

inline const Bitboard* Position::all_threats() const {
    if (!st->threats[ALL_PIECES])
        compute_threats();
    return st->threats;
}

inline Key Position::key() const { return adjust_key50(st->key, st->rule50); }

template<bool AfterMove>
inline Key Position::adjust_key50(Key k, int rule50) {
    return rule50 < 14 - AfterMove ? k : k ^ make_key((rule50 - (14 - AfterMove)) / 8) << 1;
}

// Whether the opponent is back where he was before one of his earlier moves. If not, there can be
// no upcoming repetition.
inline bool Position::may_repeat() const {
    return st->leftPlacements & placement_bit(st->nonPawnKey[~sideToMove]);
}

inline Key Position::pawn_key() const { return st->pawnKey ^ sideToMove; }

inline Key Position::material_key() const { return st->materialKey; }

inline int Position::net_stack() const { return st->netStack[sideToMove]; }

inline int Position::net_block(Color perspective) const { return st->netBlock[perspective]; }

inline const std::array<u8, COLOR_NB>& Position::net_blocks() const { return st->netBlock; }

inline Key Position::minor_piece_key() const { return st->minorPieceKey ^ sideToMove; }

inline Key Position::non_pawn_key(Color c) const { return st->nonPawnKey[c] ^ sideToMove; }

inline Value Position::non_pawn_material(Color c) const { return st->nonPawnMaterial[c]; }

inline int Position::rep_window() const { return st->repWindow; }

inline Value Position::non_pawn_material() const {
    return non_pawn_material(WHITE) + non_pawn_material(BLACK);
}

inline int Position::game_ply() const { return gamePly; }

inline int Position::rule50_count() const { return st->rule50; }

inline bool Position::is_chess960() const { return chess960; }

inline bool Position::dtz_is_dtm() const {
    return !count<PAWN>()
        && (count<ALL_PIECES>() == 3 || (count<ALL_PIECES>() == 4 && !pieces(QUEEN, ROOK)));
}

inline bool Position::capture(Move m) const {
    assert(m.is_ok());

    const MoveType mt = m.type_of();

    if (mt == NORMAL || mt == PROMOTION)
        return !empty(m.to_sq());

    return mt == EN_PASSANT;
}

// Returns true if a move is generated from the capture stage, having also
// queen promotions covered, i.e. consistency with the capture stage move
// generation is needed to avoid the generation of duplicate moves.
inline bool Position::capture_stage(Move m) const {
    assert(m.is_ok());

    const MoveType mt = m.type_of();

    if (mt == NORMAL)
        return !empty(m.to_sq());

    if (mt == PROMOTION)
        return !empty(m.to_sq()) || m.promotion_type() == QUEEN;

    return mt == EN_PASSANT;
}

inline Piece Position::captured_piece() const { return st->capturedPiece; }

// Tests whether a legal move gives a check. Nearly all moves are normal ones that do not
// open a line, these are looked up here.
inline bool Position::gives_check(Move m) const {
    assert(m.is_ok());
    assert(color_of(moved_piece(m)) == sideToMove);

    // An int, looked up ahead of the tests: a register for the piece is short in search(), and
    // compilers write the byte to the stack and read it back as a word, which has to wait.
    const int pt = type_of(moved_piece(m));

    if (m.type_of() == NORMAL && !(blockers_for_king(~sideToMove) & m.from_sq()))
        return check_squares(PieceType(pt)) & m.to_sq();

    return gives_special_check(m);
}

inline void Position::put_piece(Piece pc, Square s, DirtyThreats* const dts) {
    board[s] = pc;
    byTypeBB[ALL_PIECES] |= byTypeBB[type_of(pc)] |= s;
    byColorBB[color_of(pc)] |= s;
    pieceCount[pc]++;
    pieceCount[make_piece(color_of(pc), ALL_PIECES)]++;

    if (dts)
        update_piece_threats<true>(pc, s, dts);
}

inline void Position::remove_piece(Square s, DirtyThreats* const dts) {
    Piece pc = board[s];

    if (dts)
        update_piece_threats<false>(pc, s, dts);

    byTypeBB[ALL_PIECES] ^= s;
    byTypeBB[type_of(pc)] ^= s;
    byColorBB[color_of(pc)] ^= s;
    board[s] = NO_PIECE;
    pieceCount[pc]--;
    pieceCount[make_piece(color_of(pc), ALL_PIECES)]--;
}

inline void Position::move_piece(Square from, Square to, DirtyThreats* const dts) {
    Piece    pc     = board[from];
    Bitboard fromTo = from | to;

    if (dts)
        update_piece_threats<false>(pc, from, dts, to);

    byTypeBB[ALL_PIECES] ^= fromTo;
    byTypeBB[type_of(pc)] ^= fromTo;
    byColorBB[color_of(pc)] ^= fromTo;
    board[from] = NO_PIECE;
    board[to]   = pc;

    if (dts)
        update_piece_threats<true>(pc, to, dts, from);
}

inline void Position::swap_piece(Square s, Piece pc, DirtyThreats* const dts) {
    Piece old = board[s];

    remove_piece(s);

    if (dts)
        update_piece_threats<false, false>(old, s, dts);

    put_piece(pc, s);

    if (dts)
        update_piece_threats<true, false>(pc, s, dts);
}

inline void Position::do_move(Move m) {
    ensure_check_info();
    new (&scratchDirties.dirtyThreats) DirtyThreats;
    do_move(m, gives_check(m), scratchDirties);
}

}  // namespace Stockfish

#endif  // #ifndef POSITION_H_INCLUDED
