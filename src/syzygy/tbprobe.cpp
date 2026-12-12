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

#include "tbprobe.h"
#include "tbfile.h"

#include "../search.h"
#include "../position.h"
#include "../movegen.h"
#include "../ucioption.h"
#include "../zobrist.h"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace Stockfish {
#ifndef NO_TABLEBASES
namespace {
struct Endgame {
    Syzygy::Material counts{};
    bool             symmetric;
    Syzygy::File     wdl, dtz;
};

int  sign(int d) { return (d > 0) - (d < 0); }
// After a capture or pawn move, the child's DTZ measures the next
// sequence. Its WDL alone tells us how to score the move just played.
int  zeroing(int w) { return sign(w) * (std::abs(w) == 1 ? 101 : 1); }
bool mate(const Position& pos) { return pos.checkers() && !MoveList<ALL>(pos).size(); }

// A pinned attacker can give a false positive, so use this only to rule
// out captures. En passant is the one capture with an empty target.
bool may_capture(const Position& pos) {
    if (pos.ep_square() != SQ_NONE)
        return true;

    Color us = pos.side_to_move();
    for (Bitboard targets = pos.pieces(~us) & ~pos.pieces(KING); targets;)
        if (pos.attackers_to(pop_lsb(targets)) & pos.pieces(us))
            return true;
    return false;
}

constexpr int MaxRank = 262144, HalfRank = MaxRank / 2;

// DTZ can round down by one ply. Prefer a total of 99 or less over 100
// when both are available. A fresh-clock win at DTZ 100 is still safe
// if each subsequent move keeps the total at most 100.
int distance_rank(int d, int clock, bool repeated, bool exact) {
    int a = std::abs(d);
    if ((d > 0 && a + clock <= 99 && !repeated) || (d < 0 && 2 * a + clock < 100))
        return sign(d) * (MaxRank - (exact ? a : 0));
    return sign(d) * (HalfRank - a - clock);
}

Value distance_score(int rank, bool rule) {
    int a = std::abs(rank);
    return sign(rank)
         * (a >= (rule ? HalfRank - 100 : 1) ? VALUE_TB
                                             : PawnValue * std::max(3, a - HalfRank + 200) / 200);
}
}

struct Tablebases::Catalog {
    struct Entry {
        Key      key;
        Endgame* game;
        bool     reversed;
    };
    std::array<std::vector<Entry>, 4096>  buckets;
    std::vector<std::unique_ptr<Endgame>> games;

    static usize bucket(Key key) { return (key >> 1) & 4095; }

    void add(Endgame& game, bool reverse) {
        Key key = 0;
        for (int p = 0; p < PIECE_NB; ++p)
            for (int i = 0; i < game.counts[p]; ++i)
                key ^= Zobrist::material(reverse ? ~Piece(p) : Piece(p), i);
        buckets[bucket(key)].push_back({key, &game, reverse});
    }

    Result read(const Position& pos, int outcome = 0) const {
        if (pos.count<ALL_PIECES>() == 2)
            return {0, OK};
        Key         key     = pos.material_key();
        const auto& entries = buckets[bucket(key)];
        for (auto it = entries.rbegin(); it != entries.rend(); ++it)
            if (it->key == key)
            {
                const auto& game = *it->game;
                // Both colors share one file. With equal material the keys coincide,
                // so the mover determines which color plays table White.
                bool        flip = it->reversed || (game.symmetric && pos.side_to_move() == BLACK);
                return (outcome ? game.dtz : game.wdl)
                  .read(pos, game.counts, game.symmetric, flip, outcome);
            }
        return {};
    }
};

Tablebases::Inventory Tablebases::init(const std::string& path) {
    catalog = std::make_unique<Catalog>();
    files   = {};
    #ifdef _WIN32
    constexpr char separator = ';';
    #else
    constexpr char separator = ':';
    #endif
    std::vector<std::filesystem::path> dirs;
    std::istringstream                 paths(path);
    for (std::string dir; std::getline(paths, dir, separator);)
        if (!dir.empty())
            dirs.push_back(path_from_utf8(dir));
    if (dirs.empty())
        return files;

    auto find = [&](const std::string& name) {
        for (const auto& dir : dirs)
        {
            auto file = dir / name;
            if (std::ifstream(file, std::ios::binary))
                return file;
        }
        return std::filesystem::path{};
    };

    // Breadth-first generation orders sides by size, then by decreasing strength.
    // Equal-size pairs use that order to select the canonical color assignment.
    std::vector<std::string> sides{"K"};
    const std::string        order = "KQRBNP";
    for (usize i = 0; i < sides.size(); ++i)
    {
        auto side = sides[i];
        if (side.size() < 6)
            for (usize j = std::max<usize>(1, order.find(side.back())); j < order.size(); ++j)
                sides.push_back(side + order[j]);
    }
    for (usize i = 1; i < sides.size(); ++i)
        for (usize j = 0; j < sides.size(); ++j)
        {
            const auto& a = sides[i];
            const auto& b = sides[j];
            int         n = int(a.size() + b.size());
            if (n > 7 || b.size() > a.size())
                break;
            if (a.size() == b.size() && j < i)
                continue;
            auto name = a + "v" + b;
            auto wdl = find(name + ".rtbw"), dtz = find(name + ".rtbz");
            files.dtz += !dtz.empty();
            if (wdl.empty())
                continue;
            ++files.wdl;
            files.cardinality = std::max(files.cardinality, n);
            auto game         = std::make_unique<Endgame>();
            game->wdl.path    = std::move(wdl);
            game->dtz.path    = std::move(dtz);
            game->symmetric   = a == b;
            for (Color c : {WHITE, BLACK})
                for (char ch : c == WHITE ? a : b)
                    ++game->counts[make_piece(c, PieceType(KING - order.find(ch)))];
            catalog->add(*game, false);
            if (!game->symmetric)
                catalog->add(*game, true);
            catalog->games.push_back(std::move(game));
        }
    return files;
}

// The generator can choose any stored value for better compression when
// a winning capture exists. Even a stored loss can hide a drawing capture.
// Recover these options (including en passant) before trusting the file.
// DTZ also needs quiet pawn moves, but only on the first ply.
Tablebases::Result Tablebases::correct(Position& pos, bool includePawns) const {
    if (!(includePawns && pos.pieces(pos.side_to_move(), PAWN)) && !may_capture(pos))
        return catalog->read(pos);

    MoveList<ALL> legal(pos);
    int           best     = -2;
    usize         searched = 0;
    for (Move m : legal)
    {
        if (!pos.capture(m) && !(includePawns && type_of(pos.moved_piece(m)) == PAWN))
            continue;
        ++searched;
        pos.do_move(m);
        Result child = correct(pos, false);
        pos.undo_move(m);
        if (!child)
            return child;
        best = std::max(best, -child.score);
        if (best == 2)
            return {best, ZEROING_BEST_MOVE};
    }
    // When every legal move was searched, consulting the file could give
    // the mover a fictitious way to decline a forced capture. With no legal
    // moves we still need the table to distinguish mate from stalemate.
    if (searched && searched == legal.size())
        return {best, ZEROING_BEST_MOVE};
    Result stored = catalog->read(pos);
    if (!stored)
        return stored;
    if (best > 0 && best >= stored.score)
        return {best, ZEROING_BEST_MOVE};
    return {std::max(best, stored.score), OK};
}

Tablebases::Result Tablebases::probe_wdl(Position& pos) const {
    if (pos.can_castle(ANY_CASTLING) || pos.count<ALL_PIECES>() > 7)
        return {};
    return correct(pos, false);
}

Tablebases::Result Tablebases::probe_dtz(Position& pos) const {
    if (pos.can_castle(ANY_CASTLING) || pos.count<ALL_PIECES>() > 7)
        return {};
    return distance(pos, true);
}

Tablebases::Result Tablebases::distance(Position& pos, bool allowRecovery) const {
    Result w = correct(pos, true);
    if (!w || !w.score)
        return w;
    if (w.status == ZEROING_BEST_MOVE)
        return {zeroing(w.score), w.status};
    Result result = catalog->read(pos, w.score);
    if (result.status != CHANGE_STM)
        return result;

    // A reversible child must have a stored distance. Never recurse indefinitely
    // on a damaged table that claims both turns are missing.
    if (!allowRecovery)
        return Result::invalid_file();

    int best = 65535;
    for (Move m : MoveList<ALL>(pos))
    {
        bool reset = pos.capture(m) || type_of(pos.moved_piece(m)) == PAWN;
        pos.do_move(m);
        Result child = reset ? correct(pos, false) : distance(pos, false);
        int    d     = -child.score;
        if (reset)
            d = zeroing(d);
        else if (d != 1 || !mate(pos))
            d += sign(d);
        pos.undo_move(m);
        if (!child)
            return child;
        result.status = child.status;
        // Minimizing signed distance speeds up wins and delays losses.
        if (sign(d) == sign(w.score))
            best = std::min(best, d);
    }
    result.score = best == 65535 ? -1 : best;
    return result;
}

Tablebases::Config Tablebases::rank_root_moves(const OptionsMap&            options,
                                               Position&                    pos,
                                               Search::RootMoves&           moves,
                                               bool                         exact,
                                               const std::function<bool()>& cancelled) const {
    if (moves.empty())
        return {};
    Config config{false, bool(options["Syzygy50MoveRule"]), options["SyzygyProbeDepth"],
                  options["SyzygyProbeLimit"]};
    if (config.cardinality > files.cardinality)
    {
        config.cardinality = files.cardinality;
        config.probeDepth  = 0;
    }
    if (pos.count<ALL_PIECES>() <= config.cardinality && !pos.can_castle(ANY_CASTLING))
    {
        int  clock = pos.rule50_count();
        bool rep = pos.has_repeated(), rule = config.useRule50;
        // Where DTZ equals distance to mate, break ties in favor of faster mates.
        exact        = exact || pos.dtz_is_dtm();
        bool stopped = false;
        auto rank    = [&](bool dtz) {
            for (auto& move : moves)
            {
                Move m = move.pv[0];
                pos.do_move(m);
                Result child{0, OK};
                if (!dtz)
                {
                    if (!pos.is_draw(1))
                        child = probe_wdl(pos);
                }
                else if (!pos.rule50_count())
                {
                    child       = probe_wdl(pos);
                    child.score = zeroing(child.score);
                }
                else if (!(rule ? pos.is_draw(1) : pos.is_repetition(1)))
                {
                    child = probe_dtz(pos);
                    child.score += sign(child.score);
                    if (child.score == -2 && mate(pos))
                        child.score = -1;
                }
                pos.undo_move(m);
                if (dtz && cancelled)
                    stopped = cancelled();
                if (stopped || !child)
                    return false;
                int value = -child.score;
                if (dtz)
                {
                    move.tbRank  = distance_rank(value, clock, rep, exact);
                    move.tbScore = distance_score(move.tbRank, rule);
                }
                else
                {
                    bool inner   = std::abs(value) == 1;
                    move.tbRank  = sign(value) * (MaxRank - (inner ? 101 : 0));
                    move.tbScore = sign(value) * (inner && rule ? 2 : VALUE_TB);
                }
            }
            return true;
        };
        // A missing distance requires a fresh WDL pass over every move.
        // Ranks from the two passes cannot be compared.
        bool dtz = rank(true);
        if (dtz || (!stopped && rank(false)))
        {
            config.rootInTB = true;
            std::stable_sort(moves.begin(), moves.end(),
                             [](const auto& a, const auto& b) { return a.tbRank > b.tbRank; });
            // Only a winning WDL fallback still needs interior probes to make progress.
            if (dtz || moves.front().tbScore <= 0)
                config.cardinality = 0;
            return config;
        }
    }
    for (auto& move : moves)
        move.tbRank = 0;
    return config;
}

Tablebases::Tablebases() :
    catalog(std::make_unique<Catalog>()) { }
#else
struct Tablebases::Catalog { };
Tablebases::Tablebases() = default;
Tablebases::Inventory Tablebases::init(const std::string&) { return {}; }
Tablebases::Result    Tablebases::probe_wdl(Position&) const { return {}; }
Tablebases::Result    Tablebases::probe_dtz(Position&) const { return {}; }
Tablebases::Config    Tablebases::rank_root_moves(
  const OptionsMap&, Position&, Search::RootMoves&, bool, const std::function<bool()>&) const {
    return {};
}
#endif
Tablebases::~Tablebases() = default;
}
