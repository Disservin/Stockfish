// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef MATEPROOF_H_INCLUDED
#define MATEPROOF_H_INCLUDED

#include <algorithm>
#include <map>
#include <tuple>
#include <vector>

#include "movegen.h"
#include "position.h"

namespace Stockfish::Search {

// Single-owner, session-local bounded mate verifier. Board-only hints affect
// ordering. Only fully discharged obligations can supply a winning bound.
class MateProofGraph {
   public:
    static constexpr int Pending = -2;

    struct Goal {
        Color winner;
        int   plies;
        Move  move;
    };

    void clear() {
        hints.clear();
        graph.clear();
    }

    void seed(Position& pos, Goal goal, const std::vector<Move>& pv, usize i = 0) {
        if (i >= pv.size() || goal.plies <= 0 || !MoveList<ALL>(pos).contains(pv[i]))
            return;
        goal.move        = pv[i];
        hints[pos.key()] = goal;
        pos.do_move(goal.move);
        seed(pos, {goal.winner, goal.plies - 1, Move::none()}, pv, i + 1);
        pos.undo_move(goal.move);
    }

    // Recover a target from the previous root after backing up one move.
    std::optional<Goal> target(Position& pos) {
        if (auto it = hints.find(pos.key()); it != hints.end())
            return it->second;
        if (hints.empty())
            return {};
        for (Move move : MoveList<ALL>(pos))
        {
            pos.do_move(move);
            auto it = hints.find(pos.key());
            pos.undo_move(move);
            if (it != hints.end() && it->second.plies < MAX_PLY - 1)
                return hints[pos.key()] = {it->second.winner, it->second.plies + 1, move};
        }
        return {};
    }

    // Follow the witness at attacking nodes and the longest certified reply
    // at defending nodes. Each lookup uses the same history as verification.
    void line(Position& pos, Color winner, int horizon, std::vector<Move>& pv) const {
        auto key = context(pos, winner, horizon);
        auto it  = proof(key);
        if (it == graph.end() || it->second.result <= 0)
            return;
        Move move = it->second.best;
        pv.push_back(move);
        pos.do_move(move);
        line(pos, winner, std::get<4>(it->first) - 1, pv);
        pos.undo_move(move);
    }

    // Expose the pending branch when analysis stops, including the defender's
    // next unanswered move when the frontier has reached a defense node.
    void frontier(Position& pos, Color winner, int horizon, std::vector<Move>& pv) const {
        auto it = graph.find(context(pos, winner, horizon));
        if (it == graph.end() || it->second.result != Pending)
            return;
        const Node& node = it->second;
        if (node.next == node.moves.size())
            return;
        Move move = node.moves[node.next];
        pv.push_back(move);
        pos.do_move(move);
        frontier(pos, winner, horizon - 1, pv);
        pos.undo_move(move);
    }

    void trim() {
        if (graph.size() >= 8192)
        {
            // Parents keep their cursor past refuted children. Evicting those
            // leaves retains unfinished defense lists and proven witnesses.
            for (auto it = graph.begin(); it != graph.end();)
                if (it->second.result == Failed)
                    it = graph.erase(it);
                else
                    ++it;
            if (graph.size() >= 8192)
                graph.clear();
        }
        if (hints.size() >= 32768)
            hints.clear();
    }

    // Returns a certified upper bound on plies to mate, or a negative status.
    template<typename Stop, typename Preferred>
    int verify(Position&        pos,
               Color            winner,
               int              horizon,
               int&             budget,
               const Stop&      stop,
               const Preferred& preferred) {
        if (budget <= 0 || stop())
            return Pending;
        --budget;
        auto key = context(pos, winner, horizon);
        if (auto known = proof(key); known != graph.end())
            return known->second.result;
        auto [it, fresh]  = graph.try_emplace(std::move(key));
        Node&      node   = it->second;
        const bool attack = pos.side_to_move() == winner;
        if (fresh)
        {
            MoveList<ALL> legal(pos);
            if (legal.size() == 0)
                return node.result = pos.checkers() && !attack ? 0 : Failed;
            if (horizon == 0 || pos.is_draw(0))
                return node.result = Failed;
            node.moves.assign(legal.begin(), legal.end());
            if (attack)
                std::stable_partition(node.moves.begin(), node.moves.end(),
                                      [&](Move m) { return pos.gives_check(m); });
            auto hint  = hints.find(pos.key());
            Move first = hint == hints.end() ? preferred(pos) : hint->second.move;
            auto m     = std::find(node.moves.begin(), node.moves.end(), first);
            if (m != node.moves.end())
                std::iter_swap(node.moves.begin(), m);
        }
        if (node.result != Pending)
            return node.result;
        while (node.next < node.moves.size())
        {
            Move m = node.moves[node.next];
            pos.do_move(m);
            int child = verify(pos, winner, horizon - 1, budget, stop, preferred);
            pos.undo_move(m);
            if (child == Pending)
                return Pending;
            ++node.next;
            if (!attack && child == Failed)
                return node.result = Failed;
            if (child >= 0 && child + 1 > node.longest)
            {
                node.longest = child + 1;
                node.best    = m;
                if (attack)
                    break;
            }
        }
        if (node.longest)
            hints[pos.key()] = {winner, node.longest, node.best};
        return node.result = node.longest ? node.longest : Failed;
    }

   private:
    static constexpr int Failed = -1;
    struct Node {
        std::vector<Move> moves;
        usize             next   = 0;
        int               result = Pending, longest = 0;
        Move              best = Move::none();
    };
    std::map<Key, Goal> hints;
    using Context = std::tuple<std::string, bool, std::vector<Key>, Color, int>;
    std::map<Context, Node> graph;

    static Context context(const Position& pos, Color winner, int horizon) {
        auto fen = pos.fen();
        fen.erase(fen.rfind(' '));  // Fullmove number has no bearing on the proof.
        return {std::move(fen), pos.is_chess960(), pos.repetition_history(), winner, horizon};
    }

    auto proof(const Context& key) const -> std::map<Context, Node>::const_iterator {
        auto first         = key;
        std::get<4>(first) = 0;
        auto last          = first;
        std::get<4>(last)  = MAX_PLY;
        auto end           = graph.upper_bound(last);
        auto best          = graph.end();
        for (auto it = graph.lower_bound(first); it != end; ++it)
            if (it->second.result >= 0 && it->second.result <= std::get<4>(key)
                && (best == graph.end() || it->second.result < best->second.result))
                best = it;
        return best;
    }
};
}  // namespace Stockfish::Search
#endif
