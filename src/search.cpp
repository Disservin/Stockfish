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

#include "search.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <ratio>
#include <string>
#include <unordered_map>
#include <utility>

#include "bitboard.h"
#include "evaluate.h"
#include "history.h"
#include "misc.h"
#include "movegen.h"
#include "movepick.h"
#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#include "position.h"
#include "syzygy/tbprobe.h"
#include "thread.h"
#include "timeman.h"
#include "tt.h"
#include "types.h"
#include "uci.h"
#include "ucioption.h"

namespace Stockfish {

inline int lmr_history(int history, int depth) {
    // The weighted sum of four i16 histories has magnitude below 2^18.
    // Rounding the reciprocal up adds less than 2^-14 to the quotient
    // magnitude, less than one remainder unit for any divisor below 2^14.
    constexpr i64         Scale       = i64(1) << 32;
    static constexpr auto Multipliers = [] {
        std::array<int, 17> table{};
        for (int d = 0; d <= 16; ++d)
        {
            const int divisor = 2989 + 6 * (d - 9) * (d - 8);
            assert(divisor > 1 && divisor < (1 << 14));
            table[d] = int((Scale + divisor - 1) / divisor);
        }
        return table;
    }();
    assert(depth > 0 && std::abs(history) < (1 << 18));
    return int(divide<Scale>(i64(history) * Multipliers[std::min(depth, 16)]));
}

inline int all_node_reduction(int r, int depth) {
    // r * 268 / (256 * depth + 286) by a rounded up reciprocal. That is exact
    // as long as numerator times divisor stays below 2^40.
    constexpr i64         Scale       = i64(1) << 40;
    static constexpr auto Multipliers = [] {
        std::array<int, MAX_PLY + 4> table{};
        for (int d = 1; d < int(table.size()); ++d)
            table[d] = int((Scale + 256 * d + 285) / (256 * d + 286));
        return table;
    }();
    // A node begins with a depth below MAX_PLY. The hindsight rules can add three plies
    // and the singular search one.
    assert(depth > 0 && usize(depth) < Multipliers.size() && std::abs(r) < 60000);
    return int(divide<Scale>(i64(r * 268) * Multipliers[depth]));
}

namespace TB = Tablebases;

void syzygy_extend_pv(const OptionsMap&            options,
                      const Search::LimitsType&    limits,
                      Stockfish::Position&         root,
                      Stockfish::Search::RootMove& rootMove,
                      Value&                       v,
                      const usize                  multiPV);

using namespace Search;

namespace {

constexpr u64 NODES_LIMIT_OUTPUT = 10'000'000;

constexpr int SEARCHEDLIST_CAPACITY = 32;
using SearchedList                  = ValueList<Move, SEARCHEDLIST_CAPACITY>;

// Reductions lookup table indexed by depth or move number.
const std::array<int, MAX_MOVES> reductions = [] {
    std::array<int, MAX_MOVES> table{};
    for (usize i = 1; i < table.size(); ++i)
        table[i] = int(2872 / 128.0 * std::log(i));
    return table;
}();

// 64 * log2(n) for n >= 1
int log2_64(u64 n) {
    assert(n >= 1);
    int m = msb(n);
    return 64 * m + int((n << (63 - m)) >> 57 & 63);
}

// (*Scalers):
// The values with Scaler asterisks have proven non-linear scaling.
// They are optimized to time controls of 180 + 1.8 and longer,
// so changing them or adding conditions that are similar requires
// tests at these types of time controls.

// (*Scaler) All tuned parameters at time controls shorter than
// optimized for require verifications at longer time controls.

int correction_value(const Worker& w, const Position& pos, const Stack* const ss) {
    const auto  m      = (ss - 1)->currentMove;
    const auto& shared = w.sharedHistory;
    const int   pcv    = shared.pawn_correction_entry(pos).pawn[bool(pos.pieces(QUEEN))];
    const int   micv   = shared.minor_piece_correction_entry(pos).minor;
    const int   wnpcv  = shared.nonpawn_correction_entry<WHITE>(pos).nonPawnWhite;
    const int   bnpcv  = shared.nonpawn_correction_entry<BLACK>(pos).nonPawnBlack;
    const int   cntcv =
      m.is_ok()
          ? 8335 * (*(ss - 2)->continuationCorrectionHistory)[pos.piece_on(m.to_sq())][m.to_sq()]
            + 8337 * (*(ss - 4)->continuationCorrectionHistory)[pos.piece_on(m.to_sq())][m.to_sq()]
            + 6237 * (*(ss - 6)->continuationCorrectionHistory)[pos.piece_on(m.to_sq())][m.to_sq()]
          : 76511;

    return 14120 * pcv + 9650 * micv + 12401 * (wnpcv + bnpcv) + cntcv;
}

// Add correctionHistory value to raw staticEval and guarantee evaluation
// does not hit the tablebase range.
Value to_corrected_static_eval(const Value v, const int cv) {
    return std::clamp(v + divide<131072>(cv), VALUE_TB_LOSS_IN_MAX_PLY + 1,
                      VALUE_TB_WIN_IN_MAX_PLY - 1);
}

bool supports_eval_adjustment(const TTData& ttData, Value staticEval) {
    return is_valid(ttData.value)
        && (ttData.bound & (ttData.value > staticEval ? BOUND_LOWER : BOUND_UPPER));
}

void update_correction_history(const Position& pos,
                               Stack* const    ss,
                               Search::Worker& workerThread,
                               const int       bonus) {
    const Move m = (ss - 1)->currentMove;

    constexpr int nonPawnWeight = 179;
    auto&         shared        = workerThread.sharedHistory;

    shared.pawn_correction_entry(pos).pawn[bool(pos.pieces(QUEEN))] << bonus;
    shared.minor_piece_correction_entry(pos).minor << divide<128>(bonus * 144);
    shared.nonpawn_correction_entry<WHITE>(pos).nonPawnWhite << divide<128>(bonus * nonPawnWeight);
    shared.nonpawn_correction_entry<BLACK>(pos).nonPawnBlack << divide<128>(bonus * nonPawnWeight);

    if (m.is_ok())
    {
        const Square to = m.to_sq();
        const Piece  pc = pos.piece_on(to);
        (*(ss - 2)->continuationCorrectionHistory)[pc][to] << divide<128>(bonus * 124);
        (*(ss - 4)->continuationCorrectionHistory)[pc][to] << divide<128>(bonus * 70);
        (*(ss - 6)->continuationCorrectionHistory)[pc][to] << divide<128>(bonus * 32);
    }
}

bool can_probe_tablebase(const Position& pos, Depth depth, const TB::Config& config) {
    if (!config.cardinality)
        return false;

    const int pieces = pos.count<ALL_PIECES>();
    return pieces <= config.cardinality
        && (pieces < config.cardinality || depth >= config.probeDepth) && pos.rule50_count() == 0
        && !pos.can_castle(ANY_CASTLING);
}

std::pair<Value, Bound> tablebase_score(TB::WDLScore wdl, int ply, bool useRule50) {
    const int drawRange = useRule50 ? 1 : 0;
    // Use the range VALUE_TB to VALUE_TB_WIN_IN_MAX_PLY to score
    if (wdl < -drawRange)
        return {-VALUE_TB + ply, BOUND_UPPER};
    if (wdl > drawRange)
        return {VALUE_TB - ply, BOUND_LOWER};

    return {VALUE_DRAW + 2 * wdl, BOUND_EXACT};
}

// Add a small random component to draw evaluations to avoid 3-fold blindness
Value value_draw(usize nodes) { return VALUE_DRAW - 1 + Value(nodes & 0x2); }
Value value_to_tt(Value v, int ply);
Value value_from_tt(Value v, int ply, int r50c);
void  update_continuation_histories(Stack*            ss,
                                    Piece             pc,
                                    Square            to,
                                    int               bonus,
                                    PawnHistoryEntry* pawnEntry = nullptr,
                                    int               pawnBonus = 0);
void  update_quiet_histories(
   const Position& pos, Stack* ss, Search::Worker& workerThread, Move move, int bonus);
void update_all_stats(const Position& pos,
                      Stack*          ss,
                      Search::Worker& workerThread,
                      Move            bestMove,
                      Square          prevSq,
                      SearchedList&   quietsSearched,
                      SearchedList&   capturesSearched,
                      Depth           depth,
                      Move            ttMove);

// Detect shuffling moves in order to limit search explosions. This code was
// added in #6447 as non-regression, and so its parameters should not be tuned.
bool is_shuffling(Move move, Stack* const ss, const Position& pos) {
    if (pos.capture_stage(move) || pos.rule50_count() < 10)
        return false;
    if (pos.rep_window() < 6 || ss->ply < 20)
        return false;
    return move.from_sq() == (ss - 2)->currentMove.to_sq()
        && (ss - 2)->currentMove.from_sq() == (ss - 4)->currentMove.to_sq();
}

void recover_aborted_multipv(RootMoves& moves, usize pvIdx, usize multiPV) {
    assert(pvIdx > 0 && pvIdx < multiPV);

    const RootMove& completed     = moves[pvIdx - 1];
    RootMove&       current       = moves[pvIdx];
    const bool      completedLoss = is_loss(completed.score);

    // In multiPV analysis we do not let aborted searches spoil
    // mated-in/TB loss scores from a completed search in an earlier
    // PV line. Hence we guard against an aborted pvIdx line overtaking
    // pvIdx - 1 when pvIdx - 1 is a proven loss. Moreover, we do not
    // trust an exact loss score from an aborted search.
    if ((completedLoss && current < completed) || current.is_exact_loss())
    {
        // If previousScore is exact and worse than pvIdx - 1, we
        // can safely use it. If it is equal, we make sure it cannot
        // overtake pvIdx - 1.
        if (current.previousScore != -VALUE_INFINITE && current.previousScoreExact
            && current.previousScore <= completed.score)
        {
            current.score = current.uciScore = current.previousScore;
            current.pv                       = current.previousPV;
            current.unset_inexact();
            current.previousScore = -VALUE_INFINITE;
        }
        // Otherwise, if we can, we cap the score to the best possible, and mark
        // the score as inexact (also a valid excuse for the incomplete PV).
        else
        {
            if (completedLoss)
            {
                current.score = current.uciScore = completed.score;
                current.previousScore            = -VALUE_INFINITE;
                current.pv.resize(1);
            }
            current.inexactUpper = completedLoss;
            current.inexactLower = !completedLoss;
        }
    }

    // Finally, we mark all loss scores from partially searched moves as inexact.
    for (usize i = pvIdx + 1; i < multiPV; ++i)
        if (moves[i].is_exact_loss())
            moves[i].inexactLower = true;
}

// With rootInTB, root moves are searched in same-tbRank-groups for draws,
// and in a single win-group, or in a single loss-group.
bool same_tb_group(const RootMove& a, const RootMove& b) {
    return a.tbRank == b.tbRank || (is_decisive(a.tbScore) && a.tbScore == b.tbScore);
}

// Within a W/L group, root moves are sorted by score. If the bestmove does not have an
// exact mate score, we need to promote the best tbRank move to bestmove.
void promote_best_tb_move(RootMoves& rootMoves, const usize pvIdx, const bool stop) {
    if (!rootMoves[0].is_inexact()
        && (is_mate(rootMoves[0].score) || (is_mated(rootMoves[0].score) && (pvIdx || !stop))))
        return;

    usize last = 1;
    while (last < rootMoves.size() && same_tb_group(rootMoves[last], rootMoves[0]))
        ++last;

    // Proven mated-ins should never be promoted based on their tbRank.
    if (rootMoves[0].tbScore < 0)
        for (usize i = 1; i <= pvIdx && i < last; ++i)
            if (is_mated(rootMoves[i].score) && (rootMoves[i].is_exact_loss()))
            {
                last = i;
                break;
            }

    auto best =
      std::max_element(rootMoves.begin(), rootMoves.begin() + last,
                       [](const RootMove& a, const RootMove& b) { return a.tbRank < b.tbRank; });
    if (best->tbRank == rootMoves[0].tbRank)
        return;

    std::rotate(rootMoves.begin(), best, best + 1);

    // The promoted move may be unsearched or partially searched.
    if (rootMoves[0].score == -VALUE_INFINITE || is_mated(rootMoves[0].score))
    {
        rootMoves[0].score = rootMoves[0].uciScore = rootMoves[0].tbScore;
        rootMoves[0].unset_inexact();
    }
}

}  // namespace

Search::Worker::Worker(SharedState&                   sharedState,
                       std::unique_ptr<SearchManager> sm,
                       usize                          threadId,
                       usize                          numaThreadId,
                       usize                          numaTotalThreads,
                       NumaReplicatedAccessToken      token) :
    // Unpack the SharedState struct into member variables
    sharedHistory(sharedState.sharedHistories.at(token.get_numa_index())),
    continuationCorrectionHistory(sharedHistory.continuation_block(numaThreadId).corrections),
    moveHistories(&sharedHistory),
    continuationHistory(&sharedHistory.continuation_block(numaThreadId).table),
    threads(sharedState.threads),
    tt(sharedState.tt),
    threadIdx(threadId),
    manager(std::move(sm)),
    numaThreadIdx(numaThreadId),
    numaTotal(numaTotalThreads),
    numaAccessToken(token),
    options(sharedState.options),
    sharedHistories(sharedState.sharedHistories),
    networks(sharedState.networks),
    localNetwork(&(*networks[0])[token]) {
    clear();
}

void Search::Worker::ensure_network_replicated() {
    // Access once to force lazy initialization, avoiding initialization during search
    for (const auto* network : networks)
        network->nearest(numaAccessToken, true);

    localNetwork = &networks[currentNet]->nearest(numaAccessToken, true);
}

// Changes to another network. The accumulators that were computed with the one before are of no use
// then.
void Search::Worker::change_network(int net) {
    currentNet   = net;
    localNetwork = &networks[net]->nearest(numaAccessToken, false);
    accumulatorStack.forget();
}

// The OS may have moved a thread that is not bound, to another node or to another L3 cache, where
// other histories of moves are at home
void Search::Worker::follow_cpu() {
    if (threads.caches)
    {
        const usize total = threads.caches->num_numa_nodes();
        const usize cache = threads.caches->current_node(total);

        if (cache < total)
        {
            moveHistories       = &sharedHistories.at(cache * threads.historySets / total);
            continuationHistory = &moveHistories->continuation_block(numaThreadIdx).table;
        }
    }

    localNetwork = &networks[currentNet]->nearest(numaAccessToken, false);
}

void Search::Worker::start_searching() {

    accumulatorStack.reset();

    // Non-main threads go directly to iterative_deepening()
    if (!is_mainthread())
    {
        iterative_deepening();
        return;
    }

    main_manager()->tm.init(limits, rootPos.side_to_move(), rootPos.game_ply(), options,
                            main_manager()->originalTimeAdjust);
    tt.new_search();
    main_manager()->updates.onStart();

    if (rootMoves.empty())
    {
        main_manager()->updates.onUpdateNoMoves(
          {0, {rootPos.checkers() ? -VALUE_MATE : VALUE_DRAW, rootPos}});
        // Wait for "stop" or "ponderhit" in ponder and infinite mode (see below)
        while (!threads.stop && (main_manager()->ponder || limits.infinite))
        {}
        main_manager()->updates.onBestmove(UCIEngine::move(Move::none()), "");
        return;
    }

    // Main thread starts non-main threads, and begins own search
    threads.start_searching();
    bool uciPvSent = iterative_deepening();

    // When we reach the maximum depth, we can arrive here without a raise of
    // threads.stop. However, if we are pondering or in an infinite search,
    // the UCI protocol states that we shouldn't print the best move before the
    // GUI sends a "stop" or "ponderhit" command. We therefore simply wait here
    // until the GUI sends one of those commands.
    while (!threads.stop && (main_manager()->ponder || limits.infinite))
    {}

    // Stop the threads if not already stopped (also raise the stop if "ponderhit"
    // just reset threads.ponder).
    threads.stop = true;

    // Wait until all threads have finished
    threads.wait_for_search_finished();

    // When playing in 'nodes as time' mode, subtract the searched nodes from
    // the available ones before exiting.
    if (limits.npmsec)
        main_manager()->tm.advance_nodes_time(threads.nodes_searched()
                                              - limits.inc[rootPos.side_to_move()]);

    Worker* bestThread = this;
    Skill   skill =
      Skill(options["Skill Level"], options["UCI_LimitStrength"] ? int(options["UCI_Elo"]) : 0);

    if (!limits.depth && !skill.enabled())
        bestThread = threads.get_best_thread()->worker.get();

    main_manager()->iterValue.fill(bestThread->rootMoves[0].score);
    main_manager()->bestPreviousAverageScore = bestThread->rootMoves[0].averageScore;

    if (bestThread->rootMoves[0].pv.size() == 1
        && bestThread->rootMoves[0].extract_ponder_from_tt(tt, rootPos))
        uciPvSent = false;

    // Send PV info if it has changed since last output in iterative_deepening()
    if (!uciPvSent || bestThread != this)
        main_manager()->output_pv(*bestThread, threads, tt, bestThread->rootDepth);

    // In rare cases, output_pv() may change the ponder move through syzygy_extend_pv()
    std::string ponder;
    if (bestThread->rootMoves[0].pv.size() > 1)
        ponder = UCIEngine::move(bestThread->rootMoves[0].pv[1], rootPos.is_chess960());

    auto bestmove = UCIEngine::move(bestThread->rootMoves[0].pv[0], rootPos.is_chess960());
    main_manager()->updates.onBestmove(bestmove, ponder);
}

// Main iterative deepening loop. It calls search() repeatedly with increasing
// depth until the allocated thinking time has been consumed, the user stops
// the search, or the maximum search depth is reached.
bool Search::Worker::iterative_deepening() {

    openCount = restartPly = 0, restarted = false;
    nextLook = 0, lookFrom = NEVER, stopFlag = &threads.stop;

    SearchManager* mainThread = (is_mainthread() ? main_manager() : nullptr);

    PVMoves pv;

    RootPVMoves lastBestMovePV;
    Depth       lastBestMoveDepth = 0;
    Value       lastBestMoveScore = -VALUE_INFINITE;

    double timeReduction = 1, totBestMoveChanges = 0;
    int    iterIdx = 0;

    // Allocate stack with extra size to allow access from (ss - 7) to (ss + 2):
    // (ss - 7) is needed for update_continuation_histories(ss - 1) which accesses (ss - 6),
    // (ss + 2) is needed for initialization of cutOffCnt.
    Stack  stack[MAX_PLY + 10] = {};
    Stack* ss                  = stack + 7;

    for (int i = 7; i > 0; --i)
    {
        (ss - i)->continuationCorrectionHistory = &continuationCorrectionHistory[NO_PIECE][0];
        (ss - i)->staticEval                    = VALUE_NONE;
        (ss - i)->singular                      = false;
    }

    for (int i = 0; i <= MAX_PLY + 2; ++i)
        (ss + i)->ply = i;

    ss->pv = &pv;

    usize multiPV = usize(options["MultiPV"]);
    Skill skill(options["Skill Level"], options["UCI_LimitStrength"] ? int(options["UCI_Elo"]) : 0);

    // When playing with strength handicap enable MultiPV search that we will
    // use behind-the-scenes to retrieve a set of possible moves.
    if (skill.enabled())
        multiPV = std::max(multiPV, usize(4));

    multiPV = std::min(multiPV, rootMoves.size());

    int  searchAgainCounter = 0;
    u64  totalEffort        = 0;
    bool uciPvSent          = false;

    lowPlyHistory.fill(105);

    for (Color c : {WHITE, BLACK})
        for (int i = 0; i < UINT_16_HISTORY_SIZE; i++)
            mainHistory[c][i] = mainHistory[c][i] * 720 / 1024;

    // Iterative deepening loop until requested to stop or the target depth is reached
    while (rootDepth + 1 < MAX_PLY && !threads.stop
           && !(limits.depth && mainThread && rootDepth >= limits.depth))
    {
        rootDepth++;

        follow_cpu();

        for (int i = 7; i > 0; --i)
            (ss - i)->continuationHistory =
              &(*continuationHistory)[0][0][NO_PIECE][0];  // Use as a sentinel

        // Do not tune these values. They are not intended for playing strength.
        int seekMateThreshold = 750 + 220000 / (rootDepth * rootDepth);

        // Signal the start of a new iteration
        if (mainThread)
            uciPvSent = false;

        // Save the last iteration's scores before the first PV line is searched and
        // all the move scores except the (new) PV are set to -VALUE_INFINITE.
        for (usize i = 0; i < rootMoves.size(); ++i)
        {
            rootMoves[i].previousScore      = rootMoves[i].score;
            rootMoves[i].previousPV         = rootMoves[i].pv;
            rootMoves[i].previousScoreExact = i < multiPV;
        }

        usize pvFirst = pvLast = 0;

        if (!threads.increaseDepth)
            searchAgainCounter++;

        // MultiPV loop: we perform a full root search for each PV line
        for (pvIdx = 0; pvIdx < multiPV; ++pvIdx)
        {
            // Define the group of rootMoves being searched together
            if (!tbConfig.rootInTB)
                pvLast = rootMoves.size();
            else if (pvIdx == pvLast)
            {
                pvFirst = pvLast;
                for (pvLast++; pvLast < rootMoves.size(); pvLast++)
                    if (!same_tb_group(rootMoves[pvLast], rootMoves[pvFirst]))
                        break;
            }

            lastIterationIdxPV = rootMoves[pvIdx].previousPV;

            // Reset UCI info selDepth for each depth and each PV line
            selDepth = 0;

            seekMate = tbConfig.rootInTB
                       ? is_decisive(rootMoves[pvIdx].tbScore)
                       : rootMoves[pvIdx].previousScore != -VALUE_INFINITE
                           && std::abs(rootMoves[pvIdx].previousScore) >= seekMateThreshold;

            search_aspiration_window(ss, multiPV, searchAgainCounter);

            if (threads.stop && pvIdx)
                recover_aborted_multipv(rootMoves, pvIdx, multiPV);

            // Sort the PV lines searched so far in this group
            std::stable_sort(rootMoves.begin() + pvFirst, rootMoves.begin() + pvIdx + 1);

            // With rootInTB, ensure that the best move has the best tbRank unless it has
            // an exact mate score.
            if (tbConfig.rootInTB && is_decisive(rootMoves[0].tbScore)
                && (pvIdx + 1 == multiPV || threads.stop))
                promote_best_tb_move(rootMoves, pvIdx, threads.stop);

            // Having sorted the PV lines searched so far, we update the GUI
            if (mainThread && !threads.stop && (pvIdx + 1 == multiPV || nodes > NODES_LIMIT_OUTPUT))
            {
                main_manager()->output_pv(*this, threads, tt, rootDepth);
                uciPvSent = (pvIdx + 1 == multiPV);
            }

            if (mainThread && !pvIdx)
                totalEffort = u64(nodes);

            if (threads.stop)
                break;
        }

        const bool forgottenMate = is_mate_or_mated(lastBestMoveScore)
                                && (std::abs(rootMoves[0].score) < std::abs(lastBestMoveScore)
                                    || rootMoves[0].is_inexact());

        if (!threads.stop)
        {
            if (lastBestMovePV.empty() || lastBestMovePV[0] != rootMoves[0].pv[0])
                lastBestMoveDepth = rootDepth;

            // Do not replace (shorter) mate scores from a previous iteration
            if (!forgottenMate)
            {
                lastBestMovePV    = rootMoves[0].pv;
                lastBestMoveScore = rootMoves[0].score;
            }
        }

        const bool abortedLossSearch = threads.stop && !pvIdx && rootMoves[0].is_exact_loss();

        // An exact mated-in/TB-loss score from an aborted search cannot be
        // trusted: the loss could be delayed or refuted upon exploring the
        // remaining root-moves. Thus here we roll back to the score from the
        // previous iteration. We do the same if a search has failed to recover
        // a mate score that was found in a previous iteration.
        if (abortedLossSearch || (rootMoves[0].score != -VALUE_INFINITE && forgottenMate))
        {
            // Bring the last best move to the front for best thread selection
            if (!lastBestMovePV.empty())
            {
                Utility::move_to_front(rootMoves, [&lastPV = std::as_const(lastBestMovePV)](
                                                    const auto& rm) { return rm == lastPV[0]; });
                rootMoves[0].score = rootMoves[0].uciScore = lastBestMoveScore;
                rootMoves[0].pv                            = lastBestMovePV;
                rootMoves[0].unset_inexact();

                if (mainThread)
                    uciPvSent = false;
            }
            // For an aborted d1 search we label the loss score as inexact
            else if (abortedLossSearch)
                rootMoves[0].inexactLower = true;
        }

        // Have we found a "mate in x" after a completed iteration?
        if (limits.mate && !threads.stop && is_mate_or_mated(rootMoves[0].score)
            && VALUE_MATE - std::abs(rootMoves[0].score) <= 2 * limits.mate)
            threads.stop = true;

        if (!mainThread)
            continue;

        // If the skill level is enabled and time is up, pick a sub-optimal best move
        if (skill.enabled() && skill.time_to_pick(rootDepth))
            skill.pick_best(rootMoves, multiPV);

        // Do we have time for the next iteration? Can we stop searching now?
        if (limits.use_time_management() && !threads.stop && !mainThread->stopOnPonderhit)
        {
            u64 nodesEffort = rootMoves[0].effort * 100000 / std::max(u64(1), totalEffort);

            double fallingEval =
              (11.48 + 2.30 * (mainThread->bestPreviousAverageScore - rootMoves[0].score)
               + 1.1 * (mainThread->iterValue[iterIdx] - rootMoves[0].score))
              / 100.0;
            fallingEval = std::clamp(fallingEval, 0.576, 1.728);

            // If the bestMove is stable over several iterations, reduce time accordingly
            timeReduction = std::clamp(
              interpolate(double(rootDepth - lastBestMoveDepth), 4.96, 18.79, 0.639, 1.712), 0.629,
              1.544);

            double reduction =
              (1.468 + mainThread->previousTimeReduction) / (2.284 * timeReduction);

            std::unordered_map<Move, int, Move::MoveHash> votes;
            int                                           voters = 0, agree = 0;

            // Age out and update PV variability metric. How many threads hold the same move now?
            totBestMoveChanges /= 2;
            for (auto&& th : threads)
            {
                totBestMoveChanges += th->worker->bestMoveChanges;
                th->worker->bestMoveChanges = 0;

                if (const Move move = th->worker->bestMoveNow)
                {
                    ++voters;
                    agree = std::max(agree, ++votes[move]);
                }
            }

            double bestMoveInstability =
              1.077 + (voters > 1 ? 1.8 : 2.229) * totBestMoveChanges / threads.size();

            double highBestMoveEffort = std::clamp(
              interpolate(i64(nodesEffort), i64(75800), i64(104510), 0.969, 0.714), 0.693, 0.838);

            // With several threads their agreement takes the place of the share of the nodes
            if (voters > 1)
                highBestMoveEffort = 0.78 + 0.7 * (voters - agree) / voters;

            double totalTime = mainThread->tm.optimum() * fallingEval * reduction
                             * bestMoveInstability * highBestMoveEffort;

            if (rootMoves.size() == 1)
                // Cap used time to 0.5s for a better viewer experience
                totalTime = std::min(500.0 * std::max(limits.npmsec, TimePoint(1)), totalTime);

            auto elapsedTime = elapsed();

            // Stop the search if we have exceeded totalTime or maximum time,
            // or if we know that there are no better moves in the analysed line(s).
            if (elapsedTime > std::min(totalTime, double(mainThread->tm.maximum()))
                || rootMoves[multiPV - 1].score >= mate_in(3) || rootMoves[0].score == mated_in(2))
            {
                // If we are allowed to ponder do not stop the search now but
                // keep pondering until the GUI sends "ponderhit" or "stop".
                if (mainThread->ponder)
                    mainThread->stopOnPonderhit = true;
                else
                    threads.stop = true;
            }
            else
                threads.increaseDepth = mainThread->ponder || elapsedTime <= totalTime * 0.50;
        }

        // Check movetime here as well: extending a tablebase PV takes time but no nodes,
        // so check_time() may notice the limit several iterations late.
        if (limits.movetime && !mainThread->ponder && elapsed() >= limits.movetime)
            threads.stop = true;

        mainThread->iterValue[iterIdx] = rootMoves[0].score;
        iterIdx                        = (iterIdx + 1) & 3;
    }

    if (!mainThread)
        return false;

    mainThread->previousTimeReduction = timeReduction;

    // If the skill level is enabled, swap the best PV line with the sub-optimal one
    if (skill.enabled())
    {
        Move pick = skill.best ? skill.best : skill.pick_best(rootMoves, multiPV);
        if (pick != rootMoves[0].pv[0])
        {
            const auto bestScore = rootMoves[0].score;
            std::swap(rootMoves[0], *std::find(rootMoves.begin(), rootMoves.end(), pick));
            RootMove& rm = rootMoves[0];

            // Make sure we do not show an exact and too short mated-in score
            if (rm.score == -VALUE_INFINITE)
            {
                if (is_loss(rm.previousScore) && rm.previousScore < bestScore)
                {
                    rm.score = rm.uciScore = rm.previousScore;
                    rm.pv                  = rm.previousPV;
                    rm.inexactLower        = true;
                    rm.inexactUpper        = false;
                }
            }
            else if (is_loss(rm.score) && rm.score < bestScore)
            {
                rm.inexactLower = true;
                rm.inexactUpper = false;
            }

            uciPvSent = false;
        }
    }

    return uciPvSent;
}

void Search::Worker::search_aspiration_window(Stack* ss, usize multiPV, int searchAgainCounter) {
    // Reset aspiration window starting size
    const Value average = rootMoves[pvIdx].averageScore;
    int         delta   = 5 + threadIdx % 8 + std::abs(rootMoves[pvIdx].meanSquaredScore) / 11172;
    Value       alpha   = std::max(average - delta, -VALUE_INFINITE);
    Value       beta    = std::min(average + delta, VALUE_INFINITE);

    // Start with a small aspiration window and, in the case of a fail
    // high/low, enlarge the window progressively.
    int failedHighCnt = 0;
    while (true)
    {
        // Adjust the effective depth searched, but ensure at least one
        // effective increment for every four searchAgain steps (see issue #2717).
        const Depth adjustedDepth =
          std::max(1, rootDepth - failedHighCnt - 3 * (searchAgainCounter + 1) / 4);
        const Value bestValue = search<Root>(rootPos, ss, alpha, beta, adjustedDepth, false);

        // Bring the best move to the front. It is critical that sorting
        // is done with a stable algorithm because all the values but the
        // first and eventually the new best one is set to -VALUE_INFINITE
        // and we want to keep the same order for all the moves except the
        // new PV that goes to the front. Note that in the case of MultiPV
        // search the already searched PV lines are preserved.
        std::stable_sort(rootMoves.begin() + pvIdx, rootMoves.begin() + pvLast);

        // If search has been stopped, we break immediately. Sorting is
        // safe because RootMoves is still valid, although it refers to
        // the previous iteration.
        if (threads.stop || (bestValue > alpha && bestValue < beta))
            return;

        // When failing high/low give some update before a re-search. To avoid
        // excessive output that could hang GUIs like Fritz 19, only start
        // at nodes > 10M (rather than depth N, which can be reached quickly).
        if (is_mainthread() && multiPV == 1 && nodes > NODES_LIMIT_OUTPUT)
            main_manager()->output_pv(*this, threads, tt, rootDepth);

        // In case of failing low/high increase aspiration window and re-search,
        // otherwise exit the loop.
        if (bestValue <= alpha)
        {
            beta  = alpha;
            alpha = std::max(bestValue - delta, -VALUE_INFINITE);

            failedHighCnt = 0;
            if (is_mainthread())
                main_manager()->stopOnPonderhit = false;
        }
        else
        {
            alpha = std::max(beta - delta, alpha);
            beta  = std::min(bestValue + delta, VALUE_INFINITE);
            ++failedHighCnt;
        }

        delta += 49 * delta / 128;

        assert(alpha >= -VALUE_INFINITE && beta <= VALUE_INFINITE);
    }
}

// Fetches the hash entry of the position after a move. prefetch_key() does not model castling,
// en passant or promotion exactly: for these rare moves the prefetch lands on an unused line.
sf_always_inline void Search::Worker::prefetch_entry(const Position& pos, const Move move) const {
    prefetch(tt.get_cluster(pos.prefetch_key(move)));
}

void Search::Worker::do_move(
  Position& pos, const Move move, const bool givesCheck, const bool capture, Stack& ss) {
    // The correction-history prefetches approximate castling and promotion.
    // For these rare moves the prefetches land on unused lines.
    const Piece  pc = pos.moved_piece(move);
    const Square to = move.to_sq();

    prefetch(&(*(&ss - 1)->continuationCorrectionHistory)[pc][to]);
    prefetch(&(*(&ss - 3)->continuationCorrectionHistory)[pc][to]);
    prefetch(&(*(&ss - 5)->continuationCorrectionHistory)[pc][to]);

    if (capture)
        ss.captureEntry = &capture_entry(captureHistory, pos, move, pos.threats_by(ALL_PIECES));

    ++nodes;

    Dirties& dirties = accumulatorStack.push(pos);
    pos.do_move(move, givesCheck, dirties, moveHistories, &sharedHistory);

    ss.currentMove                   = move;
    ss.continuationHistory           = &(*continuationHistory)[ss.inCheck][capture][pc][to];
    ss.continuationCorrectionHistory = &continuationCorrectionHistory[pc][to];
}

void Search::Worker::do_null_move(Position& pos, Stack* const ss) {
    pos.do_null_move();
    ss->currentMove                   = Move::null();
    ss->continuationHistory           = &(*continuationHistory)[0][0][NO_PIECE][0];
    ss->continuationCorrectionHistory = &continuationCorrectionHistory[NO_PIECE][0];
}

void Search::Worker::undo_move(Position& pos, const Move move) {
    pos.undo_move(move);
    accumulatorStack.pop();
}

void Search::Worker::undo_null_move(Position& pos) { pos.undo_null_move(); }

// Nothing of a search that was aborted may be used
bool Search::Worker::aborted() const {
    assert((stopFlag == &RESTART) == bool(restartPly));

    return stopFlag->load(std::memory_order_relaxed);
}

// Has another thread proved a better move at a PV node whose first move is still searched here?
void Search::Worker::look_for_better_move() {

    nextLook = lookFrom = nodes + 64;

    for (int i = 0; i < openCount && !restartPly; ++i)
    {
        const OpenNode& node     = openNodes[i];
        auto [hit, data, writer] = tt.probe(node.key);

        if (hit && data.move && data.move != node.move && (data.bound & BOUND_LOWER)
            && data.depth >= node.depth && is_valid(data.value)
            && value_from_tt(data.value, node.ply, 0) > node.alpha)
        {
            restartPly = node.ply;
            lookFrom   = NEVER;
            stopFlag   = &RESTART;
        }
    }
}


// Reset histories, usually before a new game
void Search::Worker::clear() {
    mainHistory.fill(-5);
    captureHistory.fill(-731);

    // Each thread clears its part of the dynamically-sized shared histories of its node, and some
    // of the blocks of continuation histories.
    for (usize set = 0; set < threads.historySets; ++set)
    {
        auto& histories = sharedHistories.at(numaAccessToken.get_numa_index() + set);

        histories.correctionHistory.clear_range(-5, numaThreadIdx, numaTotal);
        histories.pawnHistory.clear_range(-1292, numaThreadIdx, numaTotal);

        for (usize part = 0; part < histories.continuationHistoryParts; ++part)
        {
            if ((set + part) % numaTotal != numaThreadIdx)
                continue;

            auto& block = histories.continuation_block(part);

            for (bool inCheck : {false, true})
                for (StatsType c : {NoCaptures, Captures})
                    for (auto& to : block.table[inCheck][c])
                        for (auto& h : to)
                            h.fill(-553);

            for (auto& to : block.corrections)
                for (auto& h : to)
                    h.fill(5);
        }
    }

    ttMoveHistory = -40;

    for (usize i = 0; i < refreshTables.size(); ++i)
        refreshTables[i].clear((*networks[i])[numaAccessToken]);

    accumulatorStack.clear();
}


// Main search function for both PV and non-PV nodes
template<NodeType nodeType>
Value Search::Worker::search(
  Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, const bool cutNode) {

    constexpr bool PvNode   = nodeType != NonPV;
    constexpr bool rootNode = nodeType == Root;
    const bool     allNode  = !(PvNode || cutNode);

    // Dive into quiescence search when the depth reaches zero
    if (depth <= 0)
        return qsearch<PvNode ? PV : NonPV>(pos, ss, alpha, beta);

    // Limit the depth if extensions made it too large
    depth = std::min(depth, MAX_PLY - 1);

    assert(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
    assert(PvNode || (alpha == beta - 1));
    assert(0 < depth && depth < MAX_PLY);
    assert(!(PvNode && cutNode));

    // Is this the second visit of a node that begins anew? Read before the first return, or the next
    // PV node would take it for itself.
    const bool wasRestarted = PvNode && std::exchange(restarted, false);

    // Check if we have an upcoming move that draws by repetition
    if (!rootNode && (pos.may_repeat() & (alpha < VALUE_DRAW)) && pos.upcoming_repetition(ss->ply))
    {
        alpha = value_draw(nodes);
        if (alpha >= beta)
            return alpha;
    }

    PVMoves pv;

    Move  move, bestMove;
    Depth extension, newDepth;
    Value bestValue, value, eval, maxValue, probCutBeta;
    bool  improving, opponentWorsening;

    SearchedList capturesSearched;
    SearchedList quietsSearched;

    const Depth askedDepth = depth;

    // Step 1. Initialize node
    ss->inCheck   = pos.checkers();
    ss->moveCount = 0;
    ss->followPV =
      rootNode
      || ((ss - 1)->followPV && static_cast<usize>(ss->ply - 1) < lastIterationIdxPV.size()
          && (ss - 1)->currentMove == lastIterationIdxPV[ss->ply - 1]);

    // Check for the available remaining time
    if (is_mainthread())
        main_manager()->check_time(*this);

    // Used to send selDepth info to GUI (selDepth counts from 1, ply from 0)
    if (PvNode && selDepth < ss->ply + 1)
        selDepth = ss->ply + 1;

    if (!rootNode)
    {
        assert(lookFrom == (openCount && !restartPly ? nextLook : NEVER));

        if (nodes >= lookFrom)
            look_for_better_move();

        // Step 2. Check for aborted search or immediate draw
        if (aborted() || pos.is_draw(ss->ply) || ss->ply >= MAX_PLY)
            return (ss->ply >= MAX_PLY && !ss->inCheck) ? evaluate(pos) : value_draw(nodes);

        // Step 3. Mate distance pruning. Even if we mate at the next move our score
        // would be at best mate_in(ss->ply + 1), but if alpha is already bigger because
        // a shorter mate was found upward in the tree then there is no need to search
        // because we will never beat the current alpha. Equal and opposite logic applies
        // when being mated. In either case, return a fail-high score.
        alpha = std::max(mated_in(ss->ply), alpha);
        beta  = std::min(mate_in(ss->ply + 1), beta);
        if (alpha >= beta)
            return alpha;
    }

    assert(0 <= ss->ply && ss->ply < MAX_PLY);

    const Color us             = pos.side_to_move();
    const bool  priorCapture   = pos.captured_piece();
    const Move  excludedMove   = ss->excludedMove;
    const int   priorReduction = (ss - 1)->reduction;

    const Square prevSq = (ss - 1)->currentMove.is_ok() ? (ss - 1)->currentMove.to_sq() : SQ_NONE;
    (ss - 1)->reduction = 0;
    ss->statScore       = 0;
    (ss + 2)->cutoffCnt = 0;
    (ss + 1)->priorNMPFailHigh = 0;
    ss->evalRecord             = VALUE_NONE;

    bestValue = -VALUE_INFINITE;
    maxValue  = VALUE_INFINITE;
    bestMove  = Move::none();

    const auto correctionValue = correction_value(*this, pos, ss);

    // Step 4. Transposition table lookup
    const Key posKey               = pos.key();
    auto [ttHit, ttData, ttWriter] = tt.probe(posKey);

    assert(ttHit || (ttData.move == Move::none() && ttData.value == VALUE_NONE));

    ss->ttHit            = ttHit;
    ss->singular         = false;
    ttData.move          = rootNode ? rootMoves[pvIdx].pv[0] : ttData.move;
    ttData.value         = value_from_tt(ttData.value, ss->ply, pos.rule50_count());
    ss->ttPv             = PvNode || ttData.is_pv;
    const bool ttCapture = ttData.move && pos.capture_stage(ttData.move);

    // Step 5. Static evaluation of the position
    Value unadjustedStaticEval = VALUE_NONE;

    // Skip early pruning when in check
    if (ss->inCheck)
        ss->staticEval = eval = (ss - 2)->staticEval;
    else if (excludedMove)
        unadjustedStaticEval = eval = ss->staticEval;
    else
    {
        // Never assume anything about values stored in TT
        unadjustedStaticEval = is_valid(ttData.eval) ? ttData.eval : evaluate(pos);
        ss->staticEval       = to_corrected_static_eval(unadjustedStaticEval, correctionValue);
        // ttValue can be used as a better position evaluation
        eval = supports_eval_adjustment(ttData, ss->staticEval) ? ttData.value : ss->staticEval;

        // Static evaluation is saved as it was before adjustment by correction history
        if (!ttHit)
            ttWriter.write(posKey, VALUE_NONE, ss->ttPv, BOUND_NONE, DEPTH_UNSEARCHED, Move::none(),
                           unadjustedStaticEval, tt.generation());
    }

    // Set up the improving flag, which is true if current static evaluation is
    // bigger than the previous static evaluation at our turn (if we were in
    // check at our previous move we go back until we weren't in check) and is
    // false otherwise. The improving flag is used in various pruning heuristics.
    // Similarly, opponentWorsening is true if our static evaluation is better
    // for us than at the last ply.
    const int staticEvalDiff = is_valid((ss - 1)->staticEval) && is_valid(ss->staticEval)
                               ? (ss - 1)->staticEval + ss->staticEval
                               : 0;
    improving                = ss->staticEval > (ss - 2)->staticEval;
    opponentWorsening        = staticEvalDiff > 0;

    // Hindsight adjustment of reductions based on static evaluation difference
    // The deeper the parent reduced the move, the more its reduced search can
    // distort this node, so the compensation grows with the size of the reduction.
    if (priorReduction >= 3 && !opponentWorsening)
        depth += std::min(divide<3>(priorReduction), 2);
    if (priorReduction >= 2 && depth >= 2 && staticEvalDiff > 166)
        depth--;

    // A reduced move whose static eval gain beats that of every reduced
    // sibling before it gets one ply back.
    if (priorReduction >= 1 && !ss->inCheck && !(ss - 1)->inCheck && !(ss - 1)->excludedMove)
    {
        const Value gain = -staticEvalDiff;

        if (!is_valid((ss - 1)->evalRecord))
            (ss - 1)->evalRecord = gain;
        else if (gain > (ss - 1)->evalRecord)
        {
            (ss - 1)->evalRecord = gain;
            depth++;
        }
    }

    // Step 6. At non-PV nodes we check for an early TT cutoff. Note that we
    //         always check the validity of the TT value because of access races.
    if (!PvNode && !excludedMove && is_valid(ttData.value)
        && ttData.depth > depth - (ttData.value <= beta))
    {
        // Case A: TT entry can produce a cutoff
        if ((ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER))
            && (cutNode == (ttData.value >= beta) || depth > 4))
        {
            // If the ttMove is quiet, update move sorting heuristics on TT hit
            if (ttData.move && ttData.value >= beta)
            {
                // Bonus for a quiet ttMove that fails high
                if (!ttCapture)
                    update_quiet_histories(pos, ss, *this, ttData.move, 142 * depth);

                // Extra penalty for early quiet moves of the previous ply
                if (prevSq != SQ_NONE && (ss - 1)->moveCount < 5 && !priorCapture)
                    update_continuation_histories(ss - 1, pos.piece_on(prevSq), prevSq, -2240);
            }

            // Partial workaround for the graph history interaction problem.
            // For high rule50 counts don't produce transposition table cutoffs.
            if (pos.rule50_count() < 96)
            {
                if (depth >= 7 && ttData.move && pos.legal(ttData.move)
                    && !is_decisive(ttData.value))
                {
                    auto [ttHitNext, ttDataNext, ttWriterNext] =
                      tt.probe(pos.key_after(ttData.move));

                    // Check that the ttValue after the tt move would also trigger a cutoff
                    if (!is_valid(ttDataNext.value))
                        return ttData.value;

                    if ((ttData.value >= beta) == (-ttDataNext.value >= beta))
                        return ttData.value;
                }
                else
                    return ttData.value;
            }
        }
        // Case B: No cutoff, but depth was sufficient, so the bound points the wrong way.
        else if (depth > 5)
        {
            assert(!(ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER)));

            // If such a mismatch is the only reason cutoff failed, the TT entry is now useless
            // (*Scaler) This is very close to secondary aging, a known antiscaler. The depth
            // and window conditions seem to be key to decent scaling.
            ttWriter.penalize(1);
        }
    }

    // Step 7. Tablebases probe
    if (!rootNode && !excludedMove && can_probe_tablebase(pos, depth, tbConfig))
    {
        TB::ProbeState err;
        TB::WDLScore   wdl = TB::probe_wdl(pos, &err);

        // Force check of time on the next occasion
        if (is_mainthread())
            main_manager()->callsCnt = 0;

        if (err != TB::ProbeState::FAIL)
        {
            ++tbHits;

            const auto [tbValue, bound] = tablebase_score(wdl, ss->ply, tbConfig.useRule50);

            if (bound == BOUND_EXACT || (bound == BOUND_LOWER ? tbValue >= beta : tbValue <= alpha))
            {
                ttWriter.write(posKey, value_to_tt(tbValue, ss->ply), ss->ttPv, bound,
                               std::min(MAX_PLY - 1, depth + 6), Move::none(), unadjustedStaticEval,
                               tt.generation());

                return tbValue;
            }

            if (PvNode)
            {
                if (bound == BOUND_LOWER)
                {
                    bestValue = tbValue;
                    alpha     = std::max(alpha, bestValue);
                }
                else
                    maxValue = tbValue;
            }
        }
    }

    if (ss->inCheck)
        goto moves_loop;

    // Use static evaluation difference to improve quiet move ordering
    if ((ss - 1)->currentMove.is_ok() && !(ss - 1)->inCheck && !priorCapture)
    {
        int evalDiff = std::clamp(-staticEvalDiff, -191, 177) + 60;
        mainHistory[~us][(ss - 1)->currentMove.raw()] << evalDiff * 10;
        if (!ttHit && type_of(pos.piece_on(prevSq)) != PAWN
            && (ss - 1)->currentMove.type_of() != PROMOTION)
            moveHistories->pawn_entry(pos)[pos.piece_on(prevSq)][prevSq] << evalDiff * 14;
    }
    if ((ss - 1)->currentMove.is_ok() && !(ss - 1)->inCheck && priorCapture && !excludedMove
        && prevSq != SQ_NONE)
        *(ss - 1)->captureEntry << std::clamp(-staticEvalDiff - 60, -200, 200) * 5;


    // Step 8. Razoring
    // If eval is really low, skip search entirely and return the qsearch value
    if (allNode && eval < alpha - 339 * depth && !seekMate)
        return qsearch<NonPV>(pos, ss, alpha, beta);

    // Step 9. Futility pruning: child node
    // The depth condition is important for mate finding. It should NOT be tuned.
    if (!ss->ttPv && depth < (seekMate ? 6 : 19) && eval >= beta && (!ttData.move || ttCapture)
        && !is_loss(beta) && !is_win(eval))
    {
        Value futilityMult = std::min(45 + depth * 4, 87);
        futilityMult -= 20 * !ttData.move;

        Value futilityMargin =
          futilityMult * depth
          - divide<1024>((2790 * improving + 316 * opponentWorsening) * futilityMult)
          + divide<187260>(std::abs(correctionValue));

        if (eval - futilityMargin >= beta)
            return divide<1024>(702 * beta + 322 * eval);
    }

    // Step 10. Null move search with verification search
    if (cutNode
        && ss->staticEval + 50 * ss->priorNMPFailHigh >= beta - 14 * depth - 46 * improving + 368
        && !excludedMove && pos.non_pawn_material(us) && ss->ply >= nmpMinPly && beta >= -2028)
    {
        assert((ss - 1)->currentMove != Move::null());

        // Null move dynamic reduction based on depth
        // Odd threads reduce one ply less
        Depth R = 7 + divide<3>(depth)
                + std::clamp(divide<261>(ss->staticEval - beta), 0, ss->ply / 2)
                - int(threadIdx & 1);
        R -= seekMate * R / 2;
        do_null_move(pos, ss);

        Value nullValue = -search<NonPV>(pos, ss + 1, -beta, -beta + 1, depth - R, false);

        undo_null_move(pos);

        // Do not return unproven mate or TB scores
        if (nullValue >= beta && !is_win(nullValue))
        {
            if (nmpMinPly || depth < 16)
            {
                ++ss->priorNMPFailHigh;
                return nullValue;
            }

            // Recursive verification is not allowed
            assert(!nmpMinPly);

            // Do verification search at high depths, with null move pruning
            // disabled until ply exceeds nmpMinPly.
            nmpMinPly = ss->ply + divide<4>(3 * (depth - R));

            Value v = search<NonPV>(pos, ss, beta - 1, beta, depth - R, false);

            nmpMinPly = 0;

            if (v >= beta)
            {
                ++ss->priorNMPFailHigh;
                return nullValue;
            }
        }
        // If the null move search only just failed low, a real move is likely
        // to hold beta, so search the rest of the node one ply shallower.
        else if (nullValue >= beta - 57 && depth >= 2)
            depth--;
    }

    improving |= ss->staticEval >= beta;

    // Step 11. Internal iterative reductions
    // At sufficient depth, reduce depth for PV/Cut nodes without a TTMove.
    // (*Scaler) Making IIR more aggressive scales poorly.
    if (!allNode && depth >= 6 && !ttData.move)
        depth--;

    // Step 12. ProbCut
    // If we have a good enough capture (or queen promotion) and a reduced search
    // returns a value much above beta, we can (almost) safely prune the previous move.
    probCutBeta = beta + 242 - 66 * improving;
    if (depth >= 3 && beta != VALUE_INFINITE && !is_decisive(beta)
        && !(is_valid(ttData.value) && ttData.value < probCutBeta))
    {
        assert(probCutBeta < VALUE_INFINITE && probCutBeta > beta);

        MovePicker mp(pos, ttData.move, probCutBeta - ss->staticEval, &captureHistory);

        while ((move = mp.next_move()) != Move::none())
        {
            assert(move.is_ok());

            if (move == excludedMove)
                continue;

            assert(pos.capture_stage(move));

            prefetch_entry(pos, move);
            do_move(pos, move, pos.gives_check(move), true, *ss);
            // Perform a preliminary qsearch to verify that the move holds
            value = -qsearch<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1);

            // If the qsearch held, perform the regular search at lower depth, one ply deeper for
            // the hash move
            Depth baseDepth    = std::max(depth - (improving ? 5 : 3) + (move == ttData.move), 0);
            Depth R            = std::clamp(divide<330>(value - probCutBeta), 0, baseDepth);
            Depth probCutDepth = baseDepth - R;

            if (value >= probCutBeta && probCutDepth > 0)
            {
                // Adjust the ProbCut beta to compensate for the noisier search at lower depth
                Value adjustedBeta = std::min(probCutBeta + 185 * R, VALUE_INFINITE);
                value = -search<NonPV>(pos, ss + 1, -adjustedBeta, -adjustedBeta + 1, probCutDepth,
                                       !cutNode);

                if (value < adjustedBeta && R > 0)
                {
                    // Do a fallback re-search with the original ProbCut depth and ProbCut beta
                    probCutDepth = baseDepth;
                    value        = -search<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1,
                                                  probCutDepth, !cutNode);
                }
            }

            undo_move(pos, move);

            if (restartPly)
                return VALUE_ZERO;

            if (value >= probCutBeta)
            {
                // Save ProbCut data into transposition table
                ttWriter.write(posKey, value_to_tt(value, ss->ply), ss->ttPv, BOUND_LOWER,
                               probCutDepth + 1, move, unadjustedStaticEval, tt.generation());

                if (!is_decisive(value))
                    return value - (probCutBeta - beta);
            }
        }
    }

moves_loop:  // When in check, search starts here

    // Step 13. A small ProbCut idea
    probCutBeta = beta + 404;
    if ((ttData.bound & BOUND_LOWER) && ttData.depth >= depth - 4 && ttData.value >= probCutBeta
        && !is_decisive(beta) && is_valid(ttData.value) && !is_decisive(ttData.value) && !seekMate)
        return probCutBeta;

    MovePicker mp(pos, ttData.move, depth, &mainHistory, &lowPlyHistory, &captureHistory,
                  moveHistories, ss);

    value = bestValue;

    int moveCount = 0;

    // Step 14. Loop through all legal moves until no moves remain
    // or a beta cutoff occurs.
    while ((move = mp.next_move()) != Move::none())
    {
        assert(move.is_ok());

        if (move == excludedMove)
            continue;

        // At root obey the "searchmoves" option and skip moves not listed in Root
        // Move List. In MultiPV mode we also skip PV moves that have already been
        // searched and those of lower "TB rank" if we are in a TB root position.
        if (rootNode && !std::count(rootMoves.begin() + pvIdx, rootMoves.begin() + pvLast, move))
            continue;

        ss->moveCount = ++moveCount;

        if (rootNode && is_mainthread() && nodes > NODES_LIMIT_OUTPUT)
            main_manager()->updates.onIter(
              {depth, UCIEngine::move(move, pos.is_chess960()), moveCount + pvIdx});
        if (PvNode)
            (ss + 1)->pv = nullptr;

        ss->singular           = false;
        extension              = 0;
        const Piece movedPiece = pos.moved_piece(move);
        const bool  givesCheck = pos.gives_check(move);
        const bool  capture    = pos.capture_stage(move);

        // Calculate new depth for this move
        newDepth = depth - 1;

        int r = reduction(improving, depth, moveCount);

        // Decrease reduction for PvNodes
        if (PvNode)
            r -= 532;

        // Increase reduction for ttPv nodes
        // (*Scaler) Larger values scale well.
        if (ss->ttPv)
            r += 958;

        // Step 15. Pruning at shallow depths.
        // Depth conditions are important for mate finding.
        if (!rootNode && pos.non_pawn_material(us) && bestValue != -VALUE_INFINITE
            && !is_loss(bestValue))
        {
            // Skip quiet moves if movecount exceeds our threshold
            // (moveCount >= (3 + depth * depth) / (2 - improving), without the division)
            mp.skip_quiet_moves((moveCount + 1) * (2 - improving) > 3 + depth * depth);

            // Reduced depth of the next LMR search
            int lmrDepth = newDepth - divide<1024>(r);

            if (capture || givesCheck)
            {
                const Piece capturedPiece = pos.piece_on(move.to_sq());
                const int   captHist =
                  capture_entry(captureHistory, pos, move, pos.threats_by(ALL_PIECES));

                // Futility pruning for captures
                if (!givesCheck && lmrDepth < 8)
                {
                    Value futilityValue = ss->staticEval + 234 + 238 * lmrDepth
                                        + PieceValue[capturedPiece] + divide<1024>(117 * captHist);

                    if (futilityValue <= alpha)
                        continue;
                }

                // SEE based pruning for captures and checks.
                // Avoid pruning sacrifices of our last piece for stalemate.
                const int margin = 173 * depth + divide<1024>(captHist * 33);
                if ((alpha >= VALUE_DRAW || pos.non_pawn_material(us) != PieceValue[movedPiece])
                    && !pos.see_ge(move, -margin))
                    continue;
            }
            else if (!ss->followPV || !PvNode)
            {
                int history =
                  divide<1024>(961 * (*(ss - 1)->continuationHistory)[movedPiece][move.to_sq()]
                               + 923 * (*(ss - 2)->continuationHistory)[movedPiece][move.to_sq()]
                               + 1012 * moveHistories->pawn_entry(pos)[movedPiece][move.to_sq()]);

                // Continuation history based pruning
                if (history < -4346 * depth)
                    continue;

                history += divide<32>(69 * mainHistory[us][move.raw()]);

                // (*Scaler): Generally, lower divisors scale well
                lmrDepth += lmr_history(history, depth);

                Value futilityValue =
                  ss->staticEval + 112 * lmrDepth + 86 * (ss->staticEval > alpha) + 152;

                // Futility pruning: parent node
                // (*Scaler): Generally, more frequent futility pruning scales well
                if (!ss->inCheck && lmrDepth < 12 && futilityValue <= alpha)
                {
                    if (bestValue <= futilityValue && !is_win(futilityValue))
                        bestValue = futilityValue;
                    continue;
                }

                lmrDepth = std::max(lmrDepth, 0);

                // Prune moves with negative SEE
                if (!pos.see_ge(move, -25 * lmrDepth * lmrDepth))
                    continue;
            }
        }

        prefetch_entry(pos, move);

        // Step 16. Singular Extensions
        //
        // We check for "only moves": if one move fails high on (alpha, beta) but all
        // others fail low on (alpha-s, beta-s), then that move is singular. Singular
        // moves are extended to better estimate the result of the (putatively)
        // forced line. If it's non-singular, we may do some pruning or reduction.
        //
        // Recursive excluded search is avoided. The `excludedMove` mechanism
        // was historically a hack and remains a bit fragile.
        //
        // (*Scaler) Generally, higher singularBeta (i.e closer to ttValue)
        // and lower extension margins scale well.
        if (!rootNode && move == ttData.move && !excludedMove && depth >= 6 + ss->ttPv
            && is_valid(ttData.value) && !is_decisive(ttData.value) && (ttData.bound & BOUND_LOWER)
            && ttData.depth >= depth - 3 && !is_shuffling(move, ss, pos) && !seekMate)
        {
            int singularMargin = divide<1024>(947 * depth + 970 * (ss->ttPv && !PvNode) * depth);

            // Smaller when the entry in the hash table is much deeper than this node
            if (ttData.depth >= depth + 2)
                singularMargin = divide<11>(singularMargin * 9);

            Value singularBeta  = ttData.value - singularMargin;
            Depth singularDepth = (newDepth - 1) / 2;

            ss->excludedMove = move;
            u64 nodesBefore  = nodes;
            value = search<NonPV>(pos, ss, singularBeta - 1, singularBeta, singularDepth, cutNode);
            ss->excludedMove = Move::none();

            // The value of an aborted search teaches nothing
            if (restartPly)
                return VALUE_ZERO;

            if (value < singularBeta)
            {
                // Easier after a reduction
                const int reduced      = 20 * std::max(priorReduction, 0);
                int       corrValAdj   = divide<201447>(std::abs(correctionValue));
                int       doubleMargin = -2 + 191 * PvNode - 161 * !ttCapture - corrValAdj
                                 - divide<32768>(383 * ttMoveHistory) - (ss->ply > rootDepth) * 37
                                 - reduced;
                int tripleMargin = 70 + 267 * PvNode - 198 * !ttCapture + 79 * ss->ttPv - corrValAdj
                                 - (ss->ply > rootDepth) * 42 - reduced;

                // Compare the size of the singular search tree with size expected for
                // this depth, normalized by the typical spread at that depth.
                // If it took less nodes than expected, the node is very singular, thus
                // make double and triple extensions more likely, and vice versa.
                int sd       = singularDepth;
                int expected = 62 + 186 * sd / (sd + 6);
                int spread   = 33 + 204 * sd / (sd + 6);
                int surprise = (log2_64(nodes - nodesBefore + 1) - expected) * 64 / spread;
                doubleMargin += divide<64>(surprise * 80) + 2 - 131 * sd / (sd + 3);
                tripleMargin += divide<64>(surprise * 65) + 1 - 63 * sd / (sd + 5);

                // One more ply if the move before was singular, too
                extension = 1 + (value < singularBeta - doubleMargin)
                          + (value < singularBeta - tripleMargin) + (ss - 1)->singular;
                ss->singular = true;

                depth++;
            }

            // Multi-cut pruning
            // Our ttMove is assumed to fail high based on the bound of the TT entry,
            // and if after excluding the ttMove with a reduced search we fail high
            // over the original beta, we assume this expected cut-node is not
            // singular (multiple moves fail high), and we can prune the whole
            // subtree by returning a softbound.
            else if (value >= beta && !is_decisive(value))
            {
                ttMoveHistory << -396 - 102 * depth;

                if (!ss->inCheck && value > ss->staticEval)
                {
                    const int bonus =
                      std::clamp(divide<1024>(int(value - ss->staticEval) * 704),
                                 -CORRECTION_HISTORY_LIMIT / 4, CORRECTION_HISTORY_LIMIT / 4);
                    update_correction_history(pos, ss, *this, divide<1024>(1098 * bonus));
                }

                return value;
            }

            // Negative extensions
            // If other moves failed high over (ttValue - margin) without the
            // ttMove on a reduced search, but we cannot do multi-cut because
            // (ttValue - margin) is lower than the original beta, we do not know
            // if the ttMove is singular or can do a multi-cut, so we reduce the
            // ttMove in favor of other moves based on some conditions:

            // If the ttMove is assumed to fail high over current beta or
            // if we are on a cutNode
            else if (ttData.value >= beta || cutNode)
                extension = -3 - (cutNode && ttData.value >= beta);
        }

        u64 nodeCount = rootNode ? u64(nodes) : 0;

#if defined(USE_NEON)
        // The hash entry of the next move is fetched while this one is searched. That helps cores
        // of their own, and costs a little where two threads share one.
        if (const Move next = mp.peek())
            prefetch_entry(pos, next);
#endif

        // Step 17. Make the move
        do_move(pos, move, givesCheck, capture, *ss);

        // Add extension to new depth
        newDepth += extension;

        // Step 18. Compute and apply late moves reductions/extensions (LMR)

        if (PvNode || depth > 1)
        {
            // Decrease reduction for PvNodes (*Scaler)
            if (ss->ttPv)
                r -= 3188 + PvNode * 986 + (is_valid(ttData.value) && ttData.value > alpha) * 889
                   + (ttData.depth >= depth) * (834 + cutNode * 933);

            // Base reduction offset to compensate for other tweaks
            r += 696;

            r -= moveCount * 70;
            r -= divide<25622>(std::abs(correctionValue));

            // Many of the conditions below hold about every second time, and an unpredictable
            // branch takes longer than what it leaves out. So they are factors.

            // Increase reduction for cut nodes
            r += cutNode * (4267 + 1031 * !ttData.move);

            // Increase reduction if ttMove is a capture
            r += 1057 * ttCapture;

            // Increase reduction if next ply has a lot of fail high
            const int cutoffs = (ss + 1)->cutoffCnt;
            r += (257 + 1154 * allNode) * (cutoffs > 1) + 1061 * (cutoffs > 2);

            // For first picked move (ttMove) reduce reduction
            r -= 1909 * (move == ttData.move);

            if (capture)
                ss->statScore = divide<128>(973 * int(PieceValue[pos.captured_piece()])
                                            + 124 * *ss->captureEntry);
            else
            {
                ss->statScore =
                  divide<1024>(2236 * mainHistory[us][move.raw()]
                               + 1160 * (*(ss - 1)->continuationHistory)[movedPiece][move.to_sq()]
                               + 1082 * (*(ss - 2)->continuationHistory)[movedPiece][move.to_sq()]);

                if (alpha != -VALUE_INFINITE && !is_decisive(alpha))
                    r += 3 * std::clamp(alpha - eval, -64, 96);
            }

            // Decrease/increase reduction for moves with a good/bad history
            r -= divide<4096>(ss->statScore * 429);
            if (ttData.bound == BOUND_LOWER)
                r -= 700;

            // Scale up reductions for expected ALL nodes
            r += allNode * all_node_reduction(r, depth);

            // When seeking a mate, reduce non-checking moves more and checking moves less
            if (seekMate && r > 0)
                r += (givesCheck ? -r : r) / 4;
        }

        // Apply the computed LMR
        if (depth >= 2 && moveCount > 1)
        {
            // In general we want to cap the LMR depth search at newDepth, but when
            // reduction is negative, we allow this move a limited search extension
            // beyond the first move depth. To avoid search explosion, extensions
            // are not allowed deep, relative to rootDepth, in the search tree.
            Depth d =
              std::max(1, newDepth + std::min(divide<1024>(-r), ss->ply < 2 * rootDepth ? 2 : 0))
              + PvNode;

            ss->reduction = newDepth - d;
            value         = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, d, true);
            ss->reduction = 0;

            // Do a full-depth search when reduced LMR search fails high
            // (*Scaler) Shallower searches here don't scale well
            if (value > alpha && !restartPly)
            {
                // Adjust full-depth search based on LMR results - if the result was
                // good enough search deeper, if it was bad enough search shallower.
                const bool doDeeperSearch    = d < newDepth && value > bestValue + 58;
                const bool doShallowerSearch = value < bestValue + 8;

                newDepth += doDeeperSearch - doShallowerSearch;

                if (newDepth > d)
                    value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, newDepth, !cutNode);

                // Post LMR continuation history updates
                update_continuation_histories(ss, movedPiece, move.to_sq(), 1305);
            }
        }

        // Step 19. Full-depth search when LMR is skipped
        else if (!PvNode || moveCount > 1)
        {
            // Increase reduction if ttMove is not present
            if (!ttData.move)
                r += 1244;

            // If expected reduction is high, we reduce search depth here
            value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha,
                                   newDepth - (r > 5114) - (r > 5309 && newDepth > 2), !cutNode);
        }

        // Step 20. For PV nodes only, do a full PV search on the first move
        // or after a fail high, otherwise let the parent node fail low with
        // value <= alpha and try another move.
        if (PvNode && (moveCount == 1 || value > alpha))
        {
            (ss + 1)->pv = &pv;
            (ss + 1)->pv->clear();

            // Extend 1-move PVs and moves from transposition table if we are
            // about to dive into qsearch. Decisive score handling improves
            // mate finding and retrograde analysis.
            if (rootNode
                || (move == ttData.move
                    && ((is_valid(ttData.value) && is_decisive(ttData.value) && ttData.depth > 0)
                        || ttData.depth > 1)))
                newDepth = std::max(newDepth, 1);

            const bool open = moveCount == 1 && depth >= 8 && !rootNode && !wasRestarted
                           && threads.size() >= 4 && pos.rule50_count() < 90;
            if (open)
            {
                openNodes[openCount++] = {posKey, alpha, depth, move, ss->ply};
                lookFrom               = nextLook;
            }

            value = -search<PV>(pos, ss + 1, -beta, -alpha, newDepth, false);

            if (open && --openCount == 0)
                lookFrom = NEVER;
        }

        // Step 21. Undo move
        undo_move(pos, move);

        assert(value > -VALUE_INFINITE && value < VALUE_INFINITE);

        // Another thread has proved a better move for this node: begin it anew with that one
        if (PvNode && !rootNode && restartPly == ss->ply)
        {
            restartPly = 0;
            restarted  = true;
            lookFrom   = openCount ? nextLook : NEVER;
            stopFlag   = &threads.stop;
            return search<nodeType>(pos, ss, alpha, beta, askedDepth, cutNode);
        }

        // Step 22. Check for a new best move
        // If a stop occurred, the value of the search cannot be trusted,
        // and we return immediately without updating the best move,
        // principal variation or transposition table.
        if (aborted())
            return VALUE_ZERO;

        if (rootNode)
        {
            RootMove& rm = *std::find(rootMoves.begin(), rootMoves.end(), move);

            rm.update_statistics(value, nodes - nodeCount);

            // PV move or new best move?
            if (moveCount == 1 || value > alpha)
            {
                assert((ss + 1)->pv);
                rm.update_pv(value, alpha, beta, selDepth, *(ss + 1)->pv);

                // We record the best move, and how often it has been changed in each iteration.
                // This information is used for time management. In MultiPV mode,
                // we must take care to only do this for the first PV line.
                if (!pvIdx)
                {
                    bestMoveNow = move;
                    if (moveCount > 1)
                        ++bestMoveChanges;
                }
            }
            else
                // All other moves but the PV are set to the lowest value: this
                // is not a problem when sorting because the sort is stable and the
                // move position in the list is preserved -- just the PV is pushed up.
                rm.score = -VALUE_INFINITE;
        }

        // If we have an alternative move equal in value to the current bestmove,
        // we sometimes promote it to bestmove by pretending it just exceeds
        // alpha (but not beta).
        int inc = value == bestValue && ss->ply + 2 >= rootDepth && (int(nodes) & 14) == 0
               && !is_win(std::abs(value) + 1);

        if (value + inc > bestValue)
        {
            bestValue = value;

            if (value + inc > alpha)
            {
                bestMove            = move;
                ss->bestFromTheBack = mp.from_the_back();

                // Update PV even in fail-high case
                if (PvNode && !rootNode)
                    ss->pv->update(move, (ss + 1)->pv);

                if (value < beta)
                {
                    // Tell the threads that are still inside an older first move of this node
                    if (PvNode && moveCount > 1 && depth >= 8 && !rootNode && !excludedMove
                        && threads.size() >= 4 && !is_decisive(value))
                    {
                        auto [hit, now, writer] = tt.probe(posKey);
                        if (!hit || now.depth < depth || !(now.bound & BOUND_LOWER)
                            || value_from_tt(now.value, ss->ply, pos.rule50_count()) < value)
                            writer.write(posKey, value_to_tt(value, ss->ply), true, BOUND_LOWER,
                                         depth, move, unadjustedStaticEval, tt.generation());
                    }

                    // Reduce other moves if we have found at least one score improvement
                    if (depth > 3 && depth < 12 && !is_decisive(value))
                        depth -= 3;

                    assert(depth > 0);
                    alpha = value;  // Update alpha here!
                }
                else
                {
                    // (*Scaler) Infrequent and small updates scale well
                    ss->cutoffCnt += (extension < 2) || PvNode;
                    break;  // Fail high
                }
            }
        }

        // If the move is worse than some previously searched move,
        // remember it, to update its stats later.
        if (move != bestMove && moveCount <= SEARCHEDLIST_CAPACITY)
            (capture ? capturesSearched : quietsSearched).push_back(move);
    }

    // Step 23. Check for mate and stalemate, otherwise update best move and history stats

    assert(moveCount || !ss->inCheck || excludedMove || !MoveList<ALL>(pos).size());

    // Adjust best value for fail high cases
    if (!is_decisive(bestValue) && bestValue > beta && alpha != -VALUE_INFINITE
        && !is_decisive(alpha))
        bestValue = (bestValue * depth + beta) / (depth + 1);

    // All legal moves have been searched: if there are no legal moves, it
    // must be a mate or a stalemate (just a fail low score if we are in a
    // singular extension search).
    if (!moveCount)
        bestValue = excludedMove ? alpha : ss->inCheck ? mated_in(ss->ply) : VALUE_DRAW;

    // If there is a move that produces search value greater than alpha,
    // we update the stats of searched moves.
    else if (bestMove)
    {
        update_all_stats(pos, ss, *this, bestMove, prevSq, quietsSearched, capturesSearched,
                         depth + (!ss->inCheck && ss->staticEval <= bestValue), ttData.move);
        if (!PvNode)
            ttMoveHistory << (bestMove == ttData.move ? 948 : -786);
    }

    // Bonus for the prior quiet move that caused the fail low
    else if (!priorCapture && prevSq != SQ_NONE)
    {
        int bonusScale = -235;
        bonusScale -= divide<109>((ss - 1)->statScore);
        bonusScale += std::min(59 * depth, 431);
        bonusScale += 200 * ((ss - 1)->moveCount > 8);
        bonusScale += 152 * (!ss->inCheck && bestValue <= ss->staticEval - 111);
        bonusScale += 153 * (!(ss - 1)->inCheck && bestValue <= -(ss - 1)->staticEval - 64);

        bonusScale = std::max(bonusScale, 0);

        // scaledBonus ranges from 0 to roughly 2.3M, overflows happen for
        // multipliers larger than 900
        const int scaledBonus = std::min(148 * depth - 83, 1217) * bonusScale;

        // Without a bonus only the entry with the constant of its own changes. The others stay as
        // they are, and what is not written stays in the caches of the other threads.
        if (!scaledBonus)
        {
            if ((ss - 2)->currentMove.is_ok())
                (*(ss - 2)->continuationHistory)[pos.piece_on(prevSq)][prevSq] << 73;
        }
        else
        {
            update_continuation_histories(ss - 1, pos.piece_on(prevSq), prevSq,
                                          divide<16384>(scaledBonus * 286));

            mainHistory[~us][(ss - 1)->currentMove.raw()] << divide<32768>(scaledBonus * 212);

            if (type_of(pos.piece_on(prevSq)) != PAWN
                && (ss - 1)->currentMove.type_of() != PROMOTION)
                moveHistories->pawn_entry(pos)[pos.piece_on(prevSq)][prevSq]
                  << divide<8192>(scaledBonus * 329);
        }
    }

    // Bonus for the prior capture that caused the fail low
    else if (prevSq != SQ_NONE)
    {
        assert(priorCapture);

        *(ss - 1)->captureEntry << 847;
    }

    if (PvNode)
        bestValue = std::min(bestValue, maxValue);

    // If no good move is found and the previous position was ttPv, then the previous
    // opponent move is probably good and the new position is added to the search tree.
    if (bestValue <= alpha)
        ss->ttPv = ss->ttPv || (ss - 1)->ttPv;

    // Step 24. Write gathered information in transposition table. Note that the
    // static evaluation is saved as it was before correction history.
    if (!excludedMove && !(rootNode && pvIdx))
        ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), ss->ttPv,
                       bestValue >= beta    ? BOUND_LOWER
                       : PvNode && bestMove ? BOUND_EXACT
                                            : BOUND_UPPER,
                       moveCount != 0 ? depth : std::min(MAX_PLY - 1, depth + 6), bestMove,
                       unadjustedStaticEval, tt.generation());

    // Adjust correction history if the best move is not a capture that holds its material and
    // the error direction matches whether we are above/below bounds.
    if (!ss->inCheck && (bestValue > ss->staticEval) == bool(bestMove)
        && !(bestMove && pos.capture(bestMove) && pos.see_ge(bestMove, 0)))
    {
        auto bonus =
          std::clamp(divide<128>(int(bestValue - ss->staticEval) * depth * (bestMove ? 12 : 19)),
                     -CORRECTION_HISTORY_LIMIT / 4, CORRECTION_HISTORY_LIMIT / 4);
        update_correction_history(pos, ss, *this, divide<1024>(1057 * bonus));
    }

    // The search is now complete
    assert(-VALUE_INFINITE < bestValue && bestValue < VALUE_INFINITE);
    return bestValue;
}


// Quiescence search extends the main search with tactical moves to reduce
// the horizon effect when static evaluation alone would be misleading.
// See https://www.chessprogramming.org/Horizon_Effect
// and https://www.chessprogramming.org/Quiescence_Search
template<NodeType nodeType>
Value Search::Worker::qsearch(Position& pos, Stack* ss, Value alpha, Value beta) {

    static_assert(nodeType != Root);
    constexpr bool PvNode = nodeType == PV;

    assert(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
    assert(PvNode || (alpha == beta - 1));

    // Check if we have an upcoming move that draws by repetition
    if ((pos.may_repeat() & (alpha < VALUE_DRAW)) && pos.upcoming_repetition(ss->ply))
    {
        alpha = value_draw(nodes);
        if (alpha >= beta)
            return alpha;
    }

    PVMoves pv;

    Move  move, bestMove;
    Value bestValue, value, futilityBase;
    int   moveCount;

    // Step 1. Initialize node
    if (PvNode)
    {
        (ss + 1)->pv = &pv;
        ss->pv->clear();
    }

    bestMove    = Move::none();
    ss->inCheck = pos.checkers();
    moveCount   = 0;

    // Used to send selDepth info to GUI (selDepth counts from 1, ply from 0)
    if (PvNode && selDepth < ss->ply + 1)
        selDepth = ss->ply + 1;

    // Step 2. Check for an immediate draw or maximum ply reached
    if (pos.is_draw(ss->ply) || ss->ply >= MAX_PLY)
        return (ss->ply >= MAX_PLY && !ss->inCheck) ? evaluate(pos) : VALUE_DRAW;

    assert(0 <= ss->ply && ss->ply < MAX_PLY);

    // Step 3. Transposition table lookup
    const Key posKey               = pos.key();
    auto [ttHit, ttData, ttWriter] = tt.probe(posKey);

    assert(ttHit || (ttData.move == Move::none() && ttData.value == VALUE_NONE));

    ss->ttHit    = ttHit;
    ttData.value = value_from_tt(ttData.value, ss->ply, pos.rule50_count());

    // At non-PV nodes we check for an early TT cutoff
    if (!PvNode && ttData.depth >= DEPTH_QS && is_valid(ttData.value)
        && (ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER)))
        return ttData.value;

    // Step 4. Static evaluation of the position
    Value unadjustedStaticEval = VALUE_NONE;
    if (ss->inCheck)
        bestValue = futilityBase = -VALUE_INFINITE;
    else
    {
        const auto correctionValue = correction_value(*this, pos, ss);

        // Never assume anything about values stored in TT
        unadjustedStaticEval = is_valid(ttData.eval) ? ttData.eval : evaluate(pos);
        ss->staticEval       = to_corrected_static_eval(unadjustedStaticEval, correctionValue);

        // ttValue can be used as a better position evaluation
        bestValue = supports_eval_adjustment(ttData, ss->staticEval) && !is_decisive(ttData.value)
                    ? ttData.value
                    : ss->staticEval;

        // Stand pat. Return immediately if static value is at least beta
        if (bestValue >= beta)
        {
            assert(!is_decisive(bestValue));
            bestValue = divide<1024>(478 * bestValue + 546 * beta);

            if (!ss->ttHit)
                ttWriter.write(posKey, VALUE_NONE, false, BOUND_NONE, DEPTH_UNSEARCHED,
                               Move::none(), unadjustedStaticEval, tt.generation());
            return bestValue;
        }

        if (bestValue > alpha)
            alpha = bestValue;

        futilityBase = ss->staticEval + 316;
    }

    Square prevSq = (ss - 1)->currentMove.is_ok() ? (ss - 1)->currentMove.to_sq() : SQ_NONE;

    // Initialize a MovePicker object for the current position, and prepare
    // to search the moves. We presently use two stages of move generator in
    // quiescence search: captures, or evasions only when in check.
    MovePicker mp(pos, ttData.move, DEPTH_QS, &mainHistory, &lowPlyHistory, &captureHistory,
                  moveHistories, ss);

    // Step 5. Loop through all legal moves until no moves remain
    // or a beta cutoff occurs.
    while ((move = mp.next_move()) != Move::none())
    {
        assert(move.is_ok());

        const bool givesCheck = pos.gives_check(move);
        const bool capture    = pos.capture_stage(move);

        moveCount++;

        // Step 6. Pruning
        if (bestValue != -VALUE_INFINITE && !is_loss(bestValue))
        {
            // Futility pruning and moveCount pruning
            if (!givesCheck && move.to_sq() != prevSq && futilityBase != -VALUE_INFINITE
                && !is_loss(futilityBase))
            {
                if (moveCount > 2)
                    continue;

                Value futilityValue = futilityBase + PieceValue[pos.piece_on(move.to_sq())];

                // If static eval + value of piece we are going to capture is
                // much lower than alpha, we can prune this move.
                if (futilityValue <= alpha)
                {
                    bestValue = std::max(bestValue, futilityValue);
                    continue;
                }

                // If static exchange evaluation is low enough, we can prune
                if (!pos.see_ge(move, alpha - futilityBase))
                {
                    bestValue = std::max(bestValue, std::min(alpha, futilityBase));
                    continue;
                }
            }

            // Skip non-captures
            if (!capture)
                continue;

            prefetch_entry(pos, move);

            // Do not search moves with bad enough SEE values
            if (!pos.see_ge(move, -74))
                continue;
        }

        else
            prefetch_entry(pos, move);

        // Step 7. Make and search the move
        do_move(pos, move, givesCheck, capture, *ss);

        value = -qsearch<nodeType>(pos, ss + 1, -beta, -alpha);
        undo_move(pos, move);

        assert(value > -VALUE_INFINITE && value < VALUE_INFINITE);

        // Step 8. Check for a new best move
        if (value > bestValue)
        {
            bestValue = value;

            if (value > alpha)
            {
                bestMove = move;

                // Update PV even in fail-high case
                if (PvNode)
                    ss->pv->update(move, (ss + 1)->pv);

                if (value < beta)  // Update alpha here!
                    alpha = value;
                else
                    break;  // Fail high
            }
        }
    }

    // Step 9. Check for mate and stalemate
    // All legal moves have been searched. A special case: if we are
    // in check and no legal moves were found, it is checkmate.
    if (!moveCount)
    {
        if (ss->inCheck)  // Checkmate!
        {
            assert(!MoveList<ALL>(pos).size());
            return mated_in(ss->ply);  // Plies to mate from the root
        }

        // Only check for stalemate under specific conditions
        Color us = pos.side_to_move();
        if (!(pawn_single_push_bb(us, pos.pieces(us, PAWN)) & ~pos.pieces())
            && !pos.non_pawn_material(us) && type_of(pos.captured_piece()) >= KNIGHT
            && !MoveList<ALL>(pos).size())
            bestValue = VALUE_DRAW;
    }

    if (!is_decisive(bestValue) && bestValue > beta)
        bestValue = divide<1024>(482 * bestValue + 542 * beta);

    // Step 10. Save gathered info in transposition table. The static evaluation
    // is saved as it was before adjustment by correction history.
    ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), ttData.is_pv,
                   bestValue >= beta ? BOUND_LOWER : BOUND_UPPER, DEPTH_QS, bestMove,
                   unadjustedStaticEval, tt.generation());

    // The search is now complete
    assert(-VALUE_INFINITE < bestValue && bestValue < VALUE_INFINITE);
    return bestValue;
}

int Search::Worker::reduction(bool i, Depth d, int mn) const {
    const unsigned reductionScale = reductions[d] * reductions[mn];
    return reductionScale + !i * reductionScale * 193 / 512 + 961;
}

// elapsed() returns the time elapsed since the search started. If the
// 'nodestime' option is enabled, it will return the count of nodes searched
// instead. This function is called to check whether the search should be
// stopped based on predefined thresholds like time limits or nodes searched.
TimePoint Search::Worker::elapsed() const {
    return main_manager()->tm.elapsed([this]() { return threads.nodes_searched(); });
}


// Evaluate the current position of the game tree, from the point of view of
// the side to move.
Value Search::Worker::evaluate(const Position& pos) {
    if (const int net = threads.currentNet.load(std::memory_order_relaxed); net != currentNet)
        change_network(net);

    return Eval::evaluate(*localNetwork, pos, accumulatorStack, refreshTables[currentNet]);
}

namespace {

// Adjusts a mate or TB score from "plies to mate from the root" to
// "plies to mate from the current position". Standard scores are unchanged.
// The function is called before storing a value in the transposition table.
Value value_to_tt(Value v, int ply) { return is_win(v) ? v + ply : is_loss(v) ? v - ply : v; }


// Inverse of value_to_tt(): it adjusts a mate or TB score from the transposition
// table (which refers to the plies to mate/be mated from current position) to
// "plies to mate/be mated (TB win/loss) from the root". However, to avoid
// potentially false mate or TB scores related to the 50 moves rule and the
// graph history interaction, we return the highest non-TB score instead.
Value value_from_tt(Value v, int ply, int r50c) {

    if (!is_valid(v))
        return VALUE_NONE;

    // Handle TB win or better
    if (is_win(v))
    {
        // Downgrade a potentially false mate score
        if (is_mate(v) && VALUE_MATE - v > 100 - r50c)
            return VALUE_TB_WIN_IN_MAX_PLY - 1;

        // Downgrade a potentially false TB score
        if (VALUE_TB - v > 100 - r50c)
            return VALUE_TB_WIN_IN_MAX_PLY - 1;

        return v - ply;
    }

    // Handle TB loss or worse
    if (is_loss(v))
    {
        // Downgrade a potentially false mate score
        if (is_mated(v) && VALUE_MATE + v > 100 - r50c)
            return VALUE_TB_LOSS_IN_MAX_PLY + 1;

        // Downgrade a potentially false TB score
        if (VALUE_TB + v > 100 - r50c)
            return VALUE_TB_LOSS_IN_MAX_PLY + 1;

        return v + ply;
    }

    return v;
}


// Updates stats at the end of search() when a bestMove is found
void update_all_stats(const Position& pos,
                      Stack*          ss,
                      Search::Worker& workerThread,
                      Move            bestMove,
                      Square          prevSq,
                      SearchedList&   quietsSearched,
                      SearchedList&   capturesSearched,
                      Depth           depth,
                      Move            ttMove) {

    CapturePieceToHistory& captureHistory = workerThread.captureHistory;

    int bonus = std::min(133 * depth - 85, 1379)
              + std::max(378 * (bestMove == ttMove) + divide<1024>(38 * (ss - 1)->statScore), 0);
    int malus = std::min(968 * depth - 235, 2244);

    // A best move that came from the back of the order teaches more
    bonus += 600 * ss->bestFromTheBack;

    // Important: don't remove the cast to a 64-bit number else the multiplication
    // can overflow on 32-bit platforms which would change the bench signature
    bonus += int(bonus * u64(quietsSearched.size() + capturesSearched.size()) / 256);

    if (!pos.capture_stage(bestMove))
    {
        update_quiet_histories(pos, ss, workerThread, bestMove, divide<1024>(bonus * 903));

        // Decrease stats for all non-best quiet moves
        int actualMalus = divide<1024>(malus * 1168);
        for (Move move : quietsSearched)
        {
            actualMalus = divide<1024>(actualMalus * 922);
            update_quiet_histories(pos, ss, workerThread, move, -actualMalus);
        }
    }
    else
    {
        // Increase stats for the best move in case it was a capture move
        capture_entry(captureHistory, pos, bestMove, pos.threats_by(ALL_PIECES))
          << divide<1024>(bonus * 1423);
    }

    // Extra penalty for a quiet early move that was not a TT move in
    // previous ply when it gets refuted.
    if ((ss - 1)->moveCount == 1 + (ss - 1)->ttHit && !pos.captured_piece())
        update_continuation_histories(ss - 1, pos.piece_on(prevSq), prevSq,
                                      divide<1024>(-malus * 704));

    // Decrease stats for all non-best capture moves
    for (const Move move : capturesSearched)
        capture_entry(captureHistory, pos, move, pos.threats_by(ALL_PIECES))
          << divide<1024>(-malus * 1380);
}


#ifdef USE_AVX2

// A division by D of a product of two numbers up to D is a multiplication and a shift
constexpr int LaneShift = 44;

template<typename Entry>
constexpr int lane_reciprocal() {
    constexpr u64 D = Entry::Limit, R = ((u64(1) << LaneShift) + D - 1) / D;

    static_assert(R <= std::numeric_limits<u32>::max(), "The limit is too small");
    static_assert((R * D - (u64(1) << LaneShift)) * D * D < (u64(1) << LaneShift),
                  "The quotient would not always be exact");
    return int(u32(R));
}

// StatsEntry::operator<<() for five entries of the continuation histories (lanes 0 to 4) and one
// of the pawn history (lane 5) at once. The bonus of the former comes in three factors, and the
// last one depends on how many of the entries up to this one are positive.
sf_always_inline void update_lanes(const std::array<ContinuationEntry*, 5>& entries,
                                   PawnHistoryEntry&                        pawnEntry,
                                   int                                      bonus,
                                   int                                      pawnBonus,
                                   __m256i                                  weights,
                                   __m128i                                  multipliers,
                                   __m256i                                  constant) {
    __m128i values16 = _mm_cvtsi32_si128(u16(i16(*entries[0])));
    values16         = _mm_insert_epi16(values16, i16(*entries[1]), 1);
    values16         = _mm_insert_epi16(values16, i16(*entries[2]), 2);
    values16         = _mm_insert_epi16(values16, i16(*entries[3]), 3);
    values16         = _mm_insert_epi16(values16, i16(*entries[4]), 4);
    values16         = _mm_insert_epi16(values16, i16(pawnEntry), 5);

    // Count from lane to lane, each positive entry is -1. The low byte of a lane becomes the index
    // of its multiplier, 5 for none, and the high byte asks for a zero.
    __m128i index = _mm_cmpgt_epi16(values16, _mm_setzero_si128());
    index         = _mm_add_epi16(index, _mm_slli_si128(index, 2));
    index         = _mm_add_epi16(index, _mm_slli_si128(index, 4));
    index         = _mm_add_epi16(index, _mm_slli_si128(index, 8));
    index         = _mm_add_epi16(index, _mm_set1_epi16(-256 + 5));

    // The products, divided by 65536 and rounded towards zero
    const __m256i factors =
      _mm256_madd_epi16(_mm256_cvtepu16_epi32(_mm_shuffle_epi8(multipliers, index)), weights);

    __m256i change = _mm256_mullo_epi32(_mm256_set1_epi32(bonus), factors);
    change         = _mm256_add_epi32(change, _mm256_srli_epi32(_mm256_srai_epi32(change, 31), 16));
    change         = _mm256_add_epi32(_mm256_srai_epi32(change, 16), constant);
    change         = _mm256_blend_epi32(change, _mm256_set1_epi32(pawnBonus), 1 << 5);

    constexpr int C = ContinuationEntry::Limit, P = PawnHistoryEntry::Limit;
    change = _mm256_min_epi32(change, _mm256_setr_epi32(C, C, C, C, C, P, 0, 0));
    change = _mm256_max_epi32(change, _mm256_setr_epi32(-C, -C, -C, -C, -C, -P, 0, 0));

    constexpr int RC = lane_reciprocal<ContinuationEntry>(),
                  RP = lane_reciprocal<PawnHistoryEntry>();

    const __m256i values  = _mm256_cvtepi16_epi32(values16);
    const __m256i product = _mm256_madd_epi16(_mm256_abs_epi32(values), _mm256_abs_epi32(change));
    const __m256i even    = _mm256_mul_epu32(product, _mm256_set1_epi32(RC));
    const __m256i odd     = _mm256_mul_epu32(_mm256_srli_epi64(product, 32),
                                             _mm256_setr_epi32(RC, 0, RC, 0, RP, 0, 0, 0));
    const __m256i decay   = _mm256_blend_epi32(_mm256_srli_epi64(even, LaneShift),
                                               _mm256_srli_epi64(odd, LaneShift - 32), 0b10101010);
    const __m256i result =
      _mm256_sub_epi32(_mm256_add_epi32(values, change), _mm256_sign_epi32(decay, values));
    const __m128i result16 =
      _mm_packs_epi32(_mm256_castsi256_si128(result), _mm256_extracti128_si256(result, 1));

    *entries[0] = i16(_mm_extract_epi16(result16, 0));
    *entries[1] = i16(_mm_extract_epi16(result16, 1));
    *entries[2] = i16(_mm_extract_epi16(result16, 2));
    *entries[3] = i16(_mm_extract_epi16(result16, 3));
    *entries[4] = i16(_mm_extract_epi16(result16, 4));
    pawnEntry   = i16(_mm_extract_epi16(result16, 5));
}

#endif

// Updates the continuation histories for the move pairs formed by
// the current move and the moves played in previous plies.
// An entry of the pawn history learns along with them, if there is one.
void update_continuation_histories(
  Stack* ss, Piece pc, Square to, int bonus, PawnHistoryEntry* pawnEntry, int pawnBonus) {
    static constexpr std::array<ConthistBonus, 5> conthist_bonuses = {
      {{1, 511}, {2, 345}, {3, 151}, {4, 257}, {6, 203}}};

    // Multipliers for positive history consistency
    static constexpr int CMHCMultipliers[] = {95, 98, 113, 108, 123, 119};
    int                  positiveCount     = 0;

#ifdef USE_AVX2
    PieceToHistory* const t1 = (ss - 1)->continuationHistory;
    PieceToHistory* const t2 = (ss - 2)->continuationHistory;
    PieceToHistory* const t3 = (ss - 3)->continuationHistory;
    PieceToHistory* const t4 = (ss - 4)->continuationHistory;
    PieceToHistory* const t6 = (ss - 6)->continuationHistory;

    // All entries at once, but not if the same kind of piece went to the same square twice: then
    // the second update of the table has to see the first
    if (!ss->inCheck && t1 != t3 && t2 != t4 && t2 != t6 && t4 != t6)
    {
        // Plies without a move have the table of the plies before the root. It does not learn.
        const PieceToHistory* const none = (ss - ss->ply - 1)->continuationHistory;

        PawnHistoryEntry  unusedPawn;
        ContinuationEntry unused;
        unusedPawn = 0;
        unused     = 0;

        const auto entry = [&](PieceToHistory* table) {
            return table == none ? &unused : &(*table)[pc][to];
        };

        assert((ss - 1)->currentMove.is_ok() == (t1 != none));
        assert((ss - 2)->currentMove.is_ok() == (t2 != none));
        assert((ss - 3)->currentMove.is_ok() == (t3 != none));
        assert((ss - 4)->currentMove.is_ok() == (t4 != none));
        assert((ss - 6)->currentMove.is_ok() == (t6 != none));
        assert(t1 == none || (t1 != t2 && t1 != t4 && t1 != t6));
        assert(t3 == none || (t3 != t2 && t3 != t4 && t3 != t6));

        constexpr auto W = conthist_bonuses;

        return update_lanes({entry(t1), entry(t2), entry(t3), entry(t4), entry(t6)},
                            pawnEntry ? *pawnEntry : unusedPawn, bonus, pawnBonus,
                            _mm256_setr_epi32(W[0].weight, W[1].weight, W[2].weight, W[3].weight,
                                              W[4].weight, 0, 0, 0),
                            _mm_setr_epi8(char(CMHCMultipliers[5]), char(CMHCMultipliers[4]),
                                          char(CMHCMultipliers[3]), char(CMHCMultipliers[2]),
                                          char(CMHCMultipliers[1]), char(CMHCMultipliers[0]), 0, 0,
                                          0, 0, 0, 0, 0, 0, 0, 0),
                            _mm256_setr_epi32(73, 0, 0, 0, 0, 0, 0, 0));
    }
#endif

    // One after the other. All threads write to the entries, so that they are often in the cache
    // of another core: ask for all of them before the first is worked on, then the waits overlap.
    for (const auto [i, w] : conthist_bonuses)
        if (!ss->inCheck || i <= 2)
            prefetch(&(*(ss - i)->continuationHistory)[pc][to]);

    for (const auto [i, weight] : conthist_bonuses)
    {
        // Only update the first 2 continuation histories if we are in check
        if (ss->inCheck && i > 2)
            break;

        if ((ss - i)->currentMove.is_ok())
        {
            auto& historyEntry = (*(ss - i)->continuationHistory)[pc][to];
            positiveCount += historyEntry > 0;

            int multiplier = CMHCMultipliers[positiveCount];
            historyEntry << divide<65536>(bonus * weight * multiplier) + 73 * (i < 2);
        }
    }

    if (pawnEntry)
        *pawnEntry << pawnBonus;
}

// Updates move sorting heuristics

void update_quiet_histories(
  const Position& pos, Stack* ss, Search::Worker& workerThread, Move move, int bonus) {

    const Color  us        = pos.side_to_move();
    const Piece  pc        = pos.moved_piece(move);
    const Square to        = move.to_sq();
    auto&        pawnEntry = workerThread.moveHistories->pawn_entry(pos)[pc][to];

    prefetch(&pawnEntry);  // Belongs to all threads, too

    workerThread.mainHistory[us][move.raw()] << bonus;  // Untuned to prevent duplicate effort

    if (ss->ply < LOW_PLY_HISTORY_SIZE)
        workerThread.lowPlyHistory[ss->ply][move.raw()] << divide<1024>(bonus * 734);

    update_continuation_histories(ss, pc, to, divide<1024>(bonus * 795), &pawnEntry,
                                  divide<1024>(bonus * (bonus > -5 ? 1056 : 423)));
}
}

// When playing with strength handicap, choose the best move among a set of
// RootMoves using a statistical rule dependent on 'level'.
// Idea by Heinz van Saanen.
Move Skill::pick_best(const RootMoves& rootMoves, usize multiPV) {
    static PRNG rng(now());  // PRNG sequence should be non-deterministic

    // With tablebases at the root, rootMoves are ordered by tbRank rather
    // than by score, so compute the score range explicitly to keep 'delta'
    // non-negative.
    Value topScore = rootMoves[0].score;
    Value minScore = rootMoves[0].score;
    for (usize i = 1; i < multiPV; ++i)
    {
        topScore = std::max(topScore, rootMoves[i].score);
        minScore = std::min(minScore, rootMoves[i].score);
    }
    int    delta    = std::min(topScore - minScore, int(PawnValue));
    int    maxScore = -VALUE_INFINITE;
    double weakness = 120 - 2 * level;

    // Choose best move. For each move score we add two terms dependent on
    // weakness. One is deterministic and bigger for weaker levels, and one
    // is random. Then we choose the move with the resulting highest score.
    for (usize i = 0; i < multiPV; ++i)
    {
        // This is our magic formula
        int push = int(weakness * int(topScore - rootMoves[i].score)
                       + delta * (rng.rand<unsigned>() % int(weakness)))
                 / 128;

        if (rootMoves[i].score + push >= maxScore)
        {
            maxScore = rootMoves[i].score + push;
            best     = rootMoves[i].pv[0];
        }
    }

    return best;
}

// Function to detect when we are out of available time and stop the search,
// and to print debug info.
void SearchManager::check_time(Search::Worker& worker) {

    if (--callsCnt > 0)
        return;

    // When using nodes, ensure checking rate is not lower than 0.1% of nodes
    callsCnt = worker.limits.nodes ? int(std::min(worker.limits.nodes / 1024, u64(512))) : 512;

    static TimePoint lastInfoTime = now();

    TimePoint elapsed = tm.elapsed([&worker]() { return worker.threads.nodes_searched(); });
    TimePoint tick    = worker.limits.startTime + elapsed;

    if (Eval::uses_other_nets(worker.threads.size()))
        if (const int net = Eval::net_at(worker.nodes); net != worker.threads.currentNet)
            worker.threads.currentNet = net;

    if (tick - lastInfoTime >= 1000)
    {
        lastInfoTime = tick;
        dbg_print();
    }

    // We should not stop pondering until told so by the GUI
    if (ponder)
        return;

    if ((worker.limits.use_time_management() && (elapsed > tm.maximum() || stopOnPonderhit))
        || (worker.limits.movetime && elapsed >= worker.limits.movetime)
        || (worker.limits.nodes && worker.threads.nodes_searched() >= worker.limits.nodes))
        worker.threads.stop = true;
}

void SearchManager::clear() {
    // These two affect the time taken on the first move of a game:
    bestPreviousAverageScore = VALUE_INFINITE;
    previousTimeReduction    = 0.85;

    iterValue.fill(VALUE_ZERO);
    originalTimeAdjust = -1;
    tm.clear();
}

// Used to correct and extend PVs for moves that have a TB (but not a mate) score.
// Keeps the search based PV for as long as it is verified to maintain the game
// outcome, truncates afterwards. Finally, extends to mate the PV, providing a
// possible continuation (but not a proven mating line).
void syzygy_extend_pv(const OptionsMap&         options,
                      const Search::LimitsType& limits,
                      Position&                 root,
                      RootMove&                 rootMove,
                      Value&                    v,
                      const usize               multiPV) {

    auto t_start      = std::chrono::steady_clock::now();
    int  moveOverhead = int(options["Move Overhead"]);
    bool rule50       = bool(options["Syzygy50MoveRule"]);

    // Do not use more than moveOverhead / 2 ms, if time management is active.
    // Under 'nodestime' the pos.do_move() calls come for free.
    auto time_abort = [&t_start, &moveOverhead, &limits, &multiPV]() -> bool {
        auto t_end = std::chrono::steady_clock::now();
        return !limits.npmsec && limits.use_time_management()
            && 2 * multiPV * std::chrono::duration<double, std::milli>(t_end - t_start).count()
                 >= moveOverhead;
    };

    if (time_abort())
        return;

    // Walk the PV on a copy that is never undone: the PV may exceed the
    // MAX_HIST states a Position keeps.
    std::unique_ptr<Position> walker = std::make_unique<Position>();
    Position&                 pos    = *walker;
    pos.set(root.fen(), root.is_chess960());
    pos.copy_state_infos(root);

    // Step 0, do the rootMove, no correction allowed, as needed for MultiPV in TB
    pos.do_move(rootMove.pv[0]);
    int ply = 1;

    // Step 1, walk the PV to the last position in TB with correct decisive score
    while (usize(ply) < rootMove.pv.size())
    {
        Move& pvMove = rootMove.pv[ply];

        RootMoves legalMoves;
        for (const auto& m : MoveList<ALL>(pos))
            legalMoves.emplace_back(m);

        TB::Config config = TB::rank_root_moves(options, pos, legalMoves, false, time_abort);
        RootMove&  rm     = *std::find(legalMoves.begin(), legalMoves.end(), pvMove);

        if (legalMoves[0].tbRank != rm.tbRank)
            break;

        ply++;

        pos.do_move(pvMove);

        // Do not allow for repetitions or drawing moves along the PV in TB regime
        if (config.rootInTB && ((rule50 && pos.is_draw(ply)) || pos.is_repetition(ply)))
        {
            pos.undo_move(pvMove);
            ply--;
            break;
        }

        // Full PV shown will thus be validated and end in TB. If we cannot
        // validate the full PV in time, we do not show it.
        if (config.rootInTB && time_abort())
            break;
    }

    // Resize the PV to the correct part
    rootMove.pv.resize(ply);

    // Step 2, now extend the PV to mate, as if the user explored syzygy-tables.info
    // using top ranked moves (minimal DTZ), which gives optimal mates only for simple
    // endgames e.g. KRvK.
    while (!(rule50 && pos.is_draw(0)))
    {
        if (time_abort())
            break;

        RootMoves legalMoves;
        for (const auto& m : MoveList<ALL>(pos))
        {
            auto& rm = legalMoves.emplace_back(m);
            pos.do_move(m);
            // Give a score of each move to break DTZ ties restricting opponent
            // mobility, but not giving the opponent a capture.
            for (const auto& mOpp : MoveList<ALL>(pos))
                rm.tbRank -= pos.capture(mOpp) ? 100 : 1;
            pos.undo_move(m);
        }

        // Mate found, or a stalemate: the search can get there with drawing moves only,
        // when a repetition takes the winning move from the other side
        if (legalMoves.empty())
        {
            if (!pos.checkers())
                v = VALUE_DRAW;
            break;
        }

        // Sort moves according to their above assigned rank.
        // This will break ties for moves with equal DTZ in rank_root_moves.
        std::stable_sort(
          legalMoves.begin(), legalMoves.end(),
          [](const Search::RootMove& a, const Search::RootMove& b) { return a.tbRank > b.tbRank; });

        // The winning side tries to minimize DTZ, the losing side maximizes it
        TB::Config config = TB::rank_root_moves(options, pos, legalMoves, true, time_abort);

        if (!config.rootInTB)
            break;

        // If the best move only draws, so does the PV. Without DTZ we do not follow
        // it, and without the 50-move rule nothing would end it, so we stop here
        if (legalMoves[0].tbScore == VALUE_DRAW && (!config.dtzRanked || !rule50))
        {
            v = VALUE_DRAW;
            break;
        }

        // If DTZ is not available we might not find a mate, so we bail out
        if (!config.dtzRanked)
            break;

        ply++;

        Move& pvMove = legalMoves[0].pv[0];
        rootMove.pv.push_back(pvMove);
        pos.do_move(pvMove);
    }

    // Finding a draw in this function is an exceptional case, that cannot happen
    // during engine game play, since we have a winning score, and play correctly
    // with TB support. However, it can be that a position is draw due to the 50 move
    // rule if it has been reached on the board with a non-optimal 50 move counter
    // (e.g. 8/8/6k1/3B4/3K4/4N3/8/8 w - - 54 106 ) which TB with dtz counter rounding
    // cannot always correctly rank. See also
    // https://github.com/official-stockfish/Stockfish/issues/5175#issuecomment-2058893495
    // We adjust the score to match the found PV. Note that a TB loss score can be
    // displayed if the engine did not find a drawing move yet, but eventually search
    // will figure it out (e.g. 1kq5/q2r4/5K2/8/8/8/8/7Q w - - 96 1 )
    if (rule50 ? pos.is_draw(0) : pos.is_repetition(0))
        v = VALUE_DRAW;

    // Inform if we couldn't get a full extension in time
    if (time_abort())
        sync_cout
          << "info string Syzygy based PV extension requires more time, increase Move Overhead as needed."
          << sync_endl;
}

void SearchManager::output_pv(Search::Worker&           worker,
                              const ThreadPool&         threads,
                              const TranspositionTable& tt,
                              Depth                     depth) {

    const auto nodes     = threads.nodes_searched();
    auto&      rootMoves = worker.rootMoves;
    auto&      pos       = worker.rootPos;
    usize      multiPV   = std::min(usize(worker.options["MultiPV"]), rootMoves.size());
    u64        tbHits    = threads.tb_hits() + (worker.tbConfig.rootInTB ? rootMoves.size() : 0);

    for (usize i = 0; i < multiPV; ++i)
    {
        bool usePreviousScore = rootMoves[i].score == -VALUE_INFINITE;

        if (depth == 1 && usePreviousScore && i > 0)
            continue;

        Depth d = usePreviousScore ? std::max(1, depth - 1) : depth;
        Value v = usePreviousScore ? rootMoves[i].previousScore : rootMoves[i].uciScore;

        if (v == -VALUE_INFINITE)
            v = VALUE_ZERO;

        bool isTBScore = worker.tbConfig.rootInTB && !is_mate_or_mated(v);
        v              = isTBScore ? rootMoves[i].tbScore : v;

        // Potentially correct and extend the PV, and in exceptional cases v.
        // Previous PVs have already been extended. Inexact flags indicate an unreliable PV.
        if (is_decisive(v) && !is_mate_or_mated(v) && !usePreviousScore
            && (!rootMoves[i].is_inexact() || isTBScore))
            syzygy_extend_pv(worker.options, worker.limits, pos, rootMoves[i], v, multiPV);

        std::string pv;
        for (Move m : usePreviousScore ? rootMoves[i].previousPV : rootMoves[i].pv)
            pv += UCIEngine::move(m, pos.is_chess960()) + " ";

        // Remove last whitespace
        if (!pv.empty())
            pv.pop_back();

        auto wdl = worker.options["UCI_ShowWDL"] ? UCIEngine::wdl(v, pos) : "";

        // Scores cannot be both exact and inexact
        assert(!(rootMoves[i].inexactLower && rootMoves[i].inexactUpper));
        auto bound = rootMoves[i].inexactLower ? "lowerbound"
                   : rootMoves[i].inexactUpper ? "upperbound"
                                               : "";

        InfoFull info;

        info.depth    = d;
        info.selDepth = rootMoves[i].selDepth;
        info.multiPV  = i + 1;
        info.score    = {v, pos};
        info.wdl      = wdl;

        // TB and previous scores are exact, even though their flags may say otherwise
        if (!(isTBScore || usePreviousScore))
            info.bound = bound;

        TimePoint time = std::max(TimePoint(1), tm.elapsed_time());
        info.timeMs    = time;
        info.nodes     = nodes;
        info.nps       = nodes * 1000 / time;
        info.tbHits    = tbHits;
        info.pv        = pv;
        info.hashfull  = tt.hashfull();

        updates.onUpdateFull(info);
    }
}

void RootMove::update_pv(
  Value value, Value alpha, Value beta, int selectiveDepth, const PVMoves& childPv) {
    score        = value;
    uciScore     = std::clamp(value, alpha, beta);
    inexactLower = value >= beta;
    inexactUpper = value <= alpha;
    selDepth     = selectiveDepth;

    pv.resize(1);
    pv.insert(pv.end(), childPv.begin(), childPv.end());
}

void RootMove::update_statistics(Value value, u64 nodesSearched) {

    const u64 previousEffort = std::max(u64(1), effort);
    effort += nodesSearched;

    // Exponential moving average parameters for root move
    constexpr u64 Scale          = 32;
    constexpr u64 ChiNumerator   = 3;
    constexpr u64 ChiDenominator = 2;   // Chi = 3/2 = 1.5
    constexpr u64 MinWeight      = 12;  // 37.5% minimum weight
    constexpr u64 MaxWeight      = 24;  // 75% maximum weight

    u64 w     = std::clamp((Scale * nodesSearched * ChiDenominator)
                             / (nodesSearched * ChiDenominator + ChiNumerator * previousEffort),
                           MinWeight, MaxWeight);
    u64 w_mss = std::min(w, u64(16));
    i64 v2    = i64(value) * std::abs(value);

    if (averageScore == -VALUE_INFINITE)
        averageScore = value;
    else
        averageScore = Value((value * w + averageScore * (Scale - w)) / Scale);

    if (meanSquaredScore == -VALUE_INFINITE * VALUE_INFINITE)
        meanSquaredScore = value * std::abs(value);
    else
        meanSquaredScore =
          Value((v2 * w_mss + int64_t(meanSquaredScore) * (Scale - w_mss)) / Scale);
}


// Called in case we have no ponder move before exiting the search,
// for instance, in case we stop the search during a fail high at root.
// We try hard to have a ponder move to return to the GUI, otherwise
// in case of 'ponder on' we have nothing to think about.
bool RootMove::extract_ponder_from_tt(const TranspositionTable& tt, Position& pos) {

    assert(pv.size() == 1 && pv[0] != Move::none());

    pos.do_move(pv[0]);

    if (!pos.is_draw(1))
    {
        auto [ttHit, ttData, ttWriter] = tt.probe(pos.key());
        if (ttData.move && pos.legal(ttData.move))
            pv.push_back(ttData.move);
    }

    pos.undo_move(pv[0]);
    return pv.size() > 1;
}


}  // namespace Stockfish
