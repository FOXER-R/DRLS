// Local search for DRDP: constraint weighting + configuration checking + BMS-sampled
// decrease moves, in the {0,2,3} search space, after the reductions of reduce.hpp.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "drdf.hpp"
#include "graph.hpp"

namespace drdp {

struct LsOptions {
    double time_limit = 10.0;  // seconds of search after the initial solution
    int64_t max_steps = -1;    // stop after this many iterations (-1: no limit); for tests
    // bms_samples and bms_frac are the irace configuration (tuning/irace_main_log.txt, elite 216),
    // tuned on the training graphs only; it does not differ significantly from the hand-set
    // 100 / 0.5 on the test sets (2026-11-27).
    int bms_samples = 90;      // at most this many candidates sampled for a decrease move
    double bms_frac = 0.6778;  // ... and at most ceil(bms_frac * |movable|) of them (>= 1 disables)
    bool use_cc = true;        // configuration checking on increase moves
    bool use_weights = true;   // constraint weighting (otherwise all weights stay 1)
    double damage_slack = -1;  // >= 0: weighted decrease choice restricted to sampled decreases whose
                               // unweighted loss per weight dropped is within this of the minimum
    bool bump_targets_only = false;  // weight +1 only for this iteration's repair targets still
                                     // uncovered (default: every uncovered vertex)
    double forget_avg = 0;     // > 0: when the mean weight exceeds this, w := max(1, floor(rho * w))
    double forget_rho = 0.3;   //      (weight forgetting as in NuMVC)
    int repair_tries = 1;      // uncovered vertices tried before a repair round gives up
    int repair_pick = 1;       // repair target: heaviest of this many random uncovered vertices
    bool decrease_unweighted = false;  // decreases always scored by unweighted loss (repairs stay weighted)
    int decrease_unweighted_min_n = 100000;  // ... and also on graphs with at least this many vertices
                               // (0: never). On huge graphs weighted decrease scores pick ever more
                               // damaging decreases and the search drifts (handoff, 2026-11-27).
    double unweighted_first = 0;  // > 0: share of time_limit run with unweighted decreases before
                                  // switching (once) to weighted ones from the best, weights := 1
    int64_t switch_after = 0;  // > 0: after this many iterations without a new best, flip between
                               // weighted and unweighted decreases (restart from best, weights := 1)
    int drift_threshold = -1;  // >= 0: decreases scored without weights while more than this
                               // many vertices are uncovered (drift control); -1: never
    int repair_slack = 0;      // repairs may raise the weight up to best + slack - 1
    int reload_uncovered = 0;  // > 0: when more vertices than this are uncovered, go back to the
                               // best solution (weights are kept); stops drift on huge graphs
    bool use_reductions = true;  // rule R2: a vertex with >= 2 leaves is fixed to 3, its leaves to 0
    bool use_twins = true;       // rule R3: closed twins other than the class representative -> 0
    bool use_dominance = true;   // rule R4: N[u] a proper subset of some N[v] -> f(u) != 3
    int max_check_degree = 1000; // R3/R4 are not tested on vertices of larger degree
    bool use_absorb = true;      // absorb moves (reduce.hpp) whenever the labeling is a DRDF
    bool binary_score = false;   // ablation: score covered/uncovered (0/1) instead of the
                                 // deficiency 0/1/2 (a 0-vertex with one 2-neighbour is half covered)
    bool track_redundant = true; // keep the set of lossless decreases exact and prefer them
    bool add_first = false;      // infeasible step: one repair move without the weight budget,
                                 // then decrease moves until the weight is below the best again
                                 // (default: one decrease, then repairs within the budget)
    bool verify = false;       // recompute the incremental state from scratch every step (slow)
    int64_t debug_every = 0;   // > 0: print search statistics to stderr every this many iterations
    uint64_t seed = 1;
};

struct LsResult {
    Labeling best;
    int64_t best_weight = 0;
    int64_t initial_weight = 0;
    double time_to_best = 0;  // seconds since the search started (construction included)
    double total_time = 0;
    int64_t steps = 0;
    int fixed_vertices = 0;  // isolated vertices plus those fixed by rules R2 and R3
    int r2_fixed = 0, twin_zero = 0, no_three = 0;  // per rule (see reduce.hpp)
    double reduce_time = 0;  // seconds spent computing the reductions
    int64_t absorb_moves = 0, absorb_gain = 0;  // improving absorb moves applied, weight saved
    int64_t forget_events = 0;                  // times the weights were scaled down
    int64_t reloads = 0;                        // returns to the best solution (reload_uncovered)
    int64_t unweighted_decreases = 0;           // decreases scored without weights (drift control)
    int64_t mode_switches = 0;                  // weighted <-> unweighted flips (switch_after)
    std::vector<std::pair<double, int64_t>> trace;  // (time, weight) at each improvement
};

LsResult local_search(const Graph& g, const LsOptions& opt);

}  // namespace drdp
