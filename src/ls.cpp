#include "ls.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <utility>

#include "greedy.hpp"
#include "reduce.hpp"
#include "rng.hpp"

namespace drdp {

namespace {

// Set of vertex ids with O(1) insert, erase, membership and uniform sampling.
class IndexedSet {
public:
    explicit IndexedSet(int n) : pos_(n, -1) {}
    bool contains(int v) const { return pos_[v] >= 0; }
    bool empty() const { return items_.empty(); }
    int size() const { return static_cast<int>(items_.size()); }
    int at(int i) const { return items_[i]; }
    void insert(int v) {
        if (pos_[v] >= 0) return;
        pos_[v] = static_cast<int>(items_.size());
        items_.push_back(v);
    }
    void erase(int v) {
        int p = pos_[v];
        if (p < 0) return;
        int last = items_.back();
        items_[p] = last;
        pos_[last] = p;
        items_.pop_back();
        pos_[v] = -1;
    }

private:
    std::vector<int> items_;
    std::vector<int> pos_;
};

// Deficiency of a vertex with value `value` and c2 / c3 neighbours labelled 2 / 3:
// 0 when its DRDF condition holds, otherwise how many more 2-neighbours it would need
// (2: no help at all; 1: half covered by one 2-neighbour). The search never uses value 1.
inline int raw_deficiency(int value, int c2, int c3) {
    if (value >= 2 || c3 >= 1) return 0;
    return c2 >= 2 ? 0 : 2 - c2;
}

class Search {
public:
    Search(const Graph& g, const LsOptions& opt)
        : g_(g), opt_(opt), rng_(opt.seed), n_(g.n), val_(n_, 0), n2_(n_, 0), n3_(n_, 0),
          def_(n_, 0), w_(n_, 1), conf_(n_, 1), stamp_(n_, -1), inc_iter_(n_, -1),
          fixed_(n_, 0), fl_(n_, 0), blk2_(n_, 0), blkD_(n_, 0), blkR_(n_, 0),
          uncovered_(n_), movable_(n_), redundant_(n_) {}

    LsResult run() {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - t0).count(); };

        // Reductions (reduce.hpp): fixed vertices never move, and no vertex ever exceeds its
        // cap. Initial solution: greedy within the caps, pruning (which only lowers values),
        // then the fixed values. Raising the R2 supports to 3 can only add cover, and every
        // vertex fixed to 0 by R2 or R3 is already 0, since its cap is 0.
        ReduceOptions ro;
        ro.leaves = opt_.use_reductions;
        ro.twins = opt_.use_twins;
        ro.dominance = opt_.use_dominance;
        ro.max_check_degree = opt_.max_check_degree;
        const Reduction red = reduce(g_, ro);
        const double reduce_time = elapsed();
        maxv_ = red.max_value;
        Labeling init = greedy_construct(g_, rng_, &maxv_);
        prune_redundant(g_, init, rng_);
        for (int v = 0; v < n_; ++v)
            if (red.fixed[v] >= 0) {
                fixed_[v] = 1;
                init[v] = red.fixed[v];
            }
        if (opt_.use_absorb) {
            InsideLists L = inside_lists(g_, red, opt_.max_check_degree);
            in_off_ = std::move(L.inside_offset);
            in_list_ = std::move(L.inside_list);
            // Reverse lists: the centres w whose inside list contains u. A centre's absorb
            // gain can only change when w or one of its inside vertices changes value, so
            // apply() marks those centres dirty and absorb_pass() looks at dirty ones only
            // (scanning every centre at each new best made it O(n) per improvement).
            dom_off_.assign(n_ + 1, 0);
            for (int64_t k = 0; k < static_cast<int64_t>(in_list_.size()); ++k) ++dom_off_[in_list_[k] + 1];
            for (int v = 0; v < n_; ++v) dom_off_[v + 1] += dom_off_[v];
            dom_list_.assign(in_list_.size(), 0);
            std::vector<int64_t> fill(dom_off_.begin(), dom_off_.end() - 1);
            for (int w = 0; w < n_; ++w)
                for (int64_t k = in_off_[w]; k < in_off_[w + 1]; ++k) dom_list_[fill[in_list_[k]]++] = w;
            is_centre_.assign(n_, 0);
            dirty_ = IndexedSet(n_);
            for (int w = 0; w < n_; ++w)
                if (in_off_[w + 1] > in_off_[w]) {
                    is_centre_[w] = 1;
                    dirty_.insert(w);
                }
        }
        load(init);
        LsResult res;
        res.fixed_vertices = red.num_fixed();
        res.r2_fixed = red.r2_supports + red.r2_leaves;
        res.twin_zero = red.twin_zero;
        res.no_three = red.no_three;
        res.reduce_time = reduce_time;
        res.initial_weight = weight_;
        if (opt_.use_absorb) absorb_pass(res);
        save_best(res, elapsed());
        if (opt_.unweighted_first > 0) {
            unweighted_mode_ = true;
            phase_two_pending_ = true;
        }

        while (true) {
            if ((iter_ & 63) == 0 && elapsed() >= opt_.time_limit) break;
            if (opt_.max_steps >= 0 && iter_ >= opt_.max_steps) break;
            if (movable_.empty() && uncovered_.empty()) break;  // only fixed vertices: optimal
            ++iter_;
            if (opt_.debug_every > 0 && iter_ % opt_.debug_every == 0) {
                int64_t wsum = 0, wmax = 0;
                for (int v = 0; v < n_; ++v) {
                    wsum += w_[v];
                    wmax = std::max(wmax, w_[v]);
                }
                std::fprintf(stderr, "iter=%lld W=%lld best=%lld uncovered=%d movable=%d wavg=%.2f wmax=%lld",
                             static_cast<long long>(iter_), static_cast<long long>(weight_),
                             static_cast<long long>(res.best_weight), uncovered_.size(), movable_.size(),
                             n_ ? static_cast<double>(wsum) / n_ : 0.0, static_cast<long long>(wmax));
                std::fprintf(stderr, " | repair loops %lld, ended by a failed repair %lld (%.1f%%), redundant=%d",
                             static_cast<long long>(dbg_repair_calls_), static_cast<long long>(dbg_repair_fail_),
                             dbg_repair_calls_ ? 100.0 * dbg_repair_fail_ / dbg_repair_calls_ : 0.0,
                             redundant_.size());
                dbg_repair_calls_ = dbg_repair_fail_ = 0;
                std::fprintf(stderr, " | decreases near a hole %.1f%%, mean unweighted loss %.2f, zero-loss %.1f%%",
                             dbg_decreases_ ? 100.0 * dbg_near_ / dbg_decreases_ : 0.0,
                             dbg_decreases_ ? static_cast<double>(dbg_loss_sum_) / dbg_decreases_ : 0.0,
                             dbg_decreases_ ? 100.0 * dbg_zero_loss_ / dbg_decreases_ : 0.0);
                dbg_decreases_ = dbg_near_ = dbg_loss_sum_ = dbg_zero_loss_ = 0;
                std::fprintf(stderr, " | decrease: sample worse than global %.1f%% (mean excess ratio %.2f), "
                             "global has zero-loss %.1f%%, sample has zero-loss %.1f%%\n",
                             diag_calls_ ? 100.0 * diag_missed_ / diag_calls_ : 0.0,
                             diag_missed_ ? diag_excess_ / diag_missed_ : 0.0,
                             diag_calls_ ? 100.0 * diag_global_zero_ / diag_calls_ : 0.0,
                             diag_calls_ ? 100.0 * diag_sample_zero_ / diag_calls_ : 0.0);
                diag_calls_ = diag_missed_ = diag_global_zero_ = diag_sample_zero_ = 0;
                diag_excess_ = 0;
            }
            if (uncovered_.empty()) {
                if (weight_ < res.best_weight) {
                    if (opt_.use_absorb) absorb_pass(res);
                    save_best(res, elapsed());
                }
                // Go strictly below the best weight; the next iterations repair.
                while (weight_ >= res.best_weight && !movable_.empty()) {
                    int u, b;
                    if (!pick_decrease(u, b, false)) break;
                    apply(u, b);
                }
                if (opt_.verify) verify();
                continue;
            }
            int u, b;
            targets_.clear();
            if (opt_.add_first) {
                // Cover first (no budget), then restore weight < best with decreases; the
                // vertex just raised is tabu for those decreases.
                repair_one(std::numeric_limits<int64_t>::max());
                while (weight_ >= res.best_weight) {
                    if (!pick_decrease(u, b, true)) break;
                    apply(u, b);
                }
            } else {
                if (pick_decrease(u, b, true)) {
                    if (opt_.debug_every > 0) {  // is the decrease next to an existing hole?
                        bool near = def_[u] > 0;
                        for (const int* p = g_.nbr_begin(u); p != g_.nbr_end(u) && !near; ++p) near = def_[*p] > 0;
                        ++dbg_decreases_;
                        dbg_near_ += near;
                        const int64_t l = -delta(u, b, false);
                        dbg_loss_sum_ += l;
                        dbg_zero_loss_ += (l == 0);
                    }
                    apply(u, b);
                }
                // Repair with moves that keep the weight below best + repair_slack. With no
                // slack the loop ends either in a new best solution or in an infeasible state.
                // (Allowing a last move up to the best weight let the search cycle through
                // feasible, non-improving states in which the weights below never changed;
                // with slack, the vertices uncovered by the decrease get the weight bump
                // instead when that happens, see below.)
                if (opt_.repair_slack > 0) {
                    after_decrease_.clear();
                    for (int i = 0; i < uncovered_.size(); ++i) after_decrease_.push_back(uncovered_.at(i));
                }
                const int64_t limit = res.best_weight + opt_.repair_slack;
                while (!uncovered_.empty()) {
                    bool ok = false;
                    // A random uncovered vertex may have no affordable repair while others do:
                    // try up to repair_tries of them before giving up for this iteration.
                    for (int t = 0; t < opt_.repair_tries && !ok; ++t) ok = repair_one(limit);
                    ++dbg_repair_calls_;
                    if (!ok) {
                        ++dbg_repair_fail_;
                        break;
                    }
                }
            }
            if (opt_.use_weights) {
                if (uncovered_.empty() && weight_ >= res.best_weight)
                    for (int x : after_decrease_) w_[x] += 1;  // feasible but not better (slack only)
                if (opt_.bump_targets_only) {
                    // Bounded weight injection: only this iteration's repair targets that are
                    // still uncovered, however many vertices are uncovered in total.
                    for (int x : targets_)
                        if (def_[x] > 0) {
                            w_[x] += 1;
                            ++wsum_;
                        }
                } else {
                    for (int i = 0; i < uncovered_.size(); ++i) w_[uncovered_.at(i)] += 1;
                    wsum_ += uncovered_.size();
                }
                if (opt_.forget_avg > 0 && static_cast<double>(wsum_) > opt_.forget_avg * n_) {
                    wsum_ = 0;
                    for (int v = 0; v < n_; ++v) {
                        w_[v] = std::max<int64_t>(1, static_cast<int64_t>(opt_.forget_rho * static_cast<double>(w_[v])));
                        wsum_ += w_[v];
                    }
                    ++res.forget_events;
                }
            }
            if (opt_.reload_uncovered > 0 && uncovered_.size() > opt_.reload_uncovered) {
                reload_best(res);
                ++res.reloads;
            }
            // Mode switching: after switch_after iterations without a new best, flip between
            // weighted and unweighted decrease scoring, restart from the best solution and
            // reset the weights (they were learnt under the other mode).
            // Two phases: unweighted decreases for the first unweighted_first share of the time
            // limit, then weighted decreases from the best solution with fresh weights.
            if (unweighted_mode_ && phase_two_pending_ && (iter_ & 63) == 0 &&
                elapsed() >= opt_.unweighted_first * opt_.time_limit) {
                unweighted_mode_ = false;
                phase_two_pending_ = false;
                reload_best(res);
                std::fill(w_.begin(), w_.end(), 1);
                wsum_ = n_;
                ++res.mode_switches;
            }
            if (opt_.switch_after > 0 && iter_ - last_improve_iter_ > opt_.switch_after) {
                unweighted_mode_ = !unweighted_mode_;
                reload_best(res);
                std::fill(w_.begin(), w_.end(), 1);
                wsum_ = n_;
                last_improve_iter_ = iter_;
                ++res.mode_switches;
            }
            if (opt_.verify) verify();
        }
        if (uncovered_.empty() && weight_ < res.best_weight) save_best(res, elapsed());
        res.unweighted_decreases = unweighted_decreases_;
        res.steps = iter_;
        res.total_time = elapsed();
        return res;
    }

private:
    void load(const Labeling& f) {
        weight_ = 0;
        wsum_ = 0;
        for (int v = 0; v < n_; ++v) wsum_ += w_[v];
        std::fill(n2_.begin(), n2_.end(), 0);
        std::fill(n3_.begin(), n3_.end(), 0);
        for (int v = 0; v < n_; ++v) {
            val_[v] = f[v];
            weight_ += f[v];
            for (const int* p = g_.nbr_begin(v); p != g_.nbr_end(v); ++p) {
                n2_[*p] += (f[v] == 2);
                n3_[*p] += (f[v] == 3);
            }
        }
        for (int v = 0; v < n_; ++v) {
            def_[v] = deficiency(val_[v], n2_[v], n3_[v]);
            if (def_[v] > 0) uncovered_.insert(v);
            if (val_[v] > 0 && !fixed_[v]) movable_.insert(v);
        }
        if (opt_.track_redundant) {
            for (int v = 0; v < n_; ++v) fl_[v] = flags_of(v);
            for (int v = 0; v < n_; ++v) recount_blocks(v);
            for (int v = 0; v < n_; ++v) update_redundant(v);
        }
    }

    // ---- Redundancy tracking: decreases that leave every deficiency unchanged ----------
    // A 0-vertex x blocks such decreases of some of its neighbours:
    //   kB2: n3(x) = 0 and n2(x) <= 2 -> each 2-neighbour of x (2->0 would raise x's deficiency)
    //   kD3: n3(x) = 1 and n2(x) = 0  -> its only 3-neighbour (3->2 leaves x one 2-neighbour)
    //   kR3: n3(x) = 1 and n2(x) <= 1 -> its only 3-neighbour (3->0 leaves x < two 2-neighbours)
    // blk2_[u] / blkD_[u] / blkR_[u] count the 0-neighbours of u that block u (u valued 2 / 3).
    // Lossless decreases of u: 2->0 iff blk2 = 0 and u itself stays covered as a 0
    // (n3(u) >= 1 or n2(u) >= 2); 3->0 iff blkR = 0 and the same self-condition; 3->2 iff
    // blkD = 0. Kept exact after every move at O(sum of degrees of the vertices whose flags
    // change); verify() recomputes it from scratch.
    static constexpr uint8_t kB2 = 1, kD3 = 2, kR3 = 4;
    static uint8_t block_flags(int c2, int c3) {
        uint8_t f = 0;
        if (c3 == 0 && c2 <= 2) f |= kB2;
        if (c3 == 1 && c2 == 0) f |= kD3;
        if (c3 == 1 && c2 <= 1) f |= kR3;
        return f;
    }
    uint8_t flags_of(int x) const { return val_[x] == 0 ? block_flags(n2_[x], n3_[x]) : 0; }
    void add_flags_to(int y, uint8_t f, int sign) {  // y has value >= 2
        if (val_[y] == 2) {
            blk2_[y] += sign * ((f & kB2) != 0);
        } else {
            blkD_[y] += sign * ((f & kD3) != 0);
            blkR_[y] += sign * ((f & kR3) != 0);
        }
    }
    void propagate_flags(int x, uint8_t of, uint8_t nf, int skip) {
        for (const int* p = g_.nbr_begin(x); p != g_.nbr_end(x); ++p) {
            const int y = *p;
            if (y == skip || val_[y] < 2) continue;
            add_flags_to(y, of, -1);
            add_flags_to(y, nf, +1);
            update_redundant(y);
        }
    }
    void recount_blocks(int u) {
        blk2_[u] = blkD_[u] = blkR_[u] = 0;
        if (val_[u] < 2) return;
        for (const int* p = g_.nbr_begin(u); p != g_.nbr_end(u); ++p)
            if (val_[*p] == 0) add_flags_to(u, fl_[*p], +1);
    }
    bool self_ok(int u) const { return n3_[u] >= 1 || n2_[u] >= 2; }
    // Brute-force reference for verify(): does u: val -> b leave every raw deficiency as is?
    bool raw_loss_is_zero(int u, int b) const {
        const int a = val_[u];
        if (raw_deficiency(b, n2_[u], n3_[u]) != raw_deficiency(a, n2_[u], n3_[u])) return false;
        const int d2 = (b == 2) - (a == 2), d3 = (b == 3) - (a == 3);
        for (const int* p = g_.nbr_begin(u); p != g_.nbr_end(u); ++p) {
            const int x = *p;
            if (val_[x] >= 2) continue;
            if (raw_deficiency(val_[x], n2_[x] + d2, n3_[x] + d3) != raw_deficiency(val_[x], n2_[x], n3_[x]))
                return false;
        }
        return true;
    }
    // Target value of the largest lossless decrease of u, or -1 if there is none.
    int lossless_target(int u) const {
        if (fixed_[u] || val_[u] < 2) return -1;
        if (val_[u] == 2) return (blk2_[u] == 0 && self_ok(u)) ? 0 : -1;
        if (blkR_[u] == 0 && self_ok(u)) return 0;
        return blkD_[u] == 0 ? 2 : -1;
    }
    void update_redundant(int u) {
        if (lossless_target(u) >= 0) redundant_.insert(u);
        else redundant_.erase(u);
    }

    int deficiency(int value, int c2, int c3) const {
        const int d = raw_deficiency(value, c2, c3);
        return opt_.binary_score ? (d > 0) : d;
    }

    // Applies improving absorb moves (reduce.hpp) until none is left. Requires a DRDF and
    // leaves a DRDF of smaller or equal weight.
    void absorb_pass(LsResult& res) {
        while (!dirty_.empty()) {
            const int w = dirty_.at(dirty_.size() - 1);
            dirty_.erase(w);
            int64_t inside = 0;
            for (int64_t k = in_off_[w]; k < in_off_[w + 1]; ++k)
                if (val_[in_list_[k]] >= 2) inside += val_[in_list_[k]];
            const int64_t gain = inside - (3 - val_[w]);
            if (gain <= 0) continue;
            if (val_[w] != 3) apply(w, 3);  // these applies mark further centres dirty
            for (int64_t k = in_off_[w]; k < in_off_[w + 1]; ++k)
                if (val_[in_list_[k]] >= 2) apply(in_list_[k], 0);
            ++res.absorb_moves;
            res.absorb_gain += gain;
        }
        if (opt_.verify) {
            verify();
            if (!uncovered_.empty()) throw std::logic_error("ls: absorb move broke the DRDF");
        }
    }

    // Back to the best DRDF, one apply() per differing vertex (keeps every incremental
    // structure exact). Lowerings first, then raisings.
    void reload_best(const LsResult& res) {
        for (int pass = 0; pass < 2; ++pass)
            for (int v = 0; v < n_; ++v) {
                const int t = res.best[v];
                if (t != val_[v] && ((pass == 0) == (t < val_[v]))) apply(v, t);
            }
    }

    void save_best(LsResult& res, double t) {
        last_improve_iter_ = iter_;
        res.best = val_;
        res.best_weight = weight_;
        res.time_to_best = t;
        res.trace.emplace_back(t, weight_);
    }

    // Weighted decrease of total deficiency if u takes value b (> 0 is an improvement);
    // with weighted = false every weight counts as 1.
    int64_t delta(int u, int b, bool weighted = true) const {
        const int a = val_[u];
        int64_t s = (weighted ? w_[u] : 1) * (def_[u] - deficiency(b, n2_[u], n3_[u]));
        const int d2 = (b == 2) - (a == 2), d3 = (b == 3) - (a == 3);
        for (const int* p = g_.nbr_begin(u); p != g_.nbr_end(u); ++p) {
            const int x = *p;
            if (val_[x] >= 2) continue;
            s += (weighted ? w_[x] : 1) * (def_[x] - deficiency(val_[x], n2_[x] + d2, n3_[x] + d3));
        }
        return s;
    }

    // Weighted and unweighted loss of u: val -> b (a decrease), in one pass.
    void loss_pair(int u, int b, int64_t& wl, int64_t& ul) const {
        const int a = val_[u];
        int64_t d = deficiency(b, n2_[u], n3_[u]) - def_[u];
        wl = w_[u] * d;
        ul = d;
        const int d2 = (b == 2) - (a == 2), d3 = (b == 3) - (a == 3);
        for (const int* p = g_.nbr_begin(u); p != g_.nbr_end(u); ++p) {
            const int x = *p;
            if (val_[x] >= 2) continue;
            d = deficiency(val_[x], n2_[x] + d2, n3_[x] + d3) - def_[x];
            wl += w_[x] * d;
            ul += d;
        }
    }

    void set_def(int x, int d) {
        if (d == def_[x]) return;
        def_[x] = d;
        if (d > 0) uncovered_.insert(x);
        else uncovered_.erase(x);
    }

    void apply(int u, int b) {
        const int a = val_[u];
        const bool track = opt_.track_redundant;
        const uint8_t old_fu = track ? fl_[u] : 0;
        weight_ += b - a;
        val_[u] = b;
        if (b > 0) movable_.insert(u);
        else movable_.erase(u);
        set_def(u, deficiency(b, n2_[u], n3_[u]));
        const int d2 = (b == 2) - (a == 2), d3 = (b == 3) - (a == 3);
        for (const int* p = g_.nbr_begin(u); p != g_.nbr_end(u); ++p) {
            const int x = *p;
            n2_[x] += d2;
            n3_[x] += d3;
            set_def(x, deficiency(val_[x], n2_[x], n3_[x]));
            conf_[x] = 1;
            if (track) {
                const uint8_t nf = flags_of(x);
                if (nf != fl_[x]) {
                    propagate_flags(x, fl_[x], nf, u);  // u is recounted below
                    fl_[x] = nf;
                }
                if (val_[x] >= 2) update_redundant(x);  // x's self-condition may have changed
            }
        }
        if (track) {
            const uint8_t nfu = flags_of(u);
            if (nfu != old_fu) {
                propagate_flags(u, old_fu, nfu, -1);
                fl_[u] = nfu;
            }
            recount_blocks(u);
            update_redundant(u);
        }
        if (opt_.use_absorb) {
            if (is_centre_[u]) dirty_.insert(u);
            for (int64_t k = dom_off_[u]; k < dom_off_[u + 1]; ++k) dirty_.insert(dom_list_[k]);
        }
        if (b < a) conf_[u] = 0;  // u may not go back up until a neighbour changes
        else inc_iter_[u] = iter_;
        stamp_[u] = iter_;
    }

    // Decrease move (3->0, 3->2, 2->0) with the smallest weighted deficiency increase per
    // unit of weight removed, among sampled vertices. Ties: least recently moved.
    // With `tabu`, vertices increased in the previous iteration are skipped.
    // Sample size: min(bms_samples, ceil(bms_frac * |movable|)). Capping it by a fraction of
    // |movable| keeps the choice random when few vertices are movable; otherwise the "sample"
    // is the whole set and the choice is deterministic, which made the search stall on
    // small plateaus (steam1: 6/10 seeds optimal with 50 samples, 10/10 with 10).
    bool pick_decrease(int& bu, int& bb, bool tabu) {
        const int size = movable_.size();
        if (size == 0) return false;
        // A lossless decrease, when one exists, beats every other: take the one dropping
        // the most weight (then least recently moved) among up to bms_samples of them.
        if (opt_.track_redundant && !redundant_.empty()) {
            const int rs = redundant_.size();
            const int tries = std::min(rs, opt_.bms_samples);
            const bool scan = (tries == rs);
            int cu = -1, cb = 0, cdrop = 0;
            for (int k = 0; k < tries; ++k) {
                const int u = redundant_.at(scan ? k : static_cast<int>(rng_.below(rs)));
                if (tabu && inc_iter_[u] >= iter_ - 1) continue;
                const int t = lossless_target(u);
                const int drop = val_[u] - t;
                if (cu < 0 || drop > cdrop || (drop == cdrop && stamp_[u] < stamp_[cu])) {
                    cu = u;
                    cb = t;
                    cdrop = drop;
                }
            }
            if (cu >= 0) {
                bu = cu;
                bb = cb;
                return true;
            }
        }
        int samples = std::min(opt_.bms_samples, size);
        bool scan_all = (samples == size);
        if (opt_.bms_frac < 1.0) {
            const int cap = std::max(1, static_cast<int>(std::ceil(opt_.bms_frac * size)));
            if (cap < samples) {
                samples = cap;
                scan_all = false;
            }
        }
        int64_t best_loss = -1;
        int best_drop = 1;
        bu = -1;
        // Drift control: weighted losses steer decreases away from heavy (long-uncovered)
        // vertices, which on huge graphs keeps opening new holes elsewhere. Once more than
        // drift_threshold vertices are uncovered, decreases are scored without weights,
        // which lets the search restructure around the existing holes instead.
        const bool weighted_decrease =
            !opt_.decrease_unweighted && !unweighted_mode_ &&
            !(opt_.decrease_unweighted_min_n > 0 && n_ >= opt_.decrease_unweighted_min_n) &&
            (opt_.drift_threshold < 0 || uncovered_.size() <= opt_.drift_threshold);
        if (!weighted_decrease) ++unweighted_decreases_;
        // O(|movable|) per call, so only on small instances.
        if (opt_.debug_every > 0 && tabu && size <= 5000) diag_compare_with_global(samples, size);
        if (weighted_decrease && opt_.damage_slack >= 0) {
            // Damage-bounded choice: among the sampled decreases whose unweighted loss per unit
            // of weight dropped is within damage_slack of the smallest one, take the smallest
            // weighted loss per unit dropped. Weighted losses alone end up preferring decreases
            // that uncover many fresh (light) vertices once weights have piled up around the
            // holes; on huge graphs repairs then cannot keep up and the search drifts away.
            cand_.clear();
            double min_ur = 0;
            for (int k = 0; k < samples; ++k) {
                const int u = movable_.at(scan_all ? k : static_cast<int>(rng_.below(size)));
                if (tabu && inc_iter_[u] >= iter_ - 1) continue;
                const int a = val_[u];
                for (int b : {0, 2}) {
                    if (b >= a) continue;
                    int64_t wl, ul;
                    loss_pair(u, b, wl, ul);
                    const double ur = static_cast<double>(ul) / (a - b);
                    if (cand_.empty() || ur < min_ur) min_ur = ur;
                    cand_.push_back({u, b, wl, ul, a - b});
                }
            }
            for (const Cand& c : cand_) {
                if (static_cast<double>(c.ul) / c.drop > min_ur + opt_.damage_slack + 1e-9) continue;
                bool better;
                if (bu < 0) better = true;
                else if (c.wl * best_drop != best_loss * c.drop) better = c.wl * best_drop < best_loss * c.drop;
                else better = stamp_[c.u] < stamp_[bu];
                if (better) {
                    best_loss = c.wl;
                    best_drop = c.drop;
                    bu = c.u;
                    bb = c.b;
                }
            }
            return bu >= 0;
        }
        for (int k = 0; k < samples; ++k) {
            const int u = movable_.at(scan_all ? k : static_cast<int>(rng_.below(size)));
            if (tabu && inc_iter_[u] >= iter_ - 1) continue;
            const int a = val_[u];
            for (int b : {0, 2}) {
                if (b >= a) continue;
                const int64_t loss = -delta(u, b, weighted_decrease);
                const int drop = a - b;
                bool better;
                if (bu < 0) better = true;
                else if (loss * best_drop != best_loss * drop) better = loss * best_drop < best_loss * drop;
                else better = stamp_[u] < stamp_[bu];
                if (better) {
                    best_loss = loss;
                    best_drop = drop;
                    bu = u;
                    bb = b;
                }
            }
        }
        return bu >= 0;
    }

    // Debug only: how far the sampled decrease is from the best decrease over all of
    // movable_ (same ratio rule, tabu applied). Uses its own RNG so the run is unchanged.
    void diag_compare_with_global(int samples, int size) {
        auto ratio_better = [](int64_t l1, int d1, int64_t l2, int d2) { return l1 * d2 < l2 * d1; };
        int64_t gl = -1, sl = -1;
        int gd = 1, sd = 1;
        for (int i = 0; i < size; ++i) {
            const int u = movable_.at(i);
            if (inc_iter_[u] >= iter_ - 1) continue;
            for (int b : {0, 2}) {
                if (b >= val_[u]) continue;
                const int64_t loss = -delta(u, b);
                if (gl < 0 || ratio_better(loss, val_[u] - b, gl, gd)) { gl = loss; gd = val_[u] - b; }
            }
        }
        for (int k = 0; k < samples; ++k) {
            const int u = movable_.at(static_cast<int>(diag_rng_.below(size)));
            if (inc_iter_[u] >= iter_ - 1) continue;
            for (int b : {0, 2}) {
                if (b >= val_[u]) continue;
                const int64_t loss = -delta(u, b);
                if (sl < 0 || ratio_better(loss, val_[u] - b, sl, sd)) { sl = loss; sd = val_[u] - b; }
            }
        }
        ++diag_calls_;
        if (gl >= 0 && sl >= 0 && ratio_better(gl, gd, sl, sd)) {
            ++diag_missed_;
            diag_excess_ += static_cast<double>(sl) / sd - static_cast<double>(gl) / gd;
        }
        if (gl == 0) ++diag_global_zero_;
        if (sl == 0) ++diag_sample_zero_;
    }

    // Covers part of a random uncovered vertex v with the increase move in N[v] that has
    // the best weighted gain per unit of weight added, among moves that keep the weight
    // below `limit`. Configuration checking filters the candidates; if it leaves none,
    // all candidates are allowed. Returns false if no move qualifies.
    bool repair_one(int64_t limit) {
        // Target: a random uncovered vertex, or (repair_pick > 1) the heaviest of that many
        // random ones, so that long-uncovered vertices are not left behind on huge graphs.
        int v = uncovered_.at(static_cast<int>(rng_.below(uncovered_.size())));
        for (int k = 1; k < opt_.repair_pick; ++k) {
            const int x = uncovered_.at(static_cast<int>(rng_.below(uncovered_.size())));
            if (w_[x] > w_[v]) v = x;
        }
        if (opt_.bump_targets_only) targets_.push_back(v);
        int bu = -1, bb = 0;
        int64_t best_gain = 0;
        int best_cost = 1;
        for (int pass = 0; pass < 2 && bu < 0; ++pass) {
            const bool cc = opt_.use_cc && pass == 0;
            auto consider = [&](int u) {
                if (fixed_[u]) return;
                if (cc && !conf_[u]) return;
                const int a = val_[u];
                for (int b : {2, 3}) {
                    if (b <= a || b > maxv_[u]) continue;
                    const int cost = b - a;
                    if (weight_ + cost >= limit) continue;
                    const int64_t gain = delta(u, b);
                    if (gain <= 0) continue;
                    bool better;
                    if (bu < 0) better = true;
                    else if (gain * best_cost != best_gain * cost) better = gain * best_cost > best_gain * cost;
                    else better = stamp_[u] < stamp_[bu];
                    if (better) {
                        best_gain = gain;
                        best_cost = cost;
                        bu = u;
                        bb = b;
                    }
                }
            };
            consider(v);
            for (const int* p = g_.nbr_begin(v); p != g_.nbr_end(v); ++p) consider(*p);
        }
        if (bu < 0) return false;
        apply(bu, bb);
        return true;
    }

    void verify() const {
        int64_t w = 0;
        for (int v = 0; v < n_; ++v) {
            int c2 = 0, c3 = 0;
            for (const int* p = g_.nbr_begin(v); p != g_.nbr_end(v); ++p) {
                c2 += (val_[*p] == 2);
                c3 += (val_[*p] == 3);
            }
            if (c2 != n2_[v] || c3 != n3_[v]) throw std::logic_error("ls: neighbour counts out of sync");
            if (def_[v] != deficiency(val_[v], c2, c3)) throw std::logic_error("ls: deficiency out of sync");
            if ((def_[v] > 0) != uncovered_.contains(v)) throw std::logic_error("ls: uncovered set out of sync");
            if ((val_[v] > 0 && !fixed_[v]) != movable_.contains(v)) throw std::logic_error("ls: movable set out of sync");
            if (val_[v] != 0 && val_[v] != 2 && val_[v] != 3) throw std::logic_error("ls: value outside {0,2,3}");
            if (val_[v] > maxv_[v]) throw std::logic_error("ls: value above the vertex's cap");
            w += val_[v];
        }
        if (w != weight_) throw std::logic_error("ls: weight out of sync");
        if (opt_.track_redundant) {
            for (int v = 0; v < n_; ++v)
                if (fl_[v] != flags_of(v)) throw std::logic_error("ls: block flags out of sync");
            for (int v = 0; v < n_; ++v) {
                int b2 = 0, bd = 0, br = 0;
                if (val_[v] >= 2)
                    for (const int* p = g_.nbr_begin(v); p != g_.nbr_end(v); ++p) {
                        if (val_[*p] != 0) continue;
                        const uint8_t f = flags_of(*p);
                        if (val_[v] == 2) b2 += (f & kB2) != 0;
                        else {
                            bd += (f & kD3) != 0;
                            br += (f & kR3) != 0;
                        }
                    }
                if (b2 != blk2_[v] || bd != blkD_[v] || br != blkR_[v])
                    throw std::logic_error("ls: block counters out of sync");
                const int t = lossless_target(v);
                if ((t >= 0) != redundant_.contains(v)) throw std::logic_error("ls: redundant set out of sync");
                // Cross-check against the scoring function itself: a listed decrease must
                // leave every (raw) deficiency unchanged, and a missing one must not.
                if (val_[v] >= 2 && !fixed_[v]) {
                    for (int b : {0, 2}) {
                        if (b >= val_[v]) continue;
                        const bool zero = raw_loss_is_zero(v, b);
                        const bool listed = (t == b) || (b == 2 && t == 0 && blkD_[v] == 0);
                        if (zero != listed) throw std::logic_error("ls: redundancy rule disagrees with deficiencies");
                    }
                }
            }
        }
    }

    const Graph& g_;
    LsOptions opt_;
    Rng rng_;
    int n_;
    std::vector<int> val_, n2_, n3_, def_;
    std::vector<int64_t> w_;
    std::vector<char> conf_;
    std::vector<int64_t> stamp_, inc_iter_;
    std::vector<char> fixed_;
    std::vector<uint8_t> fl_;            // block flags of 0-vertices (redundancy tracking)
    std::vector<int> blk2_, blkD_, blkR_;  // blocking 0-neighbours per vertex valued 2 / 3
    std::vector<int8_t> maxv_;  // per-vertex cap on the value (reduce.hpp)
    std::vector<int64_t> in_off_, dom_off_;  // absorb lists (reduce.hpp) and their reverse
    std::vector<int> in_list_, dom_list_;
    std::vector<char> is_centre_;
    IndexedSet dirty_{0};  // absorb centres whose gain may have changed (sized in run())
    Rng diag_rng_{12345};  // debug diagnostics only
    int64_t diag_calls_ = 0, diag_missed_ = 0, diag_global_zero_ = 0, diag_sample_zero_ = 0;
    double diag_excess_ = 0;
    IndexedSet uncovered_, movable_;
    IndexedSet redundant_;  // vertices with a lossless decrease (if track_redundant)
    int64_t weight_ = 0;
    int64_t wsum_ = 0;  // sum of all constraint weights (for forgetting)
    std::vector<int> after_decrease_;  // uncovered right after the decrease (repair_slack > 0)
    int64_t unweighted_decreases_ = 0;  // decreases scored without weights (drift control)
    std::vector<int> targets_;          // repair targets of the current iteration (bump_targets_only)
    struct Cand {
        int u, b;
        int64_t wl, ul;
        int drop;
    };
    std::vector<Cand> cand_;            // sampled decreases (damage_slack)
    bool unweighted_mode_ = false;      // current mode under switch_after / unweighted_first
    bool phase_two_pending_ = false;    // unweighted_first: the weighted phase has not started
    int64_t last_improve_iter_ = 0;
    int64_t dbg_repair_calls_ = 0, dbg_repair_fail_ = 0;
    int64_t dbg_decreases_ = 0, dbg_near_ = 0, dbg_loss_sum_ = 0, dbg_zero_loss_ = 0;
    int64_t iter_ = 0;
};

}  // namespace

LsResult local_search(const Graph& g, const LsOptions& opt) {
    Search s(g, opt);
    return s.run();
}

}  // namespace drdp
