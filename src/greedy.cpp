#include "greedy.hpp"

#include <algorithm>
#include <queue>
#include <stdexcept>

namespace drdp {

namespace {

enum Op : int { kZeroToTwo = 0, kZeroToThree = 1, kTwoToThree = 2 };
constexpr int kCost[3] = {2, 3, 1};

struct State {
    const Graph& g;
    const std::vector<int8_t>* max_value;  // optional per-vertex cap on the value
    std::vector<int> val, n2, n3;  // n2/n3: neighbours labelled 2 / 3

    State(const Graph& graph, const std::vector<int8_t>* cap)
        : g(graph), max_value(cap), val(graph.n, 0), n2(graph.n, 0), n3(graph.n, 0) {}

    bool allowed(int u, int value) const { return !max_value || (*max_value)[u] >= value; }

    // Distance from satisfying the DRDF condition at v.
    int deficiency(int v) const {
        if (val[v] >= 2 || n3[v] >= 1) return 0;
        int need = (val[v] == 1) ? 1 : 2;
        return std::max(0, need - n2[v]);
    }

    // Exact decrease of total deficiency if op were applied at u; -1 if not applicable.
    // Every value here can only go down as the construction proceeds, which is what
    // makes the lazy priority queue below exact.
    int64_t gain(int u, int op) const {
        int64_t gsum = 0;
        if (!allowed(u, op == kZeroToTwo ? 2 : 3)) return -1;
        if (op == kZeroToTwo) {
            if (val[u] != 0) return -1;
            gsum = deficiency(u);
            for (const int* p = g.nbr_begin(u); p != g.nbr_end(u); ++p) gsum += (deficiency(*p) > 0);
        } else if (op == kZeroToThree) {
            if (val[u] != 0) return -1;
            gsum = deficiency(u);
            for (const int* p = g.nbr_begin(u); p != g.nbr_end(u); ++p) gsum += deficiency(*p);
        } else {
            if (val[u] != 2) return -1;
            // A neighbour still deficient while u is a 2 has exactly one 2-neighbour (u)
            // and no 3-neighbour, so u becoming 3 fixes it completely.
            for (const int* p = g.nbr_begin(u); p != g.nbr_end(u); ++p) gsum += deficiency(*p);
        }
        return gsum;
    }

    void apply(int u, int op) {
        int d2 = 0, d3 = 0;
        if (op == kZeroToTwo) { val[u] = 2; d2 = 1; }
        else if (op == kZeroToThree) { val[u] = 3; d3 = 1; }
        else { val[u] = 3; d2 = -1; d3 = 1; }
        for (const int* p = g.nbr_begin(u); p != g.nbr_end(u); ++p) {
            n2[*p] += d2;
            n3[*p] += d3;
        }
    }
};

struct Entry {
    int64_t gain;
    int cost;
    uint64_t tag;  // random tie-breaker drawn when the entry is pushed
    int u;
    int op;
};

// Max-heap order: higher gain/cost, then higher gain, then higher tag.
struct Worse {
    bool operator()(const Entry& a, const Entry& b) const {
        // gain <= 2 * (max degree + 1) and cost <= 3, so this cannot overflow.
        int64_t lhs = a.gain * b.cost;
        int64_t rhs = b.gain * a.cost;
        if (lhs != rhs) return lhs < rhs;
        if (a.gain != b.gain) return a.gain < b.gain;
        return a.tag < b.tag;
    }
};

}  // namespace

Labeling greedy_construct(const Graph& g, Rng& rng, const std::vector<int8_t>* max_value) {
    State s(g, max_value);
    std::priority_queue<Entry, std::vector<Entry>, Worse> heap;
    int64_t total_deficiency = 0;
    for (int v = 0; v < g.n; ++v) total_deficiency += s.deficiency(v);
    for (int u = 0; u < g.n; ++u)
        for (int op : {kZeroToTwo, kZeroToThree}) {
            int64_t gn = s.gain(u, op);
            if (gn > 0) heap.push({gn, kCost[op], rng.next(), u, op});
        }

    while (total_deficiency > 0) {
        if (heap.empty()) throw std::logic_error("greedy: heap empty with deficiency left");
        Entry e = heap.top();
        heap.pop();
        int64_t now = s.gain(e.u, e.op);
        if (now <= 0) continue;  // no longer applicable or useless; gains never grow back
        if (now != e.gain) {     // stale key: reinsert with the current value
            e.gain = now;
            heap.push(e);
            continue;
        }
        s.apply(e.u, e.op);
        total_deficiency -= now;
        if (e.op == kZeroToTwo) {
            int64_t gn = s.gain(e.u, kTwoToThree);
            if (gn > 0) heap.push({gn, kCost[kTwoToThree], rng.next(), e.u, kTwoToThree});
        }
    }
    return s.val;
}

int64_t prune_redundant(const Graph& g, Labeling& f, Rng& rng) {
    std::vector<int> n2(g.n, 0), n3(g.n, 0);
    for (int v = 0; v < g.n; ++v)
        for (const int* p = g.nbr_begin(v); p != g.nbr_end(v); ++p) {
            n2[*p] += (f[v] == 2);
            n3[*p] += (f[v] == 3);
        }
    auto satisfied = [](int value, int twos, int threes) {
        if (value >= 2) return true;
        if (value == 1) return twos + threes >= 1;
        return threes >= 1 || twos >= 2;
    };
    // Can u go from f[u] to b without breaking u or any neighbour?
    auto can_lower = [&](int u, int b) {
        int a = f[u];
        if (!satisfied(b, n2[u], n3[u])) return false;
        int d2 = (b == 2) - (a == 2), d3 = (b == 3) - (a == 3);
        for (const int* p = g.nbr_begin(u); p != g.nbr_end(u); ++p)
            if (!satisfied(f[*p], n2[*p] + d2, n3[*p] + d3)) return false;
        return true;
    };

    std::vector<int> order;
    for (int v = 0; v < g.n; ++v)
        if (f[v] > 0) order.push_back(v);
    rng.shuffle(order);

    int64_t removed = 0;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int u : order) {
            if (f[u] == 0) continue;
            int targets[2] = {0, f[u] == 3 ? 2 : -1};
            for (int b : targets) {
                if (b < 0 || !can_lower(u, b)) continue;
                int a = f[u];
                int d2 = (b == 2) - (a == 2), d3 = (b == 3) - (a == 3);
                for (const int* p = g.nbr_begin(u); p != g.nbr_end(u); ++p) {
                    n2[*p] += d2;
                    n3[*p] += d3;
                }
                f[u] = b;
                removed += a - b;
                changed = true;
                break;
            }
        }
    }
    return removed;
}

}  // namespace drdp
