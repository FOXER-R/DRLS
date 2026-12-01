#include "reduce.hpp"

#include <algorithm>
#include <utility>

namespace drdp {

Reduction reduce(const Graph& g, const ReduceOptions& opt) {
    const int n = g.n;
    Reduction r;
    r.fixed.assign(n, -1);
    r.max_value.assign(n, 3);
    auto fix = [&](int v, int value) {
        r.fixed[v] = static_cast<int8_t>(value);
        r.max_value[v] = static_cast<int8_t>(value);
    };
    for (int v = 0; v < n; ++v)
        if (g.degree(v) == 0) {
            fix(v, 2);
            ++r.isolated;
        }
    if (opt.leaves) {
        for (int u = 0; u < n; ++u) {
            int leaves = 0;
            for (const int* p = g.nbr_begin(u); p != g.nbr_end(u); ++p) leaves += (g.degree(*p) == 1);
            if (leaves < 2) continue;
            fix(u, 3);
            ++r.r2_supports;
            for (const int* p = g.nbr_begin(u); p != g.nbr_end(u); ++p)
                if (g.degree(*p) == 1) {
                    fix(*p, 0);
                    ++r.r2_leaves;
                }
        }
    }
    if (!opt.twins && !opt.dominance) return r;

    // N[u] is a subset of N[v] (v a neighbour of u) iff every w in N(u) other than v is in
    // N(v); adjacency lists are sorted, so each test is a binary search. Equal sizes then
    // mean N[u] = N[v]. A closed-twin class is a clique, so its smallest id is a neighbour
    // of every other member: u is not the representative iff it has a twin v < u.
    for (int u = 0; u < n; ++u) {
        if (r.fixed[u] >= 0) continue;  // isolated or R2: never a twin or dominated (see proofs)
        const int du = g.degree(u);
        if (du > opt.max_check_degree) continue;
        bool nonrep = false, strict = false;
        for (const int* p = g.nbr_begin(u); p != g.nbr_end(u); ++p) {
            const int v = *p;
            const int dv = g.degree(v);
            if (dv < du) continue;
            const bool want_twin = opt.twins && !nonrep && dv == du && v < u;
            const bool want_strict = opt.dominance && !strict && dv > du;
            if (!want_twin && !want_strict) continue;
            bool subset = true;
            for (const int* q = g.nbr_begin(u); q != g.nbr_end(u) && subset; ++q)
                if (*q != v && !std::binary_search(g.nbr_begin(v), g.nbr_end(v), *q)) subset = false;
            if (!subset) continue;
            if (dv == du) nonrep = true;
            else strict = true;
            if ((nonrep || !opt.twins) && (strict || !opt.dominance)) break;
        }
        if (opt.twins && nonrep) {
            fix(u, 0);
            ++r.twin_zero;
        } else if (opt.dominance && strict) {
            r.max_value[u] = 2;
            ++r.no_three;
        }
    }
    return r;
}

InsideLists inside_lists(const Graph& g, const Reduction& red, int max_check_degree) {
    const int n = g.n;
    std::vector<std::pair<int, int>> pairs;  // (w, u): N[u] subset of N[w]
    for (int u = 0; u < n; ++u) {
        if (red.fixed[u] >= 0) continue;
        const int du = g.degree(u);
        if (du > max_check_degree) continue;
        for (const int* p = g.nbr_begin(u); p != g.nbr_end(u); ++p) {
            const int w = *p;
            if (g.degree(w) < du || red.max_value[w] < 3) continue;  // w must be able to take 3
            bool subset = true;
            for (const int* q = g.nbr_begin(u); q != g.nbr_end(u) && subset; ++q)
                if (*q != w && !std::binary_search(g.nbr_begin(w), g.nbr_end(w), *q)) subset = false;
            if (subset) pairs.emplace_back(w, u);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    InsideLists L;
    L.inside_offset.assign(n + 1, 0);
    for (const auto& pr : pairs) ++L.inside_offset[pr.first + 1];
    for (int w = 0; w < n; ++w) L.inside_offset[w + 1] += L.inside_offset[w];
    L.inside_list.reserve(pairs.size());
    for (const auto& pr : pairs) L.inside_list.push_back(pr.second);
    return L;
}

}  // namespace drdp
