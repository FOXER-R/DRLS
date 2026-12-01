// Reduction rules applied before the local search. Each rule only removes values that
// some optimal DRDF (over {0,2,3}) does not need, and all rules hold together in one
// optimal DRDF, so the search space keeps an optimum. Proofs: DRDP_research_handoff.md.
//
//   isolated  degree 0                          -> fixed to 2
//   R2        u has >= 2 leaf neighbours        -> u fixed to 3, those leaves fixed to 0
//   R3        closed twins, N[u] = N[v]         -> every member of a twin class except the
//                                                  smallest id is fixed to 0
//   R4        N[u] a proper subset of some N[v] -> f(u) in {0, 2}
#pragma once

#include <cstdint>
#include <vector>

#include "graph.hpp"

namespace drdp {

struct ReduceOptions {
    bool leaves = true;            // R2
    bool twins = true;             // R3
    bool dominance = true;         // R4
    int max_check_degree = 1000;   // R3/R4 skip vertices of larger degree (rules are optional)
};

struct Reduction {
    std::vector<int8_t> fixed;      // -1: free, otherwise the value the vertex is fixed to
    std::vector<int8_t> max_value;  // largest value the vertex may take (0, 2 or 3)
    int isolated = 0, r2_supports = 0, r2_leaves = 0, twin_zero = 0, no_three = 0;
    int num_fixed() const { return isolated + r2_supports + r2_leaves + twin_zero; }
};

Reduction reduce(const Graph& g, const ReduceOptions& opt);

// For every vertex w, the vertices u != w with N[u] a subset of N[w] that are not fixed
// (CSR: inside_list[inside_offset[w] .. inside_offset[w+1])). Such u are neighbours of w.
// Absorb move at w: w := 3 and every such u := 0. It keeps a DRDF a DRDF (Lemma 1 of
// the handoff: u and all of N(u) lie in N[w]) and changes the weight by
// (3 - f(w)) - sum f(u). Vertices of degree > max_check_degree are not tested as u.
struct InsideLists {
    std::vector<int64_t> inside_offset;
    std::vector<int> inside_list;
};
InsideLists inside_lists(const Graph& g, const Reduction& red, int max_check_degree);

}  // namespace drdp
