// Greedy baseline: cost-effectiveness construction plus redundancy pruning.
#pragma once

#include <cstdint>
#include <vector>

#include "drdf.hpp"
#include "graph.hpp"
#include "rng.hpp"

namespace drdp {

// Starts from f = 0 and repeatedly applies the move with the best ratio
// (deficiency removed) / (weight added), where the moves are 0->2, 0->3, 2->3 and the
// deficiency of a vertex is how far it is from satisfying its DRDF condition
// (2 or 1 for f(v)=0, 0 once satisfied). Ties: larger reduction, then random.
// Only uses values {0, 2, 3}; the result is always a DRDF.
// With `max_value`, vertex v never gets a value above (*max_value)[v]. The caps must leave
// every vertex coverable (true for the caps of reduce.hpp), otherwise std::logic_error.
Labeling greedy_construct(const Graph& g, Rng& rng, const std::vector<int8_t>* max_value = nullptr);

// Lowers values (3->0, 3->2, 2->0, 1->0) while the labeling stays a DRDF, visiting
// vertices in random order until no single lowering is possible.
// Returns the total weight removed. Requires f to be a DRDF.
int64_t prune_redundant(const Graph& g, Labeling& f, Rng& rng);

}  // namespace drdp
