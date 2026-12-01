// Double Roman dominating functions: from-scratch feasibility check and file I/O.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "graph.hpp"

namespace drdp {

using Labeling = std::vector<int>;  // f(v) in {0, 1, 2, 3}

struct CheckResult {
    bool feasible = false;
    int64_t weight = 0;
    int64_t num_violations = 0;  // vertices whose DRDF condition fails
    std::vector<int> examples;   // first few violating vertices (0-based)
    std::string error;           // set when the labeling is malformed
};

// Checks the definition directly, recounting every neighbourhood:
//   f(v) = 0 needs a neighbour with 3, or at least two distinct neighbours with 2;
//   f(v) = 1 needs a neighbour with value >= 2.
// Shares no state with any search code, so it can audit search results.
CheckResult check_drdf(const Graph& g, const Labeling& f, size_t max_examples = 10);

// Labeling file: lines starting with 'c' or '#' are comments, then the vertex
// count n, then n values f(1..n) separated by any whitespace.
Labeling read_labeling(const std::string& path);
void write_labeling(const std::string& path, const Labeling& f, const std::string& comment);

}  // namespace drdp
