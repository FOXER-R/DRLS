// Undirected simple graph in CSR form, plus readers for the benchmark formats.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace drdp {

// Vertices are 0..n-1. Every adjacency list is sorted and duplicate-free, and
// there are no self-loops, so deg(v) is the number of distinct neighbours.
struct Graph {
    int n = 0;
    std::vector<int64_t> offset;  // size n+1
    std::vector<int> adj;         // size 2m

    int64_t num_edges() const { return static_cast<int64_t>(adj.size()) / 2; }
    int degree(int v) const { return static_cast<int>(offset[v + 1] - offset[v]); }
    const int* nbr_begin(int v) const { return adj.data() + offset[v]; }
    const int* nbr_end(int v) const { return adj.data() + offset[v + 1]; }
    int max_degree() const;
    int num_isolated() const;
};

// What the reader had to clean up. Matters for the HB instances used by ILS:
// "general" MatrixMarket files list each undirected edge twice.
struct ReadStats {
    int64_t raw_entries = 0;  // edge/entry lines read from the file
    int64_t self_loops = 0;   // entries (i, i), dropped
    int64_t duplicates = 0;   // entries repeating an undirected edge already seen, merged
};

// Builds a simple graph from 0-based pairs that may contain loops and duplicates.
Graph build_graph(int n, std::vector<std::pair<int, int>> edges, ReadStats* stats);

// Reads a graph, choosing the format from the file content:
//  - "%%MatrixMarket matrix coordinate ..." header: MatrixMarket, 1-based; entry (i, j) is
//    the edge {i, j}; n = max(rows, cols) (dense "array" files are rejected: not graphs);
//  - a "p <word> n m" line before any data line: DIMACS ("e u v" lines, 1-based);
//  - otherwise: edge list, one "u v" pair per line ('#' or '%' starts a comment);
//    ids are remapped to 0..n-1 in increasing id order, so vertices that appear in
//    no edge are not represented.
// Throws std::runtime_error on malformed input.
Graph read_graph(const std::string& path, ReadStats* stats = nullptr);

// File name without directories, used as the instance name in logs.
std::string base_name(const std::string& path);

}  // namespace drdp
