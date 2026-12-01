// drdp_convert <in> <out.mtx> [--comment TEXT]
// Reads any format read_graph understands (MatrixMarket, DIMACS, edge list) and writes the
// simple undirected graph (no loops, no duplicate edges; directed inputs become undirected)
// as "MatrixMarket matrix coordinate pattern symmetric", one entry (i, j) with i > j per
// edge, 1-based. Prints one JSON line with n, m and what the reader cleaned up.
#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include "graph.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: drdp_convert <in> <out.mtx> [--comment TEXT]\n";
        return 2;
    }
    std::string in = argv[1], out = argv[2], comment;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--comment" && i + 1 < argc) comment = argv[++i];
        else {
            std::cerr << "unknown argument " << a << '\n';
            return 2;
        }
    }
    try {
        drdp::ReadStats st;
        drdp::Graph g = drdp::read_graph(in, &st);
        std::FILE* f = std::fopen(out.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot write " + out);
        std::fprintf(f, "%%%%MatrixMarket matrix coordinate pattern symmetric\n");
        if (!comment.empty()) std::fprintf(f, "%% %s\n", comment.c_str());
        std::fprintf(f, "%% converted by drdp_convert from %s: raw_entries=%lld self_loops=%lld duplicates=%lld\n",
                     drdp::base_name(in).c_str(), static_cast<long long>(st.raw_entries),
                     static_cast<long long>(st.self_loops), static_cast<long long>(st.duplicates));
        std::fprintf(f, "%d %d %lld\n", g.n, g.n, static_cast<long long>(g.num_edges()));
        for (int v = 0; v < g.n; ++v)
            for (const int* p = g.nbr_begin(v); p != g.nbr_end(v); ++p)
                if (*p < v) std::fprintf(f, "%d %d\n", v + 1, *p + 1);
        if (std::fclose(f) != 0) throw std::runtime_error("error closing " + out);
        std::cout << "{\"in\":\"" << drdp::base_name(in) << "\",\"n\":" << g.n << ",\"m\":" << g.num_edges()
                  << ",\"max_degree\":" << g.max_degree() << ",\"raw_entries\":" << st.raw_entries
                  << ",\"self_loops\":" << st.self_loops << ",\"duplicates\":" << st.duplicates << "}"
                  << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 2;
    }
}
