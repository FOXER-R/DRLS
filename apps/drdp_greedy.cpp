// drdp_greedy <graph> [--seed S] [--no-prune] [--out FILE]
// Prints one JSON line with the result. The solution is re-checked from scratch
// before printing; exit code 1 if that check fails (a bug).
#include <chrono>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

#include "drdf.hpp"
#include "graph.hpp"
#include "greedy.hpp"
#include "rng.hpp"

namespace {

std::string json_escape(const std::string& s) {
    std::string r;
    for (char c : s) {
        if (c == '"' || c == '\\') r += '\\';
        r += c;
    }
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    std::string graph_path, out_path;
    uint64_t seed = 1;
    bool prune = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--no-prune") prune = false;
        else if (graph_path.empty() && a.rfind("--", 0) != 0) graph_path = a;
        else {
            std::cerr << "usage: drdp_greedy <graph> [--seed S] [--no-prune] [--out FILE]\n";
            return 2;
        }
    }
    if (graph_path.empty()) {
        std::cerr << "usage: drdp_greedy <graph> [--seed S] [--no-prune] [--out FILE]\n";
        return 2;
    }
    try {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        drdp::ReadStats st;
        drdp::Graph g = drdp::read_graph(graph_path, &st);
        auto t1 = Clock::now();

        drdp::Rng rng(seed);
        drdp::Labeling f = drdp::greedy_construct(g, rng);
        int64_t w_construct = 0;
        for (int x : f) w_construct += x;
        if (prune) drdp::prune_redundant(g, f, rng);
        auto t2 = Clock::now();

        drdp::CheckResult r = drdp::check_drdf(g, f);
        std::string name = drdp::base_name(graph_path);
        if (!out_path.empty())
            drdp::write_labeling(out_path, f,
                                 "instance=" + name + " algo=greedy seed=" + std::to_string(seed) +
                                     " weight=" + std::to_string(r.weight));
        double read_s = std::chrono::duration<double>(t1 - t0).count();
        double solve_s = std::chrono::duration<double>(t2 - t1).count();
        std::cout << "{\"instance\":\"" << json_escape(name) << "\",\"n\":" << g.n
                  << ",\"m\":" << g.num_edges() << ",\"max_degree\":" << g.max_degree()
                  << ",\"isolated\":" << g.num_isolated() << ",\"raw_entries\":" << st.raw_entries
                  << ",\"self_loops\":" << st.self_loops << ",\"duplicate_entries\":" << st.duplicates
                  << ",\"algo\":\"greedy\",\"prune\":" << (prune ? "true" : "false")
                  << ",\"seed\":" << seed << ",\"weight_construct\":" << w_construct
                  << ",\"weight\":" << r.weight << ",\"read_s\":" << read_s
                  << ",\"time_s\":" << solve_s << ",\"time_to_best_s\":" << solve_s
                  << ",\"feasible\":" << (r.feasible ? "true" : "false") << "}" << std::endl;
        return r.feasible ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 2;
    }
}
