// drdp_check <graph> <labeling>
// Exit code: 0 feasible DRDF, 1 not a DRDF, 2 usage or input error.
#include <exception>
#include <iostream>

#include "drdf.hpp"
#include "graph.hpp"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: drdp_check <graph> <labeling>\n";
        return 2;
    }
    try {
        drdp::Graph g = drdp::read_graph(argv[1]);
        drdp::Labeling f = drdp::read_labeling(argv[2]);
        drdp::CheckResult r = drdp::check_drdf(g, f);
        if (!r.error.empty()) {
            std::cout << "ERROR " << r.error << '\n';
            return 2;
        }
        if (r.feasible) {
            std::cout << "FEASIBLE weight=" << r.weight << '\n';
            return 0;
        }
        std::cout << "INFEASIBLE weight=" << r.weight << " violations=" << r.num_violations
                  << " examples(1-based)=";
        for (size_t i = 0; i < r.examples.size(); ++i)
            std::cout << (i ? "," : "") << r.examples[i] + 1;
        std::cout << '\n';
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 2;
    }
}
