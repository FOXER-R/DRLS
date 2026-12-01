#include "drdf.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace drdp {

CheckResult check_drdf(const Graph& g, const Labeling& f, size_t max_examples) {
    CheckResult r;
    if (static_cast<int64_t>(f.size()) != g.n) {
        r.error = "labeling has " + std::to_string(f.size()) + " values, graph has " +
                  std::to_string(g.n) + " vertices";
        return r;
    }
    for (int v = 0; v < g.n; ++v) {
        if (f[v] < 0 || f[v] > 3) {
            r.error = "vertex " + std::to_string(v + 1) + " has value " + std::to_string(f[v]);
            return r;
        }
        r.weight += f[v];
    }
    for (int v = 0; v < g.n; ++v) {
        if (f[v] >= 2) continue;
        int twos = 0, threes = 0;
        for (const int* p = g.nbr_begin(v); p != g.nbr_end(v); ++p) {
            if (f[*p] == 2) ++twos;
            if (f[*p] == 3) ++threes;
        }
        bool ok = (f[v] == 0) ? (threes >= 1 || twos >= 2) : (threes + twos >= 1);
        if (!ok) {
            ++r.num_violations;
            if (r.examples.size() < max_examples) r.examples.push_back(v);
        }
    }
    r.feasible = (r.num_violations == 0);
    return r;
}

Labeling read_labeling(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::string line;
    std::stringstream body;
    while (std::getline(in, line)) {
        size_t k = line.find_first_not_of(" \t\r");
        if (k == std::string::npos) continue;
        if (line[k] == 'c' || line[k] == '#') continue;
        body << line << '\n';
    }
    int64_t n;
    if (!(body >> n) || n < 0) throw std::runtime_error(path + ": missing vertex count");
    Labeling f(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
        if (!(body >> f[i])) throw std::runtime_error(path + ": fewer than n values");
    int extra;
    if (body >> extra) throw std::runtime_error(path + ": more than n values");
    return f;
}

void write_labeling(const std::string& path, const Labeling& f, const std::string& comment) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path);
    if (!comment.empty()) out << "c " << comment << '\n';
    out << f.size() << '\n';
    for (size_t i = 0; i < f.size(); ++i) out << f[i] << ((i + 1) % 40 == 0 ? '\n' : ' ');
    out << '\n';
}

}  // namespace drdp
