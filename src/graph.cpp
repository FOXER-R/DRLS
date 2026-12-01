#include "graph.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace drdp {

int Graph::max_degree() const {
    int d = 0;
    for (int v = 0; v < n; ++v) d = std::max(d, degree(v));
    return d;
}

int Graph::num_isolated() const {
    int c = 0;
    for (int v = 0; v < n; ++v) c += (degree(v) == 0);
    return c;
}

std::string base_name(const std::string& path) {
    size_t p = path.find_last_of("/\\");
    return p == std::string::npos ? path : path.substr(p + 1);
}

Graph build_graph(int n, std::vector<std::pair<int, int>> edges, ReadStats* stats) {
    ReadStats st;
    st.raw_entries = static_cast<int64_t>(edges.size());
    size_t w = 0;
    for (size_t i = 0; i < edges.size(); ++i) {
        int u = edges[i].first, v = edges[i].second;
        if (u < 0 || v < 0 || u >= n || v >= n) throw std::runtime_error("vertex id out of range");
        if (u == v) {
            ++st.self_loops;
            continue;
        }
        if (u > v) std::swap(u, v);
        edges[w++] = {u, v};
    }
    edges.resize(w);
    std::sort(edges.begin(), edges.end());
    auto last = std::unique(edges.begin(), edges.end());
    st.duplicates = static_cast<int64_t>(edges.end() - last);
    edges.erase(last, edges.end());

    Graph g;
    g.n = n;
    g.offset.assign(static_cast<size_t>(n) + 1, 0);
    for (const auto& e : edges) {
        ++g.offset[e.first + 1];
        ++g.offset[e.second + 1];
    }
    for (int v = 0; v < n; ++v) g.offset[v + 1] += g.offset[v];
    g.adj.resize(2 * edges.size());
    std::vector<int64_t> pos(g.offset.begin(), g.offset.end() - 1);
    // Edges are sorted by (u, v) with u < v, so each list comes out sorted:
    // v receives its smaller neighbours first (in order), then its larger ones.
    for (const auto& e : edges) {
        g.adj[pos[e.first]++] = e.second;
        g.adj[pos[e.second]++] = e.first;
    }
    if (stats) *stats = st;
    return g;
}

namespace {

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    in.seekg(0, std::ios::end);
    std::streamoff size = in.tellg();
    in.seekg(0, std::ios::beg);
    std::string data(static_cast<size_t>(size), '\0');
    if (size > 0) in.read(&data[0], size);
    return data;
}

class LineReader {
public:
    explicit LineReader(const std::string& s) : s_(s) {}
    bool next(std::string_view& line) {
        if (pos_ >= s_.size()) return false;
        size_t e = s_.find('\n', pos_);
        if (e == std::string::npos) e = s_.size();
        line = std::string_view(s_).substr(pos_, e - pos_);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        pos_ = e + 1;
        ++lineno_;
        return true;
    }
    size_t lineno() const { return lineno_; }

private:
    const std::string& s_;
    size_t pos_ = 0;
    size_t lineno_ = 0;
};

bool is_space(char c) { return c == ' ' || c == '\t' || c == ','; }

std::string_view skip_space(std::string_view s) {
    size_t i = 0;
    while (i < s.size() && is_space(s[i])) ++i;
    return s.substr(i);
}

// Parses one integer token; it must end at whitespace or end of line.
bool parse_int(std::string_view& s, int64_t& out) {
    s = skip_space(s);
    if (s.empty()) return false;
    const char* b = s.data();
    const char* e = b + s.size();
    auto r = std::from_chars(b, e, out);
    if (r.ec != std::errc()) return false;
    if (r.ptr != e && !is_space(*r.ptr)) return false;
    s.remove_prefix(static_cast<size_t>(r.ptr - b));
    return true;
}

std::string lower(std::string_view s) {
    std::string r(s);
    for (char& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return r;
}

[[noreturn]] void fail(const std::string& path, size_t line, const std::string& msg) {
    throw std::runtime_error(path + ":" + std::to_string(line) + ": " + msg);
}

int checked_n(int64_t n, const std::string& path) {
    if (n < 0 || n > 2000000000) throw std::runtime_error(path + ": bad vertex count");
    return static_cast<int>(n);
}

Graph read_mtx(const std::string& data, const std::string& path, ReadStats* stats) {
    LineReader lr(data);
    std::string_view line;
    lr.next(line);
    std::string header = lower(line);
    if (header.find("coordinate") == std::string::npos)
        fail(path, 1, "only MatrixMarket coordinate format is supported");
    bool have_size = false;
    while (lr.next(line)) {
        std::string_view t = skip_space(line);
        if (t.empty() || t[0] == '%') continue;
        have_size = true;
        break;
    }
    if (!have_size) fail(path, lr.lineno(), "missing size line");
    int64_t rows, cols, nnz;
    if (!parse_int(line, rows) || !parse_int(line, cols) || !parse_int(line, nnz))
        fail(path, lr.lineno(), "size line must be 'rows cols nnz'");
    // Non-square matrices occur in the ILS benchmark (ash*, illc1033, gemat1). Row and
    // column indices share one vertex range, as in the ILS reader; n = max(rows, cols)
    // equals the ILS vertex count (rows) whenever rows >= cols, and stays defined otherwise.
    int n = checked_n(std::max(rows, cols), path);
    std::vector<std::pair<int, int>> edges;
    edges.reserve(static_cast<size_t>(std::max<int64_t>(nnz, 0)));
    int64_t read = 0;
    while (read < nnz && lr.next(line)) {
        std::string_view t = skip_space(line);
        if (t.empty() || t[0] == '%') continue;
        int64_t i, j;
        // Value columns after (i, j), if any, are ignored.
        std::string_view rest = t;
        if (!parse_int(rest, i) || !parse_int(rest, j)) fail(path, lr.lineno(), "bad entry");
        if (i < 1 || i > rows || j < 1 || j > cols) fail(path, lr.lineno(), "index out of range");
        edges.emplace_back(static_cast<int>(i - 1), static_cast<int>(j - 1));
        ++read;
    }
    if (read < nnz) fail(path, lr.lineno(), "file ends before nnz entries were read");
    return build_graph(n, std::move(edges), stats);
}

Graph read_dimacs(const std::string& data, const std::string& path, ReadStats* stats) {
    LineReader lr(data);
    std::string_view line;
    int64_t n = -1;
    std::vector<std::pair<int, int>> edges;
    while (lr.next(line)) {
        std::string_view t = skip_space(line);
        if (t.empty() || t[0] == 'c' || t[0] == '%' || t[0] == '#') continue;
        if (t[0] == 'p') {
            t.remove_prefix(1);
            t = skip_space(t);
            size_t k = 0;
            while (k < t.size() && !is_space(t[k])) ++k;  // format word, e.g. "edge" or "col"
            t.remove_prefix(k);
            int64_t m;
            if (!parse_int(t, n) || !parse_int(t, m)) fail(path, lr.lineno(), "bad 'p' line");
            edges.reserve(static_cast<size_t>(std::max<int64_t>(m, 0)));
            continue;
        }
        if (t[0] == 'e' || t[0] == 'a') {
            if (n < 0) fail(path, lr.lineno(), "edge before 'p' line");
            t.remove_prefix(1);
            int64_t u, v;
            if (!parse_int(t, u) || !parse_int(t, v)) fail(path, lr.lineno(), "bad edge line");
            if (u < 1 || u > n || v < 1 || v > n) fail(path, lr.lineno(), "vertex out of range");
            edges.emplace_back(static_cast<int>(u - 1), static_cast<int>(v - 1));
            continue;
        }
        fail(path, lr.lineno(), "unexpected line in DIMACS file");
    }
    if (n < 0) fail(path, lr.lineno(), "missing 'p' line");
    return build_graph(checked_n(n, path), std::move(edges), stats);
}

Graph read_edge_list(const std::string& data, const std::string& path, ReadStats* stats) {
    LineReader lr(data);
    std::string_view line;
    std::vector<std::pair<int64_t, int64_t>> raw;
    while (lr.next(line)) {
        std::string_view t = skip_space(line);
        if (t.empty() || t[0] == '#' || t[0] == '%') continue;
        int64_t u, v;
        // Extra columns (weights, timestamps) are ignored.
        std::string_view rest = t;
        if (!parse_int(rest, u) || !parse_int(rest, v)) fail(path, lr.lineno(), "expected 'u v'");
        raw.emplace_back(u, v);
    }
    std::vector<int64_t> ids;
    ids.reserve(raw.size() * 2);
    for (const auto& e : raw) {
        ids.push_back(e.first);
        ids.push_back(e.second);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    auto index = [&](int64_t id) {
        return static_cast<int>(std::lower_bound(ids.begin(), ids.end(), id) - ids.begin());
    };
    std::vector<std::pair<int, int>> edges;
    edges.reserve(raw.size());
    for (const auto& e : raw) edges.emplace_back(index(e.first), index(e.second));
    return build_graph(checked_n(static_cast<int64_t>(ids.size()), path), std::move(edges), stats);
}

}  // namespace

Graph read_graph(const std::string& path, ReadStats* stats) {
    std::string data = read_file(path);
    LineReader lr(data);
    std::string_view line;
    bool first = true;
    while (lr.next(line)) {
        std::string_view t = skip_space(line);
        if (first && lower(t.substr(0, 14)) == "%%matrixmarket") return read_mtx(data, path, stats);
        first = false;
        if (t.empty() || t[0] == 'c' || t[0] == '#' || t[0] == '%') continue;
        if (t[0] == 'p') return read_dimacs(data, path, stats);
        break;
    }
    return read_edge_list(data, path, stats);
}

}  // namespace drdp
