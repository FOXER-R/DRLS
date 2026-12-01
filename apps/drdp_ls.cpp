// drdp_ls <graph> [--seed S] [--time T] [--max-steps K] [--bms B] [--bms-frac F] [--no-cc]
//         [--no-weights] [--no-reduce] [--no-twins] [--no-dominance] [--max-check-degree D]
//         [--no-absorb] [--binary-score] [--verify] [--debug-every K] [--out FILE] [--trace FILE]
// --no-reduce turns off rule R2 only; R3 and R4 have their own switches (reduce.hpp).
// Prints one JSON line. The best solution is re-checked from scratch before printing;
// exit code 1 if that check fails (a bug).
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "drdf.hpp"
#include "graph.hpp"
#include "ls.hpp"

namespace {

std::string json_escape(const std::string& s) {
    std::string r;
    for (char c : s) {
        if (c == '"' || c == '\\') r += '\\';
        r += c;
    }
    return r;
}

const char* kUsage =
    "usage: drdp_ls <graph> [--seed S] [--time T] [--max-steps K] [--bms B] [--bms-frac F] [--no-cc]\n"
    "               [--no-weights] [--no-reduce] [--no-twins] [--no-dominance] [--max-check-degree D]\n"
    "               [--no-absorb] [--binary-score] [--add-first] [--no-redundant]\n"
    "               [--forget-avg G] [--forget-rho R] [--reload-uncovered K] [--repair-tries T]\n"
    "               [--repair-slack S] [--verify]\n"
    "               [--debug-every K]\n"
    "               [--out FILE] [--trace FILE|auto]\n";

}  // namespace

int main(int argc, char** argv) {
    std::string graph_path, out_path, trace_path;
    drdp::LsOptions opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error("missing value after " + a);
            return argv[++i];
        };
        try {
            if (a == "--seed") opt.seed = std::strtoull(next(), nullptr, 10);
            else if (a == "--time") opt.time_limit = std::atof(next());
            else if (a == "--max-steps") opt.max_steps = std::atoll(next());
            else if (a == "--bms") opt.bms_samples = std::atoi(next());
            else if (a == "--bms-frac") opt.bms_frac = std::atof(next());
            else if (a == "--no-cc") opt.use_cc = false;
            else if (a == "--no-weights") opt.use_weights = false;
            else if (a == "--no-reduce") opt.use_reductions = false;
            else if (a == "--no-twins") opt.use_twins = false;
            else if (a == "--no-dominance") opt.use_dominance = false;
            else if (a == "--max-check-degree") opt.max_check_degree = std::atoi(next());
            else if (a == "--no-absorb") opt.use_absorb = false;
            else if (a == "--binary-score") opt.binary_score = true;
            else if (a == "--add-first") opt.add_first = true;
            else if (a == "--no-redundant") opt.track_redundant = false;
            else if (a == "--forget-avg") opt.forget_avg = std::atof(next());
            else if (a == "--forget-rho") opt.forget_rho = std::atof(next());
            else if (a == "--reload-uncovered") opt.reload_uncovered = std::atoi(next());
            else if (a == "--repair-tries") opt.repair_tries = std::atoi(next());
            else if (a == "--repair-slack") opt.repair_slack = std::atoi(next());
            else if (a == "--repair-pick") opt.repair_pick = std::atoi(next());
            else if (a == "--decrease-unweighted") opt.decrease_unweighted = true;
            else if (a == "--decrease-unweighted-min-n") opt.decrease_unweighted_min_n = std::atoi(next());
            else if (a == "--drift-threshold") opt.drift_threshold = std::atoi(next());
            else if (a == "--switch-after") opt.switch_after = std::atoll(next());
            else if (a == "--unweighted-first") opt.unweighted_first = std::atof(next());
            else if (a == "--bump-targets") opt.bump_targets_only = true;
            else if (a == "--damage-slack") opt.damage_slack = std::atof(next());
            else if (a == "--verify") opt.verify = true;
            else if (a == "--debug-every") opt.debug_every = std::atoll(next());
            else if (a == "--out") out_path = next();
            else if (a == "--trace") trace_path = next();
            else if (graph_path.empty() && a.rfind("--", 0) != 0) graph_path = a;
            else throw std::runtime_error("unknown argument " + a);
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n' << kUsage;
            return 2;
        }
    }
    if (graph_path.empty() || opt.bms_samples < 1) {
        std::cerr << kUsage;
        return 2;
    }
    try {
        drdp::ReadStats st;
        drdp::Graph g = drdp::read_graph(graph_path, &st);
        drdp::LsResult res = drdp::local_search(g, opt);
        drdp::CheckResult r = drdp::check_drdf(g, res.best);
        std::string name = drdp::base_name(graph_path);
        if (!out_path.empty())
            drdp::write_labeling(out_path, res.best,
                                 "instance=" + name + " algo=ls seed=" + std::to_string(opt.seed) +
                                     " weight=" + std::to_string(r.weight));
        // "--trace auto" writes the trace next to the labeling (<out>.trace), so a batch runner
        // that only sets --out per run still gets one trace file per run.
        if (trace_path == "auto") trace_path = out_path.empty() ? std::string() : out_path + ".trace";
        if (!trace_path.empty()) {
            std::ofstream tr(trace_path);
            tr.precision(9);  // seconds with sub-millisecond resolution
            for (const auto& p : res.trace) tr << p.first << ' ' << p.second << '\n';
            if (!tr) throw std::runtime_error("cannot write trace file " + trace_path);
        }
        std::cout << "{\"instance\":\"" << json_escape(name) << "\",\"n\":" << g.n
                  << ",\"m\":" << g.num_edges() << ",\"algo\":\"ls\",\"seed\":" << opt.seed
                  << ",\"time_limit\":" << opt.time_limit << ",\"bms\":" << opt.bms_samples
                  << ",\"bms_frac\":" << opt.bms_frac
                  << ",\"cc\":" << (opt.use_cc ? "true" : "false")
                  << ",\"weights\":" << (opt.use_weights ? "true" : "false")
                  << ",\"reduce\":" << (opt.use_reductions ? "true" : "false")
                  << ",\"twins\":" << (opt.use_twins ? "true" : "false")
                  << ",\"dominance\":" << (opt.use_dominance ? "true" : "false")
                  << ",\"fixed_vertices\":" << res.fixed_vertices << ",\"r2_fixed\":" << res.r2_fixed
                  << ",\"twin_zero\":" << res.twin_zero << ",\"no_three\":" << res.no_three
                  << ",\"reduce_time_s\":" << res.reduce_time
                  << ",\"absorb\":" << (opt.use_absorb ? "true" : "false")
                  << ",\"binary_score\":" << (opt.binary_score ? "true" : "false")
                  << ",\"add_first\":" << (opt.add_first ? "true" : "false")
                  << ",\"redundant\":" << (opt.track_redundant ? "true" : "false")
                  << ",\"forget_avg\":" << opt.forget_avg << ",\"forget_rho\":" << opt.forget_rho
                  << ",\"forget_events\":" << res.forget_events
                  << ",\"reload_uncovered\":" << opt.reload_uncovered << ",\"reloads\":" << res.reloads
                  << ",\"repair_tries\":" << opt.repair_tries << ",\"repair_slack\":" << opt.repair_slack
                  << ",\"repair_pick\":" << opt.repair_pick
                  << ",\"decrease_unweighted\":" << (opt.decrease_unweighted ? "true" : "false")
                  << ",\"decrease_unweighted_min_n\":" << opt.decrease_unweighted_min_n
                  << ",\"drift_threshold\":" << opt.drift_threshold
                  << ",\"unweighted_decreases\":" << res.unweighted_decreases
                  << ",\"switch_after\":" << opt.switch_after << ",\"unweighted_first\":" << opt.unweighted_first
                  << ",\"mode_switches\":" << res.mode_switches
                  << ",\"bump_targets\":" << (opt.bump_targets_only ? "true" : "false")
                  << ",\"damage_slack\":" << opt.damage_slack
                  << ",\"absorb_moves\":" << res.absorb_moves << ",\"absorb_gain\":" << res.absorb_gain
                  << ",\"initial_weight\":" << res.initial_weight << ",\"weight\":" << r.weight
                  << ",\"time_to_best_s\":" << res.time_to_best << ",\"time_s\":" << res.total_time
                  << ",\"steps\":" << res.steps
                  << ",\"feasible\":" << (r.feasible ? "true" : "false") << "}" << std::endl;
        return r.feasible ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 2;
    }
}
