Diagnostic runs with the frozen solver bin_snap/v4 (2026-11-30, idle machine), quoted in the
paper (Sections 5.5 and 5.6). Each *.err file holds the --debug-every lines (stderr), each
*.out the final JSON line (stdout). Seed 1 everywhere.

diag_dblp_weighted   drdp_ls com-dblp.ungraph.mtx --seed 1 --time 600 --max-steps 60000 --debug-every 6000
                         --decrease-unweighted-min-n 0      (decreases scored with weights)
diag_dblp_unweighted drdp_ls com-dblp.ungraph.mtx --seed 1 --time 600 --max-steps 60000 --debug-every 6000
                         (default: unweighted decreases, since n >= 100000)
diag_rgg_5000        drdp_ls rgg_5000.mtx --seed 1 --time 600 --max-steps 100000 --debug-every 10000 --no-redundant
diag_cl_5000         drdp_ls cl_5000.mtx  --seed 1 --time 600 --max-steps 100000 --debug-every 10000 --no-redundant

Fields used:
  "mean unweighted loss"  average unweighted deficiency increase of the decreases chosen in the
                          window (infeasible iterations)
  "uncovered"             vertices with positive deficiency at the reporting point
  "global has zero-loss"  share of decrease steps in which some non-tabu decrease over all
                          movable vertices is lossless (only computed when |movable| <= 5000)
  "sample has zero-loss"  the same for a BMS sample of the size used by the search (B = 90)
  "sample worse than global"  share of steps in which the sampled choice is worse than the
                          best decrease over all candidates
The percentages quoted in the paper for rgg/cl are the means over the ten reporting windows.
