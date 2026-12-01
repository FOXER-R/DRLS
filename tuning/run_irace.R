# The tuning for the paper used solver version v3e, which differs from the final
# version only in the defaults that this tuning produced and in the --trace option.
# Usage (from drdp/tuning):
#   Rscript run_irace.R <maxExperiments> <seconds per run> <parallel> <solver exe>
# Writes exec/irace.Rdata (full log) and prints the elite configurations.
args <- commandArgs(trailingOnly = TRUE)
budget <- if (length(args) >= 1) args[1] else "1200"
Sys.setenv(DRDP_TUNE_TIME = if (length(args) >= 2) args[2] else "10")
par <- if (length(args) >= 3) args[3] else "4"
Sys.setenv(DRDP_LS_EXE = normalizePath(if (length(args) >= 4) args[4] else "../build/drdp_ls.exe"))
dir.create("exec", showWarnings = FALSE)
cat("solver:", Sys.getenv("DRDP_LS_EXE"), " seconds/run:", Sys.getenv("DRDP_TUNE_TIME"),
    " budget:", budget, " parallel:", par, "\n")
irace::irace_cmdline(c("--scenario", "scenario.txt", "--max-experiments", budget, "--parallel", par))
