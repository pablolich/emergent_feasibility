# scripts/pf_vs_pstab.jl
#
# Feasibility vs. stable feasibility (R3.1), on the cells where BOTH are
# measured. Reads the two merged tables and writes one figure-ready CSV:
#
#   output/selfreg_summary.csv   — bbar = 0 rows ONLY. bbar = 0 is plain KSS
#                                  (selfreg.jl: the knob is a mean on the
#                                  x_i^2 coefficient, zero recovers the
#                                  ensemble exactly), and those cells enumerate
#                                  every feasible root and classify each one,
#                                  so P_f and P_stab come from the SAME trials
#                                  and their difference is paired.
#   output/prob_feasibility.csv  — the paper's independent kss sweep, joined in
#                                  as `Pf_sweep` (K = 1000, early-stopped, so
#                                  it carries P_f but no root count). Agreement
#                                  between `Pf` and `Pf_sweep` is the check
#                                  that the stability cells sit on the same
#                                  ensemble as the published figure.
#
# Writes output/pf_vs_pstab.csv. Rendered by figures/scripts/pf_vs_pstab.py.
#
# Run: julia --project=. scripts/pf_vs_pstab.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using Printf
using DataFrames, CSV

const SUMMARY_CSV = joinpath(@__DIR__, "..", "output", "selfreg_summary.csv")
const SWEEP_CSV   = joinpath(@__DIR__, "..", "output", "prob_feasibility.csv")
const OUT_CSV     = joinpath(@__DIR__, "..", "output", "pf_vs_pstab.csv")

isfile(SUMMARY_CSV) || error("missing $(SUMMARY_CSV) — run scripts/merge_selfreg.jl first")

summary = CSV.read(SUMMARY_CSV, DataFrame)
"Pf" in names(summary) ||
    error("$(SUMMARY_CSV) predates the P_f/P_stab columns — re-run scripts/merge_selfreg.jl")

base = summary[summary.bbar .== 0.0, :]
isempty(base) && error("no bbar = 0 cells in $(SUMMARY_CSV)")

out = select(base, :n, :d,
             :n_replicates => :K,
             :mean_NR, :se_NR, :mean_Nplus, :se_Nplus, :mean_Nstab, :se_Nstab,
             :mean_Nstab_interior, :se_Nstab_interior,
             :stable_frac, :stable_frac_interior,
             :n_trials_with_feasible, :n_trials_with_stable,
             :Pf, :se_Pf, :Pstab, :se_Pstab, :Pstab_interior, :se_Pstab_interior,
             :predicted_NR, :predicted_Nplus)

# Rule-of-3 upper bound wherever no trial produced a stable feasible root: the
# point estimate is 0 and only a bound is honest.
out.Pstab_upper = [r.n_trials_with_stable == 0 ? 3 / r.K : missing for r in eachrow(out)]

# ── join the published sweep's P_f (independent seeds, K = 1000) ───────────
if isfile(SWEEP_CSV)
    sweep = CSV.read(SWEEP_CSV, DataFrame)
    kss = sweep[sweep.ensemble .== "kss", :]
    sw = combine(groupby(kss, [:n, :d]),
                 :K => sum => :K_sweep,
                 :n_feasible => sum => :nf_sweep)
    sw.Pf_sweep    = sw.nf_sweep ./ sw.K_sweep
    sw.se_Pf_sweep = sqrt.(max.(sw.Pf_sweep .* (1 .- sw.Pf_sweep), 0.0) ./ sw.K_sweep)
    out = leftjoin(out, select(sw, :n, :d, :K_sweep, :Pf_sweep, :se_Pf_sweep),
                   on = [:n, :d])
else
    @warn "missing $(SWEEP_CSV) — writing without the independent P_f column"
end

sort!(out, [:d, :n])
CSV.write(OUT_CSV, out)
@printf("wrote %s  (%d cells)\n", OUT_CSV, nrow(out))

# ── console read: is stability, not feasibility, the binding constraint? ───
println("\n     n   d       K      P_f    P_stab   P_f(sweep)   E[N_+]  E[N_stab]  stable frac")
for r in eachrow(out)
    pf_sw = ismissing(get(r, :Pf_sweep, missing)) ? "     —   " :
            @sprintf("%8.3f  ", r.Pf_sweep)
    @printf("  %3d %3d %7d %8.3f %9.4f %s %8.3f %9.4f %9.4f\n",
            r.n, r.d, r.K, r.Pf, r.Pstab, pf_sw, r.mean_Nplus, r.mean_Nstab, r.stable_frac)
end

println("\nn-trend at fixed d (the R3.1 read: E[N_+] up, E[N_stab] down):")
for dd in sort(unique(out.d))
    sub = sort(out[out.d .== dd, :], :n)
    nrow(sub) ≥ 2 || continue
    f = join([@sprintf("n%d:%.3f", r.n, r.mean_Nplus) for r in eachrow(sub)], " ")
    s = join([@sprintf("n%d:%.4f", r.n, r.mean_Nstab) for r in eachrow(sub)], " ")
    @printf("  d=%d  E[N_+]  %s\n        E[N_st] %s\n", dd, f, s)
end
