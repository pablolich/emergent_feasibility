# scripts/merge_selfreg.jl
#
# Aggregate per-cell CSVs from selfreg_cell.jl (under output/selfreg_cells/)
# into the two deliverable tables:
#
#   output/selfreg_summary.csv  — one row per (n, d, bbar, family), with
#       means + SEs of N_R, N_plus, N_stab, N_stab_interior; the trial-level
#       event probabilities P_f / P_stab and their binomial SEs; split and its
#       delta-method SE; stable fractions; Rule-of-3 bounds when stable roots
#       never appear; d^n; KSS predictions; pooled K, seeds, wall time; and
#       gate flags (Gate 1 at bbar=0 vs KSS closed form; Gate 2 symmetry).
#   output/selfreg_per_root.csv — concatenation of every per-cell root table.
#
# Pooling: multiple passes (different seeds) for the same (n, d, bbar) are
# pooled trial-wise — each trial is an independent ensemble draw, so summary
# means/SEs are computed over the union and are exact.
#
# Run: julia --project=. scripts/merge_selfreg.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using Statistics, Printf
using DataFrames, CSV
using RandomZooHOI

const CELL_DIR    = joinpath(@__DIR__, "..", "output", "selfreg_cells")
const SUMMARY_CSV = joinpath(@__DIR__, "..", "output", "selfreg_summary.csv")
const ROOTS_CSV   = joinpath(@__DIR__, "..", "output", "selfreg_per_root.csv")

isdir(CELL_DIR) || error("missing $(CELL_DIR) — run the sweep first")

trial_files = sort(filter(f -> occursin("selfreg_trials_", f) && endswith(f, ".csv"),
                          readdir(CELL_DIR; join = true)))
root_files  = sort(filter(f -> occursin("selfreg_roots_", f) && endswith(f, ".csv"),
                          readdir(CELL_DIR; join = true)))
isempty(trial_files) && error("no per-cell trial CSVs in $(CELL_DIR)")

trials = reduce(vcat, [CSV.read(f, DataFrame) for f in trial_files]; cols = :union)
@printf("read %d trial rows from %d files\n", nrow(trials), length(trial_files))

# ── concat per-root tables ────────────────────────────────────────────────
if !isempty(root_files)
    roots = reduce(vcat, [CSV.read(f, DataFrame) for f in root_files]; cols = :union)
    CSV.write(ROOTS_CSV, roots)
    @printf("wrote %s  (%d feasible-root rows)\n", ROOTS_CSV, nrow(roots))
end

# ── summarise trials per (n, d, bbar, family) ─────────────────────────────
se(x) = length(x) > 1 ? std(x) / sqrt(length(x)) : 0.0

# Binomial SE of a trial-level event rate. P_f and P_stab are EVENTS, not
# means: a trial holding three feasible roots of which none is stable
# contributes 1 to P_f and 0 to P_stab, and neither is recoverable from
# E[N_+] / E[N_stab].
binse(c::Integer, K::Integer) = sqrt(max((c / K) * (1 - c / K), 0.0) / K)

# Delta-method SE of the ratio split = mean(P)/mean(R) from paired per-trial
# (R = N_R, P = N_plus): Var(P̄/R̄) ≈ (P̄/R̄)²[Var(P̄)/P̄² + Var(R̄)/R̄² − 2 Cov/(P̄R̄)].
function split_se(R, P)
    K = length(R); K > 1 || return 0.0
    R̄, P̄ = mean(R), mean(P)
    (R̄ == 0 || P̄ == 0) && return 0.0
    vR, vP = var(R) / K, var(P) / K
    cRP    = cov(R, P) / K
    ratio  = P̄ / R̄
    val = ratio^2 * (vP / P̄^2 + vR / R̄^2 - 2 * cRP / (P̄ * R̄))
    return val > 0 ? sqrt(val) : 0.0
end

rows = NamedTuple[]
gkeys = [:n, :d, :bbar, :in_fixed_grid, :c_scaled]
for g in groupby(trials, gkeys; sort = true)
    n, d, bbar = g.n[1], g.d[1], g.bbar[1]
    K   = nrow(g)
    NR  = g.N_R; Np = g.N_plus; Ns = g.N_stab; Nsi = g.N_stab_interior
    mNR, mNp, mNs, mNsi = mean(NR), mean(Np), mean(Ns), mean(Nsi)
    split = mNR > 0 ? mNp / mNR : NaN

    n_tr_feas  = count(≥(1), Np)
    n_tr_stab  = count(≥(1), Ns)
    n_tr_stabi = count(≥(1), Nsi)
    # Rule-of-3 upper bound on P(trial has ≥1 stable root) when none observed.
    r3      = n_tr_stab  == 0 ? 3 / K : missing
    r3_int  = n_tr_stabi == 0 ? 3 / K : missing

    pred_NR = expected_real_roots(n, d)
    pred_Np = expected_positive_roots(n, d)
    ssplit  = split_se(NR, Np)

    # Gate flags (informative columns; the formal gate report is printed below).
    gate1_NR = abs(mNR - pred_NR) ≤ max(3 * se(NR), 0.10)
    gate1_Np = abs(mNp - pred_Np) ≤ max(3 * se(Np), 0.10)
    gate2    = abs(split - 2.0^(-n)) ≤ max(3 * ssplit, 0.02)

    push!(rows, (;
        n, d, bbar,
        in_fixed_grid = g.in_fixed_grid[1], c_scaled = g.c_scaled[1],
        n_replicates = K,
        mean_NR = mNR, se_NR = se(NR),
        mean_Nplus = mNp, se_Nplus = se(Np),
        mean_Nstab = mNs, se_Nstab = se(Ns),
        mean_Nstab_interior = mNsi, se_Nstab_interior = se(Nsi),
        split = split, se_split = ssplit,
        stable_frac          = mNp > 0 ? mNs  / mNp : NaN,
        stable_frac_interior = mNp > 0 ? mNsi / mNp : NaN,
        n_trials_with_feasible = n_tr_feas,
        Pf = n_tr_feas / K, se_Pf = binse(n_tr_feas, K),
        Pstab = n_tr_stab / K, se_Pstab = binse(n_tr_stab, K),
        Pstab_interior = n_tr_stabi / K, se_Pstab_interior = binse(n_tr_stabi, K),
        n_trials_with_stable = n_tr_stab,
        n_trials_with_stable_interior = n_tr_stabi,
        total_Nstab = sum(Ns), total_Nstab_interior = sum(Nsi),
        rule_of_3_upper = r3, rule_of_3_upper_interior = r3_int,
        d_to_n = d^n,
        predicted_NR = pred_NR, predicted_Nplus = pred_Np, two_pow_neg_n = 2.0^(-n),
        gate1_NR_ok = gate1_NR, gate1_Nplus_ok = gate1_Np, gate2_split_ok = gate2,
        seeds = join(sort(unique(g.seed)), ";"), n_passes = length(unique(g.seed)),
    ))
end

summary = sort(DataFrame(rows), [:d, :n, :bbar])
CSV.write(SUMMARY_CSV, summary)
@printf("wrote %s  (%d cells)\n", SUMMARY_CSV, nrow(summary))

# ── gate report ────────────────────────────────────────────────────────────
println("\n──────────────── HARD GATE 1 (bbar=0 reproduces KSS) ────────────────")
g0 = summary[summary.bbar .== 0.0, :]
all_g1 = all((g0.gate1_NR_ok .& g0.gate1_Nplus_ok))
for r in eachrow(sort(g0, [:d, :n]))
    ok = r.gate1_NR_ok && r.gate1_Nplus_ok
    @printf("  (n=%d, d=%d) N_R=%.3f vs %.3f | N_+=%.4f vs %.4f | K=%d | %s\n",
        r.n, r.d, r.mean_NR, r.predicted_NR, r.mean_Nplus, r.predicted_Nplus,
        r.n_replicates, ok ? "PASS" : "FAIL")
end
println(all_g1 ? "  GATE 1: PASS" : "  GATE 1: FAIL")

println("\n──────────────── HARD GATE 2 (split ≈ 2^-n for ALL bbar) ────────────")
all_g2 = all(summary.gate2_split_ok)
for nn in sort(unique(summary.n)), dd in sort(unique(summary.d))
    sub = summary[(summary.n .== nn) .& (summary.d .== dd), :]
    isempty(sub) && continue
    nbad = count(.!sub.gate2_split_ok)
    @printf("  (n=%d, d=%d) target 2^-n=%.4f | split range [%.4f, %.4f] | %d/%d bbar off-gate\n",
        nn, dd, 2.0^(-nn), minimum(sub.split), maximum(sub.split), nbad, nrow(sub))
end
println(all_g2 ? "  GATE 2: PASS" : "  GATE 2: CHECK (some cells off-gate — inspect MC error vs K)")

println("\n──────────────── E[N_stab_interior] n-trend for d>4 (the key read) ──")
println("  (co-emergence = this turning UP with n at the supply-growing d's)")
for dd in sort(unique(summary[summary.d .> 4, :d]))
    dsub = summary[(summary.d .== dd) .& summary.in_fixed_grid, :]
    isempty(dsub) && continue
    @printf("  ── d=%d  (supply (√d/2)^n = %.3f^n) ──\n", dd, sqrt(dd) / 2)
    for bb in sort(unique(dsub.bbar))
        sub = sort(dsub[dsub.bbar .== bb, :], :n)
        trend = join([@sprintf("n%d:%.4f±%.4f", r.n, r.mean_Nstab_interior, r.se_Nstab_interior)
                      for r in eachrow(sub)], "  ")
        @printf("    bbar=%6.2f | %s\n", bb, trend)
    end
end
