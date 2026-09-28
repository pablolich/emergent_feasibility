# scripts/merge_orthant_stats.jl
#
# Pool the per-cell CSVs written by `orthant_stats_cell.jl` into two tidy
# tables, one row-set per (ensemble, n, d) cell:
#
#     output/orthant_stats.csv   one row per cell    (P2 + T1)
#     output/orthant_hist.csv    one row per orthant (P1)
#
# RECOMPUTED FROM RAW, not concatenated. Every quantity here is a ratio of sums
# over trials or a bootstrap SE, and neither pools by averaging per-chunk
# summaries: S_ratio is Σ_k S_k / Σ_k S_pred_k, whose chunk-wise mean is a
# different (and wrong) number whenever the chunks differ in size or in the law
# of N_R. So the merge rebuilds each cell's per-trial occupancy from
# output/orthant_occupancy/ + output/orthant_trials/ and re-runs the SAME
# estimators the cell script ran — `orthant_summary`, `orthant_histogram`
# in `src/orthants.jl`. One definition, two call sites, no possibility of
# drift.
#
# A single-chunk cell therefore reproduces its own per-cell CSV exactly, and
# the per-cell files stay useful on their own (inspect one cell without a
# merge).
#
# Run: julia --project=. scripts/merge_orthant_stats.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using DataFrames, CSV, Printf
using RandomZooHOI

const OUT       = joinpath(@__DIR__, "..", "output")
const OCC_DIR   = joinpath(OUT, "orthant_occupancy")
const TRIAL_DIR = joinpath(OUT, "orthant_trials")
const CELL_KEY  = [:ensemble, :n, :d]

_read_dir(dir) = begin
    isdir(dir) || error("missing $(dir) — run the sweep first")
    files = sort(filter(f -> endswith(f, ".csv"), readdir(dir; join = true)))
    isempty(files) && error("no per-cell CSVs in $(dir)")
    (reduce(vcat, [CSV.read(f, DataFrame) for f in files]; cols = :union), length(files))
end

occ_all, n_occ_files     = _read_dir(OCC_DIR)
trials_all, n_trl_files  = _read_dir(TRIAL_DIR)
@printf("read %d occupancy files (%d rows), %d trial files (%d rows)\n",
        n_occ_files, nrow(occ_all), n_trl_files, nrow(trials_all))

stats_rows = DataFrame[]
hist_rows  = DataFrame[]

for (key, trials) in pairs(groupby(trials_all, CELL_KEY))
    ensemble, n, d = key.ensemble, key.n, key.d

    # Pooled trial index. Chunks of one cell carry DIFFERENT seeds by the seed
    # rule, so (seed, trial) is unique across chunks; if it ever is not, two
    # chunks ran the same stream and pooling them would double-count identical
    # trials while halving every SE. Cheap to check, invisible if not.
    trials = sort(DataFrame(trials), [:seed, :trial])
    keys_st = collect(zip(trials.seed, trials.trial))
    allunique(keys_st) ||
        error("($ensemble, n=$n, d=$d): repeated (seed, trial) — two chunks share a stream")
    slot = Dict(k => i for (i, k) in enumerate(keys_st))
    K    = nrow(trials)

    occupancy = [Dict{Int,Int}() for _ in 1:K]
    sub = occ_all[(occ_all.ensemble .== ensemble) .& (occ_all.n .== n) .& (occ_all.d .== d), :]
    for r in eachrow(sub)
        i = get(slot, (r.seed, r.trial), nothing)
        i === nothing &&
            error("($ensemble, n=$n, d=$d): occupancy row (seed=$(r.seed), trial=$(r.trial)) " *
                  "has no matching trial row — the two tables are from different runs")
        occupancy[i][r.orthant] = get(occupancy[i], r.orthant, 0) + r.count
    end

    res = (; n, d, occupancy,
             n_paths       = trials.n_paths,
             n_success     = trials.n_success,
             n_real        = trials.n_real,
             min_abs_coord = trials.min_abs_coord)
    st   = orthant_summary(res)
    hist = orthant_histogram(n, occupancy)

    label(m) = (ensemble = fill(ensemble, m), n = fill(n, m), d = fill(d, m))
    n_chunks = length(unique(trials.seed))
    push!(stats_rows, DataFrame(; label(1)..., n_chunks = [n_chunks],
                                (k => [v] for (k, v) in pairs(st))...))
    push!(hist_rows, hcat(DataFrame(; label(length(hist))...), DataFrame(hist)))

    @printf("%-12s n=%d d=%d  K=%-5d chunks=%d  S=%.3f±%.3f  D=%.3f±%.3f  Pf_emp=%.3f  err_indep=%+.3f  err_jensen=%+.3f\n",
            ensemble, n, d, K, n_chunks, st.S_ratio, st.S_ratio_se,
            st.D_ratio, st.D_ratio_se, st.Pf_emp, st.err_indep, st.err_jensen)
end

for (rows, name) in ((stats_rows, "orthant_stats.csv"),
                     (hist_rows,  "orthant_hist.csv"))
    df = sort(reduce(vcat, rows; cols = :union), CELL_KEY)
    path = joinpath(OUT, name)
    CSV.write(path, df)
    @printf("wrote %s  (%d rows)\n", path, nrow(df))
end

# Coverage: which (ensemble, n, d) cells are present, and how many trials each
# carries. Heterogeneous K across cells is expected — the cost model tapers K
# as cells get expensive, and every estimator here pools trial-wise.
stats = reduce(vcat, stats_rows; cols = :union)
ns = sort(unique(stats.n)); ds = sort(unique(stats.d))
println("\ncoverage (K per cell; rows = ensemble × d, cols = n):")
print("               ")
for n in ns
    @printf("n=%-6d ", n)
end
println()
for ens in sort(unique(stats.ensemble)), d in ds
    @printf("%-11s d=%d  ", ens, d)
    for n in ns
        i = findfirst(r -> r.ensemble == ens && r.n == n && r.d == d, eachrow(stats))
        i === nothing ? print("   ·     ") : @printf("%-8d ", stats.K[i])
    end
    println()
end

# Threats to validity, cell by cell: any lost path biases everything
# conditioned on N_R, and any root sitting on x_i ≈ 0 has an orthant decided by
# the tolerance rather than the geometry. Silence here is the expected result.
bad = stats[(stats.fail_rate .> 0) .| (stats.boundary_frac .> 0), :]
if nrow(bad) > 0
    println("\ncells with lost paths or boundary-adjacent roots:")
    for r in eachrow(bad)
        @printf("  %-12s n=%d d=%d  fail_rate=%.4f  boundary_frac=%.4f  S_ratio %.3f -> %.3f (clean, K=%d)\n",
                r.ensemble, r.n, r.d, r.fail_rate, r.boundary_frac,
                r.S_ratio, r.S_ratio_clean, r.K_clean)
    end
else
    println("\nno lost paths, no boundary-adjacent roots in any cell.")
end

# Control: the P_f measured here must agree WITHIN SE with the KSS cells
# already in output/prob_feasibility.csv (plan §2.6). Statistical, never
# bit-exact — that sweep used per-ensemble seed offsets and this study a
# different master seed, deliberately, so agreement is evidence rather than a
# tautology. A cell that disagrees means the enumeration or the orthant
# convention is wrong, which every statistic above then inherits.
const REF_CSV = joinpath(OUT, "prob_feasibility.csv")

# In a function, not at top level: a bare `for` opens a soft scope, where
# accumulating into a global is a warning in Julia 1.12 and an error in the
# body that reads it back.
function cross_check(stats, ref_csv)
    if !isfile(ref_csv)
        println("\ncontrol skipped: no $(ref_csv) — run merge_prob_feasibility.jl first")
        return
    end
    ref = CSV.read(ref_csv, DataFrame)
    ref = ref[ref.ensemble .== "kss", :]
    println("\ncontrol — Pf_emp (kss arm) vs output/prob_feasibility.csv:")
    n_checked = 0
    n_off     = 0
    for r in eachrow(stats[stats.ensemble .== "kss", :])
        i = findfirst(x -> x.n == r.n && x.d == r.d, eachrow(ref))
        i === nothing && continue
        n_checked += 1
        se = sqrt(r.Pf_emp_se^2 + ref.se[i]^2)
        z  = iszero(se) ? 0.0 : (r.Pf_emp - ref.probability[i]) / se
        abs(z) > 3 && (n_off += 1)
        @printf("  n=%d d=%d  here=%.3f±%.3f  sweep=%.3f±%.3f  z=%+.2f%s\n",
                r.n, r.d, r.Pf_emp, r.Pf_emp_se, ref.probability[i], ref.se[i], z,
                abs(z) > 3 ? "   <-- DISAGREES" : "")
    end
    n_checked == 0 ?
        println("  (no overlapping (n, d) cells)") :
        @printf("  %d/%d cells beyond 3 SE\n", n_off, n_checked)
    return
end

cross_check(stats, REF_CSV)

# D saturates once N_R >> 2^n, where it stops being informative about B. Flag
# it rather than dropping it: S is reported everywhere and does not saturate.
hot = stats[stats.D_coverage .> 0.8, :]
if nrow(hot) > 0
    println("\nD saturated (>80% of orthants occupied) — read S, not D, in:")
    for r in eachrow(hot)
        @printf("  %-12s n=%d d=%d  coverage=%.2f\n", r.ensemble, r.n, r.d, r.D_coverage)
    end
end
