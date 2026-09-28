# scripts/merge_prob_feasibility.jl
#
# Aggregate per-chunk CSVs written by `prob_feasibility_cell.jl`
# (under output/prob_feasibility/) into a single tidy table at
# output/prob_feasibility.csv with one row per cell, where a cell is
# (ensemble, n, d, p, b_growth, b_inter, mu_growth, mu_inter):
#
#     K_total      = sum of per-chunk K
#     n_feasible   = sum of per-chunk n_feasible
#     probability  = n_feasible / K_total
#     se           = sqrt(p (1 - p) / K_total)     (Wald)
#     n_chunks     = number of CSVs aggregated
#     seconds      = sum of per-chunk wall times
#
# If output/prob_feasibility_trials/ exists, its per-trial rows are also
# concatenated (no aggregation) into output/prob_feasibility_trials.csv.
# That file is the input to a paired comparison between cells: under the
# CRN seed policy sibling (b_growth, b_inter) cells at one (n, d) share a
# seed, so joining on (n, d, seed, trial) lines up trials that saw the same
# coefficient draw, and the 2x2 table of joint outcomes gives the paired
# (McNemar) SE the aggregate cannot.
#
# Legacy un-chunked CSVs (`<e>_n<n>_d<d>.csv` from pre-p-axis runs)
# count as a single chunk and are assigned `p = missing`; aggregation
# is correct either way. The sign/mean axes are handled the same way.
#
# The group key must name EVERY axis that distinguishes a cell. The nine
# (b_growth, b_inter) cells of the R2.4 grid share (ensemble, n, d, p), so
# grouping on that alone would sum their `n_feasible` into one row — a
# feasibility averaged across biases, reported with an SE computed on 9K
# trials, with no error raised anywhere. `(s_growth, s_inter)` is on the
# key for the same reason: R3.3's C3 and C4 differ from each other in the
# bias and mean too, but a pair of cells separated by scale ALONE (the
# variance-sensitivity check that moment-matching invites) would otherwise
# pool silently.
#
# Run: julia --project=. scripts/merge_prob_feasibility.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using DataFrames, CSV, Printf

const CELL_DIR   = joinpath(@__DIR__, "..", "output", "prob_feasibility")
const OUT_CSV    = joinpath(@__DIR__, "..", "output", "prob_feasibility.csv")
const TRIAL_DIR  = joinpath(@__DIR__, "..", "output", "prob_feasibility_trials")
const TRIAL_CSV  = joinpath(@__DIR__, "..", "output", "prob_feasibility_trials.csv")

const N_RANGE = 1:7
const D_RANGE = 1:6
const ENSEMBLES = ("kss", "taylor", "truncated", "sparse", "uniform",
                   "taylor05", "signed")
const GROUP_KEY = [:ensemble, :n, :d, :p,
                   :b_growth, :b_inter, :mu_growth, :mu_inter,
                   :s_growth, :s_inter]

isdir(CELL_DIR) || error("missing $(CELL_DIR) — run the sweep first")

files = sort(filter(f -> endswith(f, ".csv"), readdir(CELL_DIR; join = true)))
isempty(files) && error("no per-chunk CSVs in $(CELL_DIR)")

chunks = reduce(vcat, [CSV.read(f, DataFrame) for f in files]; cols = :union)
# `cols = :union` already fills `missing` for a column some files lack, so
# these guards only cover the all-legacy case: no file on disk has the axis
# at all. `groupby` defaults to `skipmissing = false`, so legacy rows form
# their own group rather than vanishing.
for col in GROUP_KEY
    hasproperty(chunks, col) || (chunks[!, col] = fill(missing, nrow(chunks)))
end
df = combine(groupby(chunks, GROUP_KEY),
             :n_feasible => sum => :n_feasible,
             :K          => sum => :K,
             :seconds    => sum => :seconds,
             nrow        => :n_chunks)

df.probability = df.n_feasible ./ df.K
df.se          = sqrt.(df.probability .* (1 .- df.probability) ./ df.K)

sort!(df, GROUP_KEY)
select!(df, [GROUP_KEY; [:K, :n_feasible, :probability, :se, :n_chunks, :seconds]])
CSV.write(OUT_CSV, df)
@printf("wrote %s  (%d cells from %d chunk files)\n", OUT_CSV, nrow(df), length(files))

# Per-trial rows: concatenated, never aggregated. (seed, trial) is unique
# within a cell because chunks of one cell carry different seeds.
if isdir(TRIAL_DIR)
    tfiles = sort(filter(f -> endswith(f, ".csv"), readdir(TRIAL_DIR; join = true)))
    if !isempty(tfiles)
        trials = reduce(vcat, [CSV.read(f, DataFrame) for f in tfiles]; cols = :union)
        CSV.write(TRIAL_CSV, trials)
        @printf("wrote %s  (%d trial rows from %d files)\n",
                TRIAL_CSV, nrow(trials), length(tfiles))
    end
end

# Coverage matrix: which (ensemble, n, d) cells are present? (p is summarised
# separately below.)
println("\ncoverage (rows = ensemble × d, cols = n):")
print("        ")
for n in N_RANGE
    @printf("n=%d ", n)
end
println()
for ens in ENSEMBLES, d in D_RANGE
    @printf("%-6s d=%d  ", ens, d)
    for n in N_RANGE
        present = any((df.ensemble .== ens) .& (df.n .== n) .& (df.d .== d))
        print(present ? " ✓  " : " ·  ")
    end
    println()
end

# p coverage for the sparse ensemble
if any(df.ensemble .== "sparse")
    ps = sort(unique(skipmissing(df.p[df.ensemble .== "sparse"])))
    @printf("\nsparse p-axis: %s\n", join(string.(ps), ", "))
end

# (b_growth, b_inter) coverage for the signed ensemble — the axis the
# coverage matrix above collapses over.
if any(df.ensemble .== "signed")
    sub = df[df.ensemble .== "signed", :]
    println("\nsigned (b_growth, b_inter) grid (cells = (n, d) pairs present):")
    bgs = sort(unique(skipmissing(sub.b_growth)))
    bis = sort(unique(skipmissing(sub.b_inter)); rev = true)
    print("            ")
    for bg in bgs
        @printf("bg=%-5.2f ", bg)
    end
    println()
    for bi in bis
        @printf("bi=%-5.2f   ", bi)
        for bg in bgs
            k = count(r -> !ismissing(r.b_growth) && !ismissing(r.b_inter) &&
                           r.b_growth == bg && r.b_inter == bi, eachrow(sub))
            @printf("%-8d ", k)
        end
        println()
    end
end
