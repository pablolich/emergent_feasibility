# scripts/merge_prob_feasibility.jl
#
# Aggregate per-chunk CSVs written by `prob_feasibility_cell.jl`
# (under output/prob_feasibility/) into a single tidy table at
# output/prob_feasibility.csv with one row per (ensemble, n, d, p):
#
#     K_total      = sum of per-chunk K
#     n_feasible   = sum of per-chunk n_feasible
#     probability  = n_feasible / K_total
#     se           = sqrt(p (1 - p) / K_total)     (Wald)
#     n_chunks     = number of CSVs aggregated
#     seconds      = sum of per-chunk wall times
#
# Legacy un-chunked CSVs (`<e>_n<n>_d<d>.csv` from pre-p-axis runs)
# count as a single chunk and are assigned `p = missing`; aggregation
# is correct either way.
#
# Run: julia --project=. scripts/merge_prob_feasibility.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using DataFrames, CSV, Printf

const CELL_DIR = joinpath(@__DIR__, "..", "output", "prob_feasibility")
const OUT_CSV  = joinpath(@__DIR__, "..", "output", "prob_feasibility.csv")

const N_RANGE = 1:7
const D_RANGE = 1:6
const ENSEMBLES = ("kss", "taylor", "truncated", "sparse", "uniform", "taylor05")

isdir(CELL_DIR) || error("missing $(CELL_DIR) — run the sweep first")

files = sort(filter(f -> endswith(f, ".csv"), readdir(CELL_DIR; join = true)))
isempty(files) && error("no per-chunk CSVs in $(CELL_DIR)")

chunks = reduce(vcat, [CSV.read(f, DataFrame) for f in files]; cols = :union)
# Legacy chunks pre-dating the p axis have no `:p` column. Treat them as
# missing so the groupby keeps them distinct from p-tagged dense rows.
hasproperty(chunks, :p) || (chunks.p = fill(missing, nrow(chunks)))

df = combine(groupby(chunks, [:ensemble, :n, :d, :p]),
             :n_feasible => sum => :n_feasible,
             :K          => sum => :K,
             :seconds    => sum => :seconds,
             nrow        => :n_chunks)

df.probability = df.n_feasible ./ df.K
df.se          = sqrt.(df.probability .* (1 .- df.probability) ./ df.K)

sort!(df, [:ensemble, :n, :d, :p])
select!(df, [:ensemble, :n, :d, :p, :K, :n_feasible, :probability, :se, :n_chunks, :seconds])
CSV.write(OUT_CSV, df)
@printf("wrote %s  (%d cells from %d chunk files)\n", OUT_CSV, nrow(df), length(files))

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
