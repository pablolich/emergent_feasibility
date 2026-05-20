# scripts/feasibility_kss_vs_taylor.jl
#
# Side-by-side Monte Carlo estimate of P(N_R+ ≥ 1) for the KSS and Taylor
# variance schedules across an (n, d) grid. Writes one row per cell to
# output/feasibility_kss_vs_taylor.csv. Feeds figures/scripts/feasibility_kss_vs_taylor.py.
#
# Run: julia --project=. -t auto scripts/feasibility_kss_vs_taylor.jl
# CLI: julia ... feasibility_kss_vs_taylor.jl <n_range> <d_range> [K]

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using Random, Printf, Statistics
using DataFrames, CSV
using RandomZooHOI

function _parse_range(s::AbstractString)
    parts = split(s, ":")
    length(parts) == 1 && return parse(Int, parts[1]):parse(Int, parts[1])
    length(parts) == 2 && return parse(Int, parts[1]):parse(Int, parts[2])
    throw(ArgumentError("range spec must be 'a' or 'a:b', got $s"))
end

const SEED    = 20260519
const N_RANGE = length(ARGS) ≥ 1 ? _parse_range(ARGS[1]) : 1:5
const D_RANGE = length(ARGS) ≥ 2 ? _parse_range(ARGS[2]) : 2:4
const K       = length(ARGS) ≥ 3 ? parse(Int, ARGS[3])   : 200
const OUT_CSV = joinpath(@__DIR__, "..", "output", "feasibility_kss_vs_taylor.csv")

rows = NamedTuple[]
for d in D_RANGE, n in N_RANGE
    rng_k = MersenneTwister(SEED + 10n + d)
    rng_t = MersenneTwister(SEED + 10n + d + 1000)
    t0 = time()
    r_kss = prob_feasibility(n, d; trials = K, rng = rng_k)
    r_tay = prob_feasibility(n, d; trials = K, rng = rng_t,
                              variance_schedule = taylor_variance)
    dt = time() - t0
    push!(rows, (
        n             = n,
        d             = d,
        K             = K,
        p_kss         = r_kss.probability,
        se_kss        = r_kss.se,
        p_taylor      = r_tay.probability,
        se_taylor     = r_tay.se,
        expected_pos  = expected_positive_roots(n, d),
        seconds       = dt,
    ))
    @info @sprintf("(n=%d, d=%d) KSS=%.3f±%.3f  Taylor=%.3f±%.3f  E[N_R+]=%.3f  (%.1fs)",
                   n, d, r_kss.probability, r_kss.se,
                   r_tay.probability, r_tay.se,
                   expected_positive_roots(n, d), dt)
end

mkpath(dirname(OUT_CSV))
CSV.write(OUT_CSV, DataFrame(rows))
println("wrote ", OUT_CSV)
