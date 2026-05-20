# scripts/variance_structure.jl
#
# Tabulate Var[T_{i j_1 ... j_p}] at the canonical multi-index
# l = (p, 0, ..., 0) for both ensembles implemented in this repo:
#
#   KSS:    Var[a_l] = multinomial(d, l)              = d! / (p!(d-p)!)
#   Taylor: Var[a_l] = (rate^|l| / prod l_j!)^2       = (rate^p / p!)^2
#
# At this canonical l, polynomial-coef variance = tensor-coef variance
# (the permutation multiplicity is 1), so the (p, d) grid carries
# Var[T] unambiguously for both schedules. Reproduces SI Fig. "Variance
# of the GLV coefficients" for KSS; Taylor is the natural analog.
#
# Run: julia --project=. scripts/variance_structure.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using DataFrames, CSV
using RandomZooHOI: multinomial_variance, taylor_variance

const P_RANGE = 0:6
const D_RANGE = 1:6
const OUT_CSV = joinpath(@__DIR__, "..", "output", "variance_structure.csv")

rows = NamedTuple[]
for d in D_RANGE, p in P_RANGE
    l  = [p]
    ok = p ≤ d
    push!(rows, (
        p          = p,
        d          = d,
        var_kss    = ok ? multinomial_variance(d, l) : NaN,
        var_taylor = ok ? taylor_variance(d, l)      : NaN,
    ))
end

mkpath(dirname(OUT_CSV))
CSV.write(OUT_CSV, DataFrame(rows))
println("wrote ", OUT_CSV)
