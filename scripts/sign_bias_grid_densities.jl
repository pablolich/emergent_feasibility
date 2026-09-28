# scripts/sign_bias_grid_densities.jl
#
# Coefficient densities across the (b_growth, b_inter) corner grid of the
# R2.4 disentangling experiment. Feeds
# figures/scripts/sign_bias_grid_densities.py.
#
# Each cell of the grid is one ensemble. Within a cell the two orders carry
# independent sign biases:
#
#   growth term       |l| = 0,  direction s = +1,  bias b_growth
#   interaction terms |l| >= 1, direction s = -1,  bias b_inter
#
# Sign-bias draw: x ~ N(0, sigma^2); with probability b, x <- s|x|. So b = 0
# leaves the order symmetric and b = 1 restricts its sign outright. The four
# corners are the ensembles that answer R2.4:
#
#   (0, 0)  Taylor / KSS      -- transition present
#   (1, 0)  positive growth rates only
#   (0, 1)  competitive interactions only
#   (1, 1)  `truncated`       -- transition absent
#
# E[a^2] = sigma^2 at every b (the |.| mask is inert on the second moment),
# so the KSS variance schedule is held fixed across the whole grid and only
# the sign structure varies.
#
# Run: julia --project=. scripts/sign_bias_grid_densities.jl [sigma]

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using Printf
using DataFrames, CSV

const B_GRID  = (0.0, 0.5, 1.0)
const N_GRID  = 401
const X_SPAN  = 4.0
const OUT_CSV = joinpath(@__DIR__, "..", "output", "sign_bias_grid_densities.csv")

phi(x, s) = exp(-x^2 / (2s^2)) / (s * sqrt(2pi))
pdf_bias(x, sig, b, sgn) = b * 2 * phi(x, sig) * (sgn * x > 0) + (1 - b) * phi(x, sig)
shift(sig, b, sgn)       = sgn * b * sig * sqrt(2 / pi)

# Corner ensembles: the cells that carry the R2.4 argument.
function corner(bg, bi)
    (bg, bi) == (0.0, 0.0) && return "Taylor / KSS"
    (bg, bi) == (1.0, 0.0) && return "growth only"
    (bg, bi) == (0.0, 1.0) && return "interactions only"
    (bg, bi) == (1.0, 1.0) && return "truncated"
    return ""
end

function main()
    sig = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 1.0
    xs  = range(-X_SPAN * sig, X_SPAN * sig; length = N_GRID)

    rows = NamedTuple[]
    for bg in B_GRID, bi in B_GRID
        for (term, b, sgn) in (("growth", bg, 1.0), ("interaction", bi, -1.0))
            for x in xs
                push!(rows, (
                    b_growth = bg,
                    b_inter  = bi,
                    corner   = corner(bg, bi),
                    term     = term,
                    b        = b,
                    sgn      = sgn,
                    sigma    = sig,
                    x        = x,
                    pdf      = pdf_bias(x, sig, b, sgn),
                    mean_an  = shift(sig, b, sgn),
                ))
            end
        end
    end

    mkpath(dirname(OUT_CSV))
    CSV.write(OUT_CSV, DataFrame(rows))
    println("wrote ", OUT_CSV)

    # Cheap check: each density integrates to 1 and carries E[a^2] = sigma^2.
    h = step(xs)
    println("\nnormalisation / second moment (sigma=", sig, ")")
    @printf("%-6s %-6s %-12s %10s %10s\n", "b_g", "b_i", "term", "int pdf", "E[a^2]")
    for bg in B_GRID, bi in B_GRID
        for (term, b, sgn) in (("growth", bg, 1.0), ("interaction", bi, -1.0))
            ps = [pdf_bias(x, sig, b, sgn) for x in xs]
            @printf("%-6.2f %-6.2f %-12s %10.5f %10.5f\n", bg, bi, term,
                    sum(ps) * h, sum(ps .* xs .^ 2) * h)
        end
    end
end

main()
