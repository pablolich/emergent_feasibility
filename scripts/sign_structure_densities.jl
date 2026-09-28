# scripts/sign_structure_densities.jl
#
# Coefficient densities for the four (mean x shape) cells of the R2.4 / R3.3
# sign-structure design. Feeds figures/scripts/sign_structure_densities.py.
#
# All four cells hold the schedule's second moment fixed, E[a^2] = sigma^2,
# so nothing but the mean and the shape varies across the 2x2:
#
#                    symmetric shape          asymmetric shape
#   E[a] = 0     C1  N(0, s2)                 C4  recentred + rescaled bias
#   E[a] != 0    C3  translated Gaussian      C2  sign bias  (= `truncated` at b=1)
#
# Sign-bias draw (the b-route): x ~ N(0, s2); with probability b, x <- s|x|.
# Direction s = -1 gives the competitive interaction terms; s = +1 would give
# the growth-rate term. Moments:
#
#   E[Y]   = s b sigma sqrt(2/pi)  =: m
#   E[Y^2] = sigma^2                       (|N|^2 = N^2, so the mask is inert)
#   Var[Y] = sigma^2 (1 - 2 b^2 / pi)  =: v = sigma^2 c^2
#
# C3 matches C2 on both moments: N(m, v). C4 recentres C2 and rescales by 1/c,
# restoring Var = E[a^2] = sigma^2 with the skew intact.
#
# Run: julia --project=. scripts/sign_structure_densities.jl [sigma] [s]

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using Random, Printf, Statistics
using DataFrames, CSV

const B_VALUES = (0.25, 0.5, 0.75, 1.0)
const N_GRID   = 801
const X_SPAN   = 4.0            # grid half-width in units of sigma
const N_CHECK  = 2_000_000      # samples for the moment sanity check
const OUT_CSV  = joinpath(@__DIR__, "..", "output", "sign_structure_densities.csv")

phi(x, s) = exp(-x^2 / (2s^2)) / (s * sqrt(2pi))

# Sign-bias mixture: mass b on the half-normal in direction sgn, 1-b symmetric.
pdf_bias(x, sig, b, sgn) = b * 2 * phi(x, sig) * (sgn * x > 0) + (1 - b) * phi(x, sig)

shift(sig, b, sgn) = sgn * b * sig * sqrt(2 / pi)
scale(b)           = sqrt(1 - 2b^2 / pi)

pdf_c1(x, sig, b, sgn) = phi(x, sig)
pdf_c2(x, sig, b, sgn) = pdf_bias(x, sig, b, sgn)
pdf_c3(x, sig, b, sgn) = phi(x - shift(sig, b, sgn), sig * scale(b))
function pdf_c4(x, sig, b, sgn)
    c = scale(b)
    return c * pdf_bias(c * x + shift(sig, b, sgn), sig, b, sgn)
end

const CELLS = (
    (id = "C1", label = "symmetric, E[a]=0",    mean_zero = true,  symmetric = true,
     ensemble = "Taylor / KSS baseline",        pdf = pdf_c1),
    (id = "C4", label = "asymmetric, E[a]=0",   mean_zero = true,  symmetric = false,
     ensemble = "recentred sign bias (new)",    pdf = pdf_c4),
    (id = "C3", label = "symmetric, E[a]!=0",   mean_zero = false, symmetric = true,
     ensemble = "translated Gaussian (mu)",     pdf = pdf_c3),
    (id = "C2", label = "asymmetric, E[a]!=0",  mean_zero = false, symmetric = false,
     ensemble = "sign bias (truncated at b=1)", pdf = pdf_c2),
)

# Draw one sample from each cell -- reference implementation for the
# `signed_variance` wrapper, and the basis of the moment check below.
function draw(id, rng, sig, b, sgn)
    x = sig * randn(rng)
    y = rand(rng) < b ? sgn * abs(x) : x          # the b-route draw
    id == "C1" && return x
    id == "C2" && return y
    id == "C3" && return shift(sig, b, sgn) + sig * scale(b) * randn(rng)
    id == "C4" && return (y - shift(sig, b, sgn)) / scale(b)
    error("unknown cell $id")
end

function main()
    sig = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 1.0
    sgn = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : -1.0   # competitive

    xs = range(-X_SPAN * sig, X_SPAN * sig; length = N_GRID)

    rows = NamedTuple[]
    for cell in CELLS, b in B_VALUES
        m_an = cell.id in ("C2", "C3") ? shift(sig, b, sgn) : 0.0
        v_an = cell.id in ("C2", "C3") ? (sig * scale(b))^2 : sig^2
        for x in xs
            push!(rows, (
                cell        = cell.id,
                label       = cell.label,
                ensemble    = cell.ensemble,
                mean_zero   = cell.mean_zero,
                symmetric   = cell.symmetric,
                b           = b,
                sigma       = sig,
                sgn         = sgn,
                x           = x,
                pdf         = cell.pdf(x, sig, b, sgn),
                mean_an     = m_an,
                var_an      = v_an,
                second_mom  = v_an + m_an^2,
            ))
        end
    end

    mkpath(dirname(OUT_CSV))
    CSV.write(OUT_CSV, DataFrame(rows))
    println("wrote ", OUT_CSV)

    # Sanity check: sampled moments vs the closed forms above, and the
    # invariant that every cell carries the schedule's second moment.
    println("\nmoment check (sigma=", sig, ", s=", sgn, ", ", N_CHECK, " samples)")
    @printf("%-4s %-6s %8s %8s %8s %8s %10s %10s\n",
            "cell", "b", "mean", "mean_an", "var", "var_an", "E[a^2]", "target")
    for cell in CELLS, b in B_VALUES
        rng = MersenneTwister(20260825)
        ys  = [draw(cell.id, rng, sig, b, sgn) for _ in 1:N_CHECK]
        m_an = cell.id in ("C2", "C3") ? shift(sig, b, sgn) : 0.0
        v_an = cell.id in ("C2", "C3") ? (sig * scale(b))^2 : sig^2
        @printf("%-4s %-6.2f %8.4f %8.4f %8.4f %8.4f %10.4f %10.4f\n",
                cell.id, b, mean(ys), m_an, var(ys), v_an, mean(abs2, ys), sig^2)
    end
end

main()
