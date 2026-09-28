# selfreg.jl
#
# Symmetry-safe self-regulation knob for the KSS ensemble. Adds a
# deterministic NEGATIVE mean −bbar to each equation's pure self-quadratic
# coefficient (the x_i^2 term of equation i), leaving every other coefficient
# the zero-mean KSS draw. bbar ≥ 0; bbar = 0 recovers KSS exactly.
#
# Why this lives BESIDE sampling.jl and not inside it:
#   The per-(i, l) spec quadruple (σ², p_keep, sgn, dist) returned by
#   `_draw_spec` has no MEAN slot — KSS is strictly zero-mean. The knob is a
#   deterministic offset on a target PARAMETER, not a property of the variance
#   schedule, so shoehorning it into `variance_schedule` would violate the
#   "each wrapper owns exactly one slot" contract. We instead REUSE
#   `sample_kss_parametric` unchanged and only compute which parameter slots
#   carry the self-quadratic coefficients; the mean is added to the homotopy
#   target at solve time (`target = means .+ g .* σs`).
#
# Symmetry argument (the reason the knob is "safe"): x_i^2 is even in every
# variable, so a nonzero mean on its coefficient is invariant under every
# single-coordinate sign flip x_k → −x_k. The coordinate-wise sign symmetry
# that gives orthant-uniformity of the KSS roots therefore survives for every
# bbar, so E[N_R+] / E[N_R] = 2^{-n} for all bbar. Meanwhile the community-
# matrix diagonal gains a deterministic −2·bbar·(x_i*)^2 ≤ 0 self-limitation
# term — the symmetry-compatible analogue of dialing up the diagonal.

"""
    self_quadratic_slots(n::Int, d::Int) -> Vector{Int}

Column-major parameter indices of each equation's own `x_i^2` coefficient in
the dense parametric system built by `sample_kss_parametric(n, d)`. Slot `i`
is `(m_i − 1)·n + i`, where `m_i` is the position of the multi-index `2·e_i`
in the enumeration `for k in 0:d, l in multiexponents(n, k)` (the same order
the sampler uses). For the dense KSS schedule no monomial is dropped, so this
combinatorial index coincides with the sampler's retained-monomial index.

Errors if `d < 2` (no quadratic term exists, so the knob is undefined).

# Example
```julia
self_quadratic_slots(2, 2)   # [7, 12]  (x₁² coeff of eq 1, x₂² coeff of eq 2)
```
"""
function self_quadratic_slots(n::Int, d::Int)
    n ≥ 1 || throw(ArgumentError("n must be ≥ 1, got $n"))
    d ≥ 2 || throw(ArgumentError("self-regulation needs d ≥ 2, got d = $d"))
    slots = zeros(Int, n)
    m = 0
    for k in 0:d, l in multiexponents(n, k)
        m += 1
        k == 2 || continue                       # 2·e_i has total degree 2
        lv = collect(Int, l)
        for i in 1:n
            lv[i] == 2 && (slots[i] = (m - 1) * n + i)   # all-zero except a 2 in slot i
        end
    end
    all(>(0), slots) ||
        error("failed to locate all self-quadratic slots (n = $n, d = $d)")
    return slots
end

"""
    selfreg_means(m_par::Int, slots, bbar::Real) -> Vector{Float64}

Mean-offset vector for the parametric homotopy target: `−bbar` on each
self-quadratic `slots` entry, zero everywhere else. Length `m_par`
(= `length(σs)`). The per-trial target parameters are then

    target = selfreg_means(length(σs), slots, bbar) .+ g .* σs

with `g` the unit coefficient draw (`randn` for the plain-KSS baseline).
"""
function selfreg_means(m_par::Int, slots::AbstractVector{<:Integer}, bbar::Real)
    bbar ≥ 0 || throw(ArgumentError("bbar must be ≥ 0, got $bbar"))
    means = zeros(Float64, m_par)
    @inbounds for s in slots
        means[s] = -float(bbar)
    end
    return means
end

"""
    sample_selfreg_parametric(n::Int, d::Int;
                              variance_schedule = multinomial_variance)
        -> (F::System, σs, p_keep, signs, dists, slots::Vector{Int})

`sample_kss_parametric(n, d; variance_schedule)` plus the self-quadratic slot
indices `slots = self_quadratic_slots(n, d)` (the base sampler's `μs` is
consumed here, not returned: a schedule with a nonzero mean is rejected,
since the knob owns the mean slot). The baseline ensemble is plain
KSS (`multinomial_variance`); the self-regulation mean is injected at solve
time via `selfreg_means`, never through the variance schedule.

# Example
```julia
F, σs, p_keep, signs, dists, slots = sample_selfreg_parametric(3, 5)
means  = selfreg_means(length(σs), slots, 2.0)        # bbar = 2
target = means .+ randn(length(σs)) .* σs             # one self-reg KSS draw
R = HomotopyContinuation.solve(F; target_parameters = target)
```
"""
function sample_selfreg_parametric(n::Int, d::Int;
                                   variance_schedule = multinomial_variance)
    F, σs, p_keep, signs, dists, μs = sample_kss_parametric(n, d;
                                                            variance_schedule = variance_schedule)
    # The knob owns the parameter MEAN, and `selfreg_means` builds that vector
    # from scratch — a base schedule carrying its own μ would be silently
    # dropped at target-assembly time, so refuse the stack rather than lose it.
    all(iszero, μs) ||
        throw(ArgumentError("sample_selfreg_parametric: base schedule carries a nonzero " *
                            "mean (signed_variance); the self-regulation knob owns the mean slot"))
    slots = self_quadratic_slots(n, d)
    return F, σs, p_keep, signs, dists, slots
end
