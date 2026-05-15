# sampling.jl
#
# Build a HomotopyContinuation.System whose coefficients are i.i.d. Gaussian
# with a user-specified variance schedule on the multi-index `l`. The default
# schedule reproduces the KSS distribution (the GLV+HOI <-> KSS equivalence
# of the user's draft, SI Eq. 14).
#
# Future variants (variance decay with |l|, sparsity in the coefficient
# tensor, saturating-response polynomializations) plug in by passing a
# different `variance_schedule` to `sample_kss_system` — `solve.jl`,
# `count.jl`, and the analytics layer remain untouched.

"""
    multinomial_variance(d::Int, l::AbstractVector{<:Integer}) -> Float64

KSS variance for the coefficient on the monomial `x^l` in a polynomial of
total degree `d`:

    Var(a_l) = multinomial(d; l_1, …, l_n, d - |l|)
             = d! / (l_1! ⋯ l_n! · (d - |l|)!)

Errors if `sum(l) > d`. Returned as `Float64` so callers can take square
roots without further conversion.

# Example
```julia
multinomial_variance(4, [2, 1, 0])   # 12.0
```
"""
function multinomial_variance(d::Int, l::AbstractVector{<:Integer})
    s = sum(l)
    s ≤ d || throw(ArgumentError("sum(l) = $s exceeds d = $d"))
    return Float64(multinomial(l..., d - s))
end

"""
    sample_kss_system(n::Int, d::Int;
                      rng::AbstractRNG = Random.default_rng(),
                      variance_schedule = multinomial_variance) -> System

Draw a random dense polynomial system of `n` equations of total degree `d`
in `n` variables. Coefficients are independent `Normal(0, σ_l)` with
`σ_l^2 = variance_schedule(d, l)`, evaluated for every multi-index `l` with
`|l| ≤ d`. The default schedule yields the KSS distribution.

`variance_schedule(d, l)` must return a non-negative `Real`. Pass any
function with that signature to swap in a non-KSS ensemble (decaying-variance
Taylor schedule, sparse mask, etc.) without modifying this file.

# Example
```julia
F = sample_kss_system(3, 2; rng = MersenneTwister(0))
```
"""
function sample_kss_system(n::Int, d::Int;
                           rng::AbstractRNG = Random.default_rng(),
                           variance_schedule = multinomial_variance)
    n ≥ 1 || throw(ArgumentError("n must be ≥ 1, got $n"))
    d ≥ 1 || throw(ArgumentError("d must be ≥ 1, got $d"))

    @var x[1:n]
    polys = Vector{Expression}(undef, n)

    for i in 1:n
        acc = Expression(0)
        # iterate every multi-index l with |l| ≤ d
        for k in 0:d, l in multiexponents(n, k)
            σ² = variance_schedule(d, l)
            σ² ≥ 0 || throw(ArgumentError("variance_schedule returned negative value $σ² at l = $l"))
            c = randn(rng) * sqrt(σ²)
            iszero(c) && continue           # skip exact zeros (e.g. masked / zero-variance entries)
            mono = _monomial(x, l)
            acc += c * mono
        end
        polys[i] = acc
    end

    return System(polys; variables = collect(x))
end

# build x_1^{l_1} ⋯ x_n^{l_n}; returns Expression(1) when all powers are zero.
function _monomial(x, l)
    m = Expression(1)
    @inbounds for j in eachindex(l)
        lj = l[j]
        lj == 0 && continue
        m *= x[j]^lj
    end
    return m
end
