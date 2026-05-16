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

"""
    sample_kss_parametric(n::Int, d::Int;
                          variance_schedule = multinomial_variance)
    -> (F::System, σs::Vector{Float64})

Build a parametric dense polynomial system once. `F` carries one
coefficient parameter per (equation, retained monomial) pair; `σs` is the
matching standard-deviation vector. Multi-indices whose schedule variance
is exactly zero are dropped from `F` entirely (so sparse masks shrink the
parameter list).

Use this for K-batched sweeps at fixed `(n, d)`: build once, then call
`HomotopyContinuation.solve(F, sols_start; start_parameters = p_start,
target_parameters = p_k)` for each `p_k = randn(rng, length(σs)) .* σs`.
The expression graph is compiled once instead of K times — the dominant
cost in the per-call `solve` path for moderate `(n, d)`.

# Example
```julia
F, σs = sample_kss_parametric(3, 2)
p₀ = randn(MersenneTwister(0), length(σs)) .* σs
R₀ = HomotopyContinuation.solve(F; target_parameters = p₀)
```
"""
function sample_kss_parametric(n::Int, d::Int;
                               variance_schedule = multinomial_variance)
    n ≥ 1 || throw(ArgumentError("n must be ≥ 1, got $n"))
    d ≥ 1 || throw(ArgumentError("d must be ≥ 1, got $d"))

    kept_l = Vector{Vector{Int}}()
    σ_l    = Float64[]
    for k in 0:d, l in multiexponents(n, k)
        σ² = variance_schedule(d, l)
        σ² ≥ 0 || throw(ArgumentError("variance_schedule returned negative value $σ² at l = $l"))
        σ² == 0 && continue
        push!(kept_l, collect(Int, l))
        push!(σ_l, sqrt(σ²))
    end
    M = length(kept_l)

    @var x[1:n] a[1:n, 1:M]
    polys = Vector{Expression}(undef, n)
    for i in 1:n
        acc = Expression(0)
        @inbounds for m in 1:M
            acc += a[i, m] * _monomial(x, kept_l[m])
        end
        polys[i] = acc
    end

    # vec(a) is column-major: positions (m-1)*n + 1 .. m*n hold the n equations'
    # coefficients on the m-th monomial, all sharing σ_l[m].
    σs = [σ_l[m] for m in 1:M for _ in 1:n]
    return System(polys; variables = collect(x), parameters = vec(a)), σs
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
