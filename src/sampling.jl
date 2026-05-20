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
    taylor_variance(d::Int, l::AbstractVector{<:Integer}; rate::Real = 1.0) -> Float64

Taylor-decay variance for the coefficient on the monomial `x^l` in a
polynomial of total degree `d`:

    Var(a_l) = rate^(2|l|) / (l_1! ⋯ l_n!)^2

Models the coefficients of a truncated multivariate Taylor expansion
`f(x) = Σ_l (∂^l f)(0) · x^l / l!` whose derivatives `(∂^l f)(0)` are i.i.d.
Gaussian. `rate ∈ (0, 1]` shrinks the effective radius of convergence:
smaller `rate` ⇒ steeper decay in `|l|`. The default `rate = 1` is the bare
Taylor form.

Errors if `sum(l) > d` or `rate < 0`.

# Example
```julia
F = sample_kss_system(3, 4; variance_schedule = taylor_variance)

# steeper decay (rate < 1)
sched = (d, l) -> taylor_variance(d, l; rate = 0.5)
F = sample_kss_system(3, 4; variance_schedule = sched)
```
"""
function taylor_variance(d::Int, l::AbstractVector{<:Integer}; rate::Real = 1.0)
    s = sum(l)
    s ≤ d || throw(ArgumentError("sum(l) = $s exceeds d = $d"))
    rate ≥ 0 || throw(ArgumentError("rate must be ≥ 0, got $rate"))
    w = 1.0
    @inbounds for lj in l
        w *= factorial(lj)
    end
    return (Float64(rate)^s / w)^2
end

"""
    SparseSchedule{B}

Composable variance schedule that overlays a per-(i, l) Bernoulli mask
on a base variance `base::B`. Coefficients on multi-indices `l` with
`sum(l) ≥ min_masked_order` are independently retained with probability
`p`; lower-order entries are always present.

The mask is not stored on the struct — it is redrawn per-equation per
sample call by the sampler. Build via `sparse_variance(; p, ...)`.
"""
struct SparseSchedule{B}
    base::B
    p::Float64
    min_masked_order::Int
end

# 2-arg call returns the base variance (mask lives in `_draw_spec`); keeps
# diagnostic uses like `sched(d, l)` working.
(s::SparseSchedule)(d::Int, l) = s.base(d, l)

# Dispatch hook: any 2-arg schedule (closures, multinomial_variance,
# taylor_variance, …) ignores `i`. SparseSchedule consults `i` through
# `_draw_spec` below.
@inline _variance_at(sched, d, l, i) = sched(d, l)

# Returns (σ², p_keep) per (i, l). Default p_keep = 1.0 preserves the
# dense path bit-for-bit. SparseSchedule overrides p_keep for the
# higher-order block.
@inline _draw_spec(sched, d, l, i) = (_variance_at(sched, d, l, i), 1.0)
@inline _draw_spec(sched::SparseSchedule, d, l, i) =
    (sched.base(d, l), sum(l) ≥ sched.min_masked_order ? sched.p : 1.0)

"""
    sparse_variance(; p::Real,
                    base = multinomial_variance,
                    min_masked_order::Int = 3) -> SparseSchedule

Build a sparse-mask variance schedule. Coefficients with
`sum(l) ≥ min_masked_order` are independently retained with probability
`p` (per equation, per multi-index); lower-order entries are always
present. The base variance is `base(d, l)` — defaults to KSS multinomial,
composes with `taylor_variance` or any user schedule.

The mask is freshly drawn at every coefficient (or every parameter-homotopy
trial in the fast path), so Monte Carlo estimates marginalise over both
mask and coefficients.

# Example
```julia
sched = sparse_variance(; p = 0.3)
F = sample_kss_system(4, 3; variance_schedule = sched)

# Compose with Taylor decay
sched_tay = sparse_variance(; p = 0.3, base = taylor_variance)
```
"""
function sparse_variance(; p::Real,
                         base = multinomial_variance,
                         min_masked_order::Int = 3)
    0 ≤ p ≤ 1 || throw(ArgumentError("p must be in [0,1], got $p"))
    min_masked_order ≥ 0 || throw(ArgumentError("min_masked_order must be ≥ 0, got $min_masked_order"))
    return SparseSchedule(base, Float64(p), min_masked_order)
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
            σ², p_keep = _draw_spec(variance_schedule, d, l, i)
            σ² ≥ 0 || throw(ArgumentError("variance_schedule returned negative variance $σ² at l = $l"))
            0 ≤ p_keep ≤ 1 || throw(ArgumentError("variance_schedule returned p_keep $p_keep ∉ [0,1] at l = $l, i = $i"))
            # Branch on p_keep == 1.0 so the dense RNG stream is preserved
            # bit-for-bit (no spurious `rand` draw on the dense path).
            c = isone(p_keep) ?
                randn(rng) * sqrt(σ²) :
                (rand(rng) < p_keep) * randn(rng) * sqrt(σ²)
            iszero(c) && continue           # skip exact zeros (masked / zero-variance entries)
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
    -> (F::System, σs::Vector{Float64}, p_keep::Vector{Float64})

Build a parametric dense polynomial system once. `F` carries one
coefficient parameter per (equation, retained monomial) pair; `σs` is
the matching standard-deviation vector and `p_keep` is the matching
Bernoulli retention vector (entries in `[0, 1]`; `1.0` for any schedule
that doesn't mask). Both vectors share the column-major layout: position
`(m-1)*n + i` holds the spec for equation `i` on retained monomial `m`.

A monomial is globally dropped only if *every* equation either has
`σ = 0` or `p_keep = 0` for it.

The fast path consumes `(F, σs, p_keep)` by drawing per-trial parameter
vectors as

    target_params = (randn(rng, m_par) .* σs) .* (rand(rng, m_par) .< p_keep)

so each Monte Carlo trial gets a fresh Bernoulli mask in addition to
fresh Gaussian coefficients. When `p_keep` is all ones the mask
collapses out and the dense KSS draw is recovered bit-identically.

# Example
```julia
F, σs, p_keep = sample_kss_parametric(3, 2)
p₀ = (randn(MersenneTwister(0), length(σs)) .* σs) .*
     (rand(MersenneTwister(0), length(σs)) .< p_keep)
R₀ = HomotopyContinuation.solve(F; target_parameters = p₀)
```
"""
function sample_kss_parametric(n::Int, d::Int;
                               variance_schedule = multinomial_variance)
    n ≥ 1 || throw(ArgumentError("n must be ≥ 1, got $n"))
    d ≥ 1 || throw(ArgumentError("d must be ≥ 1, got $d"))

    kept_l    = Vector{Vector{Int}}()
    σ_im_keep = Vector{Vector{Float64}}()
    p_im_keep = Vector{Vector{Float64}}()
    for k in 0:d, l in multiexponents(n, k)
        l_vec = collect(Int, l)
        σs_per_eq = Vector{Float64}(undef, n)
        ps_per_eq = Vector{Float64}(undef, n)
        for i in 1:n
            σ², p_keep = _draw_spec(variance_schedule, d, l_vec, i)
            σ² ≥ 0 || throw(ArgumentError("variance_schedule returned negative variance $σ² at l = $l_vec"))
            0 ≤ p_keep ≤ 1 || throw(ArgumentError("variance_schedule returned p_keep $p_keep ∉ [0,1] at l = $l_vec, i = $i"))
            σs_per_eq[i] = sqrt(σ²)
            ps_per_eq[i] = p_keep
        end
        # Drop only if every equation either zeroes σ or zeroes p_keep:
        # the monomial cannot contribute to any equation in any draw.
        all(j -> iszero(σs_per_eq[j]) || iszero(ps_per_eq[j]), 1:n) && continue
        push!(kept_l, l_vec)
        push!(σ_im_keep, σs_per_eq)
        push!(p_im_keep, ps_per_eq)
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

    # vec(a) is column-major: position (m-1)*n + i holds equation i's
    # coefficient on retained monomial m.
    σs     = [σ_im_keep[m][i] for m in 1:M for i in 1:n]
    p_keep = [p_im_keep[m][i] for m in 1:M for i in 1:n]
    return System(polys; variables = collect(x), parameters = vec(a)), σs, p_keep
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
