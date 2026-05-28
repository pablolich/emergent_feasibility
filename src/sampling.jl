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

# 2-arg call returns the base variance (mask/sign live in `_draw_spec`);
# keeps diagnostic uses like `sched(d, l)` working — nested wrappers
# unwind down to the deepest variance callable.
(s::SparseSchedule)(d::Int, l) = s.base(d, l)

# Per-(i, l) spec quadruple `(σ², p_keep, sgn, dist)`:
#   σ²       — variance for the coefficient (Gaussian or zero-mean Uniform).
#   p_keep   — Bernoulli retention probability ∈ [0, 1].
#   sgn      — sign-restriction flag ∈ {0.0, +1.0, −1.0}:
#                 0.0  → draw from the full distribution;
#                ±1.0  → draw sgn · |·|  (truncated to that half-line).
#   dist     — distribution family ∈ {:gaussian, :uniform}:
#                :gaussian → coefficient ~ N(0, σ²);
#                :uniform  → coefficient ~ U(−√(3σ²), +√(3σ²))  (same variance).
#
# Wrappers compose recursively: each one overlays exactly one slot
# and delegates the rest to its base. So variance / sparsity / sign /
# distribution stack in any order (`TruncatedSchedule(sparse_variance(...))`,
# `uniform_variance(; base = truncated_variance(...))`, …) without any
# inner layer's contribution being silently dropped.

# Base case: a bare callable `(d, l) -> σ²` is dense Gaussian.
@inline _draw_spec(sched, d, l, i) = (sched(d, l), 1.0, 0.0, :gaussian)

# Unit-variance, zero-mean draw for the requested family.
# Uniform half-width √3 gives Var = (2√3)²/12 = 1, matching randn().
@inline _unit_draw(rng, dist::Symbol) =
    dist === :uniform ? (2 * rand(rng) - 1) * sqrt(3.0) : randn(rng)

# Sparse mask: overlay p_keep, delegate σ², sgn, dist to the base.
@inline function _draw_spec(s::SparseSchedule, d, l, i)
    σ², _, sgn, dist = _draw_spec(s.base, d, l, i)
    p_keep = sum(l) ≥ s.min_masked_order ? s.p : 1.0
    return (σ², p_keep, sgn, dist)
end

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
    TruncatedSchedule{B}

Sign-restriction wrapper over a base schedule. Coefficients are drawn
as `sgn(l) · |N(0, σ²(d, l))|` with `sgn` fixed per multi-index:

    sgn(l) = +1   if |l| = 0      (constant / growth-rate term)
             −1   if |l| ≥ 1      (interaction / HOI terms)

This maps the polynomial onto the standard GLV competitive form
`dx_i/dt = x_i (r_i − A x − B x x − …)`: positive intrinsic rate,
all interaction coefficients negative.

Composes recursively with `SparseSchedule` and any user-supplied
variance schedule — `_draw_spec` overlays the sign and delegates
σ² and p_keep to the base. Build via `truncated_variance(; base)`.
"""
struct TruncatedSchedule{B}
    base::B
end

# 2-arg passthrough so diagnostic uses like `sched(d, l)` keep working
# under arbitrary nesting.
(s::TruncatedSchedule)(d::Int, l) = s.base(d, l)

# Truncation: overlay sgn, delegate σ², p_keep, dist to the base.
@inline function _draw_spec(s::TruncatedSchedule, d, l, i)
    σ², p_keep, _, dist = _draw_spec(s.base, d, l, i)
    sgn = iszero(sum(l)) ? +1.0 : -1.0
    return (σ², p_keep, sgn, dist)
end

"""
    truncated_variance(; base = taylor_variance) -> TruncatedSchedule

Build a sign-restricted ("truncated Gaussian") schedule that yields
purely competitive systems: the constant term is drawn from
`+|N(0, σ_0²)|`, every higher-order coefficient from `−|N(0, σ_l²)|`.

The default base is `taylor_variance`; pass any 2-arg `(d, l) -> σ²`
callable or wrapper schedule to swap (e.g. `multinomial_variance`,
`sparse_variance(; p = 0.3, base = taylor_variance)`).

# Example
```julia
# Dense truncated-Taylor (competitive)
F = sample_kss_system(3, 4; variance_schedule = truncated_variance())

# Truncated-KSS
F = sample_kss_system(3, 4; variance_schedule = truncated_variance(; base = multinomial_variance))

# Sparse mask on top of the competitive ensemble — both stackings are
# legal and give the same draw distribution.
sched = truncated_variance(; base = sparse_variance(; p = 0.3, base = taylor_variance))
```
"""
truncated_variance(; base = taylor_variance) = TruncatedSchedule(base)

"""
    UniformSchedule{B}

Distribution-family wrapper over a base schedule. Coefficients are
drawn from a zero-mean Uniform distribution rather than Gaussian,
scaled to keep `Var(a_l) = σ²(d, l)`:

    a_l  ~  U(−√(3σ²), +√(3σ²))            (sgn = 0)
    a_l  ~  sgn · |U(0, √(3σ²))|           (sgn = ±1, truncated half-line)

Composes recursively with `SparseSchedule` and `TruncatedSchedule` —
`_draw_spec` overlays the distribution family and delegates σ², p_keep,
sgn to the base. Build via `uniform_variance(; base)`.
"""
struct UniformSchedule{B}
    base::B
end

# 2-arg passthrough so diagnostic uses like `sched(d, l)` keep working
# under arbitrary nesting.
(s::UniformSchedule)(d::Int, l) = s.base(d, l)

# Uniform: overlay dist, delegate σ², p_keep, sgn to the base.
@inline function _draw_spec(s::UniformSchedule, d, l, i)
    σ², p_keep, sgn, _ = _draw_spec(s.base, d, l, i)
    return (σ², p_keep, sgn, :uniform)
end

"""
    uniform_variance(; base = taylor_variance) -> UniformSchedule

Build a Uniform-distribution wrapper: coefficients are drawn from a
zero-mean Uniform with the variance dictated by `base(d, l)` rather
than from a Gaussian. The half-width is `√(3σ²)`, so the Uniform and
Gaussian ensembles agree on every second moment but differ in tails
and have bounded support.

The default base is `taylor_variance`; pass any 2-arg `(d, l) -> σ²`
callable or wrapper schedule (e.g. `multinomial_variance`,
`sparse_variance(...)`, `truncated_variance(...)`) to swap. Composes
in any order with the other wrappers.

# Example
```julia
# Dense uniform Taylor
F = sample_kss_system(3, 4; variance_schedule = uniform_variance())

# Uniform KSS
F = sample_kss_system(3, 4;
        variance_schedule = uniform_variance(; base = multinomial_variance))

# Sparse uniform truncated-Taylor (competitive, bounded coefficients,
# Bernoulli HOI mask). All three stackings give the same draw law.
sched = uniform_variance(;
    base = truncated_variance(; base = sparse_variance(; p = 0.3,
                                                       base = taylor_variance)))
```
"""
uniform_variance(; base = taylor_variance) = UniformSchedule(base)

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
            σ², p_keep, sgn, dist = _draw_spec(variance_schedule, d, l, i)
            σ² ≥ 0 || throw(ArgumentError("variance_schedule returned negative variance $σ² at l = $l"))
            0 ≤ p_keep ≤ 1 || throw(ArgumentError("variance_schedule returned p_keep $p_keep ∉ [0,1] at l = $l, i = $i"))
            # Branch on p_keep == 1.0 so the dense RNG stream is preserved
            # bit-for-bit (no spurious `rand` draw on the dense path). The
            # masked branch keeps the prior `rand` → `(unit draw)` order.
            if isone(p_keep)
                g = _unit_draw(rng, dist)
                c = (iszero(sgn) ? g : sgn * abs(g)) * sqrt(σ²)
            else
                take = rand(rng) < p_keep
                g    = _unit_draw(rng, dist)
                c    = take * (iszero(sgn) ? g : sgn * abs(g)) * sqrt(σ²)
            end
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
    -> (F::System, σs::Vector{Float64}, p_keep::Vector{Float64},
        signs::Vector{Float64}, dists::Vector{Symbol})

Build a parametric dense polynomial system once. `F` carries one
coefficient parameter per (equation, retained monomial) pair. The four
returned per-parameter vectors share a column-major layout — position
`(m-1)*n + i` holds the spec for equation `i` on retained monomial `m`:

- `σs`     — standard deviation of the coefficient's draw.
- `p_keep` — Bernoulli retention probability (∈ [0, 1]; `1.0` for
              any schedule without sparsity).
- `signs`  — sign-restriction flag (`0.0` = unrestricted draw;
              `±1.0` = truncated to that half-line, i.e. drawn from
              `sgn · |·|`). `0.0` for any schedule without sign
              restriction.
- `dists`  — distribution family (`:gaussian` or `:uniform`). All
              `:gaussian` for any schedule without `uniform_variance`
              in the stack.

A monomial is globally dropped only if *every* equation either has
`σ = 0` or `p_keep = 0` for it. Sign restrictions never drop a
parameter.

The fast path consumes the 5-tuple by drawing per-trial parameter
vectors as

    g = randn(rng, m_par)                                  # or uniform half-width √3
    has_trunc && (@. g = ifelse(iszero(signs), g, signs * abs(g)))
    target_params = (g .* σs) .* (rand(rng, m_par) .< p_keep)   # mask only if sparse

so each Monte Carlo trial gets fresh coefficients and, for sparse
schedules, a fresh Bernoulli mask. When `signs` is all zeros,
`p_keep` is all ones, and `dists` is all `:gaussian`, the dense KSS
draw is recovered bit-identically.

Old destructures (`F, σs`, `F, σs, p_keep`, `F, σs, p_keep, signs`)
continue to work — Julia ignores trailing tuple elements.

# Example
```julia
F, σs, p_keep, signs, dists = sample_kss_parametric(3, 2)
g  = randn(MersenneTwister(0), length(σs))
p₀ = (g .* σs) .* (rand(MersenneTwister(0), length(σs)) .< p_keep)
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
    s_im_keep = Vector{Vector{Float64}}()
    d_im_keep = Vector{Vector{Symbol}}()
    for k in 0:d, l in multiexponents(n, k)
        l_vec = collect(Int, l)
        σs_per_eq = Vector{Float64}(undef, n)
        ps_per_eq = Vector{Float64}(undef, n)
        ss_per_eq = Vector{Float64}(undef, n)
        ds_per_eq = Vector{Symbol}(undef, n)
        for i in 1:n
            σ², p_keep, sgn, dist = _draw_spec(variance_schedule, d, l_vec, i)
            σ² ≥ 0 || throw(ArgumentError("variance_schedule returned negative variance $σ² at l = $l_vec"))
            0 ≤ p_keep ≤ 1 || throw(ArgumentError("variance_schedule returned p_keep $p_keep ∉ [0,1] at l = $l_vec, i = $i"))
            sgn ∈ (-1.0, 0.0, +1.0) || throw(ArgumentError("variance_schedule returned sgn $sgn ∉ {-1, 0, +1} at l = $l_vec, i = $i"))
            dist ∈ (:gaussian, :uniform) || throw(ArgumentError("variance_schedule returned dist $dist ∉ {:gaussian, :uniform} at l = $l_vec, i = $i"))
            σs_per_eq[i] = sqrt(σ²)
            ps_per_eq[i] = p_keep
            ss_per_eq[i] = sgn
            ds_per_eq[i] = dist
        end
        # Drop only if every equation either zeroes σ or zeroes p_keep:
        # the monomial cannot contribute to any equation in any draw.
        # Sign restrictions don't drop — a half-Gaussian still spans
        # nonzero values.
        all(j -> iszero(σs_per_eq[j]) || iszero(ps_per_eq[j]), 1:n) && continue
        push!(kept_l, l_vec)
        push!(σ_im_keep, σs_per_eq)
        push!(p_im_keep, ps_per_eq)
        push!(s_im_keep, ss_per_eq)
        push!(d_im_keep, ds_per_eq)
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
    signs  = [s_im_keep[m][i] for m in 1:M for i in 1:n]
    dists  = [d_im_keep[m][i] for m in 1:M for i in 1:n]
    return System(polys; variables = collect(x), parameters = vec(a)),
           σs, p_keep, signs, dists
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
