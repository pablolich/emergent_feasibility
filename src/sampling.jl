# sampling.jl
#
# Build a HomotopyContinuation.System whose coefficients are i.i.d. Gaussian
# with a user-specified variance schedule on the multi-index `l`. The default
# schedule reproduces the KSS distribution (the GLV+HOI <-> KSS equivalence
# of the paper, SI Eq. 14).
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
`p`; lower-order entries are always present. The default threshold is 2,
i.e. every higher-order interaction is masked and only growth rates
(`|l| = 0`) and pairwise couplings (`|l| = 1`) stay dense.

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

# Per-(i, l) spec quintuple `(σ², p_keep, sgn, dist, μ)`:
#   σ²       — variance for the coefficient (Gaussian or zero-mean Uniform).
#                Owned by the variance layer; a wrapper may rescale it
#                (`signed_variance`'s `s_*`) but must do so multiplicatively,
#                so the layers below keep their say.
#   p_keep   — Bernoulli retention probability ∈ [0, 1].
#   sgn      — sign bias ∈ [−1.0, +1.0]:
#                 0.0  → draw from the full distribution;
#                ±1.0  → draw sgn · |·|  (truncated to that half-line);
#                 b    → fold to sign(b) · |·| with probability |b|.
#   dist     — distribution family ∈ {:gaussian, :uniform}:
#                :gaussian → coefficient ~ N(0, σ²);
#                :uniform  → coefficient ~ U(−√(3σ²), +√(3σ²))  (same variance).
#   μ        — additive mean, applied as a translation after scaling by σ.
#                Consumes no randomness. Note `sgn` and `μ` are independent
#                knobs on the same coefficient: a partial fold already shifts
#                the mean to `b·σ√(2/π)`, so pair the two deliberately (see
#                `signed_variance`).
#
# Wrappers compose recursively: each one overlays exactly the slots it owns
# and delegates the rest to its base. So variance / sparsity / sign /
# distribution / mean stack in any order (`TruncatedSchedule(sparse_variance(...))`,
# `uniform_variance(; base = truncated_variance(...))`, …) without any
# inner layer's contribution being silently dropped.
#
# When extending: a wrapper that reads its base with too FEW names silently
# discards the inner layer's contribution to the slots it dropped — Julia
# ignores trailing tuple elements, so it compiles and runs. Always destructure
# the full quintuple and re-emit every slot you do not own.

# Base case: a bare callable `(d, l) -> σ²` is dense, Gaussian, unbiased,
# mean-zero.
@inline _draw_spec(sched, d, l, i) = (sched(d, l), 1.0, 0.0, :gaussian, 0.0)

# Unit-variance, zero-mean draw for the requested family.
# Uniform half-width √3 gives Var = (2√3)²/12 = 1, matching randn().
@inline _unit_draw(rng, dist::Symbol) =
    dist === :uniform ? (2 * rand(rng) - 1) * sqrt(3.0) : randn(rng)

# Sign-bias overlay on an already-drawn unit value.
#
# Consumes randomness ONLY in the partial case `0 < |sgn| < 1`; the
# saturated (`±1`) and unbiased (`0`) cases are pure transforms, so every
# pre-existing schedule keeps its RNG stream bit-for-bit. That gate is
# load-bearing: without it, adding this slot would silently invalidate
# every `truncated_*.csv` already on disk.
@inline function _apply_sign(rng, g, sgn)
    iszero(sgn)        && return g
    isone(abs(sgn))    && return sgn * abs(g)
    return rand(rng) < abs(sgn) ? sign(sgn) * abs(g) : g
end

# Sparse mask: overlay p_keep, delegate σ², sgn, dist to the base.
@inline function _draw_spec(s::SparseSchedule, d, l, i)
    σ², _, sgn, dist, μ = _draw_spec(s.base, d, l, i)
    p_keep = sum(l) ≥ s.min_masked_order ? s.p : 1.0
    return (σ², p_keep, sgn, dist, μ)
end

"""
    sparse_variance(; p::Real,
                    base = multinomial_variance,
                    min_masked_order::Int = 2) -> SparseSchedule

Build a sparse-mask variance schedule. Coefficients with
`sum(l) ≥ min_masked_order` are independently retained with probability
`p` (per equation, per multi-index); lower-order entries are always
present. The default `min_masked_order = 2` masks every higher-order
interaction — `|l| = 2` is the three-way term `B_ijk x_j x_k` — leaving
growth rates (`|l| = 0`) and pairwise couplings (`|l| = 1`) dense. The
base variance is `base(d, l)` — defaults to KSS multinomial, composes
with `taylor_variance` or any user schedule.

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
                         min_masked_order::Int = 2)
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
    σ², p_keep, _, dist, μ = _draw_spec(s.base, d, l, i)
    sgn = iszero(sum(l)) ? +1.0 : -1.0
    return (σ², p_keep, sgn, dist, μ)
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
function truncated_variance(; base = taylor_variance)
    _sign_is_owned(base) && throw(ArgumentError(
        "base already writes the sgn slot (truncated_variance / signed_variance); " *
        "the two would silently override each other. Use a single sign wrapper."))
    return TruncatedSchedule(base)
end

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
    σ², p_keep, sgn, _, μ = _draw_spec(s.base, d, l, i)
    return (σ², p_keep, sgn, :uniform, μ)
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
    SignedSchedule{B}

Sign-bias, mean-shift and scale wrapper over a base schedule, with all
three knobs set independently on the growth term (`|l| = 0`) and the
interaction terms (`|l| ≥ 1`). Overlays `sgn` and `μ`, rescales σ²;
delegates p_keep and dist.

Sign bias `b ∈ [−1, 1]`: draw `x`, then replace it by `sign(b)·|x|` with
probability `|b|`. So `b = 0` is the unrestricted draw and `b = ±1` is the
fully folded half-line — `TruncatedSchedule` is exactly
`(b_growth, b_inter) = (+1, −1)`.

**Competition lives at negative `b_inter`.** A positive `b_inter` gives an
all-mutualistic system, where `r + Ax + Bxx + … > 0` for every `x > 0`, so
no positive equilibrium exists at any `(n, d)` — a degenerate corner, not
an ensemble.

`μ_growth` / `μ_inter` are in **units of σ**: the emitted mean is
`μ_* · σ(d, l)`, so one number gives the same standardised shift on every
multi-index. An absolute mean would be incomparable across `l` — under
`taylor_variance` at `d = 3`, σ runs from 1.0 down to 0.167, so a scalar
`μ = −0.8` would sit at 0.8σ on the pairwise terms and 4.8σ on the cubic
ones, making the HOI block effectively deterministic.

The fold preserves the second moment (`E[a²] = σ²` for every `b`) but
shifts the mean to `b·σ·E|z|`, where `z` is the unit draw: `√(2/π)` for
`:gaussian`, `√3/2` for `:uniform`. `μ` is the independent translation, so
a mean-zero skewed ensemble is `μ_* = −b·E|z|` against a nonzero `b`, and a
symmetric mean-shifted one is `b = 0` against a nonzero `μ_*`.

`s_growth` / `s_inter` multiply σ (so σ² by `s²`), and `μ_*` is read in
units of the *scaled* σ — scaling the ensemble scales σ and μ together, as
scaling a distribution should, which makes the knob commute with the mean
rather than fight it. It exists because recentring alone does **not**
preserve the second moment: folding then subtracting the induced mean
leaves `E[a²] = σ²(1 − b²E|z|²) < σ²`, so a mean-zero *skewed* ensemble
needs `s = 1/√(1 − b²E|z|²)` to land back on `σ²`. Without it a recentred
cell silently varies variance and sign structure at once, which is the one
confound the R2.4 / R3.3 grids are built to exclude. `fold_moments`
returns the `(m, c)` pair these constructions need.

The `sgn` slot has exactly one owner: stacking this wrapper with
`TruncatedSchedule` is rejected at construction rather than silently
resolved last-writer-wins. `truncated_variance()` is precisely
`signed_variance(; b_growth = 1.0, b_inter = -1.0)`. Build via
`signed_variance(; ...)`.
"""
struct SignedSchedule{B}
    base::B
    b_growth::Float64
    b_inter::Float64
    μ_growth::Float64
    μ_inter::Float64
    s_growth::Float64
    s_inter::Float64
end

# 2-arg passthrough so diagnostic uses like `sched(d, l)` keep working
# under arbitrary nesting.
(s::SignedSchedule)(d::Int, l) = s.base(d, l)

# Sign bias + mean + scale: overlay sgn and μ, rescale the delegated σ²,
# pass p_keep and dist through untouched.
@inline function _draw_spec(s::SignedSchedule, d, l, i)
    σ², p_keep, _, dist, _ = _draw_spec(s.base, d, l, i)
    zeroth = iszero(sum(l))
    # `scale` multiplies σ, so it multiplies σ² by its square. At the default
    # 1.0 this is exact (`x * 1.0 === x`), which is what keeps the inert
    # wrapper bit-for-bit identical to its base.
    scale  = zeroth ? s.s_growth : s.s_inter
    σ²_eff = σ² * scale^2
    # μ is stored in units of the EFFECTIVE σ and emitted as an absolute
    # mean, so the spec slot keeps its plain "additive mean" meaning for
    # every consumer, and `scale` commutes with the mean: scaling the
    # ensemble scales σ and μ together, as scaling a distribution should.
    return (σ²_eff, p_keep,
            zeroth ? s.b_growth : s.b_inter,
            dist,
            (zeroth ? s.μ_growth : s.μ_inter) * sqrt(σ²_eff))
end

"""
    signed_variance(; b_growth = 0.0, b_inter = 0.0,
                      μ_growth = 0.0, μ_inter = 0.0,
                      s_growth = 1.0, s_inter = 1.0,
                      base = taylor_variance) -> SignedSchedule

Build a sign-bias / mean-shift / scale schedule. `b_*` are fold
probabilities in `[−1, 1]` (sign gives the half-line, magnitude the fold
probability); `μ_*` are additive means in units of the effective σ; `s_*`
multiply σ and must be `> 0`. At their defaults (`b = μ = 0`, `s = 1`)
`signed_variance()` reproduces `base` exactly — including its RNG stream.

The partial-fold branch is gated and neither `μ` nor `s` consumes
randomness, so composing this wrapper at saturation or at zero costs
nothing: `signed_variance(; b_growth = 1.0, b_inter = -1.0)` draws the
identical stream to `truncated_variance()`.

# Example
```julia
# Competitive interactions, symmetric growth — one arm of the R2.4 grid.
sched = signed_variance(; b_inter = -1.0)

# Positive growth, symmetric interactions — the other arm.
sched = signed_variance(; b_growth = 1.0)

# Intermediate asymmetry.
sched = signed_variance(; b_growth = 0.5, b_inter = -0.5)

# Mean-shifted but symmetric-in-shape (a mean-negative Gaussian, not a
# half-Gaussian): the ecologically natural "competition-dominated" reading.
sched = signed_variance(; μ_inter = -0.8)

# The R3.3 (mean × shape) cells, all four moment-matched to E[a²] = σ².
# C1 is the baseline; C2 is `truncated`; C3 and C4 split C2's mean shift
# from its skew, and are what `s_*` exists for.
b      = -1.0                       # competitive corner
m, c   = fold_moments(b)            # m = b√(2/π), c = √(1 − m²)

C1 = signed_variance()                                        # symmetric, E[a] = 0
C2 = signed_variance(; b_inter = b)                           # skewed,    E[a] ≠ 0
C3 = signed_variance(; μ_inter = m / c,   s_inter = c)        # symmetric, E[a] ≠ 0
C4 = signed_variance(; b_inter = b, μ_inter = -m, s_inter = 1 / c)  # skewed, E[a] = 0

# Composes in any order with the other wrappers.
sched = uniform_variance(; base = signed_variance(; b_inter = -0.5,
                             base = sparse_variance(; p = 0.3)))
```

!!! note
    Pass `dist = :uniform` to `fold_moments` when the stack also carries
    `uniform_variance` — `E|z|` differs between the families, so the
    Gaussian `(m, c)` would leave a uniform cell off its moment target.
"""
# The `sgn` slot has a single owner. `TruncatedSchedule` and
# `SignedSchedule` both write it, so stacking them is order-dependent and
# would silently discard the inner one — exactly the failure mode the
# quintuple contract warns about, but between two wrappers rather than
# inside one. Reject it at construction; `truncated` is a special case of
# `signed`, so the stack is never needed.
_writes_sign(::Any)               = false
_writes_sign(::TruncatedSchedule) = true
_writes_sign(::SignedSchedule)    = true
function _sign_is_owned(sched)
    _writes_sign(sched) && return true
    hasproperty(sched, :base) || return false
    return _sign_is_owned(sched.base)
end

function signed_variance(; b_growth::Real = 0.0,
                           b_inter::Real  = 0.0,
                           μ_growth::Real = 0.0,
                           μ_inter::Real  = 0.0,
                           s_growth::Real = 1.0,
                           s_inter::Real  = 1.0,
                           base = taylor_variance)
    -1 ≤ b_growth ≤ 1 || throw(ArgumentError("b_growth must be in [-1, 1], got $b_growth"))
    -1 ≤ b_inter  ≤ 1 || throw(ArgumentError("b_inter must be in [-1, 1], got $b_inter"))
    isfinite(μ_growth) || throw(ArgumentError("μ_growth must be finite, got $μ_growth"))
    isfinite(μ_inter)  || throw(ArgumentError("μ_inter must be finite, got $μ_inter"))
    # Strictly positive: `s = 0` would collapse σ to zero and hand the drop
    # rule a deterministic coefficient, and a negative scale would flip the
    # half-line the fold already owns. Neither is an ensemble anyone wants
    # by accident; `b` and `μ` are the knobs for sign and location.
    (isfinite(s_growth) && s_growth > 0) ||
        throw(ArgumentError("s_growth must be finite and > 0, got $s_growth"))
    (isfinite(s_inter) && s_inter > 0) ||
        throw(ArgumentError("s_inter must be finite and > 0, got $s_inter"))
    _sign_is_owned(base) && throw(ArgumentError(
        "base already writes the sgn slot (truncated_variance / signed_variance); " *
        "the two would silently override each other. truncated_variance() is " *
        "signed_variance(; b_growth = 1.0, b_inter = -1.0) — use one or the other."))
    return SignedSchedule(base, Float64(b_growth), Float64(b_inter),
                          Float64(μ_growth), Float64(μ_inter),
                          Float64(s_growth), Float64(s_inter))
end

"""
    fold_moments(b; dist = :gaussian) -> (m, c)

Moments of the unit sign-fold at bias `b`: `m = E[z']` and
`c = √(Var[z'])`, where `z'` is a unit-variance draw `z` folded onto
`sign(b)·|z|` with probability `|b|`. `m = b·E|z|` and `c² = 1 − b²E|z|²`,
with `E|z| = √(2/π)` for `:gaussian` and `√3/2` for `:uniform`.

These are the two numbers Experiment B's moment-matched cells are built
from — see `signed_variance`'s example block.
"""
function fold_moments(b::Real; dist::Symbol = :gaussian)
    -1 ≤ b ≤ 1 || throw(ArgumentError("b must be in [-1, 1], got $b"))
    E_abs = dist === :uniform  ? sqrt(3.0) / 2 :
            dist === :gaussian ? sqrt(2 / π)   :
            throw(ArgumentError("dist must be :gaussian or :uniform, got $dist"))
    m = b * E_abs
    return (m, sqrt(1 - m^2))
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
            σ², p_keep, sgn, dist, μ = _draw_spec(variance_schedule, d, l, i)
            σ² ≥ 0 || throw(ArgumentError("variance_schedule returned negative variance $σ² at l = $l"))
            0 ≤ p_keep ≤ 1 || throw(ArgumentError("variance_schedule returned p_keep $p_keep ∉ [0,1] at l = $l, i = $i"))
            -1 ≤ sgn ≤ 1 || throw(ArgumentError("variance_schedule returned sgn $sgn ∉ [-1,+1] at l = $l, i = $i"))
            dist ∈ (:gaussian, :uniform) || throw(ArgumentError("variance_schedule returned dist $dist ∉ {:gaussian, :uniform} at l = $l, i = $i"))
            isfinite(μ) || throw(ArgumentError("variance_schedule returned non-finite μ $μ at l = $l, i = $i"))
            # Branch on p_keep == 1.0 so the dense RNG stream is preserved
            # bit-for-bit (no spurious `rand` draw on the dense path). The
            # masked branch keeps the prior `rand` → `(unit draw)` order.
            # `_apply_sign` draws only under a partial bias. No `iszero(μ)`
            # gate here (unlike `_draw_params`): the ±0.0 it would protect is
            # discarded by the `iszero(c)` skip two lines down either way.
            if isone(p_keep)
                g = _apply_sign(rng, _unit_draw(rng, dist), sgn)
                c = g * sqrt(σ²) + μ
            else
                take = rand(rng) < p_keep
                g    = _apply_sign(rng, _unit_draw(rng, dist), sgn)
                c    = take * (g * sqrt(σ²) + μ)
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
        signs::Vector{Float64}, dists::Vector{Symbol}, μs::Vector{Float64})

Build a parametric dense polynomial system once. `F` carries one
coefficient parameter per (equation, retained monomial) pair. The five
returned per-parameter vectors share a column-major layout — position
`(m-1)*n + i` holds the spec for equation `i` on retained monomial `m`:

- `σs`     — standard deviation of the coefficient's draw.
- `p_keep` — Bernoulli retention probability (∈ [0, 1]; `1.0` for
              any schedule without sparsity).
- `signs`  — sign bias ∈ [−1, 1] (`0.0` = unrestricted draw; `±1.0` =
              folded onto that half-line, i.e. drawn from `sgn · |·|`;
              intermediate `b` = folded with probability `|b|`). `0.0`
              for any schedule without sign restriction.
- `dists`  — distribution family (`:gaussian` or `:uniform`). All
              `:gaussian` for any schedule without `uniform_variance`
              in the stack.
- `μs`     — additive mean, applied after scaling by σ. All zeros for
              any schedule without `signed_variance` in the stack.

A monomial is globally dropped only if *every* equation has it
identically zero — `(σ = 0 and μ = 0)` or `p_keep = 0`. A nonzero mean
on a zero-variance coefficient is deterministically nonzero and must
survive, or `m_par` shifts and relocates every subsequent draw on every
schedule. Sign restrictions never drop a parameter.

The fast path consumes the 6-tuple by drawing per-trial parameter
vectors as

    g = randn(rng, m_par)                                  # or uniform half-width √3
    (fold g onto sign(b)·|g| with probability |b|)         # only if signs ≠ 0
    target_params = (g .* σs .+ μs) .* (rand(rng, m_par) .< p_keep)  # mask only if sparse

so each Monte Carlo trial gets fresh coefficients and, for sparse
schedules, a fresh Bernoulli mask. See `_draw_params` for the exact
stream, whose branch structure exists to keep every pre-existing
ensemble bit-identical: when `signs` is all zeros or saturated at `±1`,
`μs` is all zeros, `p_keep` is all ones, and `dists` is all `:gaussian`,
no additional randomness is consumed.

Old destructures (`F, σs`, `F, σs, p_keep`, `F, σs, p_keep, signs`,
`F, σs, p_keep, signs, dists`) continue to work — Julia ignores trailing
tuple elements.

# Example
```julia
F, σs, p_keep, signs, dists, μs = sample_kss_parametric(3, 2)
g  = randn(MersenneTwister(0), length(σs))
p₀ = (g .* σs .+ μs) .* (rand(MersenneTwister(0), length(σs)) .< p_keep)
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
    m_im_keep = Vector{Vector{Float64}}()
    for k in 0:d, l in multiexponents(n, k)
        l_vec = collect(Int, l)
        σs_per_eq = Vector{Float64}(undef, n)
        ps_per_eq = Vector{Float64}(undef, n)
        ss_per_eq = Vector{Float64}(undef, n)
        ds_per_eq = Vector{Symbol}(undef, n)
        μs_per_eq = Vector{Float64}(undef, n)
        for i in 1:n
            σ², p_keep, sgn, dist, μ = _draw_spec(variance_schedule, d, l_vec, i)
            σ² ≥ 0 || throw(ArgumentError("variance_schedule returned negative variance $σ² at l = $l_vec"))
            0 ≤ p_keep ≤ 1 || throw(ArgumentError("variance_schedule returned p_keep $p_keep ∉ [0,1] at l = $l_vec, i = $i"))
            -1 ≤ sgn ≤ 1 || throw(ArgumentError("variance_schedule returned sgn $sgn ∉ [-1,+1] at l = $l_vec, i = $i"))
            dist ∈ (:gaussian, :uniform) || throw(ArgumentError("variance_schedule returned dist $dist ∉ {:gaussian, :uniform} at l = $l_vec, i = $i"))
            isfinite(μ) || throw(ArgumentError("variance_schedule returned non-finite μ $μ at l = $l_vec, i = $i"))
            σs_per_eq[i] = sqrt(σ²)
            ps_per_eq[i] = p_keep
            ss_per_eq[i] = sgn
            ds_per_eq[i] = dist
            μs_per_eq[i] = μ
        end
        # Drop only if the monomial cannot contribute to any equation in any
        # draw: for every equation, either it is identically zero (σ = 0 AND
        # μ = 0) or it is always masked out (p_keep = 0). A zero-variance
        # coefficient with a nonzero mean is deterministically nonzero and
        # must be kept — dropping it changes M, hence m_par, hence the length
        # of `p_start = randn(rng, ComplexF64, m_par)`, which relocates every
        # subsequent draw on EVERY schedule including plain KSS.
        # Sign restrictions don't drop — a half-Gaussian still spans
        # nonzero values.
        all(j -> (iszero(σs_per_eq[j]) && iszero(μs_per_eq[j])) ||
                 iszero(ps_per_eq[j]), 1:n) && continue
        push!(kept_l, l_vec)
        push!(σ_im_keep, σs_per_eq)
        push!(p_im_keep, ps_per_eq)
        push!(s_im_keep, ss_per_eq)
        push!(d_im_keep, ds_per_eq)
        push!(m_im_keep, μs_per_eq)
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
    μs     = [m_im_keep[m][i] for m in 1:M for i in 1:n]
    return System(polys; variables = collect(x), parameters = vec(a)),
           σs, p_keep, signs, dists, μs
end

"""
    _draw_params(rng, σs, p_keep, signs, dists, μs, trials) -> Vector{Vector{Float64}}

Pre-draw `trials` parameter vectors for the `sample_kss_parametric` fast
path. Serial by construction so a threaded solve loop downstream stays
reproducible under a single user-supplied `rng` regardless of thread count.

RNG order per trial: unit draw → (optional partial-fold `rand`) → (mean
translation, consumes nothing) → (optional sparse `rand`).

Three branches exist purely to hold pre-existing streams fixed:

  - the sign overlay draws only under a PARTIAL bias `0 < |b| < 1`; at
    `b = 0` and `b = ±1` it is a pure transform, so `truncated` keeps its
    stream and every `truncated_*.csv` on disk stays reproducible.
  - the `μ` translation is skipped when `μs` is all zeros — `+0.0` would
    otherwise flip a `-0.0` coefficient (from `g < 0` times `σ = 0`) to
    `+0.0`, changing the bit pattern without changing the value.
  - `is_dense` skips the mask draw, preserving the plain-KSS stream.

Lives here rather than in `count.jl` because it is the fast-path mirror of
the `sample_kss_system` draw loop: both consume the same `_draw_spec`
quintuple, and a new spec slot has to land in both or neither.

Internal, and deliberately callable without a solve: the stream it produces
is pinned by the golden tests, which is the only way to assert the
bit-identity guarantee the schedule wrappers rest on.
"""
function _draw_params(rng::AbstractRNG,
                      σs::AbstractVector{Float64},
                      p_keep::AbstractVector{Float64},
                      signs::AbstractVector{Float64},
                      dists::AbstractVector{Symbol},
                      μs::AbstractVector{Float64},
                      trials::Int)
    m_par       = length(σs)
    is_dense    = all(isone, p_keep)
    has_partial = any(b -> 0 < abs(b) < 1, signs)
    # Saturated-only, and deliberately disjoint from `has_partial`: the
    # `signs * abs(g)` form below scales magnitudes rather than folding
    # signs, so it is correct only at |b| = 1. Naming it after the
    # precondition keeps the branch order from being load-bearing.
    has_saturated = any(!iszero, signs) && !has_partial
    has_mean      = any(!iszero, μs)
    all_uniform   = !isempty(dists) && all(d -> d === :uniform, dists)
    all_gaussian  = all(d -> d === :gaussian, dists)
    absb = has_partial ? abs.(signs)  : signs
    sgnb = has_partial ? sign.(signs) : signs
    params = Vector{Vector{Float64}}(undef, trials)
    for k in 1:trials
        g = if all_uniform
            (rand(rng, m_par) .* 2 .- 1) .* sqrt(3.0)
        elseif all_gaussian
            randn(rng, m_par)
        else
            # Mixed family. Not produced by the current wrappers (each
            # composes globally) but kept for safety.
            [d === :uniform ? (2 * rand(rng) - 1) * sqrt(3.0) : randn(rng)
             for d in dists]
        end
        if has_partial
            u = rand(rng, m_par)
            @. g = ifelse(u < absb, sgnb * abs(g), g)
        elseif has_saturated
            @. g = ifelse(iszero(signs), g, signs * abs(g))
        end
        p = g .* σs
        has_mean && (p .+= μs)
        is_dense || (p .*= (rand(rng, m_par) .< p_keep))
        params[k] = p
    end
    return params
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
