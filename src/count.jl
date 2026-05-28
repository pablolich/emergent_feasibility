# count.jl
#
# Counters built on the filters in `solve.jl`. Kept separate so that future
# classifiers (mixed sign patterns, stability-filtered equilibria, Pf-style
# estimators, …) can land here without touching the solver.

# Path-level mirror of `positive_roots`. Used as `stop_early_cb` in
# `prob_feasibility` so tracking aborts the moment one positive endpoint
# appears. Only safe when the consumer reduces the result to a Bernoulli
# `≥ 1` indicator — using it where a count or other statistic is required
# would silently truncate the per-trial enumeration.
function _is_positive_path(r; tol::Real = 1e-8)
    HomotopyContinuation.is_success(r)     || return false
    HomotopyContinuation.is_finite(r)      || return false
    HomotopyContinuation.is_nonsingular(r) || return false
    s = HomotopyContinuation.solution(r)
    maximum(abs ∘ imag, s) < tol || return false
    return minimum(real, s) > -tol
end

"""
    count_complex(R::Result) -> Int

Number of regular (non-singular, finite) solutions in `R`.

# Example
```julia
count_complex(solve_system(sample_kss_system(2, 3)))
```
"""
count_complex(R::Result) = length(all_complex_roots(R))

"""
    count_real(R::Result; tol::Real = 1e-8) -> Int

Number of solutions in `R` classified real by `real_roots`.

# Example
```julia
count_real(solve_system(sample_kss_system(2, 3)))
```
"""
count_real(R::Result; tol::Real = 1e-8) = length(real_roots(R; tol = tol))

"""
    count_positive(R::Result; tol::Real = 1e-8) -> Int

Number of solutions in `R` classified positive by `positive_roots`.

# Example
```julia
count_positive(solve_system(sample_kss_system(2, 3)))
```
"""
count_positive(R::Result; tol::Real = 1e-8) = length(positive_roots(R; tol = tol))

# Wald-SE Bernoulli stats from a vector of positive-root counts.
function _feasibility_stats(positive_counts::AbstractVector{<:Integer})
    K = length(positive_counts)
    K ≥ 1 || throw(ArgumentError("need at least one trial, got K = $K"))
    n_feasible = count(≥(1), positive_counts)
    p          = n_feasible / K
    se         = K > 1 ? sqrt(p * (1 - p) / K) : 0.0
    return (probability = p, se = se, n_trials = K, n_feasible = n_feasible)
end

"""
    prob_feasibility(sample_fn;
                     trials::Int        = 200,
                     tol::Real          = 1e-8,
                     rng::AbstractRNG   = Random.default_rng(),
                     show_progress::Bool = false)
        -> (probability, se, n_trials, n_feasible)

Monte Carlo estimate of `P(N_R+ ≥ 1)` for the ensemble defined by
`sample_fn(rng) -> System`. Sampler-agnostic: any ensemble (KSS, Taylor,
sparse mask, …) plugs in by passing the matching closure.

Returned `se` is the Wald SE of a Bernoulli proportion.

# Example
```julia
prob_feasibility(rng -> sample_kss_system(3, 4; rng); trials = 500)
prob_feasibility(rng -> sample_kss_system(3, 4; rng,
                       variance_schedule = taylor_variance); trials = 500)
```
"""
function prob_feasibility(sample_fn;
                          trials::Int         = 200,
                          tol::Real           = 1e-8,
                          rng::AbstractRNG    = Random.default_rng(),
                          show_progress::Bool = false)
    trials ≥ 1 || throw(ArgumentError("trials must be ≥ 1, got $trials"))
    positive_counts = Vector{Int}(undef, trials)
    for k in 1:trials
        F = sample_fn(rng)
        R = solve_system(F; show_progress = show_progress)
        positive_counts[k] = count_positive(R; tol = tol)
    end
    return _feasibility_stats(positive_counts)
end

"""
    prob_feasibility(n::Int, d::Int;
                     variance_schedule = multinomial_variance,
                     trials::Int      = 200,
                     tol::Real        = 1e-8,
                     rng::AbstractRNG = Random.default_rng())
        -> (probability, se, n_trials, n_feasible)

Fast-path estimate of `P(N_R+ ≥ 1)` for a dense `n`-variable, total-degree-`d`
ensemble defined by `variance_schedule`. Compiles the parametric system
once via `sample_kss_parametric`, solves a generic complex start once via
total-degree, then runs `trials` parameter homotopies. Drastically faster
than the generic method at fixed `(n, d)`.

The K trials are parallelized via `Threads.@threads`, so launch Julia with
`-t auto` (or `JULIA_NUM_THREADS=<N>`) to see the speedup. Each per-trial
solve runs `threading = false` to keep HC.jl from competing for the same
cores, and `stop_early_cb` aborts tracking as soon as one positive
endpoint appears (safe here because the consumer only needs `≥ 1`).
Parameter draws are pre-computed serially so the result is reproducible
under a fixed `rng` regardless of thread count.

# Example
```julia
prob_feasibility(3, 4; trials = 500)                                       # KSS
prob_feasibility(3, 4; variance_schedule = taylor_variance, trials = 500)  # Taylor
```
"""
function prob_feasibility(n::Int, d::Int;
                          variance_schedule  = multinomial_variance,
                          trials::Int        = 200,
                          tol::Real          = 1e-8,
                          rng::AbstractRNG   = Random.default_rng())
    trials ≥ 1 || throw(ArgumentError("trials must be ≥ 1, got $trials"))

    F, σs, p_keep, signs, dists = sample_kss_parametric(n, d;
                                                        variance_schedule = variance_schedule)
    m_par = length(σs)

    # Complex start (off the real discriminant) tracked once via total-degree.
    p_start = randn(rng, ComplexF64, m_par)
    R_start = HomotopyContinuation.solve(F;
                                         target_parameters = p_start,
                                         start_system      = :total_degree,
                                         show_progress     = false)
    sols_start = solutions(R_start)

    # Pre-draw all parameter vectors serially so the threaded loop stays
    # reproducible under a single user-supplied RNG. RNG order per trial:
    # unit draw → (optional truncation overlay) → (optional sparse `rand`).
    # The dense + Gaussian + non-truncated path preserves bit-for-bit the
    # prior RNG stream (vector `randn`); the uniform path uses a vector
    # `rand` of equal length.
    is_dense    = all(isone, p_keep)
    has_trunc   = any(!iszero, signs)
    all_uniform = !isempty(dists) && all(d -> d === :uniform, dists)
    params = Vector{Vector{Float64}}(undef, trials)
    for k in 1:trials
        g = if all_uniform
            (rand(rng, m_par) .* 2 .- 1) .* sqrt(3.0)
        elseif all(d -> d === :gaussian, dists)
            randn(rng, m_par)
        else
            # Mixed family. Not produced by the current wrappers (each
            # composes globally) but kept for safety.
            [d === :uniform ? (2 * rand(rng) - 1) * sqrt(3.0) : randn(rng)
             for d in dists]
        end
        has_trunc && (@. g = ifelse(iszero(signs), g, signs * abs(g)))
        p = g .* σs
        is_dense || (p .*= (rand(rng, m_par) .< p_keep))
        params[k] = p
    end

    indicators = zeros(Int, trials)
    Threads.@threads for k in 1:trials
        # HC.jl drops the result when stop_early_cb fires true; capture the
        # trigger via a Ref so we don't have to read paths back from Result.
        flag = Ref(false)
        cb = r -> begin
            ok = _is_positive_path(r; tol = tol)
            ok && (flag[] = true)
            return ok
        end
        HomotopyContinuation.solve(F, sols_start;
                                   start_parameters  = p_start,
                                   target_parameters = params[k],
                                   show_progress     = false,
                                   threading         = false,
                                   stop_early_cb     = cb)
        indicators[k] = flag[] ? 1 : 0
    end
    return _feasibility_stats(indicators)
end
