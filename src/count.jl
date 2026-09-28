# count.jl
#
# Counters built on the filters in `solve.jl`. Kept separate so the solver is
# not touched when a counter changes. A new CLASSIFIER (orthant occupancy,
# stability filters, Pf-style estimators, …) gets its own file under `src/`
# instead — see `orthants.jl` — and builds on the same `solve.jl` filters;
# this file stays counters.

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
#
# `indicators` is the per-trial Bernoulli outcome in trial order, kept
# alongside the aggregate rather than discarded. `n_feasible` is a
# sufficient statistic for a single cell, but not for a *difference*
# between two cells run on common random numbers (same seed, same
# `(n, d)`): there the trials are paired, and the covariance term that
# makes the paired SE smaller than the independent one is recoverable
# only from the joint 2×2 table. Summing first throws that away
# irreversibly.
function _feasibility_stats(positive_counts::AbstractVector{<:Integer})
    K = length(positive_counts)
    K ≥ 1 || throw(ArgumentError("need at least one trial, got K = $K"))
    indicators = BitVector(positive_counts .≥ 1)
    n_feasible = count(indicators)
    p          = n_feasible / K
    se         = K > 1 ? sqrt(p * (1 - p) / K) : 0.0
    return (probability = p, se = se, n_trials = K, n_feasible = n_feasible,
            indicators = indicators)
end

"""
    prob_feasibility(sample_fn;
                     trials::Int        = 200,
                     tol::Real          = 1e-8,
                     rng::AbstractRNG   = Random.default_rng(),
                     show_progress::Bool = false)
        -> (probability, se, n_trials, n_feasible, indicators)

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
        -> (probability, se, n_trials, n_feasible, indicators)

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
under a fixed `rng` regardless of thread count — which is also what makes
common random numbers work across ensembles: two schedules driven from the
same seed at the same `(n, d)` fold the *same* draw on trial `k`, so the
returned `indicators` of the two runs are paired trial-by-trial.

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

    F, σs, p_keep, signs, dists, μs = sample_kss_parametric(n, d;
                                                            variance_schedule = variance_schedule)
    m_par = length(σs)

    # Complex start (off the real discriminant) tracked once via total-degree.
    p_start = randn(rng, ComplexF64, m_par)
    R_start = HomotopyContinuation.solve(F;
                                         target_parameters = p_start,
                                         start_system      = :total_degree,
                                         show_progress     = false)
    sols_start = solutions(R_start)

    params = _draw_params(rng, σs, p_keep, signs, dists, μs, trials)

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
