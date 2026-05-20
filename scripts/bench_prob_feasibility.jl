# bench_prob_feasibility.jl
#
# Benchmark three implementations of `prob_feasibility` on the parametric
# fast path:
#
#   (1) baseline     — full enumeration of all paths, serial outer loop,
#                      HC.jl threading on (current `count.jl` implementation).
#   (2) early-stop   — `stop_early_cb` aborts the moment the first positive
#                      endpoint is observed; serial outer loop, HC threading on.
#   (3) early+thr    — early-stop + `Threads.@threads` over the K trials;
#                      HC threading off so threads don't fight each other.
#
# All three are seeded identically so the P estimate should match across
# variants (verifies correctness alongside timing).
#
# Run:
#   julia --project=. -t auto scripts/bench_prob_feasibility.jl

using Random
using Printf
using HomotopyContinuation
const HC = HomotopyContinuation

using RandomZooHOI

const TOL = 1e-8

# Predicate matching `positive_roots`: tracked successfully, finite,
# non-singular, real, all coords > -tol.
function is_positive_path(r; tol::Real = TOL)
    HC.is_success(r)     || return false
    HC.is_finite(r)      || return false
    HC.is_nonsingular(r) || return false
    s = HC.solution(r)
    maximum(abs ∘ imag, s) < tol || return false
    return minimum(real, s) > -tol
end

# Shared setup: compile parametric system once, solve start system once.
function _setup(n::Int, d::Int, rng::AbstractRNG)
    F, σs = sample_kss_parametric(n, d)
    m_par = length(σs)
    p_start = randn(rng, ComplexF64, m_par)
    R_start = HC.solve(F; target_parameters = p_start,
                       start_system = :total_degree, show_progress = false)
    return F, σs, m_par, p_start, solutions(R_start)
end

function bench_baseline(n, d; trials, rng)
    F, σs, m_par, p_start, sols_start = _setup(n, d, rng)
    n_feasible = 0
    for k in 1:trials
        p_k = randn(rng, m_par) .* σs
        R_k = HC.solve(F, sols_start;
                       start_parameters  = p_start,
                       target_parameters = p_k,
                       show_progress     = false)
        count_positive(R_k; tol = TOL) ≥ 1 && (n_feasible += 1)
    end
    return n_feasible / trials, n_feasible
end

function bench_early(n, d; trials, rng)
    F, σs, m_par, p_start, sols_start = _setup(n, d, rng)
    n_feasible = 0
    for k in 1:trials
        p_k = randn(rng, m_par) .* σs
        # HC.jl drops the result when stop_early_cb fires true, so we capture
        # the trigger as a side effect of the callback itself.
        flag = Ref(false)
        cb = r -> (ok = is_positive_path(r); ok && (flag[] = true); ok)
        HC.solve(F, sols_start;
                 start_parameters  = p_start,
                 target_parameters = p_k,
                 show_progress     = false,
                 stop_early_cb     = cb)
        flag[] && (n_feasible += 1)
    end
    return n_feasible / trials, n_feasible
end

function bench_threaded(n, d; trials, rng)
    F, σs, m_par, p_start, sols_start = _setup(n, d, rng)
    # Pre-draw all parameter vectors serially → reproducible + thread-safe.
    params = [randn(rng, m_par) .* σs for _ in 1:trials]
    indicators = zeros(Int, trials)
    Threads.@threads for k in 1:trials
        flag = Ref(false)               # fresh per task — no race
        cb = r -> (ok = is_positive_path(r); ok && (flag[] = true); ok)
        HC.solve(F, sols_start;
                 start_parameters  = p_start,
                 target_parameters = params[k],
                 show_progress     = false,
                 threading         = false,
                 stop_early_cb     = cb)
        indicators[k] = flag[] ? 1 : 0
    end
    n_feasible = sum(indicators)
    return n_feasible / trials, n_feasible
end

function run_case(n, d; trials = 500, warmup = 5)
    @printf("\n=== (n, d) = (%d, %d)   trials = %d   julia threads = %d ===\n",
            n, d, trials, Threads.nthreads())

    # Warmup each variant (amortize HC compile / JIT).
    bench_baseline(n, d; trials = warmup, rng = MersenneTwister(42))
    bench_early(   n, d; trials = warmup, rng = MersenneTwister(42))
    bench_threaded(n, d; trials = warmup, rng = MersenneTwister(42))

    # Time each variant — same seed → same systems → same P estimate.
    t_b = @elapsed (p_b, k_b) = bench_baseline(n, d; trials = trials, rng = MersenneTwister(1))
    t_e = @elapsed (p_e, k_e) = bench_early(   n, d; trials = trials, rng = MersenneTwister(1))
    t_t = @elapsed (p_t, k_t) = bench_threaded(n, d; trials = trials, rng = MersenneTwister(1))

    @printf("  baseline       %8.3f s    P = %.3f  (k = %d)\n",
            t_b, p_b, k_b)
    @printf("  early-stop     %8.3f s    P = %.3f  (k = %d)   speedup = %5.2fx\n",
            t_e, p_e, k_e, t_b / t_e)
    @printf("  early+thread   %8.3f s    P = %.3f  (k = %d)   speedup = %5.2fx\n",
            t_t, p_t, k_t, t_b / t_t)
end

run_case(2, 3; trials = 1000)
run_case(3, 3; trials = 1000)
