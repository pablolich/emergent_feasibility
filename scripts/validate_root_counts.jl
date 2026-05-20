# scripts/validate_root_counts.jl
#
# Numerical check that the KSS-equivalent random GLV+HOI ensemble reproduces
#     E[N_R]  = sqrt(d)^n
#     E[N_R+] = (sqrt(d)/2)^n
# across (n, d) ∈ {1,…,6} × {2, 3, 4}.
#
# Pass criterion (per cell): |sample_mean - prediction| ≤ 3·SE(sample_mean),
# where SE = sample_std / sqrt(K) (Wald). For predictions below
# `ABS_FALLBACK_THRESHOLD` (where the relative-error metric becomes noisy),
# the gate falls back to an absolute tolerance `ABS_FALLBACK_TOL`.
#
# Run: julia --project scripts/validate_root_counts.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using Random, Statistics, Printf, Logging
using DataFrames, CSV
using HomotopyContinuation
using RandomZooHOI

# ─── configuration ──────────────────────────────────────────────────────────
# Ranges are CLI-overridable: `julia ... validate_root_counts.jl <n> <d> [K]`
# where each range is `a` (single int) or `a:b` (Julia UnitRange syntax).
function _parse_range(s::AbstractString)
    parts = split(s, ":")
    if length(parts) == 1
        v = parse(Int, parts[1]); return v:v
    elseif length(parts) == 2
        return parse(Int, parts[1]):parse(Int, parts[2])
    else
        throw(ArgumentError("range spec must be 'a' or 'a:b', got $s"))
    end
end

const SEED                   = 20260515
const N_RANGE                = length(ARGS) ≥ 1 ? _parse_range(ARGS[1]) : 1:6
const D_RANGE                = length(ARGS) ≥ 2 ? _parse_range(ARGS[2]) : 2:4
const K                      = length(ARGS) ≥ 3 ? parse(Int, ARGS[3])   : 200
const SE_GATE                = 3.0          # multiples of SE for the pass gate
const ABS_FALLBACK_THRESHOLD = 0.1          # use absolute tol when prediction < this
const ABS_FALLBACK_TOL       = 0.10         # absolute slack for tiny-prediction cells
const REAL_TOL               = 1e-8
const POSITIVE_TOL           = 1e-8
const OUT_CSV                = joinpath(@__DIR__, "..", "output", "validate_root_counts.csv")
# ────────────────────────────────────────────────────────────────────────────

Random.seed!(SEED)

"""
Run K systems for one (n, d) cell. Returns sample means + SEs.

Uses `sample_kss_parametric` to build the System once and then solves
each of the K coefficient draws via parameter homotopy from a fixed
generic start. Avoids the O(K) cost of re-compiling the expression
graph in `sample_kss_system`.
"""
function sweep_cell(n::Int, d::Int, K::Int)
    F, σs, _ = sample_kss_parametric(n, d)   # dense KSS path: p_keep is all 1.0, ignored.
    m_par = length(σs)

    # Generic COMPLEX start, solved once via total-degree. Complex coefficients
    # keep the homotopy path away from the real discriminant locus — otherwise
    # straight-line homotopy between two real KSS draws loses paths to
    # `terminated_step_size_too_small`.
    p_start = randn(ComplexF64, m_par)
    R_start = HomotopyContinuation.solve(F;
                                         target_parameters = p_start,
                                         start_system      = :total_degree,
                                         show_progress     = false)
    sols_start = solutions(R_start)

    # Pre-draw K parameter vectors serially from the script-level seeded
    # global RNG. The threaded loop below touches no RNG, so per-trial
    # results stay reproducible regardless of thread count.
    params = [randn(m_par) .* σs for _ in 1:K]

    real_counts     = Vector{Int}(undef, K)
    positive_counts = Vector{Int}(undef, K)

    # K trials in parallel; HC.jl's per-solve threading off to avoid
    # nesting threads. No `stop_early_cb` here: the script gates on
    # `E[N_R]` and `E[N_R+]`, both of which need the full per-trial counts.
    Threads.@threads for k in 1:K
        R_k = HomotopyContinuation.solve(F, sols_start;
                                         start_parameters  = p_start,
                                         target_parameters = params[k],
                                         show_progress     = false,
                                         threading         = false)
        real_counts[k]     = count_real(R_k;     tol = REAL_TOL)
        positive_counts[k] = count_positive(R_k; tol = POSITIVE_TOL)
    end
    # Feasibility = P(N_R+ ≥ 1); Wald SE for a Bernoulli proportion.
    p_feas  = mean(positive_counts .≥ 1)
    se_feas = K > 1 ? sqrt(p_feas * (1 - p_feas) / K) : 0.0

    return (
        mean_real        = mean(real_counts),
        mean_positive    = mean(positive_counts),
        feasibility_prob = p_feas,
        se_real          = K > 1 ? std(real_counts)     / sqrt(K) : 0.0,
        se_positive      = K > 1 ? std(positive_counts) / sqrt(K) : 0.0,
        se_feasibility   = se_feas,
    )
end

"Pass test for a single quantity, with absolute fallback for small predictions."
function passes(observed::Real, predicted::Real, se::Real)
    abs_diff = abs(observed - predicted)
    if predicted < ABS_FALLBACK_THRESHOLD
        return abs_diff ≤ max(SE_GATE * se, ABS_FALLBACK_TOL)
    else
        return abs_diff ≤ SE_GATE * se
    end
end

function rel_error(observed::Real, predicted::Real)
    predicted == 0 && return Inf
    return abs(observed - predicted) / predicted
end

function main()
    @info "validate_root_counts" SEED N_RANGE D_RANGE K
    rows = NamedTuple[]
    cell_pass = Bool[]

    for d in D_RANGE, n in N_RANGE
        t0 = time()
        s  = sweep_cell(n, d, K)
        dt = time() - t0

        pred_real = expected_real_roots(n, d)
        pred_pos  = expected_positive_roots(n, d)

        ok_real = passes(s.mean_real,     pred_real, s.se_real)
        ok_pos  = passes(s.mean_positive, pred_pos,  s.se_positive)
        push!(cell_pass, ok_real && ok_pos)

        push!(rows, (
            n                        = n,
            d                        = d,
            K                        = K,
            mean_real                = s.mean_real,
            mean_positive            = s.mean_positive,
            predicted_real           = pred_real,
            predicted_positive       = pred_pos,
            relative_error_real      = rel_error(s.mean_real, pred_real),
            relative_error_positive  = rel_error(s.mean_positive, pred_pos),
            se_real                  = s.se_real,
            se_positive              = s.se_positive,
            feasibility_prob         = s.feasibility_prob,
            se_feasibility           = s.se_feasibility,
            pass_real                = ok_real,
            pass_positive            = ok_pos,
            seconds                  = dt,
        ))

        @info @sprintf("(n=%d, d=%d) μR=%.3f vs %.3f | μ+=%.4f vs %.4f | %s (%.1fs)",
                       n, d, s.mean_real, pred_real,
                       s.mean_positive, pred_pos,
                       (ok_real && ok_pos) ? "PASS" : "FAIL", dt)
    end

    df = DataFrame(rows)
    mkpath(dirname(OUT_CSV))
    CSV.write(OUT_CSV, df)

    println("\n──────────────────── summary ────────────────────")
    println(df)
    println("─────────────────────────────────────────────────")
    @printf("CSV written to: %s\n", OUT_CSV)

    n_pass  = count(cell_pass)
    n_total = length(cell_pass)
    @printf("Cells passing (%.0f·SE gate, abs fallback %.2f when E<%.2f): %d / %d\n",
            SE_GATE, ABS_FALLBACK_TOL, ABS_FALLBACK_THRESHOLD, n_pass, n_total)

    if n_pass == n_total
        println("OVERALL: PASS")
        return 0
    else
        println("OVERALL: FAIL")
        return 1
    end
end

exit(main())
