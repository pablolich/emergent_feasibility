# orthants.jl
#
# Orthant occupancy: which of the 2^n sign orthants the real roots of a sampled
# system land in, recorded PER TRIAL.
#
# Exists to separate the two assumptions stacked behind
#
#     P_f  ≈  1 − (1 − 2^-n)^E[N_R]
#
#   A (uniformity)    E[N_o] = E[N_R] / 2^n for every orthant o. EXACT, given
#                     the reflection symmetry of the ensemble — it is the whole
#                     content of E[N_R+] = E[N_R] / 2^n.
#   B (independence)  given N_R = j, the occupancies (N_o) are
#                     Multinomial(j, uniform). THE APPROXIMATION; exact only at
#                     d = 1.
#
# They fail differently: losing A takes the closed form with it, while losing B
# leaves E[N_R+] exact and moves only P_f. Key structural fact driving the
# design: A is visible in a histogram pooled over trials, B is NOT — independent,
# clustered and repelled occupancies all pool to the same flat histogram. So the
# per-trial occupancy is the unit of record here, and a pooled count is never
# enough.
#
# New classifier ⇒ new file: this builds on `solve.jl`'s filters
# and `sampling.jl`'s parametric fast path, and leaves both — and `count.jl` —
# untouched.
#
# The driver mirrors `prob_feasibility(n, d; …)` with ONE deliberate difference:
# no `stop_early_cb`. That callback aborts tracking at the first positive
# endpoint, which is exactly why no CSV in `output/prob_feasibility/` can answer
# this question — every one of them has a truncated root enumeration by
# construction. Full enumeration is the cost of the study.

"""
    n_orthants(n::Int) -> Int

`2^n`, the number of sign orthants in `n` dimensions.
"""
function n_orthants(n::Int)
    1 ≤ n ≤ 62 || throw(ArgumentError("need 1 ≤ n ≤ 62, got n = $n"))
    return 1 << n
end

"""
    feasible_orthant(n::Int) -> Int

Index of the all-positive orthant, `2^n - 1`.
"""
feasible_orthant(n::Int) = n_orthants(n) - 1

"""
    orthant_index(x::AbstractVector{<:Real}; tol::Real = 1e-8) -> Int

Index of the sign orthant containing `x`, as `Σ_i 2^(i-1) · 1[x_i > -tol]`;
runs `0` (every coordinate negative) to `2^n - 1` (every coordinate positive).

The `> -tol` rule is `positive_roots`' rule verbatim, so
`orthant_index(x) == feasible_orthant(n)` exactly when `positive_roots` keeps
`x`. That equivalence is load-bearing, not cosmetic: any other convention makes
the `P_f` measured here incomparable with the feasibility sweep already on disk.

# Example
```julia
orthant_index([1.0, -1.0])   # 1
orthant_index([1.0,  1.0])   # 3 == feasible_orthant(2)
```
"""
function orthant_index(x::AbstractVector{<:Real}; tol::Real = 1e-8)
    n = length(x)
    1 ≤ n ≤ 62 || throw(ArgumentError("need 1 ≤ length(x) ≤ 62, got $n"))
    o = 0
    @inbounds for i in 1:n
        x[i] > -tol && (o |= 1 << (i - 1))
    end
    return o
end

"""
    orthant_occupancy(n::Int, d::Int;
                      variance_schedule = multinomial_variance,
                      trials::Int      = 200,
                      tol::Real        = 1e-8,
                      rng::AbstractRNG = Random.default_rng(),
                      batch::Int       = 0,
                      progress::Bool   = false,
                      label::AbstractString = "")
        -> NamedTuple

Enumerate the real roots of `trials` independent draws from the dense
`(n, d)` ensemble defined by `variance_schedule`, and record which orthant each
one lands in, trial by trial.

Returns `(; n, d, trials, occupancy, n_paths, n_success, n_singular, n_infinity,
n_real, n_positive, min_abs_coord)`, where `occupancy[k]` maps orthant index →
count for trial `k` (occupied orthants only) and the rest are per-trial vectors.
`min_abs_coord[k]` is the smallest `|x_i|` over the trial's real roots (`Inf`
when it has none) — the boundary-proximity diagnostic, since a root sitting on
`x_i ≈ 0` has an arbitrary orthant.

Same fast path as `prob_feasibility(n, d)`: compile the parametric system once,
solve one generic complex start via total-degree, then run `trials` parameter
homotopies over `Threads.@threads`. Parameter draws are pre-computed serially,
so the result is reproducible under a fixed `rng` regardless of thread count —
which is also what pairs two schedules driven from the same seed at the same
`(n, d)` trial by trial.

Unlike `prob_feasibility` there is NO `stop_early_cb`: every path is tracked to
its endpoint, because a truncated enumeration cannot support any statistic
beyond the `≥ 1` indicator.

`batch` sets how many trials run between progress lines (`0` → about twenty
lines over the run, but never fewer trials than there are threads: a batch is
the unit of parallelism, so a smaller one leaves threads idle and at
`trials < nthreads` would run the whole K-loop serially). `progress` prints
elapsed + ETC and flushes, because SLURM block-buffers redirected output and an
unflushed line is invisible until the job exits.

# Example
```julia
res = orthant_occupancy(3, 3; trials = 50, rng = MersenneTwister(1))
res.occupancy[1]     # e.g. Dict(7 => 1, 2 => 2, 5 => 1)
```
"""
function orthant_occupancy(n::Int, d::Int;
                           variance_schedule = multinomial_variance,
                           trials::Int           = 200,
                           tol::Real             = 1e-8,
                           rng::AbstractRNG      = Random.default_rng(),
                           batch::Int            = 0,
                           progress::Bool        = false,
                           label::AbstractString = "")
    n ≥ 1      || throw(ArgumentError("n must be ≥ 1, got $n"))
    d ≥ 1      || throw(ArgumentError("d must be ≥ 1, got $d"))
    trials ≥ 1 || throw(ArgumentError("trials must be ≥ 1, got $trials"))
    batch ≥ 0  || throw(ArgumentError("batch must be ≥ 0, got $batch"))

    F, σs, p_keep, signs, dists, μs =
        sample_kss_parametric(n, d; variance_schedule = variance_schedule)
    m_par = length(σs)

    # Complex start (off the real discriminant) tracked once via total-degree.
    # Drawn before the parameters, as in `prob_feasibility`, so two schedules
    # sharing a seed at one (n, d) also share this and every later draw.
    p_start = randn(rng, ComplexF64, m_par)
    R_start = HomotopyContinuation.solve(F;
                                         target_parameters = p_start,
                                         start_system      = :total_degree,
                                         show_progress     = false)
    sols_start = solutions(R_start)

    params = _draw_params(rng, σs, p_keep, signs, dists, μs, trials)

    occupancy     = Vector{Dict{Int,Int}}(undef, trials)
    n_paths       = zeros(Int, trials)
    n_success     = zeros(Int, trials)
    n_singular    = zeros(Int, trials)
    n_infinity    = zeros(Int, trials)
    n_real        = zeros(Int, trials)
    n_positive    = zeros(Int, trials)
    min_abs_coord = fill(Inf, trials)

    feas = feasible_orthant(n)
    # A batch is the unit of parallelism as well as of progress reporting, so
    # the default floors at the thread count: `cld(trials, 20)` alone silently
    # serialises every run with `trials < 20 · nthreads`.
    bs   = batch > 0 ? batch : max(Threads.nthreads(), cld(trials, 20))
    t0   = time()
    done = 0
    for part in Iterators.partition(1:trials, bs)
        Threads.@threads for k in part
            R = HomotopyContinuation.solve(F, sols_start;
                                           start_parameters  = p_start,
                                           target_parameters = params[k],
                                           show_progress     = false,
                                           threading         = false)
            occ  = Dict{Int,Int}()
            mabs = Inf
            # `real_roots` rather than a hand-rolled filter, so the imaginary-part
            # convention is shared with the rest of the package by construction.
            for x in real_roots(R; tol = tol)
                o      = orthant_index(x; tol = tol)
                occ[o] = get(occ, o, 0) + 1
                m      = minimum(abs, x)
                m < mabs && (mabs = m)
            end
            occupancy[k]     = occ
            n_paths[k]       = HomotopyContinuation.ntracked(R)
            n_success[k]     = HomotopyContinuation.nsolutions(R)
            n_singular[k]    = HomotopyContinuation.nsingular(R)
            n_infinity[k]    = HomotopyContinuation.nat_infinity(R)
            n_real[k]        = sum(values(occ); init = 0)
            n_positive[k]    = get(occ, feas, 0)
            min_abs_coord[k] = mabs
        end
        done += length(part)
        if progress
            el  = time() - t0
            etc = el * (trials - done) / done
            pfx = isempty(label) ? "" : label * ": "
            println(stdout, "$(pfx)$(done)/$(trials) trials | elapsed " *
                            "$(round(Int, el))s | ETC $(round(Int, etc))s")
            flush(stdout)
        end
    end

    return (; n, d, trials, occupancy, n_paths, n_success, n_singular,
              n_infinity, n_real, n_positive, min_abs_coord)
end

# ---------------------------------------------------------------------------
# Estimators. All of them take the per-trial occupancy and nothing else, so the
# cell script and the merge step compute identical numbers from raw data — the
# merge pools chunks by re-running these over the concatenated trials rather
# than trying to average per-chunk summaries.
# ---------------------------------------------------------------------------

_mean(v) = isempty(v) ? NaN : sum(v) / length(v)

function _std(v)
    K = length(v)
    K < 2 && return NaN
    m = _mean(v)
    return sqrt(sum(x -> (x - m)^2, v) / (K - 1))
end

# SE of a bootstrap replicate vector. Non-finite replicates (a resample whose
# denominator came out zero — d = 1, where every binom(N_o, 2) and its prediction
# are 0) are dropped rather than allowed to poison the whole SE with a NaN.
_boot_se(v) = _std(filter(isfinite, v))

_ratio(num, den) = (s = sum(den); iszero(s) ? NaN : sum(num) / s)

# Per-trial quantities every estimator below is built from.
#
#   j     N_R, the real-root count            = Σ_o N_o
#   pos   N_+,  the feasible-orthant count    = N_{2^n-1}
#   S     Σ_o binom(N_o, 2), co-located pairs. THE HEADLINE: its null
#         expectation binom(j,2)·2^-n is exact by linearity alone (overlapping
#         pairs are irrelevant), it never saturates, and it is the leading order
#         at which independence can fail. Clustering pushes the ratio above 1.
#   D     #{o : N_o ≥ 1}, boxes covered. The same emptiness question as P_f
#         asked over all 2^n boxes instead of one, so far more precise —
#         but it SATURATES once N_R ≫ 2^n, and its sign flips: clustering
#         pushes it BELOW 1.
#   N     the 2^n × K table of per-orthant counts, for the f_o histogram.
#         Orthant-major so a bootstrap replicate sums whole columns,
#         which are contiguous.
function _trial_quantities(n::Int, occupancy::AbstractVector)
    K    = length(occupancy)
    B    = n_orthants(n)
    n ≤ 20 || throw(ArgumentError("materialising 2^n orthants needs n ≤ 20, got $n"))
    q    = 1 / B
    feas = B - 1

    j    = zeros(Float64, K)
    pos  = zeros(Float64, K)
    S    = zeros(Float64, K)
    Sp   = zeros(Float64, K)
    D    = zeros(Float64, K)
    Dp   = zeros(Float64, K)
    N    = zeros(Float64, B, K)          # orthant-major: bootstrap sums columns

    for k in 1:K
        occ = occupancy[k]
        jk  = 0
        sk  = 0.0
        dk  = 0
        for (o, c) in occ
            0 ≤ o < B || throw(ArgumentError("orthant $o out of range for n = $n"))
            c ≥ 0 || throw(ArgumentError("negative count $c at orthant $o"))
            iszero(c) && continue
            jk += c
            sk += c * (c - 1) / 2
            dk += 1
            N[o + 1, k] += c
        end
        j[k]   = jk
        pos[k] = get(occ, feas, 0)
        S[k]   = sk
        Sp[k]  = jk * (jk - 1) / 2 * q
        D[k]   = dk
        Dp[k]  = B * (1 - (1 - q)^jk)
    end
    return (; K, B, q, j, pos, S, Sp, D, Dp, N)
end

# Bootstrap over TRIALS — never over roots, since roots within a trial are
# dependent and that dependence is the object of study. One shared resampling
# pass drives every ratio, so the SEs are mutually consistent: each replicate
# draws K trial indices with replacement and re-sums the columns of `M`
# (quantity × trial, contiguous down a column) before any ratio is formed.
function _bootstrap_sums(M::AbstractMatrix{Float64}, n_bootstrap::Int, rng::AbstractRNG)
    Q, K = size(M)
    S    = zeros(Float64, Q, n_bootstrap)
    idx  = Vector{Int}(undef, K)
    for b in 1:n_bootstrap
        rand!(rng, idx, 1:K)
        @inbounds for t in 1:K
            kt = idx[t]
            @simd for r in 1:Q
                S[r, b] += M[r, kt]
            end
        end
    end
    return S
end

"""
    orthant_stats(n::Int, d::Int, occupancy::AbstractVector;
                  n_bootstrap::Int = 2000,
                  rng::AbstractRNG = MersenneTwister(20260901))
        -> NamedTuple

Scalar summaries of one cell's per-trial occupancy: the uniformity check (A),
the two independence statistics (B), and the four-way `P_f` decomposition.

`P_f` decomposition, all four from the same trials:

    Pf_emp        = mean_k 1[N_+ ≥ 1]                     # truth
    Pf_indep      = 1 − mean_k (1−2^-n)^{N_R(k)}          # empirical N_R law, B assumed
    Pf_paper_emp  = 1 − (1−2^-n)^{mean_k N_R(k)}          # + Jensen
    Pf_paper      = 1 − (1−2^-n)^{√dⁿ}                    # + closed form

so `err_indep` isolates the independence error, `err_jensen` the Jensen error
(signed `≤ 0`, since `a^t` is convex — the paper's form overestimates), and
`err_closed` the closed-form/path-loss residual, which doubles as a check on
`E[N_R] = √dⁿ`.

SEs are trial-level bootstraps. `f_max_dev_se` is the SE of `f_o` at the
observed argmax orthant, not of the maximum statistic itself, which would be
biased upward by the selection.

# Example
```julia
res = orthant_occupancy(2, 2; trials = 100, rng = MersenneTwister(1))
orthant_stats(2, 2, res.occupancy).S_ratio
```
"""
function orthant_stats(n::Int, d::Int, occupancy::AbstractVector;
                       n_bootstrap::Int = 2000,
                       rng::AbstractRNG = MersenneTwister(20260901))
    isempty(occupancy) && throw(ArgumentError("need at least one trial"))
    t = _trial_quantities(n, occupancy)
    K, B, q = t.K, t.B, t.q

    total_real = sum(t.j)
    f          = iszero(total_real) ? fill(NaN, B) : vec(sum(t.N; dims = 2)) ./ total_real
    dev        = abs.(f .- q)
    f_max_dev, imax = iszero(total_real) ? (NaN, 1) : findmax(dev)

    S_ratio = _ratio(t.S, t.Sp)
    D_ratio = _ratio(t.D, t.Dp)

    # Rows: S, Sp, D, Dp, N_R, then the orthant at the observed argmax.
    M = vcat(t.S', t.Sp', t.D', t.Dp', t.j', t.N[imax:imax, :])
    if K ≥ 2 && n_bootstrap ≥ 2
        Sb = _bootstrap_sums(M, n_bootstrap, rng)
        S_ratio_se   = _boot_se([iszero(Sb[2, b]) ? NaN : Sb[1, b] / Sb[2, b] for b in 1:n_bootstrap])
        D_ratio_se   = _boot_se([iszero(Sb[4, b]) ? NaN : Sb[3, b] / Sb[4, b] for b in 1:n_bootstrap])
        f_max_dev_se = _boot_se([iszero(Sb[5, b]) ? NaN : Sb[6, b] / Sb[5, b] for b in 1:n_bootstrap])
    else
        S_ratio_se = D_ratio_se = f_max_dev_se = NaN
    end

    Pf_emp       = count(≥(1), t.pos) / K
    Pf_emp_se    = K > 1 ? sqrt(Pf_emp * (1 - Pf_emp) / K) : 0.0
    Pf_indep     = 1 - _mean((1 - q) .^ t.j)
    mean_n_real  = _mean(t.j)
    Pf_paper_emp = 1 - (1 - q)^mean_n_real
    Pf_paper     = 1 - (1 - q)^expected_real_roots(n, d)

    return (; K, n_orthants = B,
              f_max_dev, f_max_dev_se, f_max_orthant = imax - 1,
              S_ratio, S_ratio_se, D_ratio, D_ratio_se,
              D_coverage = _mean(t.D) / B,
              Pf_emp, Pf_emp_se, Pf_indep, Pf_paper_emp, Pf_paper,
              err_indep  = Pf_emp - Pf_indep,
              err_jensen = Pf_indep - Pf_paper_emp,
              err_closed = Pf_paper_emp - Pf_paper,
              mean_n_real,
              expected_n_real     = expected_real_roots(n, d),
              mean_n_positive     = _mean(t.pos),
              expected_n_positive = expected_positive_roots(n, d))
end

"""
    orthant_histogram(n::Int, occupancy::AbstractVector;
                      n_bootstrap::Int = 2000,
                      rng::AbstractRNG = MersenneTwister(20260901))
        -> Vector{NamedTuple}

Pooled occupancy fraction per orthant — the assumption-A histogram (deliverable
P1). One row per orthant `0:2^n-1`, carrying `n_pos` (how many coordinates are
positive there, `count_ones(o)`), the pooled `count`, `frac = count / ΣN_R`,
its bootstrap SE, and the flat prediction `2^-n`.

Pooling over trials is legitimate HERE and only here: A is a statement about
marginals. It says nothing about B — clustered, independent and repelled
occupancies all pool to the same flat histogram.
"""
function orthant_histogram(n::Int, occupancy::AbstractVector;
                           n_bootstrap::Int = 2000,
                           rng::AbstractRNG = MersenneTwister(20260901))
    isempty(occupancy) && throw(ArgumentError("need at least one trial"))
    t = _trial_quantities(n, occupancy)
    K, B, q = t.K, t.B, t.q

    counts     = vec(sum(t.N; dims = 2))
    total_real = sum(t.j)
    frac       = iszero(total_real) ? fill(NaN, B) : counts ./ total_real

    se = fill(NaN, B)
    if K ≥ 2 && n_bootstrap ≥ 2 && !iszero(total_real)
        S = _bootstrap_sums(vcat(t.j', t.N), n_bootstrap, rng)
        for o in 1:B
            se[o] = _boot_se([iszero(S[1, b]) ? NaN : S[o + 1, b] / S[1, b]
                              for b in 1:n_bootstrap])
        end
    end

    return [(; orthant = o, n_pos = count_ones(o), count = Int(counts[o + 1]),
               frac = frac[o + 1], frac_se = se[o + 1], frac_pred = q)
            for o in 0:(B - 1)]
end

"""
    orthant_summary(res; boundary_tol::Real = 1e-6,
                    n_bootstrap::Int = 2000,
                    rng::AbstractRNG = MersenneTwister(20260901))
        -> NamedTuple

The one-row cell summary: `orthant_stats` plus the validity diagnostics that
live in the per-trial table rather than in the occupancy.

`res` is `orthant_occupancy`'s return value, or anything carrying the same
`n, d, occupancy, n_paths, n_success, n_real, min_abs_coord` fields — which is
how the merge step rebuilds a pooled cell from the CSVs and gets numbers
identical to the cell script's by construction.

- `fail_rate` — fraction of trials in which some path did not end at a regular
  finite solution. Such a trial undercounts `N_R`, biasing everything
  conditioned on it, so the headline ratios are recomputed over the clean
  subset as `S_ratio_clean` / `D_ratio_clean` / `Pf_emp_clean`. With no
  failures these are the full-sample values, unrecomputed and hence exactly
  equal.
- `boundary_frac` — fraction of trials with a real root within `boundary_tol`
  of a coordinate hyperplane, where the orthant assignment is decided by the
  `1e-8` tolerance rather than by the geometry.
"""
function orthant_summary(res;
                         boundary_tol::Real = 1e-6,
                         n_bootstrap::Int   = 2000,
                         rng::AbstractRNG   = MersenneTwister(20260901))
    n, d = res.n, res.d
    st   = orthant_stats(n, d, res.occupancy; n_bootstrap = n_bootstrap, rng = rng)
    K    = length(res.occupancy)

    # `n_real` is recomputed from the occupancy inside the driver, so a
    # disagreement here means the two tables were assembled from different runs
    # — worth an error rather than a silently mismatched row.
    length(res.n_real) == K ||
        throw(ArgumentError("n_real has $(length(res.n_real)) entries, occupancy has $K"))
    all(k -> res.n_real[k] == sum(values(res.occupancy[k]); init = 0), 1:K) ||
        throw(ArgumentError("n_real disagrees with the occupancy table"))

    keep      = res.n_success .== res.n_paths
    fail_rate = 1 - count(keep) / K
    K_clean   = count(keep)
    if iszero(fail_rate)
        S_ratio_clean, D_ratio_clean, Pf_emp_clean = st.S_ratio, st.D_ratio, st.Pf_emp
    elseif K_clean ≥ 1
        cl = orthant_stats(n, d, res.occupancy[keep]; n_bootstrap = 0, rng = rng)
        S_ratio_clean, D_ratio_clean, Pf_emp_clean = cl.S_ratio, cl.D_ratio, cl.Pf_emp
    else
        S_ratio_clean = D_ratio_clean = Pf_emp_clean = NaN
    end

    return (; st...,
              fail_rate,
              boundary_frac = count(<(boundary_tol), res.min_abs_coord) / K,
              K_clean, S_ratio_clean, D_ratio_clean, Pf_emp_clean)
end
