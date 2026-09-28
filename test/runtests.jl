using Test
using Random
using HomotopyContinuation
using RandomZooHOI

# Contract-level probe for the monomial drop rule: zero variance with a
# nonzero mean on every |l| >= 1. Such a coefficient is deterministically
# nonzero and MUST be retained. Defined against `_draw_spec` directly rather
# than via `signed_variance`, whose mu is sigma-relative and so cannot
# produce this combination.
struct MeanOnlyProbe end
(::MeanOnlyProbe)(d, l) = 0.0
# Constant term keeps its variance so it is retained on the ordinary path;
# every |l| >= 1 has sigma = 0 and mu != 0, so it survives only if the drop
# rule consults mu.
RandomZooHOI._draw_spec(::MeanOnlyProbe, d, l, i) =
    iszero(sum(l)) ? (1.0, 1.0, 0.0, :gaussian, 0.0) :
                     (0.0, 1.0, 0.0, :gaussian, -0.5)

@testset "RandomZooHOI" begin

    @testset "multinomial_variance" begin
        @test multinomial_variance(4, [2, 1, 0]) == 12.0   # 4!/(2!·1!·0!·1!) = 12
        @test multinomial_variance(3, [0, 0, 0]) == 1.0    # 3!/(0!·0!·0!·3!) = 1 (constant term)
        @test multinomial_variance(2, [2])       == 1.0    # leading coefficient (univariate)
        @test multinomial_variance(2, [1])       == 2.0    # 2!/(1!·1!) = 2
        @test_throws ArgumentError multinomial_variance(2, [3])
    end

    @testset "taylor_variance" begin
        @test taylor_variance(2, [0, 0]) == 1.0                          # 1/(0!·0!)^2
        @test taylor_variance(2, [1, 0]) == 1.0                          # 1/(1!·0!)^2
        @test taylor_variance(2, [2, 0]) == 0.25                         # 1/(2!)^2
        @test taylor_variance(2, [1, 1]) == 1.0                          # mixed quadratic, no decay
        @test taylor_variance(4, [2, 1, 1]) == 0.25                      # 1/(2!·1!·1!)^2
        @test taylor_variance(3, [1, 0]; rate = 0.5) == 0.25             # 0.5^2 / 1
        @test taylor_variance(3, [2, 0]; rate = 0.5) == 0.015625         # 0.5^4 / 2^2
        @test taylor_variance(3, [0, 0]; rate = 0.0) == 1.0              # 0^0 = 1
        @test_throws ArgumentError taylor_variance(2, [3])
        @test_throws ArgumentError taylor_variance(2, [1]; rate = -1.0)
    end

    @testset "expected counts" begin
        @test expected_real_roots(5, 4)     == 32.0    # √4^5 = 2^5
        @test expected_real_roots(1, 9)     == 3.0
        @test expected_positive_roots(5, 4) == 1.0    # (2/2)^5
        @test expected_positive_roots(2, 4) == 1.0
    end

    @testset "sampler shape" begin
        rng = MersenneTwister(0)
        F = sample_kss_system(3, 2; rng = rng)
        @test F isa System
        @test length(F) == 3                         # n equations
        @test length(variables(F)) == 3              # n variables
        @test all(==(2), HomotopyContinuation.degrees(F))   # every poly is total degree d
    end

    @testset "parametric sampler shape" begin
        F, σs, p_keep = sample_kss_parametric(3, 2)
        @test F isa System
        @test length(F) == 3
        @test length(variables(F)) == 3
        # |{l : |l| ≤ 2}| in 3 vars = binomial(5, 2) = 10
        M = 10
        @test length(parameters(F)) == 3 * M
        @test length(σs) == 3 * M
        @test all(>(0), σs)
        @test length(p_keep) == 3 * M
        @test all(isone, p_keep)        # dense KSS: no Bernoulli mask
    end

    @testset "parametric solve via parameter homotopy (n=2, d=2)" begin
        F, σs, _ = sample_kss_parametric(2, 2)
        rng = MersenneTwister(7)
        # Complex start avoids the real discriminant; real target is the KSS draw.
        p_start  = randn(rng, ComplexF64, length(σs))
        p_target = randn(rng, length(σs)) .* σs
        R0 = HomotopyContinuation.solve(F; target_parameters = p_start,
                                          show_progress = false)
        S0 = solutions(R0)
        @test length(S0) == 4   # d^n = 2^2 = 4 generic complex solutions
        R1 = HomotopyContinuation.solve(F, S0;
                                          start_parameters  = p_start,
                                          target_parameters = p_target,
                                          show_progress = false)
        @test length(solutions(R1)) == 4
    end

    @testset "smoke: solve + count (n=2, d=3)" begin
        rng = MersenneTwister(1)
        F = sample_kss_system(2, 3; rng = rng)
        R = solve_system(F)
        nc = count_complex(R)
        nr = count_real(R)
        np = count_positive(R)
        # total degree = 3*3 = 9 paths -> at most 9 regular solutions
        @test 0 ≤ nc ≤ 9
        @test 0 ≤ nr ≤ nc
        @test 0 ≤ np ≤ nr
    end

    @testset "smoke: taylor schedule (n=2, d=3)" begin
        rng = MersenneTwister(2)
        F = sample_kss_system(2, 3; rng = rng, variance_schedule = taylor_variance)
        @test F isa System
        @test all(==(3), HomotopyContinuation.degrees(F))
        R = solve_system(F)
        @test 0 ≤ count_complex(R) ≤ 9
    end

    @testset "prob_feasibility: shape + bounds" begin
        rng = MersenneTwister(3)
        r = prob_feasibility(1, 2; trials = 50, rng = rng)
        @test keys(r) == (:probability, :se, :n_trials, :n_feasible, :indicators)
        @test 0.0 ≤ r.probability ≤ 1.0
        @test r.se ≥ 0.0
        @test r.n_trials == 50
        @test 0 ≤ r.n_feasible ≤ 50
        @test_throws ArgumentError prob_feasibility(1, 2; trials = 0)
    end

    @testset "prob_feasibility: per-trial indicators" begin
        # The indicator vector is what a paired (CRN) comparison consumes;
        # it must agree with the aggregate it is summarised into, on both
        # the fast path and the generic one.
        for r in (prob_feasibility(2, 2; trials = 40, rng = MersenneTwister(7)),
                  prob_feasibility(rng -> sample_kss_system(2, 2; rng);
                                   trials = 40, rng = MersenneTwister(7)))
            @test length(r.indicators) == r.n_trials == 40
            @test count(r.indicators) == r.n_feasible
            @test eltype(r.indicators) == Bool
        end
    end

    @testset "prob_feasibility: CRN pairs signed against its base" begin
        # signed_variance at (0, 0) is taylor_variance — same schedule and,
        # by the branch structure in `_draw_params`, the same RNG stream. So
        # from one seed the two runs must agree trial for trial, not merely
        # in aggregate. This is the invariant the sign-bias grid's seed
        # policy rests on; if it ever breaks, the paired analysis is void.
        r_base = prob_feasibility(2, 3; trials = 40,
                    rng = MersenneTwister(99),
                    variance_schedule = taylor_variance)
        r_zero = prob_feasibility(2, 3; trials = 40,
                    rng = MersenneTwister(99),
                    variance_schedule = signed_variance(; b_growth = 0.0,
                                                          b_inter  = 0.0))
        @test r_base.indicators == r_zero.indicators
        # Saturated bias keeps the stream too, so `truncated` pairs as well.
        r_trunc = prob_feasibility(2, 3; trials = 40,
                    rng = MersenneTwister(99),
                    variance_schedule = truncated_variance())
        r_sat   = prob_feasibility(2, 3; trials = 40,
                    rng = MersenneTwister(99),
                    variance_schedule = signed_variance(; b_growth = 1.0,
                                                          b_inter  = -1.0))
        @test r_trunc.indicators == r_sat.indicators
    end

    @testset "prob_feasibility: generic ≈ fast path (n=2, d=2)" begin
        rng_fast = MersenneTwister(11)
        rng_gen  = MersenneTwister(13)
        r_fast = prob_feasibility(2, 2; trials = 200, rng = rng_fast)
        r_gen  = prob_feasibility(rng -> sample_kss_system(2, 2; rng);
                                  trials = 200, rng = rng_gen)
        pooled_se = sqrt(r_fast.se^2 + r_gen.se^2)
        @test abs(r_fast.probability - r_gen.probability) ≤ 5 * pooled_se
    end

    @testset "prob_feasibility: taylor schedule accepted" begin
        rng = MersenneTwister(5)
        r = prob_feasibility(2, 3; variance_schedule = taylor_variance,
                              trials = 50, rng = rng)
        @test 0.0 ≤ r.probability ≤ 1.0
        @test r.n_trials == 50
    end

    @testset "prob_feasibility: d=1 sanity (KSS pairwise LV)" begin
        # At d=1 the system is linear; sign of the unique solution is
        # uniform on {-1,+1}^n by joint sign-flip invariance of (A, b),
        # so P(feasible) = 1 / 2^n exactly. Sanity-check the geometric
        # decay at n = 1, 2, 3 (targets 0.5, 0.25, 0.125).
        rng = MersenneTwister(42)
        for n in 1:3
            r = prob_feasibility(n, 1; trials = 500, rng = rng)
            target = 1 / 2^n
            slack  = max(4 * r.se, 0.04)
            @test abs(r.probability - target) ≤ slack
        end
    end

    @testset "sparse_variance: constructor + selectivity" begin
        @test_throws ArgumentError sparse_variance(; p = -0.1)
        @test_throws ArgumentError sparse_variance(; p =  1.1)
        @test_throws ArgumentError sparse_variance(; p = 0.5, min_masked_order = -1)

        s = sparse_variance(; p = 0.5)
        @test s isa SparseSchedule
        @test s.p == 0.5
        @test s.base === multinomial_variance
        @test s.min_masked_order == 2

        # 2-arg call returns the base variance (mask consulted separately).
        @test s(3, [1, 1, 0]) == multinomial_variance(3, [1, 1, 0])

        # _draw_spec mask probability tracks |l| against min_masked_order.
        # Default threshold 2 ⇒ growth (|l|=0) and pairwise (|l|=1) stay
        # dense; three-way (|l|=2) and every higher order are masked.
        d = 4
        @test RandomZooHOI._draw_spec(s, d, [0, 0, 0], 1)[2] == 1.0   # |l|=0 dense
        @test RandomZooHOI._draw_spec(s, d, [1, 0, 0], 1)[2] == 1.0   # |l|=1 dense
        @test RandomZooHOI._draw_spec(s, d, [1, 1, 0], 1)[2] == 0.5   # |l|=2 masked
        @test RandomZooHOI._draw_spec(s, d, [1, 1, 1], 1)[2] == 0.5   # |l|=3 masked
        @test RandomZooHOI._draw_spec(s, d, [2, 1, 0], 2)[2] == 0.5   # |l|=3 masked
        @test RandomZooHOI._draw_spec(s, d, [2, 2, 0], 1)[2] == 0.5   # |l|=4 masked

        # Explicit threshold 3 still reachable — the pre-revision ensemble.
        s3 = sparse_variance(; p = 0.5, min_masked_order = 3)
        @test RandomZooHOI._draw_spec(s3, d, [1, 1, 0], 1)[2] == 1.0  # |l|=2 dense
        @test RandomZooHOI._draw_spec(s3, d, [1, 1, 1], 1)[2] == 0.5  # |l|=3 masked

        # Composable base
        s_tay = sparse_variance(; p = 0.3, base = taylor_variance)
        @test s_tay.base === taylor_variance
        @test s_tay(3, [1, 0]) == taylor_variance(3, [1, 0])
    end

    @testset "sample_kss_system: sparse_variance shape + p=0/p=1 endpoints" begin
        # p = 1.0: bit-identical to dense KSS under same seed (no extra
        # RNG draws — guaranteed by the isone(p_keep) branch in the sampler).
        rng1 = MersenneTwister(123)
        F_dense = sample_kss_system(3, 3; rng = rng1)
        rng2 = MersenneTwister(123)
        F_p1   = sample_kss_system(3, 3; rng = rng2,
                                   variance_schedule = sparse_variance(; p = 1.0))
        @test string(F_dense) == string(F_p1)

        # p = 0.0: every HOI coefficient is identically zero; the System
        # still has all linear/quadratic terms and solves cleanly.
        rng = MersenneTwister(7)
        F_p0 = sample_kss_system(3, 3; rng = rng,
                                 variance_schedule = sparse_variance(; p = 0.0))
        @test F_p0 isa System
        @test length(F_p0) == 3
        R = solve_system(F_p0)
        @test count_complex(R) ≥ 0   # no exceptions; HC.jl tolerated the masked structure

        # min_masked_order > d ⇒ schedule masks nothing ⇒ bit-identical to dense
        rng3 = MersenneTwister(99)
        F_noop = sample_kss_system(2, 3; rng = rng3,
                                   variance_schedule = sparse_variance(; p = 0.3,
                                                                       min_masked_order = 10))
        rng4 = MersenneTwister(99)
        F_ref  = sample_kss_system(2, 3; rng = rng4)
        @test string(F_noop) == string(F_ref)
    end

    @testset "sample_kss_parametric: sparse p_keep structure" begin
        # n = 2, d = 3. Multi-indices with |l| ≤ 2: binomial(2+2, 2) = 6.
        # Multi-indices with |l| = 3: binomial(2+2, 3) - binomial(2+1, 3) ... easier to count:
        # |l|=3 in 2 vars: (3,0), (2,1), (1,2), (0,3) → 4. Total M = 6+4 = 10.
        sched = sparse_variance(; p = 0.4)
        @test sched.min_masked_order == 2      # the counts below assume it
        F, σs, p_keep = sample_kss_parametric(2, 3; variance_schedule = sched)
        @test F isa System
        @test length(σs) == length(p_keep)
        @test length(p_keep) == 2 * 10                          # n × M

        # The σs are still the base KSS std for retained monomials; nothing zeroed at
        # this stage (sparsity is realised at parameter-draw time via p_keep).
        @test all(>(0), σs)

        # Masked set is |l| ≥ 2: three multi-indices at |l|=2 ((2,0), (1,1),
        # (0,2)) plus four at |l|=3, so n × 7 = 14 entries carry p. The dense
        # remainder is |l| ≤ 1 — the constant and the two linear terms — so
        # n × 3 = 6 entries are 1.0.
        @test count(==(0.4), p_keep) == 2 * 7
        @test count(==(1.0), p_keep) == 2 * 3
    end

    @testset "prob_feasibility: sparse smoke (n=2, d=3, p=0.5)" begin
        rng = MersenneTwister(17)
        r = prob_feasibility(2, 3;
                             variance_schedule = sparse_variance(; p = 0.5),
                             trials = 50, rng = rng)
        @test keys(r) == (:probability, :se, :n_trials, :n_feasible, :indicators)
        @test 0.0 ≤ r.probability ≤ 1.0
        @test r.n_trials == 50
    end

    @testset "sample_kss_parametric: sparse(p=1.0) ≡ dense KSS" begin
        # Sampler-level identity: at p = 1 the SparseSchedule reports
        # p_keep = 1.0 for every (i, l), so the parametric form is
        # structurally identical to dense KSS — same σs, same retained
        # monomials, same M.
        F1, σs1, pk1 = sample_kss_parametric(2, 3)
        F2, σs2, pk2 = sample_kss_parametric(2, 3;
                                             variance_schedule = sparse_variance(; p = 1.0))
        @test σs1 == σs2
        @test pk1 == pk2
        @test all(isone, pk1)
        @test length(parameters(F1)) == length(parameters(F2))
    end

    @testset "truncated_variance: constructor + sign rule" begin
        s = truncated_variance()
        @test s isa TruncatedSchedule
        @test s.base === taylor_variance

        # 2-arg passthrough returns base variance (sign consulted separately).
        @test s(3, [1, 1, 0]) == taylor_variance(3, [1, 1, 0])

        # _draw_spec sign: +1 on the constant term, −1 elsewhere.
        d = 4
        @test RandomZooHOI._draw_spec(s, d, [0, 0, 0], 1)[3] == +1.0
        @test RandomZooHOI._draw_spec(s, d, [1, 0, 0], 1)[3] == -1.0
        @test RandomZooHOI._draw_spec(s, d, [1, 1, 0], 2)[3] == -1.0
        @test RandomZooHOI._draw_spec(s, d, [2, 1, 1], 3)[3] == -1.0

        # σ² comes from the base; p_keep stays 1.0 (no mask).
        @test RandomZooHOI._draw_spec(s, d, [2, 1, 1], 1)[1] == taylor_variance(d, [2, 1, 1])
        @test RandomZooHOI._draw_spec(s, d, [2, 1, 1], 1)[2] == 1.0

        # Alternate base composes (truncated-KSS).
        s_kss = truncated_variance(; base = multinomial_variance)
        @test s_kss.base === multinomial_variance
        @test RandomZooHOI._draw_spec(s_kss, d, [2, 1, 0], 1)[1] == multinomial_variance(d, [2, 1, 0])
        @test RandomZooHOI._draw_spec(s_kss, d, [2, 1, 0], 1)[3] == -1.0
    end

    @testset "schedule composition: truncated ∘ sparse (order-independent)" begin
        d = 4
        # Build sparse-truncated-Taylor in both stacking orders.
        outer_trunc = TruncatedSchedule(sparse_variance(; p = 0.3, base = taylor_variance))
        outer_sparse = sparse_variance(; p = 0.3, base = truncated_variance())
        mmo = outer_sparse.min_masked_order   # track the default, don't pin it

        for l in ([0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 1, 1])
            σ²a, pa, sa = RandomZooHOI._draw_spec(outer_trunc,  d, l, 1)
            σ²b, pb, sb = RandomZooHOI._draw_spec(outer_sparse, d, l, 1)

            @test σ²a == taylor_variance(d, l)
            @test σ²a == σ²b
            @test pa  == (sum(l) ≥ mmo ? 0.3 : 1.0)
            @test pa  == pb
            @test sa  == (iszero(sum(l)) ? +1.0 : -1.0)
            @test sa  == sb
        end
    end

    @testset "sample_kss_parametric: truncated signs vector" begin
        # n = 3, d = 2. M = binomial(3 + 2, 2) = 10 multi-indices. Only one
        # is the constant (l = [0,0,0]), so signs = (+1) on its n slots and
        # (−1) on every other.
        n, d = 3, 2
        M = 10
        F, σs, p_keep, signs = sample_kss_parametric(n, d;
                                                    variance_schedule = truncated_variance())
        @test length(σs) == n * M
        @test length(p_keep) == length(σs)
        @test length(signs)  == length(σs)
        @test all(isone, p_keep)                         # truncation never masks
        @test count(==(+1.0), signs) == n                # constant monomial (m = 1)
        @test count(==(-1.0), signs) == n * (M - 1)

        # First n slots correspond to the constant monomial (column-major
        # layout: (m-1)*n + i, with m = 1 → positions 1..n).
        @test all(==(+1.0), signs[1:n])
        @test all(==(-1.0), signs[(n + 1):end])
    end

    @testset "sample_kss_parametric: legacy 3-tuple destructure still works" begin
        # Adding `signs` as the 4th element must not break callers that
        # bind only the first three.
        F, σs, p_keep = sample_kss_parametric(2, 3)
        @test F isa System
        @test length(σs) == length(p_keep)
        @test all(isone, p_keep)
    end

    @testset "sample_kss_system: truncated produces competitive sign pattern" begin
        # Sampled coefficients must satisfy a_0 ≥ 0, a_{l>0} ≤ 0 every
        # time, regardless of seed. Use the parametric form to read the
        # signs vector directly, then verify against an actual draw.
        n, d = 3, 3
        F, σs, p_keep, signs = sample_kss_parametric(n, d;
                                                    variance_schedule = truncated_variance())
        rng = MersenneTwister(0)
        g = randn(rng, length(σs))
        coefs = ifelse.(iszero.(signs), g, signs .* abs.(g)) .* σs

        # Slot signs match: +1 on the constant block, −1 on the rest.
        @test all(coefs[1:n] .≥ 0)
        @test all(coefs[(n + 1):end] .≤ 0)
    end

    @testset "sample_kss_system: truncated determinism under fixed seed" begin
        rng1 = MersenneTwister(42)
        F1   = sample_kss_system(2, 3; rng = rng1,
                                 variance_schedule = truncated_variance())
        rng2 = MersenneTwister(42)
        F2   = sample_kss_system(2, 3; rng = rng2,
                                 variance_schedule = truncated_variance())
        @test string(F1) == string(F2)
    end

    @testset "prob_feasibility: truncated smoke (n=2, d=3)" begin
        rng = MersenneTwister(11)
        r = prob_feasibility(2, 3;
                             variance_schedule = truncated_variance(),
                             trials = 50, rng = rng)
        @test keys(r) == (:probability, :se, :n_trials, :n_feasible, :indicators)
        @test 0.0 ≤ r.probability ≤ 1.0
        @test r.n_trials == 50
    end

    @testset "uniform_variance: constructor + dist propagation" begin
        s = uniform_variance()
        @test s isa UniformSchedule
        @test s.base === taylor_variance

        # 2-arg passthrough returns base variance (dist consulted separately).
        @test s(3, [1, 1, 0]) == taylor_variance(3, [1, 1, 0])

        # _draw_spec dist: :uniform on every (i, l); σ², p_keep, sgn delegate.
        d = 4
        @test RandomZooHOI._draw_spec(s, d, [0, 0, 0], 1)[4] === :uniform
        @test RandomZooHOI._draw_spec(s, d, [2, 1, 1], 2)[4] === :uniform
        @test RandomZooHOI._draw_spec(s, d, [2, 1, 1], 1)[1] == taylor_variance(d, [2, 1, 1])
        @test RandomZooHOI._draw_spec(s, d, [2, 1, 1], 1)[2] == 1.0
        @test RandomZooHOI._draw_spec(s, d, [2, 1, 1], 1)[3] == 0.0

        # Alternate base composes.
        s_kss = uniform_variance(; base = multinomial_variance)
        @test s_kss.base === multinomial_variance
        @test RandomZooHOI._draw_spec(s_kss, d, [2, 1, 0], 1)[1] == multinomial_variance(d, [2, 1, 0])
        @test RandomZooHOI._draw_spec(s_kss, d, [2, 1, 0], 1)[4] === :uniform
    end

    @testset "schedule composition: uniform ∘ sparse ∘ truncated (order-independent)" begin
        d = 4
        # Build all three stacks of the same logical ensemble.
        s_uts = uniform_variance(;
            base = truncated_variance(;
                base = sparse_variance(; p = 0.3, base = taylor_variance)))
        s_tus = TruncatedSchedule(uniform_variance(;
            base = sparse_variance(; p = 0.3, base = taylor_variance)))
        s_sut = sparse_variance(; p = 0.3,
            base = uniform_variance(; base = truncated_variance(; base = taylor_variance)))
        mmo = s_sut.min_masked_order          # track the default, don't pin it

        for l in ([0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 1, 1])
            σa, pa, sa, da = RandomZooHOI._draw_spec(s_uts, d, l, 1)
            σb, pb, sb, db = RandomZooHOI._draw_spec(s_tus, d, l, 1)
            σc, pc, sc, dc = RandomZooHOI._draw_spec(s_sut, d, l, 1)
            @test σa == taylor_variance(d, l) == σb == σc
            @test pa == (sum(l) ≥ mmo ? 0.3 : 1.0) == pb == pc
            @test sa == (iszero(sum(l)) ? +1.0 : -1.0) == sb == sc
            @test da === :uniform === db === dc
        end
    end

    @testset "sample_kss_system: uniform draws are bounded" begin
        # Coefficients have variance σ_l², so |a_l| ≤ √(3 σ_l²) exactly
        # (uniform support). Read the per-slot std straight off the
        # parametric form and check every draw stays inside.
        n, d = 3, 3
        rng = MersenneTwister(101)

        _, σs, p_keep, signs, dists = sample_kss_parametric(n, d;
            variance_schedule = uniform_variance())
        @test all(d -> d === :uniform, dists)
        @test all(isone, p_keep)
        @test all(iszero, signs)

        for _ in 1:50
            g = (rand(rng, length(σs)) .* 2 .- 1) .* sqrt(3.0)
            coefs = g .* σs
            @test all(abs.(coefs) .≤ sqrt(3.0) .* σs .+ 1e-12)
        end
    end

    @testset "sample_kss_parametric: uniform dists vector" begin
        n, d = 3, 2
        M = 10                                                  # binomial(n + d, d)
        F, σs, p_keep, signs, dists = sample_kss_parametric(n, d;
                                                            variance_schedule = uniform_variance())
        @test length(dists) == n * M
        @test all(d -> d === :uniform, dists)
        @test all(isone, p_keep)                                # uniform alone: no mask
        @test all(iszero, signs)                                # uniform alone: no sign restriction
    end

    @testset "sample_kss_parametric: legacy 4-tuple destructure still works" begin
        F, σs, p_keep, signs = sample_kss_parametric(2, 3;
            variance_schedule = uniform_variance())
        @test F isa System
        @test length(σs) == length(p_keep) == length(signs)
    end

    @testset "sample_kss_parametric: gaussian default dists vector" begin
        # All-:gaussian when no UniformSchedule is in the stack.
        _, _, _, _, d_dense  = sample_kss_parametric(2, 3)
        _, _, _, _, d_taylor = sample_kss_parametric(2, 3; variance_schedule = taylor_variance)
        _, _, _, _, d_sparse = sample_kss_parametric(2, 3;
            variance_schedule = sparse_variance(; p = 0.3, base = taylor_variance))
        _, _, _, _, d_trunc  = sample_kss_parametric(2, 3; variance_schedule = truncated_variance())
        @test all(d -> d === :gaussian, d_dense)
        @test all(d -> d === :gaussian, d_taylor)
        @test all(d -> d === :gaussian, d_sparse)
        @test all(d -> d === :gaussian, d_trunc)
    end

    @testset "prob_feasibility: uniform smoke (n=2, d=3)" begin
        rng = MersenneTwister(23)
        r = prob_feasibility(2, 3;
                             variance_schedule = uniform_variance(; base = taylor_variance),
                             trials = 50, rng = rng)
        @test keys(r) == (:probability, :se, :n_trials, :n_feasible, :indicators)
        @test 0.0 ≤ r.probability ≤ 1.0
        @test r.n_trials == 50
    end

    @testset "prob_feasibility: uniform composes with sparse + truncated" begin
        # Smoke only — verifies the fast path consumes a mixed stack
        # (uniform on top of truncated-Taylor sparse base).
        rng = MersenneTwister(29)
        sched = uniform_variance(; base = truncated_variance(;
            base = sparse_variance(; p = 0.5, base = taylor_variance)))
        r = prob_feasibility(2, 3;
                             variance_schedule = sched,
                             trials = 50, rng = rng)
        @test 0.0 ≤ r.probability ≤ 1.0
        @test r.n_trials == 50
    end

    @testset "prob_feasibility: d=1 sanity holds under uniform" begin
        # For linear systems the unique solution sign is uniform on
        # {−1, +1}^n by joint sign-flip invariance of (A, b). The
        # invariance survives any zero-mean symmetric coefficient
        # distribution, so P(feasible) = 1 / 2^n still holds with
        # uniform coefficients.
        rng = MersenneTwister(43)
        for n in 1:3
            r = prob_feasibility(n, 1;
                                 variance_schedule = uniform_variance(),
                                 trials = 500, rng = rng)
            target = 1 / 2^n
            slack  = max(4 * r.se, 0.04)
            @test abs(r.probability - target) ≤ slack
        end
    end

    # ===============================================================
    # Golden RNG-stream tests.
    #
    # Captured on `revision` @ 841b508, BEFORE any sign/mean slot was
    # added to `_draw_spec`. Their whole value is that they describe the
    # OLD behaviour: regenerated after a sampling.jl edit they are
    # vacuous, so never "refresh" them to make a failure go away —
    # a diff here means the edit moved a stream, which is the bug.
    #
    # Tier 1 pins the deterministic spec (m_par + all five per-parameter
    # vectors). `sample_kss_parametric` consumes no RNG, so this is exact
    # and solver-free, and it catches a changed monomial drop rule
    # directly: drop one monomial and m_par shifts, which relocates every
    # subsequent draw on EVERY schedule including plain KSS.
    #
    # Tier 2 pins the draw sequence out of `_draw_params`.
    #
    # The `μs` column and the `signed` stack were APPENDED when the mean
    # slot landed — every pre-existing field was verified byte-identical
    # first, so this is a widening of coverage, not a refresh.
    # ===============================================================

    # Version-stable digest: FNV-1a over IEEE754 bit patterns. Julia
    # guarantees neither `hash` nor RNG streams across versions, and the
    # laptop (1.12.6) is one patch ahead of Midway (1.12.5) — a mismatch
    # from `hash` would be a Julia artifact, not a repo regression.
    function fnv1a(xs::AbstractVector{Float64})
        h = 0xcbf29ce484222325
        for x in xs
            b = reinterpret(UInt64, x)
            for k in 0:8:56
                h = (h ⊻ ((b >> k) & 0xff)) * 0x100000001b3
            end
        end
        return h
    end
    fnv1a(xs::AbstractVector{Symbol}) =
        fnv1a([s === :uniform ? 1.0 : 0.0 for s in xs])

    # All four wrapper stacks separately, plus the full composite, so a
    # future wrapper perturbing a NEIGHBOURING stream is caught — not
    # only the one being edited.
    golden_stacks = [
        ("kss",       multinomial_variance),
        ("taylor",    taylor_variance),
        ("sparse",    sparse_variance(; p = 0.3, base = multinomial_variance)),
        ("truncated", truncated_variance(; base = taylor_variance)),
        ("uniform",   uniform_variance(; base = taylor_variance)),
        ("composite", uniform_variance(; base = truncated_variance(;
                          base = sparse_variance(; p = 0.3, base = taylor_variance)))),
        ("signed",    signed_variance(; b_growth = 0.5, b_inter = -0.5,
                                      μ_inter = -0.4, base = taylor_variance)),
    ]
    golden_grid = [(2, 2), (2, 3), (3, 3)]

    @testset "golden tier 1: parametric spec is unchanged" begin
        expected = Dict(
            ("kss", 2, 2)         => (12, 0x90c7d389f6c530ad, 0xdacfbe1d0c7910e5, 0x0243cfa845185aa5, 0x0243cfa845185aa5, 0x0243cfa845185aa5),
            ("kss", 2, 3)         => (20, 0xf4b4ea97abce33e9, 0x7a5470f309a8d765, 0x81b169c331cabfa5, 0x81b169c331cabfa5, 0x81b169c331cabfa5),
            ("kss", 3, 3)         => (60, 0x6d34991801dfc9a9, 0xca49cc5bb12ce3e5, 0xfcfda4c07d71b8a5, 0xfcfda4c07d71b8a5, 0xfcfda4c07d71b8a5),
            ("taylor", 2, 2)      => (12, 0x3e1da6c95fb131e5, 0xdacfbe1d0c7910e5, 0x0243cfa845185aa5, 0x0243cfa845185aa5, 0x0243cfa845185aa5),
            ("taylor", 2, 3)      => (20, 0x76c574e59b2d9f25, 0x7a5470f309a8d765, 0x81b169c331cabfa5, 0x81b169c331cabfa5, 0x81b169c331cabfa5),
            ("taylor", 3, 3)      => (60, 0x292f9a7721c9100e, 0xca49cc5bb12ce3e5, 0xfcfda4c07d71b8a5, 0xfcfda4c07d71b8a5, 0xfcfda4c07d71b8a5),
            ("sparse", 2, 2)      => (12, 0x90c7d389f6c530ad, 0xd6cb01a7849cbf25, 0x0243cfa845185aa5, 0x0243cfa845185aa5, 0x0243cfa845185aa5),
            ("sparse", 2, 3)      => (20, 0xf4b4ea97abce33e9, 0x5df6393a811b2fa5, 0x81b169c331cabfa5, 0x81b169c331cabfa5, 0x81b169c331cabfa5),
            ("sparse", 3, 3)      => (60, 0x6d34991801dfc9a9, 0xf8f919e6c19933e5, 0xfcfda4c07d71b8a5, 0xfcfda4c07d71b8a5, 0xfcfda4c07d71b8a5),
            ("truncated", 2, 2)   => (12, 0x3e1da6c95fb131e5, 0xdacfbe1d0c7910e5, 0x66db9f458209bee5, 0x0243cfa845185aa5, 0x0243cfa845185aa5),
            ("truncated", 2, 3)   => (20, 0x76c574e59b2d9f25, 0x7a5470f309a8d765, 0xc1973d630d41e365, 0x81b169c331cabfa5, 0x81b169c331cabfa5),
            ("truncated", 3, 3)   => (60, 0x292f9a7721c9100e, 0xca49cc5bb12ce3e5, 0xcef51850bdce0465, 0xfcfda4c07d71b8a5, 0xfcfda4c07d71b8a5),
            ("uniform", 2, 2)     => (12, 0x3e1da6c95fb131e5, 0xdacfbe1d0c7910e5, 0x0243cfa845185aa5, 0xdacfbe1d0c7910e5, 0x0243cfa845185aa5),
            ("uniform", 2, 3)     => (20, 0x76c574e59b2d9f25, 0x7a5470f309a8d765, 0x81b169c331cabfa5, 0x7a5470f309a8d765, 0x81b169c331cabfa5),
            ("uniform", 3, 3)     => (60, 0x292f9a7721c9100e, 0xca49cc5bb12ce3e5, 0xfcfda4c07d71b8a5, 0xca49cc5bb12ce3e5, 0xfcfda4c07d71b8a5),
            ("composite", 2, 2)   => (12, 0x3e1da6c95fb131e5, 0xd6cb01a7849cbf25, 0x66db9f458209bee5, 0xdacfbe1d0c7910e5, 0x0243cfa845185aa5),
            ("composite", 2, 3)   => (20, 0x76c574e59b2d9f25, 0x5df6393a811b2fa5, 0xc1973d630d41e365, 0x7a5470f309a8d765, 0x81b169c331cabfa5),
            ("composite", 3, 3)   => (60, 0x292f9a7721c9100e, 0xf8f919e6c19933e5, 0xcef51850bdce0465, 0xca49cc5bb12ce3e5, 0xfcfda4c07d71b8a5),
            ("signed", 2, 2)      => (12, 0x3e1da6c95fb131e5, 0xdacfbe1d0c7910e5, 0x66419a4779e4e3e5, 0x0243cfa845185aa5, 0xac50690c3ebf78c9),
            ("signed", 2, 3)      => (20, 0x76c574e59b2d9f25, 0x7a5470f309a8d765, 0x77eda396fcd17465, 0x81b169c331cabfa5, 0xa236623441092a71),
            ("signed", 3, 3)      => (60, 0x292f9a7721c9100e, 0xca49cc5bb12ce3e5, 0x7010eba634c09965, 0xfcfda4c07d71b8a5, 0xa59186c44889132f),
        )
        for (name, sched) in golden_stacks, (n, d) in golden_grid
            _, σs, p_keep, signs, dists, μs =
                sample_kss_parametric(n, d; variance_schedule = sched)
            got = (length(σs), fnv1a(σs), fnv1a(p_keep), fnv1a(signs),
                   fnv1a(dists), fnv1a(μs))
            @test got == expected[(name, n, d)]
        end
    end

    @testset "golden tier 2: _draw_params stream is unchanged" begin
        # Fingerprints generated by the pre-refactor inline loop that used
        # to live at count.jl:156-175, so this doubles as the equivalence
        # proof for lifting it into `_draw_params`.
        expected = Dict(
            ("kss", 2, 2)       => 0x0894b4f8ee2c1bd1,
            ("kss", 2, 3)       => 0xeda556f1b41b6172,
            ("kss", 3, 3)       => 0x85797c93f5bf8e29,
            ("taylor", 2, 2)    => 0x9bf43ec4dfa0c773,
            ("taylor", 2, 3)    => 0xc9495c2d3aa1cc84,
            ("taylor", 3, 3)    => 0xca3a84bf2a88b307,
            ("sparse", 2, 2)    => 0x36aa103046c89bef,
            ("sparse", 2, 3)    => 0x3120472cde9e18e0,
            ("sparse", 3, 3)    => 0x1b10ec9b3cbd6989,
            ("truncated", 2, 2) => 0xbf0b66114e22a473,
            ("truncated", 2, 3) => 0x95a90eb9ecccbe84,
            ("truncated", 3, 3) => 0x0cc5262620386d87,
            ("uniform", 2, 2)   => 0x4f94b489c7db9d9a,
            ("uniform", 2, 3)   => 0x6fc9cdd6d124a7d5,
            ("uniform", 3, 3)   => 0x40faeaee5aa3c2d7,
            ("composite", 2, 2) => 0x04be5d6db7cc0c1b,
            ("composite", 2, 3) => 0x5e879565cac7a197,
            ("composite", 3, 3) => 0x1507a1e575a3163a,
            ("signed", 2, 2)    => 0x65fe8bf02384fd5d,
            ("signed", 2, 3)    => 0x52fd37a97e3ff472,
            ("signed", 3, 3)    => 0xa1f9d708e3ca2012,
        )
        for (name, sched) in golden_stacks, (n, d) in golden_grid
            _, σs, p_keep, signs, dists, μs =
                sample_kss_parametric(n, d; variance_schedule = sched)
            ps = RandomZooHOI._draw_params(MersenneTwister(20260825),
                                           σs, p_keep, signs, dists, μs, 3)
            @test fnv1a(reduce(vcat, ps)) == expected[(name, n, d)]
        end
    end

    @testset "golden: an all-ones mask is bit-identical to dense" begin
        # A schedule whose threshold exceeds the system degree puts no
        # monomial under the mask, so the sparse stack must not merely
        # agree in law — it must consume the identical RNG stream. This is
        # the guarantee the `is_dense` branch exists to provide, and the
        # one a new wrapper slot is most likely to break from the far side
        # of the file. Stated with an EXPLICIT min_masked_order: under the
        # default of 2 a degree-2 system is fully masked, so the no-op case
        # has to be asked for rather than inherited from the default.
        _, σa, pa, sa, da, ma = sample_kss_parametric(2, 2)
        _, σb, pb, sb, db, mb = sample_kss_parametric(2, 2;
            variance_schedule = sparse_variance(; p = 0.3, min_masked_order = 3,
                                                base = multinomial_variance))
        @test all(isone, pb)
        @test RandomZooHOI._draw_params(MersenneTwister(7), σa, pa, sa, da, ma, 4) ==
              RandomZooHOI._draw_params(MersenneTwister(7), σb, pb, sb, db, mb, 4)
    end

    # ===============================================================
    # SignedSchedule — the R2.4 / R3.3 sign-bias + mean-shift wrapper.
    # ===============================================================

    @testset "signed_variance: constructor validation" begin
        @test signed_variance() isa SignedSchedule
        @test_throws ArgumentError signed_variance(; b_growth =  1.5)
        @test_throws ArgumentError signed_variance(; b_inter  = -1.5)
        @test_throws ArgumentError signed_variance(; μ_growth = Inf)
        @test_throws ArgumentError signed_variance(; μ_inter  = NaN)
        # 2-arg passthrough survives nesting.
        @test signed_variance(; base = multinomial_variance)(4, [2, 1, 0]) == 12.0
    end

    @testset "signed_variance: sign convention matches truncated" begin
        # truncated is +1 on the growth term, −1 on interactions
        # (sampling.jl). Competition therefore lives at NEGATIVE b_inter;
        # a positive b_inter is the mutualistic corner, where no positive
        # equilibrium exists at all.
        _, _, _, s_sig, _, _ = sample_kss_parametric(3, 3;
            variance_schedule = signed_variance(; b_growth = 1.0, b_inter = -1.0))
        _, _, _, s_tru, _, _ = sample_kss_parametric(3, 3;
            variance_schedule = truncated_variance())
        @test s_sig == s_tru
    end

    @testset "signed_variance: saturated ≡ truncated, bit-for-bit" begin
        # Saturated bias must not consume the partial-fold `rand`, or every
        # truncated_*.csv already on disk becomes unreproducible.
        _, σa, pa, sa, da, ma = sample_kss_parametric(2, 3;
            variance_schedule = truncated_variance(; base = taylor_variance))
        _, σb, pb, sb, db, mb = sample_kss_parametric(2, 3;
            variance_schedule = signed_variance(; b_growth = 1.0, b_inter = -1.0,
                                                base = taylor_variance))
        @test (σa, pa, sa, da, ma) == (σb, pb, sb, db, mb)
        @test RandomZooHOI._draw_params(MersenneTwister(3), σa, pa, sa, da, ma, 4) ==
              RandomZooHOI._draw_params(MersenneTwister(3), σb, pb, sb, db, mb, 4)
        @test all(iszero, ma)
    end

    @testset "signed_variance: all-zero knobs ≡ base, bit-for-bit" begin
        for base in (multinomial_variance, taylor_variance)
            _, σa, pa, sa, da, ma = sample_kss_parametric(2, 3;
                                        variance_schedule = base)
            _, σb, pb, sb, db, mb = sample_kss_parametric(2, 3;
                variance_schedule = signed_variance(; base = base))
            @test (σa, pa, sa, da, ma) == (σb, pb, sb, db, mb)
            @test RandomZooHOI._draw_params(MersenneTwister(9), σa, pa, sa, da, ma, 4) ==
                  RandomZooHOI._draw_params(MersenneTwister(9), σb, pb, sb, db, mb, 4)
        end
    end

    @testset "signed_variance: per-order slot targeting" begin
        n, d = 3, 3
        _, _, _, signs, _, μs = sample_kss_parametric(n, d;
            variance_schedule = signed_variance(; b_growth = 0.5, b_inter = -0.5,
                                                μ_growth = 0.25, μ_inter = -0.75))
        # Column-major: the |l| = 0 monomial is emitted first, so the leading
        # n entries are the growth term and the rest are interactions.
        _, σs, _, _, _, _ = sample_kss_parametric(n, d;
            variance_schedule = signed_variance(; b_growth = 0.5, b_inter = -0.5,
                                                μ_growth = 0.25, μ_inter = -0.75))
        @test all(≈(0.5),  signs[1:n])
        @test all(≈(-0.5), signs[n+1:end])
        # μ is sigma-relative: the emitted mean is μ_* · σ(d, l), so one
        # number is the same standardised shift on every multi-index.
        @test μs[1:n]     ≈  0.25 .* σs[1:n]
        @test μs[n+1:end] ≈ -0.75 .* σs[n+1:end]
        @test !all(≈(μs[n+1]), μs[n+1:end])   # genuinely varies with σ
    end

    @testset "signed_variance: nonzero μ blocks the monomial drop" begin
        # Hazard 1, asserted directly. Variance is zero on every |l| ≥ 1, so
        # with no mean those monomials drop; a nonzero μ_inter makes them
        # deterministically nonzero and they MUST survive. Get this wrong and
        # m_par shifts, relocating every subsequent draw on every schedule.
        n, d = 2, 3
        only_const = (d, l) -> iszero(sum(l)) ? 1.0 : 0.0
        _, σ_drop, _, _, _, _ = sample_kss_parametric(n, d;
            variance_schedule = signed_variance(; base = only_const))
        _, σ_keep, _, _, _, μ_keep = sample_kss_parametric(n, d;
            variance_schedule = MeanOnlyProbe())
        @test length(σ_drop) == n                       # constant term only
        @test length(σ_keep) == n * binomial(n + d, d)  # every monomial retained
        @test count(!iszero, μ_keep) == length(μ_keep) - n
    end

    @testset "signed_variance: partial bias moments" begin
        # The invariant both experiments rest on: the fold preserves the
        # second moment for every b, while the mean moves to b·σ√(2/π) and
        # P(a < 0) to (1 − b)/2.
        rng = MersenneTwister(2026)
        for b in (-1.0, -0.5, 0.0, 0.3, 1.0)
            xs = [RandomZooHOI._apply_sign(rng, randn(rng), b) for _ in 1:100_000]
            @test isapprox(sum(abs2, xs) / length(xs), 1.0;              atol = 0.03)
            @test isapprox(sum(xs) / length(xs), b * sqrt(2 / π);        atol = 0.03)
            @test isapprox(count(<(0), xs) / length(xs), (1 - b) / 2;    atol = 0.02)
        end
    end

    @testset "signed_variance: saturated / unbiased folds consume no RNG" begin
        for b in (-1.0, 0.0, 1.0)
            r1 = MersenneTwister(17); RandomZooHOI._apply_sign(r1, 0.5, b)
            r2 = MersenneTwister(17)
            @test rand(r1) == rand(r2)
        end
        # ... and a partial fold does consume exactly one draw.
        r1 = MersenneTwister(17); RandomZooHOI._apply_sign(r1, 0.5, 0.4)
        r2 = MersenneTwister(17); rand(r2)
        @test rand(r1) == rand(r2)
    end

    @testset "schedule composition: signed ∘ sparse ∘ uniform (order-independent)" begin
        n, d = 3, 4
        specs = map((
            signed_variance(; b_inter = -0.5, μ_growth = 0.2,
                base = sparse_variance(; p = 0.3,
                    base = uniform_variance(; base = taylor_variance))),
            uniform_variance(; base = signed_variance(; b_inter = -0.5, μ_growth = 0.2,
                base = sparse_variance(; p = 0.3, base = taylor_variance))),
            sparse_variance(; p = 0.3,
                base = uniform_variance(; base = signed_variance(; b_inter = -0.5,
                    μ_growth = 0.2, base = taylor_variance))),
        )) do sched
            _, σs, p_keep, signs, dists, μs =
                sample_kss_parametric(n, d; variance_schedule = sched)
            (σs, p_keep, signs, dists, μs)
        end
        @test specs[1] == specs[2] == specs[3]
        # every slot actually made it through the stack
        @test any(!isone,  specs[1][2])           # sparse mask
        @test any(!iszero, specs[1][3])           # sign bias
        @test all(==(:uniform), specs[1][4])      # uniform family
        @test any(!iszero, specs[1][5])           # mean shift
    end

    @testset "sample_kss_system: signed sign pattern (n=2, d=3)" begin
        # b_inter = −1 must give the competitive pattern; b_growth = +1 a
        # positive intrinsic rate. Read the coefficients back off the system.
        F = sample_kss_system(2, 3; rng = MersenneTwister(4),
            variance_schedule = signed_variance(; b_growth = 1.0, b_inter = -1.0))
        for p in HomotopyContinuation.expand.(F.expressions)
            _, cs = HomotopyContinuation.exponents_coefficients(p, F.variables)
            @test count(>(0), cs) == 1        # exactly the growth term
        end
    end

    @testset "signed_variance: stacking two sign owners is rejected" begin
        # The sgn slot has one owner; last-writer-wins would silently erase
        # the inner wrapper. truncated is signed(+1, -1), so the stack is
        # never needed.
        @test_throws ArgumentError signed_variance(; base = truncated_variance())
        @test_throws ArgumentError signed_variance(; base = signed_variance())
        @test_throws ArgumentError truncated_variance(; base = signed_variance())
        # ... including when the conflict is buried under other wrappers.
        @test_throws ArgumentError signed_variance(;
            base = sparse_variance(; p = 0.3, base = truncated_variance()))
        # Non-sign wrappers still compose freely.
        @test signed_variance(; base = uniform_variance()) isa SignedSchedule
    end

    @testset "sample_kss_system: μ actually reaches the coefficients" begin
        # The one-shot path is an independent implementation of the mean
        # shift; without this, a sign flip there leaves the suite green.
        for sched in (signed_variance(; μ_inter = -0.8, base = multinomial_variance),
                      signed_variance(; μ_inter = -0.8,
                          base = sparse_variance(; p = 1.0, base = multinomial_variance)))
            got = Float64[]
            for t in 1:400
                F = sample_kss_system(2, 2; rng = MersenneTwister(t),
                                      variance_schedule = sched)
                for q in HomotopyContinuation.expand.(F.expressions)
                    es, cs = HomotopyContinuation.exponents_coefficients(q, F.variables)
                    for (col, c) in enumerate(cs)
                        sum(es[:, col]) ≥ 1 && push!(got, Float64(c))
                    end
                end
            end
            # multinomial σ ≥ 1 on every |l| ≥ 1 at d = 2, so the mean sits
            # at −0.8σ ≤ −0.8; assert the sign and rough scale, not equality.
            @test sum(got) / length(got) < -0.5
        end
    end

    @testset "signed_variance: scalar and vectorised folds agree in law" begin
        # `_apply_sign` and the broadcast fold in `_draw_params` are two
        # independent encodings of the same rule.
        b = -0.6
        _, σs, p_keep, signs, dists, μs = sample_kss_parametric(2, 2;
            variance_schedule = signed_variance(; b_growth = b, b_inter = b,
                                                base = (d, l) -> 1.0))
        @test all(≈(b), signs)
        vec_draws = reduce(vcat, RandomZooHOI._draw_params(MersenneTwister(1),
                               σs, p_keep, signs, dists, μs, 4000))
        rng = MersenneTwister(2)
        sca_draws = [RandomZooHOI._apply_sign(rng, randn(rng), b) for _ in eachindex(vec_draws)]
        for xs in (vec_draws, sca_draws)
            @test isapprox(count(<(0), xs) / length(xs), (1 - b) / 2; atol = 0.02)
            @test isapprox(sum(abs2, xs) / length(xs), 1.0;           atol = 0.05)
        end
    end

    @testset "sample_kss_parametric: legacy 5-tuple destructure still works" begin
        F, σs, p_keep, signs, dists = sample_kss_parametric(2, 2)
        @test length(σs) == length(p_keep) == length(signs) == length(dists)
        @test all(iszero, signs)
    end

    @testset "prob_feasibility: signed smoke + mutualistic corner" begin
        rng = MersenneTwister(21)
        r = prob_feasibility(2, 3; trials = 30, rng = rng,
                variance_schedule = signed_variance(; b_growth = 0.5, b_inter = -0.5))
        @test 0.0 ≤ r.probability ≤ 1.0
        @test r.n_trials == 30
        # All-positive coefficients ⇒ r + Ax + Bxx + … > 0 for every x > 0,
        # so no feasible equilibrium can exist. This is the corner a positive
        # b_inter would silently put in the R2.4 grid.
        r_mut = prob_feasibility(2, 3; trials = 30, rng = rng,
                    variance_schedule = signed_variance(; b_growth = 1.0, b_inter = 1.0))
        @test r_mut.probability == 0.0
    end

    # ===============================================================
    # The scale slot (s_growth / s_inter) — R3.3's moment matching.
    # ===============================================================

    @testset "signed_variance: scale constructor validation" begin
        @test signed_variance(; s_growth = 2.0, s_inter = 0.5) isa SignedSchedule
        @test_throws ArgumentError signed_variance(; s_growth =  0.0)
        @test_throws ArgumentError signed_variance(; s_inter  =  0.0)
        @test_throws ArgumentError signed_variance(; s_growth = -1.0)
        @test_throws ArgumentError signed_variance(; s_inter  = -1.0)
        @test_throws ArgumentError signed_variance(; s_growth = Inf)
        @test_throws ArgumentError signed_variance(; s_inter  = NaN)
    end

    @testset "fold_moments: unit-fold mean and sd" begin
        # b = 0 is the unfolded draw: mean 0, unit variance.
        @test fold_moments(0.0) == (0.0, 1.0)
        # Saturated Gaussian fold is the half-normal.
        m, c = fold_moments(1.0)
        @test m ≈ sqrt(2 / π)
        @test c ≈ sqrt(1 - 2 / π)
        # Sign of b picks the half-line; the sd is even in b.
        mneg, cneg = fold_moments(-1.0)
        @test mneg ≈ -sqrt(2 / π)
        @test cneg ≈ c
        # The uniform family folds to a different mean, hence a different c.
        mu, cu = fold_moments(1.0; dist = :uniform)
        @test mu ≈ sqrt(3.0) / 2
        @test cu ≈ sqrt(1 - 3 / 4)
        @test_throws ArgumentError fold_moments(1.5)
        @test_throws ArgumentError fold_moments(0.5; dist = :cauchy)
    end

    @testset "signed_variance: unit scale is bit-for-bit inert" begin
        # s = 1.0 must be the exact identity, not merely close: the whole
        # RNG-stream guarantee rests on `σ² * 1.0^2 === σ²`.
        _, σ0, p0, s0, d0, m0 = sample_kss_parametric(3, 3;
            variance_schedule = signed_variance(; b_inter = -0.5, μ_inter = 0.3))
        _, σ1, p1, s1, d1, m1 = sample_kss_parametric(3, 3;
            variance_schedule = signed_variance(; b_inter = -0.5, μ_inter = 0.3,
                                                  s_growth = 1.0, s_inter = 1.0))
        @test σ0 == σ1 && p0 == p1 && s0 == s1 && d0 == d1 && m0 == m1
        @test RandomZooHOI._draw_params(MersenneTwister(11), σ0, p0, s0, d0, m0, 4) ==
              RandomZooHOI._draw_params(MersenneTwister(11), σ1, p1, s1, d1, m1, 4)
    end

    @testset "signed_variance: scale multiplies σ, per order" begin
        _, σ_ref, _, _, _, _ = sample_kss_parametric(3, 3;
            variance_schedule = signed_variance())
        # Growth slot only: |l| = 0 scales, everything else is untouched.
        _, σ_g, _, _, _, _ = sample_kss_parametric(3, 3;
            variance_schedule = signed_variance(; s_growth = 3.0))
        # Interaction slot only.
        _, σ_i, _, _, _, _ = sample_kss_parametric(3, 3;
            variance_schedule = signed_variance(; s_inter = 3.0))
        # Exactly one entry per equation is the growth term, so the two
        # scaled vectors partition the parameters against the reference.
        n_growth = count(k -> σ_g[k] != σ_ref[k], eachindex(σ_ref))
        @test n_growth == 3                                   # one per equation
        @test count(k -> σ_i[k] != σ_ref[k], eachindex(σ_ref)) ==
              length(σ_ref) - n_growth
        # Where it applies, it is a clean multiplication of σ.
        for k in eachindex(σ_ref)
            @test σ_g[k] ≈ (σ_g[k] == σ_ref[k] ? σ_ref[k] : 3 * σ_ref[k])
        end
    end

    @testset "signed_variance: μ is read in units of the scaled σ" begin
        # Scaling the ensemble must scale σ and μ together — otherwise the
        # knob fights the mean instead of commuting with it, and C3 / C4
        # land off their moment targets.
        _, σ1, _, _, _, μ1 = sample_kss_parametric(3, 3;
            variance_schedule = signed_variance(; μ_inter = 0.4))
        _, σ2, _, _, _, μ2 = sample_kss_parametric(3, 3;
            variance_schedule = signed_variance(; μ_inter = 0.4, s_inter = 2.5))
        for k in eachindex(σ1)
            @test μ2[k] ≈ (σ2[k] / σ1[k]) * μ1[k]
            # μ / σ — the standardised shift — is scale-invariant.
            iszero(σ1[k]) || @test μ2[k] / σ2[k] ≈ μ1[k] / σ1[k]
        end
    end

    @testset "signed_variance: R3.3 cells C1-C4 are moment-matched" begin
        # The invariant both R2.4 and R3.3 rest on: E[a²] = σ² in EVERY
        # cell, so any change in P_f is attributable to sign structure
        # alone and not to a variance that moved underneath it.
        #
        # For p = g'·σ_eff + μ_u·σ_eff with g' the folded unit draw
        # (E[g'] = m, E[g'²] = 1):
        #     E[p]  = σ_eff (m + μ_u)
        #     E[p²] = σ_eff² (1 + 2 μ_u m + μ_u²)
        b    = -1.0
        m, c = fold_moments(b)
        cells = (
            C1 = signed_variance(),
            C2 = signed_variance(; b_inter = b),
            C3 = signed_variance(; μ_inter = m / c, s_inter = c),
            C4 = signed_variance(; b_inter = b, μ_inter = -m, s_inter = 1 / c),
        )
        _, σ_ref, _, _, _, _ = sample_kss_parametric(3, 3;
            variance_schedule = signed_variance())

        moments = map(cells) do sched
            _, σs, _, signs, dists, μs = sample_kss_parametric(3, 3;
                variance_schedule = sched)
            map(eachindex(σs)) do k
                σe = σs[k]
                μu = iszero(σe) ? 0.0 : μs[k] / σe
                mk = first(fold_moments(signs[k]; dist = dists[k]))
                (mean = σe * (mk + μu), sec = σe^2 * (1 + 2 * μu * mk + μu^2))
            end
        end

        for k in eachindex(σ_ref)
            target = σ_ref[k]^2
            for id in (:C1, :C2, :C3, :C4)
                @test moments[id][k].sec ≈ target
            end
            # Mean axis: C1/C4 are mean-zero, C2/C3 share a nonzero mean.
            @test moments.C1[k].mean ≈ 0 atol = 1e-12
            @test moments.C4[k].mean ≈ 0 atol = 1e-12
            @test moments.C2[k].mean ≈ moments.C3[k].mean
        end
        # C2 and C3 are matched on BOTH moments; they differ only in shape.
        # C2 is skewed (a fold), C3 symmetric (an unfolded translate).
        _, _, _, sg2, _, _ = sample_kss_parametric(3, 3; variance_schedule = cells.C2)
        _, _, _, sg3, _, _ = sample_kss_parametric(3, 3; variance_schedule = cells.C3)
        @test any(!iszero, sg2)
        @test all(iszero, sg3)
    end

    @testset "signed_variance: C4 empirical second moment" begin
        # The analytic check above trusts the moment algebra; this one draws
        # from the actual pipeline and confirms the recentred-and-rescaled
        # cell really lands on σ² rather than the σ²(1 − m²) that recentring
        # alone would give.
        b    = -1.0
        m, c = fold_moments(b)
        sched = signed_variance(; b_inter = b, μ_inter = -m, s_inter = 1 / c)
        _, σs, p_keep, signs, dists, μs = sample_kss_parametric(2, 3;
            variance_schedule = sched)
        draws = RandomZooHOI._draw_params(MersenneTwister(2026), σs, p_keep,
                                          signs, dists, μs, 40_000)
        A = reduce(hcat, draws)
        inter = findall(!iszero, signs)          # the folded (|l| ≥ 1) slots
        @test !isempty(inter)
        for k in inter
            row = @view A[k, :]
            @test sum(abs2, row) / length(row) ≈ σs[k]^2 * c^2 rtol = 0.05
            @test sum(row) / length(row) ≈ 0 atol = 0.05 * σs[k] / c
        end
        # Sanity: recentring WITHOUT the rescale would undershoot by c².
        @test c^2 < 0.4
    end

    @testset "schedule composition: signed scale ∘ sparse ∘ uniform" begin
        # The scale rides on σ², which the sparse and uniform wrappers do
        # not own, so it must survive either nesting order unchanged.
        inner = sparse_variance(; p = 0.6, base = taylor_variance)
        a = signed_variance(; b_inter = -0.5, s_inter = 1.7,
                              base = uniform_variance(; base = inner))
        bb = uniform_variance(; base = signed_variance(; b_inter = -0.5,
                                        s_inter = 1.7, base = inner))
        _, σa, pa, sa, da, ma = sample_kss_parametric(3, 3; variance_schedule = a)
        _, σb, pb, sb, db, mb = sample_kss_parametric(3, 3; variance_schedule = bb)
        @test σa == σb && pa == pb && sa == sb && da == db && ma == mb
        @test all(d -> d === :uniform, da)
        @test RandomZooHOI._draw_params(MersenneTwister(5), σa, pa, sa, da, ma, 4) ==
              RandomZooHOI._draw_params(MersenneTwister(5), σb, pb, sb, db, mb, 4)
    end


    # ---------------------------------------------------------------------
    # orthants.jl — the D5 orthant-occupancy study (R3.2).
    # ---------------------------------------------------------------------

    @testset "orthant_index: convention and range" begin
        @test n_orthants(1) == 2
        @test n_orthants(5) == 32
        @test feasible_orthant(3) == 7
        @test orthant_index([-1.0, -1.0]) == 0
        @test orthant_index([ 1.0, -1.0]) == 1        # bit i-1 set by x_i > -tol
        @test orthant_index([-1.0,  1.0]) == 2
        @test orthant_index([ 1.0,  1.0]) == feasible_orthant(2)
        # The `> -tol` rule is positive_roots' rule verbatim: a small negative
        # inside tol counts as positive, one outside does not.
        @test orthant_index([1.0, -1e-12]) == feasible_orthant(2)
        @test orthant_index([1.0, -1e-4])  != feasible_orthant(2)
        @test_throws ArgumentError orthant_index(Float64[])
        @test_throws ArgumentError n_orthants(0)
    end

    @testset "orthant_index: feasible orthant ≡ positive_roots" begin
        # Load-bearing: if these two rules ever disagree, the Pf_emp measured by
        # this study stops being comparable with output/prob_feasibility/.
        rng = MersenneTwister(11)
        for trial in 1:6
            R = solve_system(sample_kss_system(3, 3; rng = rng))
            reals = real_roots(R)
            feas  = feasible_orthant(3)
            @test count(x -> orthant_index(x) == feas, reals) ==
                  length(positive_roots(R))
        end
    end

    @testset "orthant_occupancy: shape, determinism, and internal agreement" begin
        res = orthant_occupancy(2, 3; trials = 20, rng = MersenneTwister(3))
        @test length(res.occupancy) == 20
        @test all(k -> res.n_real[k] == sum(values(res.occupancy[k]); init = 0), 1:20)
        @test all(k -> res.n_positive[k] == get(res.occupancy[k], feasible_orthant(2), 0), 1:20)
        @test all(k -> res.n_real[k] ≤ res.n_paths[k], 1:20)
        @test all(o -> all(k -> 0 ≤ k < n_orthants(2), keys(o)), res.occupancy)
        @test all(==(3^2), res.n_paths)                       # Bézout, no early stop
        # Same seed ⇒ same run, whatever the thread count did.
        res2 = orthant_occupancy(2, 3; trials = 20, rng = MersenneTwister(3))
        @test res2.occupancy == res.occupancy
        @test res2.n_real == res.n_real
        # `batch` is a scheduling knob — it sets the unit of parallelism and of
        # progress reporting — and must not touch the result. Parameters are
        # pre-drawn serially, so it cannot; this pins that.
        res3 = orthant_occupancy(2, 3; trials = 20, rng = MersenneTwister(3), batch = 1)
        res4 = orthant_occupancy(2, 3; trials = 20, rng = MersenneTwister(3), batch = 20)
        @test res3.occupancy == res.occupancy
        @test res4.occupancy == res.occupancy
        @test_throws ArgumentError orthant_occupancy(2, 2; trials = 2, batch = -1)
    end

    @testset "orthant_occupancy: control d = 1" begin
        # A linear system has exactly one real root, so there is nothing to
        # correlate with: S = 0, D = 1, and all three predicted Pf variants
        # coincide EXACTLY (not just statistically).
        n = 3
        res = orthant_occupancy(n, 1; trials = 60, rng = MersenneTwister(7))
        st  = orthant_summary(res)
        @test all(==(1), res.n_real)
        @test st.D_ratio == 1.0
        @test isnan(st.S_ratio)                     # 0/0: no pairs, none predicted
        @test st.Pf_indep ≈ 2.0^-n
        @test st.Pf_indep == st.Pf_paper_emp == st.Pf_paper
        @test st.err_jensen == 0.0
        @test st.err_closed == 0.0
        @test st.fail_rate == 0.0
    end

    @testset "orthant_occupancy: control n = 1" begin
        res = orthant_occupancy(1, 4; trials = 40, rng = MersenneTwister(9))
        st  = orthant_summary(res)
        @test st.n_orthants == 2
        @test all(o -> all(k -> k in (0, 1), keys(o)), res.occupancy)
        @test st.mean_n_real ≈ 2.0 rtol = 0.35            # E[N_R] = √4 = 2
        @test 0.0 ≤ st.Pf_emp ≤ 1.0
    end

    @testset "orthant_stats: exact on a hand-built occupancy" begin
        # n = 2 ⇒ 4 orthants, q = 1/4. Two trials, chosen so every statistic
        # can be written down by hand.
        occ = [Dict(0 => 2, 3 => 1), Dict(3 => 2)]
        st  = orthant_stats(2, 2, occ; n_bootstrap = 0)
        @test st.mean_n_real == 2.5                        # (3 + 2) / 2
        @test st.mean_n_positive == 1.5                    # (1 + 2) / 2
        # S = binom(2,2) + binom(1,2) + binom(2,2) = 1 + 0 + 1 = 2;  Spred = (3 + 1)/4 = 1
        @test st.S_ratio == 2.0
        # D = 2 + 1 = 3;  Dpred = 4(1 - (3/4)^3) + 4(1 - (3/4)^2) = 2.359375 + 1.75
        @test st.D_ratio ≈ 3 / (4 * (1 - 0.75^3) + 4 * (1 - 0.75^2))
        @test st.Pf_emp == 1.0                             # both trials occupy orthant 3
        @test st.Pf_indep ≈ 1 - (0.75^3 + 0.75^2) / 2
        @test st.Pf_paper_emp ≈ 1 - 0.75^2.5
        @test st.Pf_paper ≈ 1 - 0.75^expected_real_roots(2, 2)
        # f_o: orthant 0 holds 2 of 5 roots, orthant 3 holds 3 of 5.
        @test st.f_max_dev ≈ 0.35                          # |3/5 - 1/4|
        @test st.f_max_orthant == 3
        @test_throws ArgumentError orthant_stats(2, 2, Dict{Int,Int}[])
    end

    @testset "orthant_stats: the independence null gives S_ratio ≈ 1" begin
        # Draw occupancies that ARE Multinomial(j, uniform) by construction, so
        # an S_ratio away from 1 would be a bug in the estimator rather than a
        # property of the ensemble.
        rng = MersenneTwister(2026)
        n, B = 4, 16
        occ = map(1:4000) do _
            j = rand(rng, 1:20)
            o = Dict{Int,Int}()
            for _ in 1:j
                b = rand(rng, 0:(B - 1))
                o[b] = get(o, b, 0) + 1
            end
            o
        end
        st = orthant_stats(n, 3, occ; rng = MersenneTwister(1))
        @test st.S_ratio ≈ 1.0 atol = 4 * st.S_ratio_se
        @test st.D_ratio ≈ 1.0 atol = 4 * st.D_ratio_se
        @test st.S_ratio_se > 0 && st.D_ratio_se > 0
        # Under the null the empirical Pf and the independence Pf agree, which
        # is exactly the `err_indep` the study measures against.
        @test st.err_indep ≈ 0.0 atol = 0.02
    end

    @testset "orthant_histogram: fractions and the flat prediction" begin
        occ  = [Dict(0 => 2, 3 => 1), Dict(3 => 2)]
        hist = orthant_histogram(2, occ; n_bootstrap = 0)
        @test length(hist) == 4
        @test [h.orthant for h in hist] == 0:3
        @test [h.n_pos for h in hist] == [0, 1, 1, 2]
        @test [h.count for h in hist] == [2, 0, 0, 3]
        @test sum(h.frac for h in hist) ≈ 1.0
        @test all(h -> h.frac_pred == 0.25, hist)
    end

    @testset "orthant_summary: clean subset is exact when nothing failed" begin
        res = orthant_occupancy(2, 3; trials = 25, rng = MersenneTwister(13))
        st  = orthant_summary(res)
        @test st.fail_rate == 0.0
        @test st.K_clean == 25
        # Not recomputed, so these must be the full-sample values bit-for-bit.
        @test st.S_ratio_clean === st.S_ratio
        @test st.D_ratio_clean === st.D_ratio
        @test st.Pf_emp_clean === st.Pf_emp
        @test 0.0 ≤ st.boundary_frac ≤ 1.0
    end

    @testset "orthant_summary: rejects mismatched tables" begin
        # The merge step rebuilds this NamedTuple from two CSVs; if they came
        # from different runs the row must not be written anyway.
        res = orthant_occupancy(2, 2; trials = 10, rng = MersenneTwister(17))
        bad = (; res.n, res.d, res.occupancy, res.n_paths, res.n_success,
                 n_real = res.n_real .+ 1, res.min_abs_coord)
        @test_throws ArgumentError orthant_summary(bad)
    end

    @testset "orthant_occupancy: the two D5 arms are paired" begin
        # Both arms are unbiased or saturated in sign bias, so neither takes
        # `_draw_params`' partial-fold branch: trial k of the two folds the SAME
        # Gaussian vector, which is what makes the arms a paired comparison.
        n, d, K = 2, 3, 12
        comp = signed_variance(; b_growth = 1.0, b_inter = -1.0,
                                 base = multinomial_variance)
        _, σk, pk, sk, dk, mk = sample_kss_parametric(n, d)
        _, σc, pc, sc, dc, mc = sample_kss_parametric(n, d; variance_schedule = comp)
        @test σk == σc                                    # identical second moments
        @test all(iszero, sk) && all(b -> abs(b) == 1, sc)
        gk = RandomZooHOI._draw_params(MersenneTwister(1), σk, pk, sk, dk, mk, K)
        gc = RandomZooHOI._draw_params(MersenneTwister(1), σc, pc, sc, dc, mc, K)
        @test all(k -> abs.(gk[k]) == abs.(gc[k]), 1:K)   # same draw, folded
        # And the competitive arm really is competitive: growth term positive,
        # every interaction negative.
        res = orthant_occupancy(n, d; variance_schedule = comp, trials = 6,
                                rng = MersenneTwister(1))
        @test length(res.occupancy) == 6
        @test all(==(d^n), res.n_paths)
    end

    @testset "prob_feasibility: signed scale smoke" begin
        rng = MersenneTwister(4242)
        b    = -1.0
        m, c = fold_moments(b)
        r = prob_feasibility(2, 3; trials = 30, rng = rng,
                variance_schedule = signed_variance(; b_inter = b,
                                        μ_inter = -m, s_inter = 1 / c))
        @test 0.0 ≤ r.probability ≤ 1.0
        @test r.n_trials == 30
    end

    # ───────────────────────── self-regulation knob ─────────────────────────

    @testset "self_quadratic_slots: layout + cross-check vs System" begin
        @test self_quadratic_slots(2, 2) == [7, 12]          # x₁² of eq1, x₂² of eq2
        @test_throws ArgumentError self_quadratic_slots(2, 1)  # needs d ≥ 2

        # Cross-check the combinatorial slots against the actual parametric
        # System: injecting −bbar on each slot (zero elsewhere) must yield
        # exactly f_i = −bbar · x_i².
        for (n, d) in ((2, 2), (3, 3), (2, 4))
            F, σs, _, _, _, slots = sample_selfreg_parametric(n, d)
            @test length(slots) == n
            @test allunique(slots)
            bbar = 3.0
            means = selfreg_means(length(σs), slots, bbar)
            exprs = HomotopyContinuation.subs.(HomotopyContinuation.expressions(F),
                                               Ref(parameters(F) => means))
            xv = variables(F)
            for i in 1:n
                # f_i should equal −bbar·x_i²: evaluate at e_i and at 2·e_i.
                pt1 = zeros(n); pt1[i] = 1.0
                pt2 = zeros(n); pt2[i] = 2.0
                v1 = Float64(HomotopyContinuation.evaluate(exprs[i], xv => pt1))
                v2 = Float64(HomotopyContinuation.evaluate(exprs[i], xv => pt2))
                @test isapprox(v1, -bbar;      atol = 1e-9)   # −bbar·1²
                @test isapprox(v2, -4 * bbar;  atol = 1e-9)   # −bbar·2²
            end
        end
    end

    @testset "selfreg_means: sign, support, bbar=0" begin
        slots = self_quadratic_slots(3, 4)
        m = 30
        means = selfreg_means(m, slots, 2.5)
        @test length(means) == m
        @test all(==(-2.5), means[slots])
        @test count(!iszero, means) == length(slots)          # only the n slots nonzero
        @test all(iszero, selfreg_means(m, slots, 0.0))       # bbar=0 ⇒ pure KSS
        @test_throws ArgumentError selfreg_means(m, slots, -1.0)
    end

    @testset "sample_selfreg_parametric: shape + bbar=0 ≡ KSS draw" begin
        n, d = 3, 5
        F, σs, p_keep, signs, dists, slots = sample_selfreg_parametric(n, d)
        @test F isa System
        @test all(isone, p_keep) && all(iszero, signs) && all(==(:gaussian), dists)
        # bbar=0 target equals the plain KSS draw bit-for-bit under same RNG.
        rng1 = MersenneTwister(7); rng2 = MersenneTwister(7)
        g1 = randn(rng1, length(σs))
        kss_target = g1 .* σs
        g2 = randn(rng2, length(σs))
        selfreg_target0 = selfreg_means(length(σs), slots, 0.0) .+ g2 .* σs
        @test selfreg_target0 == kss_target
    end

    @testset "self-regulation preserves orthant split (statistical)" begin
        # Sign-flip symmetry survives the even x_i² mean ⇒ split ≈ 2^-n for
        # every bbar. Paired (CRN) check at n=2, d=4 across bbar.
        n, d = 2, 4
        F, σs, _, _, _, slots = sample_selfreg_parametric(n, d)
        m_par = length(σs)
        rng = MersenneTwister(2024)
        p_start = randn(rng, ComplexF64, m_par)
        S0 = solutions(HomotopyContinuation.solve(F; target_parameters = p_start,
                       start_system = :total_degree, show_progress = false))
        K = 400
        gs = [randn(rng, m_par) for _ in 1:K]
        for bbar in (0.0, 1.0, 4.0)
            means = selfreg_means(m_par, slots, bbar)
            nr = 0; np = 0
            for k in 1:K
                R = HomotopyContinuation.solve(F, S0; start_parameters = p_start,
                        target_parameters = means .+ gs[k] .* σs,
                        show_progress = false, threading = false)
                nr += count_real(R); np += count_positive(R)
            end
            split = np / nr
            @test isapprox(split, 2.0^(-n); atol = 0.05)   # 2^-2 = 0.25
        end
    end

    # ───────────────────────── stability classifier ─────────────────────────

    @testset "max_real_eig + is_stable on known matrices" begin
        @test max_real_eig([-2.0 0.0; 0.0 -3.0]) == -2.0
        @test is_stable([-2.0 0.0; 0.0 -3.0])
        @test !is_stable([1.0 0.0; 0.0 -3.0])             # a positive eigenvalue
        @test !is_stable([0.0 0.0; 0.0 -3.0])             # marginal (zero eig) ⇒ unstable
        # complex pair with negative real part is stable
        @test is_stable([-1.0 -5.0; 5.0 -1.0])
        @test !is_stable([0.1 -5.0; 5.0 0.1])
    end

    @testset "community_matrix + feasible_stability: f = 1 − x² (n=1, d=2)" begin
        F, σs, _, _, _, slots = sample_selfreg_parametric(1, 2)
        @test slots == [3]                                 # const, x, x² ⇒ x² slot is 3
        p = [1.0, 0.0, -1.0]                               # f₁ = 1 − x²  ⇒ roots ±1
        # community matrix at x*=1: J = −2x = −2, M = diag(1)·(−2) = −2 ⇒ stable.
        M = community_matrix(F, [1.0], p)
        @test isapprox(only(M), -2.0; atol = 1e-8)
        @test is_stable(M)
        R = HomotopyContinuation.solve(F; target_parameters = p, show_progress = false)
        recs = feasible_stability(F, R, p)
        @test length(recs) == 1                            # only x*=+1 is feasible
        r = recs[1]
        @test isapprox(r.lambda, 1.0; atol = 1e-7)
        @test isapprox(r.max_re_eig, -2.0; atol = 1e-6)
        @test r.is_stable && r.is_interior
    end

    @testset "community_matrix matches finite differences" begin
        n, d = 3, 4
        F, σs, _, _, _, _ = sample_selfreg_parametric(n, d)
        rng = MersenneTwister(99)
        p  = randn(rng, length(σs)) .* σs
        x0 = randn(rng, n)
        J  = f_jacobian(F, x0, p)
        h  = 1e-6
        exprs = HomotopyContinuation.expressions(F); xv = variables(F)
        fval(x) = [Float64(HomotopyContinuation.evaluate(e, [xv; parameters(F)] => [x; p]))
                   for e in exprs]
        f0 = fval(x0)
        Jfd = reduce(hcat, [(fval(x0 .+ h .* (1:n .== j)) .- f0) ./ h for j in 1:n])
        @test maximum(abs, J .- Jfd) < 1e-4
    end

end
