using Test
using Random
using HomotopyContinuation
using RandomZooHOI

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
        @test keys(r) == (:probability, :se, :n_trials, :n_feasible)
        @test 0.0 ≤ r.probability ≤ 1.0
        @test r.se ≥ 0.0
        @test r.n_trials == 50
        @test 0 ≤ r.n_feasible ≤ 50
        @test_throws ArgumentError prob_feasibility(1, 2; trials = 0)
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
        @test s.min_masked_order == 3

        # 2-arg call returns the base variance (mask consulted separately).
        @test s(3, [1, 1, 0]) == multinomial_variance(3, [1, 1, 0])

        # _draw_spec mask probability tracks |l| against min_masked_order.
        d = 4
        @test RandomZooHOI._draw_spec(s, d, [1, 0, 0], 1)[2] == 1.0   # |l|=1 dense
        @test RandomZooHOI._draw_spec(s, d, [1, 1, 0], 1)[2] == 1.0   # |l|=2 dense
        @test RandomZooHOI._draw_spec(s, d, [1, 1, 1], 1)[2] == 0.5   # |l|=3 masked
        @test RandomZooHOI._draw_spec(s, d, [2, 1, 0], 2)[2] == 0.5   # |l|=3 masked
        @test RandomZooHOI._draw_spec(s, d, [2, 2, 0], 1)[2] == 0.5   # |l|=4 masked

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
        F, σs, p_keep = sample_kss_parametric(2, 3;
                                              variance_schedule = sparse_variance(; p = 0.4))
        @test F isa System
        @test length(σs) == length(p_keep)
        @test length(p_keep) == 2 * 10                          # n × M

        # The σs are still the base KSS std for retained monomials; nothing zeroed at
        # this stage (sparsity is realised at parameter-draw time via p_keep).
        @test all(>(0), σs)

        # Counts of 0.4 entries should equal n × #{l : |l| ≥ 3} = 2 × 4 = 8.
        # Other entries should be 1.0.
        @test count(==(0.4), p_keep) == 2 * 4
        @test count(==(1.0), p_keep) == 2 * 6
    end

    @testset "prob_feasibility: sparse smoke (n=2, d=3, p=0.5)" begin
        rng = MersenneTwister(17)
        r = prob_feasibility(2, 3;
                             variance_schedule = sparse_variance(; p = 0.5),
                             trials = 50, rng = rng)
        @test keys(r) == (:probability, :se, :n_trials, :n_feasible)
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

end
