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

end
