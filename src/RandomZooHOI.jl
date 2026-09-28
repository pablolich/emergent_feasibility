"""
    RandomZooHOI

Numerical infrastructure for random Generalized Lotka-Volterra systems with
higher-order interactions (GLV+HOI), exploiting their equivalence to the
Kostlan-Shub-Smale (KSS) class of random polynomial systems.

The package is split into four orthogonal layers:

  - `sampling.jl`  — draw a `HomotopyContinuation.System` from a chosen
                     coefficient distribution. The KSS variance schedule is
                     the default; alternative schedules are pluggable via the
                     `variance_schedule` keyword and require no changes
                     elsewhere.
  - `solve.jl`     — thin wrapper around `HomotopyContinuation.solve` plus
                     filters that classify path endpoints as
                     complex / real / positive.
  - `count.jl`     — counters built on the `solve.jl` filters.
  - `selfreg.jl`   — symmetry-safe self-regulation knob (a deterministic
                     negative mean on each equation's own x_i^2 coefficient);
                     `bbar = 0` recovers KSS exactly.
  - `stability.jl` — community-matrix classifier: M = diag(x*)·J at a feasible
                     equilibrium, its spectral abscissa and stability flag.
  - `orthants.jl`  — orthant-occupancy classifier + estimators: which of the
                     2^n sign orthants each real root lands in, per trial.
                     A new classifier gets a new file like this one; it does
                     not go into `solve.jl` or `count.jl`.
  - `analytics.jl` — closed-form predictions for the KSS distribution.

Public API (re-exported below):

    sample_kss_system, sample_kss_parametric,
    multinomial_variance, taylor_variance,
    sparse_variance, SparseSchedule,
    truncated_variance, TruncatedSchedule,
    uniform_variance, UniformSchedule,
    signed_variance, SignedSchedule, fold_moments,
    sample_selfreg_parametric, self_quadratic_slots, selfreg_means,
    solve_system, all_complex_roots, real_roots, positive_roots,
    count_complex, count_real, count_positive, prob_feasibility,
    f_jacobian, community_matrix, max_real_eig, is_stable, feasible_stability,
    orthant_index, n_orthants, feasible_orthant, orthant_occupancy,
    orthant_stats, orthant_histogram, orthant_summary,
    expected_real_roots, expected_positive_roots
"""
module RandomZooHOI

using Random
using LinearAlgebra
using Combinatorics
using Distributions
using HomotopyContinuation

include("analytics.jl")
include("sampling.jl")
include("selfreg.jl")
include("solve.jl")
include("count.jl")
include("stability.jl")
include("orthants.jl")

export sample_kss_system, sample_kss_parametric, multinomial_variance, taylor_variance
export sparse_variance, SparseSchedule
export truncated_variance, TruncatedSchedule
export uniform_variance, UniformSchedule
export signed_variance, SignedSchedule, fold_moments
export sample_selfreg_parametric, self_quadratic_slots, selfreg_means
export solve_system, all_complex_roots, real_roots, positive_roots
export count_complex, count_real, count_positive, prob_feasibility
export f_jacobian, community_matrix, max_real_eig, is_stable, feasible_stability
export orthant_index, n_orthants, feasible_orthant, orthant_occupancy
export orthant_stats, orthant_histogram, orthant_summary
export expected_real_roots, expected_positive_roots

end # module
