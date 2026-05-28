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
  - `count.jl`     — counters built on the `solve.jl` filters. Future
                     classifiers (sign-pattern counts, stability filters,
                     Pf estimators) belong here, not in `solve.jl`.
  - `analytics.jl` — closed-form predictions for the KSS distribution.

Public API (re-exported below):

    sample_kss_system, sample_kss_parametric,
    multinomial_variance, taylor_variance,
    sparse_variance, SparseSchedule,
    truncated_variance, TruncatedSchedule,
    uniform_variance, UniformSchedule,
    solve_system, all_complex_roots, real_roots, positive_roots,
    count_complex, count_real, count_positive, prob_feasibility,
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
include("solve.jl")
include("count.jl")

export sample_kss_system, sample_kss_parametric, multinomial_variance, taylor_variance
export sparse_variance, SparseSchedule
export truncated_variance, TruncatedSchedule
export uniform_variance, UniformSchedule
export solve_system, all_complex_roots, real_roots, positive_roots
export count_complex, count_real, count_positive, prob_feasibility
export expected_real_roots, expected_positive_roots

end # module
