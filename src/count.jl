# count.jl
#
# Counters built on the filters in `solve.jl`. Kept separate so that future
# classifiers (mixed sign patterns, stability-filtered equilibria, Pf-style
# estimators, …) can land here without touching the solver.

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
