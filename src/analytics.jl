# analytics.jl
#
# Closed-form predictions for the KSS-equivalent random GLV+HOI ensemble.
# Source: Shub & Smale (1993), "Complexity of Bezout's theorem II"; see also
# Eqs. (15)-(16) of the user's SI draft for the GLV+HOI form.

"""
    expected_real_roots(n::Int, d::Int) -> Float64

Mean number of real solutions of an `n`-equation, degree-`d` KSS system.
Closed form: `E[N_R] = sqrt(d)^n` (Shub-Smale 1993).

# Example
```julia
expected_real_roots(5, 4)   # 32.0
```
"""
expected_real_roots(n::Int, d::Int) = sqrt(d)^n

"""
    expected_positive_roots(n::Int, d::Int) -> Float64

Mean number of positive solutions (all coordinates strictly positive) of an
`n`-equation, degree-`d` KSS system. By orthant-symmetry of the KSS
distribution under coordinate sign-flips, each of the 2^n orthants contains
the same expected count, so `E[N_R+] = E[N_R] / 2^n = (sqrt(d) / 2)^n`.

# Example
```julia
expected_positive_roots(5, 4)   # 1.0
```
"""
expected_positive_roots(n::Int, d::Int) = (sqrt(d) / 2)^n
