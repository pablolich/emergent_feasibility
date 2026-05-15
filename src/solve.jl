# solve.jl
#
# Thin wrappers around `HomotopyContinuation.solve` plus per-solution
# filters that classify path endpoints as complex / real / positive.
# Counting is delegated to `count.jl` so post-hoc classifiers (stability
# filters, sign-pattern counts, …) can be added without touching this file.

"""
    solve_system(F::System; show_progress::Bool = false) -> Result

Solve `F` with `HomotopyContinuation.solve` using a total-degree start
system. Total-degree is preferred over polyhedral here because every
coefficient in our ensemble is generic, so the polyhedral sparsity gain
does not apply.

# Example
```julia
R = solve_system(sample_kss_system(2, 3))
```
"""
function solve_system(F::System; show_progress::Bool = false)
    return HomotopyContinuation.solve(F; show_progress = show_progress,
                                      start_system = :total_degree)
end

"""
    all_complex_roots(R::Result) -> Vector{Vector{ComplexF64}}

Every regular (non-singular, finite) solution returned by the homotopy,
as complex vectors. This is exactly `HomotopyContinuation.solutions(R)`.

# Example
```julia
sols = all_complex_roots(solve_system(sample_kss_system(2, 3)))
```
"""
all_complex_roots(R::Result) = solutions(R)

"""
    real_roots(R::Result; tol::Real = 1e-8) -> Vector{Vector{Float64}}

Solutions whose every imaginary part has magnitude `< tol`, returned as
real vectors (the imaginary part is dropped).

# Example
```julia
real_roots(solve_system(sample_kss_system(2, 3)))
```
"""
function real_roots(R::Result; tol::Real = 1e-8)
    out = Vector{Vector{Float64}}()
    for s in solutions(R)
        if maximum(abs ∘ imag, s) < tol
            push!(out, real.(s))
        end
    end
    return out
end

"""
    positive_roots(R::Result; tol::Real = 1e-8) -> Vector{Vector{Float64}}

Real solutions whose minimum coordinate exceeds `-tol`. Small negatives
(within `tol` of zero) are clamped to zero before being returned.

# Example
```julia
positive_roots(solve_system(sample_kss_system(2, 3)))
```
"""
function positive_roots(R::Result; tol::Real = 1e-8)
    out = Vector{Vector{Float64}}()
    for s in real_roots(R; tol = tol)
        if minimum(s) > -tol
            push!(out, max.(s, 0.0))
        end
    end
    return out
end
