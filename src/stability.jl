# stability.jl
#
# Community-matrix / linear-stability classifier for equilibria of the
# per-capita dynamics  dx_i/dt = x_i · f_i(x).
#
# At ANY equilibrium f(x*) = 0, so
#     ∂(x_i f_i)/∂x_j |_{x*} = δ_ij f_i(x*) + x_i* ∂f_i/∂x_j(x*)
#                            = x_i* J_{ij}            (the f(x*)=0 term drops),
# hence the community matrix is  M = diag(x*) · J  with J = ∂f/∂x. The
# identity is valid ONLY at equilibria, which is all we ever evaluate.
#
# The f-Jacobian is computed EXACTLY via HomotopyContinuation.jacobian (exact
# symbolic differentiation of the System), never by finite differences.
#
# New classifier ⇒ new file: built on solve.jl's `positive_roots` filter;
# solve.jl and count.jl are untouched.

"""
    f_jacobian(F::System, x, p) -> Matrix{Float64}

Exact Jacobian `J_{ij} = ∂f_i/∂x_j` of the parametric system `F` evaluated at
point `x` with parameter values `p`. Thin wrapper over
`HomotopyContinuation.jacobian`, which differentiates with respect to the
system variables only (`p` held fixed).
"""
f_jacobian(F::System, x::AbstractVector, p::AbstractVector) =
    HomotopyContinuation.jacobian(F, x, p)

"""
    community_matrix(F::System, x_star, p) -> Matrix{Float64}

Community matrix `M = diag(x_star) · J(x_star, p)` for the GLV+HOI dynamics
`dx_i/dt = x_i f_i(x)`. Valid only at an equilibrium (`f(x_star) = 0`); pass a
root returned by the solver.
"""
function community_matrix(F::System, x_star::AbstractVector, p::AbstractVector)
    J = f_jacobian(F, x_star, p)
    return Diagonal(x_star) * J
end

"""
    max_real_eig(M) -> Float64

Largest real part among the eigenvalues of `M`. `M` is generally
non-symmetric, so eigenvalues are complex; we take the maximum real part
(the spectral abscissa).
"""
max_real_eig(M::AbstractMatrix) = maximum(real, eigvals(Matrix(M)))

"""
    is_stable(M; eig_tol::Real = 1e-8) -> Bool

Linear stability of an equilibrium with community matrix `M`: `true` iff
`max_real_eig(M) < −eig_tol`. A boundary equilibrium (a coordinate clamped to
0 by `positive_roots`) zeroes the corresponding row of `M`, giving a zero
eigenvalue (Re = 0 ≥ −eig_tol) → classified unstable, the conservative choice.
"""
is_stable(M::AbstractMatrix; eig_tol::Real = 1e-8) = max_real_eig(M) < -eig_tol

"""
    feasible_stability(F::System, R, p;
                       tol::Real = 1e-8, eig_tol::Real = 1e-8)
        -> Vector{@NamedTuple{x::Vector{Float64}, lambda::Float64,
                              min_coord::Float64, max_re_eig::Float64,
                              is_stable::Bool, is_interior::Bool}}

For each feasible (positive) root of result `R`, compute its community matrix
and return a record holding:

- `x`           — the root vector (small negatives clamped to 0 by `positive_roots`).
- `lambda`      — abundance scale `‖x‖₂`.
- `min_coord`   — smallest coordinate (a boundary diagnostic).
- `max_re_eig`  — spectral abscissa `max Re eig(M)`.
- `is_stable`   — `max_re_eig < −eig_tol`.
- `is_interior` — `min_coord > tol` (strictly interior; the stable-coexistence
                  set is `is_stable & is_interior`).

Built on `positive_roots` (solve.jl). Single-threaded by design — call it in
a serial pass after the threaded solve loop, so concurrent access to `F`'s
evaluation buffers is never an issue.
"""
function feasible_stability(F::System, R, p::AbstractVector;
                            tol::Real = 1e-8, eig_tol::Real = 1e-8)
    recs = @NamedTuple{x::Vector{Float64}, lambda::Float64, min_coord::Float64,
                       max_re_eig::Float64, is_stable::Bool, is_interior::Bool}[]
    for x_star in positive_roots(R; tol = tol)
        M  = community_matrix(F, x_star, p)
        mr = max_real_eig(M)
        push!(recs, (x = x_star,
                     lambda = norm(x_star),
                     min_coord = minimum(x_star),
                     max_re_eig = mr,
                     is_stable = mr < -eig_tol,
                     is_interior = minimum(x_star) > tol))
    end
    return recs
end
