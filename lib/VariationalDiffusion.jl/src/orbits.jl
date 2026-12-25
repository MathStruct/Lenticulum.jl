# ---------------------------------------------------------------------------
# Answers that come as an orbit of a known symmetry (F34).
#
# If the query's energy is invariant under the rotations exp(tA), its minimisers form orbits, J_FF is
# singular along them, and `isposdef` or a condition number decide by rounding. With the generators
# known, both are asked across the orbit only. See `orbits.md`.
# ---------------------------------------------------------------------------

# A field that is equivariant up to rounding passes, one that is so only approximately does not.
_orbit_tol(m, z, ps) = 10 * sqrt(_arith_eps(m, z, ps))

"""
    orbit_tangents(m, z, z₀, ρ, ps, st, generators) -> Matrix

An orthonormal basis, on the free coordinates, of the directions ``A_jz`` in which the symmetry with the
skew-symmetric matrices `generators` (each acting on the full state) moves `z`. It has fewer columns than
there are generators where some of them fix `z`, or move it in dependent directions.

Throws an `ArgumentError` when a generator is not a symmetry of the query:
- it is not skew-symmetric, or it moves a hard-clamped coordinate;
- soft evidence breaks it: ``D = \\operatorname{diag}\\rho^2`` must commute with ``A``, and ``ADz_0 = 0``. This
  is tested on the evidence itself, since at a single point it can go unnoticed (a sensor tangent to a circle);
- the field is not equivariant at `z`. For ``r(e^{tA}z) = e^{tA}r(z)`` the derivative at ``t = 0`` is
  ``J_{FF}Az = Ar(z)``, which holds at every `z`, a root or not. A test at one point is no proof of a symmetry.
"""
function orbit_tangents(m::AbstractImplicitRelation, z, z₀, ρ, ps, st, generators)
    free = .!isinf.(ρ)
    D = ρ[free] .^ 2
    n, tol = count(free), _orbit_tol(m, z, ps)
    T = float(eltype(z))
    r = first(implicit_residual(m, z, z₀, ρ, ps, st))[free]
    J = _free_operators(m, z, ρ, ps, st).J
    probe = randn(Random.Xoshiro(0), T, n)
    slope = norm(J(probe)) / norm(probe)                       # the size of J, for the comparison below
    a = zeros(T, n, length(generators))
    size_A = zero(T)
    for (j, A) in enumerate(generators)
        size(A) == (length(z), length(z)) || throw(DimensionMismatch(
            "generator $j is $(size(A)), the state has $(length(z)) coordinates"))
        s = norm(A)
        size_A = max(size_A, s)
        norm(A + A') <= tol * s || throw(ArgumentError("generator $j is not skew-symmetric"))
        norm(A[.!free, :]) <= tol * s || throw(ArgumentError("generator $j moves a clamped coordinate"))
        AF = A[free, free]
        (norm(D .* AF .- AF .* D') <= tol * s * norm(D, Inf) && norm(AF * (D .* z₀[free])) <= tol * s * norm(D .* z₀[free])) ||
            throw(ArgumentError("the soft evidence breaks the symmetry of generator $j; leave it out for this query"))
        v = AF * z[free]
        norm(J(v) .- AF * r) <= tol * (slope * norm(v) + s * norm(r)) ||
            throw(ArgumentError("the relation does not have the symmetry of generator $j at this point"))
        a[:, j] .= v
    end
    F = LinearAlgebra.svd(a)
    return F.U[:, F.S .> tol * size_A * (1 + norm(z))]
end

# J with the tangents U lifted by σ, so that it is regular exactly if J is regular across the orbit.
_lift(J::AbstractMatrix, U) = J .+ _lift_size(LinearAlgebra.opnorm(Matrix(J), 1)) .* (U * U')
_lift(apply, σ, U) = v -> apply(v) .+ σ .* (U * (U' * v))
_lift_size(σ) = σ > 0 ? σ : one(σ)

# the stability flag of `sol`, across the orbit
function _stable_across(ls::DenseSolve, m, z, ρ, ps, st, U)
    free = .!isinf.(ρ)
    J = prior_jacobian(m, z, ps, st; coords = free) .+ Diagonal(ρ[free] .^ 2)
    return _stable(_lift(J, U))
end
function _stable_across(ls::KrylovSolve, m, z, ρ, ps, st, U)
    op = _free_operators(m, z, ρ, ps, st)
    return _lambda_min(_lift(op.S, _probe_size(op.S, op.n, op.T), U), op.n, ls, op.T) > 0
end
_probe_size(S, n, T) = (v = randn(Random.Xoshiro(1), T, n); n == 0 ? one(T) : T(_lift_size(norm(S(v)) / norm(v))))

function _across_orbit(ls, m, sol, z₀, ρ, ps, st, generators)
    U = orbit_tangents(m, sol.z, z₀, ρ, ps, st, generators)
    return ImplicitSolution(sol.z, sol.residual, sol.iters, sol.converged, _stable_across(ls, m, sol.z, ρ, ps, st, U))
end

# The adjoint across the orbit: J' λ = b with λ ⟂ U. It exists only for a cotangent b ⟂ U, that is for a
# readout that does not change along the orbit. J need not be symmetric: JU = 0 gives U'λ = 0, so λ is the
# adjoint of the problem on the slice, and the derivative is right wherever the inputs move roots to roots.
function _adjoint_across(ls, m, sol, z₀, ρ, b, ps, st, generators)
    z = sol.z
    U = orbit_tangents(m, z, z₀, ρ, ps, st, generators)
    tol = _orbit_tol(m, z, ps)
    norm(U' * b) <= tol * norm(b) || throw(ArgumentError(
        "implicit_pullback: the readout changes along the orbit of answers, so its derivative depends on which " *
        "of them is chosen. Pass the cotangent of a readout that is invariant under the generators"))
    λ = _adjoint_solve(ls, m, z, ρ, b, ps, st, U)
    return λ .- U * (U' * λ)
end
