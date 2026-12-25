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
        _evidence_keeps(AF, D, z₀[free], tol * s) ||
            throw(ArgumentError("the soft evidence breaks the symmetry of generator $j; leave it out for this query"))
        v = AF * z[free]
        norm(J(v) .- AF * r) <= tol * (slope * norm(v) + s * norm(r)) ||
            throw(ArgumentError("the relation does not have the symmetry of generator $j at this point"))
        a[:, j] .= v
    end
    F = LinearAlgebra.svd(a)
    return F.U[:, F.S .> tol * size_A * (1 + norm(z))]
end

# Soft evidence N(z₀, D⁻¹) is invariant under exp(tA). `tol` includes the size of A.
_evidence_keeps(A, D, z₀, tol) =
    norm(D .* A .- A .* D') <= tol * norm(D, Inf) && norm(A * (D .* z₀)) <= tol * norm(D .* z₀)

# the generators that are symmetries of this query's evidence too
function _kept_generators(generators::Vector{Matrix{T}}, z₀, ρ) where {T}
    isempty(generators) && return generators
    free = .!isinf.(ρ)
    tol = 10 * sqrt(eps(T))
    return filter(generators) do A
        norm(A[.!free, :]) <= tol * norm(A) && _evidence_keeps(A[free, free], ρ[free] .^ 2, z₀[free], tol * norm(A))
    end
end

# The generators that only soft evidence breaks: they move no clamped coordinate.
function _softly_broken(generators::Vector{Matrix{T}}, z₀, ρ) where {T}
    isempty(generators) && return generators
    kept, clamped = _kept_generators(generators, z₀, ρ), isinf.(ρ)
    return filter(A -> !(A in kept) && norm(A[clamped, :]) <= 10 * sqrt(eps(T)) * norm(A), generators)
end

# Does an answer lie on a long arc, so that Laplace's approximation along the orbit is wrong? Its angle under a generator
# has the deviation √(v'Σv)/|v|² for v = Az, times the fastest frequency. At 0.15 the error is a few percent.
function _long_arc(m, sol, ρ, ps, st, generators)
    free = .!isinf.(ρ)
    J = prior_jacobian(m, sol.z, ps, st; coords = free) .+ Diagonal(ρ[free] .^ 2)
    F = LinearAlgebra.cholesky(Symmetric((J .+ J') ./ 2); check = false)
    LinearAlgebra.issuccess(F) || return true
    tol = _orbit_tol(m, sol.z, ps)
    return any(generators) do A
        v = A[free, free] * sol.z[free]
        norm(v) > tol * norm(A) * (1 + norm(sol.z)) || return false
        return sqrt(dot(v, F \ v)) / sum(abs2, v) * LinearAlgebra.opnorm(A) > 0.15
    end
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

# --- an orbit as one answer (F48) ---

# The one generator that moves z, on the free coordinates, or `nothing` if z is fixed. With several the orbit can be a
# surface, whose area is not computed here.
function _moving_generator(z, free, generators, tol)
    moving = [A[free, free] for A in generators if norm(A[free, free] * z[free]) > tol * norm(A) * (1 + norm(z))]
    isempty(moving) && return nothing
    length(moving) == 1 || throw(ArgumentError(
        "$(length(moving)) generators move this answer; an orbit counts as one answer only if a single generator moves it"))
    return only(moving)
end

# exp(tA) = V exp(-itΩ) V', and the period of z under it: the frequencies that occur in z are multiples of one.
struct _Circle{T<:Real}
    V::Matrix{Complex{T}}
    ω::Vector{T}
    period::T
    harmonics::Int
end
function _circle(A, z, tol)
    F = LinearAlgebra.eigen(LinearAlgebra.Hermitian(im .* A))
    ω, c = F.values, abs.(F.vectors' * z)
    top = maximum(abs, ω)
    present = [w for (w, a) in zip(ω, c) if w > tol * top && a > tol * (1 + norm(z))]
    base = foldl((a, b) -> _common_frequency(a, b, sqrt(tol) * top), present)
    h = round(Int, maximum(present) / base)
    h <= 16 || throw(ArgumentError("the orbit of this answer does not close, or only after more than 16 turns"))
    return _Circle(Matrix(F.vectors), ω, 2 * oftype(base, π) / base, h)
end
function _common_frequency(a, b, tol)
    while b > tol
        a, b = b, abs(a - round(a / b) * b)
    end
    return a
end

# the distance of y from the orbit of z
function _orbit_distance(C::_Circle, z, y)
    c = conj.(C.V' * y) .* (C.V' * z)
    f(t) = real(sum(c .* cis.(-t .* C.ω)))
    n = 32 * C.harmonics
    t = argmax(f, (0:(n - 1)) .* (C.period / n))
    for _ in 1:6                                               # Newton's method from the best of the grid
        d1 = imag(sum(c .* C.ω .* cis.(-t .* C.ω)))
        d2 = -real(sum(c .* C.ω .^ 2 .* cis.(-t .* C.ω)))
        d2 < 0 || break
        t -= d1 / d2
    end
    return sqrt(max(sum(abs2, z) + sum(abs2, y) - 2f(t), 0))
end

function _on_known_orbit(roots, z, free, generators, unique_tol, tol)
    A = _moving_generator(z, free, generators, tol)
    A === nothing && return false
    C = _circle(A, z[free], tol)
    return any(r -> _orbit_distance(C, z[free], r.z[free]) <= unique_tol * (1 + norm(z)), roots)
end

# The Gaussians of all answers and their log masses, not normalised. An orbit gives several Gaussians.
function _answer_components(m, roots, z₀, ρ, ps, st, coords, linsolve, generators)
    isempty(generators) && return _laplace_components(m, roots, z₀, ρ, ps, st, coords, linsolve)
    linsolve isa DenseSolve || throw(ArgumentError("an orbit as an answer needs linsolve = DenseSolve()"))
    free, idx = .!isinf.(ρ), _indices(coords)
    _check_free(free, idx)
    pos = cumsum(free)[idx]
    parts = map(roots) do r
        A = _moving_generator(r.z, free, generators, _orbit_tol(m, r.z, ps))
        A === nothing && return _laplace_components(m, [r], z₀, ρ, ps, st, coords, linsolve)
        J = prior_jacobian(m, r.z, ps, st; coords = free) .+ Diagonal(ρ[free] .^ 2)
        comps, logmass = _orbit_components((J .+ J') ./ 2, A, r.z[free], pos, _orbit_tol(m, r.z, ps))
        E = _has_energy(m) ? _query_energy(m, r.z, z₀, ρ, ps, st) : zero(logmass)
        # without an energy every answer has the same weight, an orbit too
        return (comps, fill((_has_energy(m) ? logmass - E : zero(logmass)) - log(length(comps)), length(comps)))
    end
    return (reduce(vcat, map(first, parts)), reduce(vcat, map(last, parts)))
end

# The orbit of z under exp(tA) as Gaussians at equal distances on the coordinates `pos`, and the log of the orbit's mass
# relative to e^{-E}, with the factor (2π)^{n/2} left out as for a single answer.
# Each Gaussian has the mean and covariance of an arc, on which t is normal with deviation δ. The average over all of
# them is then the average over the orbit, so the mixture has the orbit's mean and covariance exactly.
function _orbit_components(J, A, z, pos, tol)
    C = _circle(A, z, tol)
    v, a = A * z, A * (A * z)
    speed = norm(v)
    u = v ./ speed
    σ = _lift_size(LinearAlgebra.opnorm(J, 1))
    F = LinearAlgebra.cholesky(Symmetric(J .+ σ .* (u .* u')))
    Σ = inv(F) .- (u .* u') ./ σ                                # across the orbit
    len = C.period * speed
    logmass = log(len) - (LinearAlgebra.logdet(F) - log(σ) + log(2 * oftype(len, π))) / 2
    # The arcs overlap with deviation 0.6 of their distance, which leaves a ripple of 0.2 %. An arc is
    # (δ speed)²κ/2 = δ²|A²z|/2 high; this stays below a tenth of the smallest width across.
    width = length(z) == 1 ? one(speed) : 1 / sqrt(LinearAlgebra.opnorm(J, 2))
    n = max(8, 2 * C.harmonics + 1, ceil(Int, 0.6 * C.period * sqrt(5 * norm(a) / width)))
    δ = oftype(speed, 0.6) * C.period / n
    ẑ = C.V' * z
    M = (ẑ .* ẑ' .+ C.V' * Σ * C.V) .* exp.(-(δ .* (C.ω .- C.ω')) .^ 2 ./ 2)
    mean = exp.(-(δ .* C.ω) .^ 2 ./ 2) .* ẑ
    K = M .- mean .* mean'
    comps = map(0:(n - 1)) do k
        W = C.V[pos, :] .* transpose(cis.(-(k * C.period / n) .* C.ω))
        LenticulumCore.Gaussian(real.(W * mean), Matrix(Symmetric(real.(W * K * W'))))
    end
    return (comps, logmass)
end
