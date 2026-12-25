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

# The orbit of z under the group of the generators, on the free coordinates: `nothing` if z is fixed, the matrix of one
# rotation if it is a curve, or a `_Sphere`.
function _orbit_of(z, free, generators, tol)
    x = z[free]
    all_ = [Matrix{eltype(x)}(A[free, free]) for A in generators]
    moving = [A for A in all_ if norm(A * x) > tol * norm(A) * (1 + norm(z))]
    isempty(moving) && return nothing
    length(moving) == 1 && length(all_) == 1 && return only(moving)
    lifts, small = _algebra_on_orbit(all_, x, tol)
    length(lifts) == 1 && return first(moving)
    length(lifts) == 3 || throw(ArgumentError(
        "the generators move this answer over a surface that is not a sphere; an orbit counts as one answer only if it is a closed " *
        "curve, or the sphere of a rotation in space"))
    return _sphere(lifts, small, x, tol)
end

# A basis of the span of the generators as they act on the orbit of z: on the smallest subspace that contains z and that they
# keep. Two generators that agree there count once. Returns the basis as combinations of the generators, and on that subspace.
function _algebra_on_orbit(As::Vector{Matrix{T}}, z::Vector{T}, tol) where {T}
    Q = _kept_subspace(As, z, tol)
    acts = [Q' * A * Q for A in As]
    F = LinearAlgebra.svd(_columns(map(vec, acts)))
    r = count(>(tol * F.S[1]), F.S)
    combine(Ms, i) = sum(Ms[j] .* (F.V[j, i] / F.S[i]) for j in eachindex(Ms))
    return ([combine(As, i) for i in 1:r], [combine(acts, i) for i in 1:r])
end
function _kept_subspace(As::Vector{Matrix{T}}, z::Vector{T}, tol) where {T}
    basis = [z ./ norm(z)]
    k = 1
    while k <= length(basis)
        for A in As
            v = A * basis[k]
            for _ in 1:2, q in basis
                v .-= dot(q, v) .* q
            end
            norm(v) > tol * norm(A) && push!(basis, v ./ norm(v))
        end
        k += 1
    end
    return _columns(basis)
end
_columns(vs::Vector{Vector{T}}) where {T} = T[v[i] for i in eachindex(first(vs)), v in vs]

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

# The sphere {g z} of a rotation group: [L₁, L₂] = L₃ and cyclic, L₃z = 0, and |L₁z| = |L₂z| = `radius`. With `half`, opposite
# directions give the same point, so the orbit is half a sphere. `top` is the largest frequency of a generator.
struct _Sphere{T<:Real}
    L::NTuple{3,Matrix{T}}
    V1::Matrix{Complex{T}}
    ω1::Vector{T}
    V3::Matrix{Complex{T}}
    ω3::Vector{T}
    radius::T
    half::Bool
    top::Int
end
function _sphere(lifts::Vector{Matrix{T}}, small::Vector{Matrix{T}}, z::Vector{T}, tol) where {T}
    bracket(A, B) = A * B .- B * A
    c = dot(bracket(small[1], small[2]), small[3])
    closed = all(((1, 2, 3), (2, 3, 1), (3, 1, 2))) do (i, j, k)
        norm(bracket(small[i], small[j]) .- c .* small[k]) <= sqrt(tol)
    end
    (closed && abs(c) > sqrt(tol)) || throw(ArgumentError("the generators that move this answer do not form the rotations of space"))
    L = [M ./ c for M in lifts]
    F = LinearAlgebra.svd(_columns([M * z for M in L]))
    F.S[3] <= sqrt(tol) * F.S[1] || throw(ArgumentError(
        "every rotation of space moves this answer, so its orbit has three dimensions; only closed curves and spheres count as one answer"))
    # turn the axes so that the third one keeps z
    R = Matrix(F.V)
    LinearAlgebra.det(R) < 0 && (R[:, 1] .*= -1)
    turned = ntuple(k -> L[1] .* R[1, k] .+ L[2] .* R[2, k] .+ L[3] .* R[3, k], 3)
    E1, E3 = LinearAlgebra.eigen(LinearAlgebra.Hermitian(im .* turned[1])), LinearAlgebra.eigen(LinearAlgebra.Hermitian(im .* turned[3]))
    V1, V3 = Matrix(E1.vectors), Matrix(E3.vectors)
    opposite = _turn(V1, E1.values, T(π)) * z
    return _Sphere(turned, V1, E1.values, V3, E3.values, norm(turned[1] * z), norm(opposite .- z) <= sqrt(tol) * norm(z),
                   ceil(Int, maximum(abs, E3.values) - sqrt(tol)))
end
_turn(V, ω, t) = real.((V .* transpose(cis.(-t .* ω))) * V')

# the distance of y from the orbit of z
function _orbit_distance(S::_Sphere{T}, z, y) where {T}
    n = 4 * S.top + 4
    best, x = T(-Inf), z
    for θ in (0:n) .* (T(π) / n)
        w = _turn(S.V1, S.ω1, θ) * z
        for φ in (0:(2n - 1)) .* (T(π) / n)
            p = _turn(S.V3, S.ω3, φ) * w
            dot(y, p) > best && ((best, x) = (dot(y, p), p))
        end
    end
    for _ in 1:8
        x = _climb(S, x, y)
    end
    return min(norm(y .- x), sqrt(max(sum(abs2, z) + sum(abs2, y) - 2best, 0)))
end
# a step of Newton's method for the largest y'gx over the rotations g
function _climb(S::_Sphere{T}, x::Vector{T}, y) where {T}
    D = _columns([M * x for M in S.L])
    N = _columns([M' * y for M in S.L])
    H = -(N' * D)                                              # -yᵀLᵢLⱼx
    E = LinearAlgebra.eigen(Symmetric((H .+ H') ./ 2))
    g = E.vectors' * (D' * y)
    small = sqrt(eps(T)) * max(E.values[3], eps(T))
    τ = E.vectors * map((a, λ) -> λ > small ? a / λ : zero(T), g, E.values)
    return exp(τ[1] .* S.L[1] .+ τ[2] .* S.L[2] .+ τ[3] .* S.L[3]) * x
end

_curve(A::Matrix, z, tol) = _circle(A, z, tol)
_curve(S::_Sphere, z, tol) = S

function _on_known_orbit(roots, z, free, generators, unique_tol, tol)
    A = _orbit_of(z, free, generators, tol)
    A === nothing && return false
    C = _curve(A, z[free], tol)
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
        A = _orbit_of(r.z, free, generators, _orbit_tol(m, r.z, ps))
        A === nothing && return _laplace_components(m, [r], z₀, ρ, ps, st, coords, linsolve)
        J = prior_jacobian(m, r.z, ps, st; coords = free) .+ Diagonal(ρ[free] .^ 2)
        comps, logmass, shares = _orbit_components((J .+ J') ./ 2, A, r.z[free], pos, _orbit_tol(m, r.z, ps))
        E = _has_energy(m) ? _query_energy(m, r.z, z₀, ρ, ps, st) : zero(logmass)
        # without an energy every answer has the same weight, an orbit too
        return (comps, (_has_energy(m) ? logmass - E : zero(logmass)) .+ shares)
    end
    return (reduce(vcat, map(first, parts)), reduce(vcat, map(last, parts)))
end

# The orbit of z under exp(tA) as Gaussians at equal distances on the coordinates `pos`, the log of the orbit's mass
# relative to e^{-E}, with the factor (2π)^{n/2} left out as for a single answer, and the log weights of the Gaussians (sum 1).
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
    return (comps, logmass, fill(-log(oftype(logmass, n)), n))
end

# The same for a sphere. The Gaussians lie on circles of latitude: Gauss' nodes in cos θ, and equal steps in φ, fewer near the poles. With
# their weights every polynomial up to the degree of the second moments has its exact average, so mean and covariance are again exact.
# A patch is the average over small rotations about the axes perpendicular to L₃, whose angle has the deviation δ in each of two directions.
function _orbit_components(J, S::_Sphere{T}, z, pos, tol) where {T}
    U = hcat(S.L[1] * z, S.L[2] * z) ./ S.radius
    σ = _lift_size(LinearAlgebra.opnorm(J, 1))
    F = LinearAlgebra.cholesky(Symmetric(J .+ σ .* (U * U')))
    Σ = inv(F) .- (U * U') ./ σ
    area = 4 * T(π) * S.radius^2 / (S.half ? 2 : 1)
    logmass = log(area) - (LinearAlgebra.logdet(F) - 2 * log(σ)) / 2 - log(2 * T(π))
    δ = min(sqrt(T(0.2) / sqrt(LinearAlgebra.opnorm(J, 2)) / norm(S.L[1] * (S.L[1] * z))), T(0.5))      # as for a curve
    gap = δ / T(0.6)
    M, mean = _patch(S, z, z * z' .+ Σ, δ)
    K = M .- mean .* mean'
    m = max(S.top + 1, ceil(Int, T(π) / gap), 4)
    nθ = m + (S.half && isodd(m))
    c, wc = _gauss(T, zeros(T, nθ), [k / sqrt(4 * T(k)^2 - 1) for k in 1:(nθ - 1)])
    lowest = S.half ? nθ ÷ 2 + 1 : 1
    turns = [(q, max(2 * S.top + 1, ceil(Int, 2 * T(π) * sqrt(max(1 - c[q]^2, 0)) / gap))) for q in lowest:nθ]
    comps = [_on_sphere(S, mean, K, acos(clamp(c[q], -one(T), one(T))), 2 * T(π) * (k + T(q % 2) / 2) / nφ, pos) for (q, nφ) in turns for k in 1:nφ]
    logw = [log(wc[q] * (S.half ? 2 : 1) / nφ) for (q, nφ) in turns for _ in 1:nφ]
    return (comps, logmass, logw)
end
function _on_sphere(S::_Sphere, μ, K, θ, φ, pos)
    W = _turn(S.V3, S.ω3, φ)[pos, :] * _turn(S.V1, S.ω1, θ)
    return LenticulumCore.Gaussian(W * μ, Matrix(Symmetric(W * K * W')))
end
# The second moments M₀ and the mean z after small rotations about the axes perpendicular to L₃. Their angle r has the density
# r exp(-r²/2δ²)/δ², so r²/2δ² is exponential (Gauss and Laguerre), and the direction of the axis is uniform.
function _patch(S::_Sphere{T}, z, M₀, δ) where {T}
    e, w = _gauss(T, [2k - 1 for k in 1:8], 1:7)
    tilts = [_turn(S.V1, S.ω1, δ * sqrt(2x)) for x in e]
    turns = [_turn(S.V3, S.ω3, T(π) * k / (S.top + 1)) for k in 0:(2 * S.top + 1)]
    M = sum(p .* (G * M₀ * G') for (p, G) in zip(w, tilts))
    mean = sum(p .* (G * z) for (p, G) in zip(w, tilts))
    return (sum(G * M * G' for G in turns) ./ length(turns), sum(G * mean for G in turns) ./ length(turns))
end
# Nodes and weights (with sum 1) of Gauss' quadrature from its three-term recurrence (Golub & Welsch)
function _gauss(::Type{T}, a, b) where {T}
    E = LinearAlgebra.eigen(LinearAlgebra.SymTridiagonal(Vector{T}(a), Vector{T}(b)))
    return (E.values, E.vectors[1, :] .^ 2)
end
