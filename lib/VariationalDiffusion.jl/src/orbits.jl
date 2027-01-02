# ---------------------------------------------------------------------------
# Answers that come as an orbit of a known symmetry (F34).
#
# If the query's energy is invariant under the rotations exp(tA), its minimisers form orbits, J_FF is
# singular along them, and `isposdef` or a condition number decide by rounding. With the generators
# known, both are asked across the orbit only. See `orbits.md`.
# ---------------------------------------------------------------------------

# A field that is equivariant up to rounding passes, one that is so only approximately does not.
_orbit_tol(m, z, ps) = 10 * sqrt(_arith_eps(m, z, ps))

# The orbits take singular values and eigenvectors, which LinearAlgebra has for Float64 and smaller types only.
_check_decompositions(::Type) = nothing
function _check_decompositions(::Type{T}) where {T<:AbstractFloat}
    T <: Union{Float16,Float32,Float64} || hasmethod(LinearAlgebra.eigen!, Tuple{LinearAlgebra.Hermitian{Complex{T},Matrix{Complex{T}}}}) || throw(ArgumentError(
        "generators need singular values and eigenvectors, which $T does not have; use Float64, or load GenericLinearAlgebra.jl"))
    return nothing
end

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
    _check_decompositions(float(promote_type(T, eltype(ρ))))
    r = first(implicit_residual(m, z, z₀, ρ, ps, st))[free]
    J = _free_operators(m, z, ρ, ps, st).J
    probe = randn(Random.Xoshiro(0), T, n)
    slope = norm(J(probe)) / norm(probe)                       # the size of J, for the comparison below
    a = zeros(T, n, length(generators))
    for (j, A) in enumerate(generators)
        size(A) == (length(z), length(z)) || throw(DimensionMismatch(
            "generator $j is $(size(A)), the state has $(length(z)) coordinates"))
        s = norm(A)
        norm(A + A') <= tol * s || throw(ArgumentError("generator $j is not skew-symmetric"))
        norm(A[.!free, :]) <= tol * s || throw(ArgumentError("generator $j moves a clamped coordinate"))
        AF = A[free, free]
        _evidence_keeps(AF, D, z₀[free], tol * s) ||
            throw(ArgumentError("the soft evidence breaks the symmetry of generator $j; leave it out for this query"))
        v = AF * z[free]
        rounding = 100 * _arith_eps(m, z, ps) * slope * s * norm(z[free])                 # all there is on the axis of a rotation
        norm(J(v) .- AF * r) <= tol * (slope * norm(v) + s * norm(r)) + rounding ||
            throw(ArgumentError("the relation does not have the symmetry of generator $j at this point"))
        s > 0 && (a[:, j] .= v ./ s)                                        # a symmetry has no scale of its own
    end
    F = LinearAlgebra.svd(a)
    size_ = maximum(A -> _moved_size(A[free, free], z[free]), generators; init = zero(T))
    return F.U[:, _moves.(F.S, size_, tol)]
end
# Does a generator of norm 1 move the answer, if it moves it by v? `size` is that of the coordinates it touches. It counts only with its rounding: beside a
# circle of radius 50 one of radius 0.1 is still a circle.
_moves(v, size, tol) = v > tol + 20 * eps(typeof(v)) * size
# the size of the coordinates that A touches: a rotation does not notice how large the others are
_moved_size(A, x) = norm(x[vec(any(!iszero, A; dims = 2))])

# Soft evidence N(z₀, D⁻¹) is invariant under exp(tA). `tol` includes the size of A.
_evidence_keeps(A, D, z₀, tol) = norm(_evidence_defect(A, D, z₀, _support(A))) <= tol
# A linear map of A that is zero exactly if the evidence keeps A. Precisions are compared pair by pair and the mean on the coordinates `support` only: strong
# evidence elsewhere says nothing about these. A mean of 100 eps or less is rounding.
function _evidence_defect(A, D, z₀, support)
    D = float.(D)                                              # evidence can be given as integers
    differ(a, b) = a == b ? zero(a) : (a - b) / (a + b)
    η = D .* z₀
    size_ = max(norm(η[support]), 10 * sqrt(eps(eltype(η))) * maximum(D[support]; init = zero(eltype(D))))
    return [vec(A .* differ.(D, D')); A * η ./ (size_ > 0 ? size_ : one(size_))]
end
_support(A) = vec(any(!iszero, A; dims = 2))

# A basis of the span of the generators in which each moves as few coordinates as possible (Gauss and Jordan, with full pivoting). [A + B, B] and [A, B] are the
# same symmetries, and only the second says that A and B move different coordinates.
function _separated(generators::Vector{Matrix{T}}) where {T}
    As = [A ./ norm(A) for A in generators if !iszero(A)]
    isempty(As) && return As
    M, rank_, smallest = _columns(map(vec, As)), 0, one(T)
    for k in axes(M, 2)
        pivot, at = findmax(abs, view(M, :, k:size(M, 2)))
        pivot > sqrt(eps(T)) || break                          # frequencies 1 and 16 against 1 and 15 leave 0.003
        smallest = min(smallest, pivot)
        i, j = at[1], at[2] + k - 1
        M[:, [k, j]] = M[:, [j, k]]
        M[:, k] ./= M[i, k]
        for l in axes(M, 2)
            l == k || (M[:, l] .-= M[i, l] .* M[:, k])
        end
        rank_ = k
    end
    n = size(first(As), 1)
    rounding, r = one(T) / smallest, rank_                      # not captured while they change: the types would be lost
    return [_without_rounding(reshape(M[:, k], n, n), rounding) for k in 1:r]
end
# Zero where only rounding is left, so that a matrix shows which coordinates it moves. A larger entry belongs to the symmetry, however small it is.
_without_rounding(A::Matrix{T}, size) where {T} = map(a -> abs(a) > 10 * eps(T) * size ? a : zero(T), A)
# The combinations of the generators on which the linear map f vanishes. All of them can be kept although no single one is, or the reverse.
function _where_zero(f::F, As::Vector{Matrix{T}}) where {F,T}
    isempty(As) && return As
    units = [A ./ norm(A) for A in As]
    M = _columns([Vector{T}(f(A)) for A in units])
    tol = 10 * sqrt(eps(T))
    norm(M) <= tol && return As
    E = LinearAlgebra.svd([M; zeros(T, length(As), length(As))])            # as many singular values as generators
    return _separated([sum(E.V[j, k] .* units[j] for j in eachindex(units)) for k in eachindex(E.S) if E.S[k] <= tol])
end

# The generators that are symmetries of this query's evidence too, and those that only soft evidence breaks: they move no clamped coordinate.
function _split_generators(generators::Vector{Matrix{T}}, z₀, ρ) where {T}
    kept, broken = Matrix{T}[], Matrix{T}[]
    isempty(generators) && return (kept, broken)
    _check_decompositions(T)
    clamped = isinf.(ρ)
    D, z = T.(ifelse.(clamped, zero(eltype(ρ)), ρ) .^ 2), T.(z₀)
    unclamped = any(clamped) ? _where_zero(A -> vec(A[clamped, :]), _separated(generators)) : _separated(generators)
    for group in _independent_groups(unclamped)
        support = reduce((a, b) -> a .| b, map(_support, group))
        whole = filter(A -> _evidence_keeps(A, D, z, 10 * sqrt(eps(T)) * norm(A)), _where_zero(A -> _evidence_defect(A, D, z, support), group))
        append!(kept, whole)
        length(whole) == length(group) || append!(broken, filter(A -> !_in_span(A, whole), group))
    end
    return (kept, broken)
end
function _in_span(A::Matrix{T}, As) where {T}
    isempty(As) && return false
    F = LinearAlgebra.svd(_columns(map(vec, As)))
    return norm(vec(A) .- F.U * (F.U' * vec(A))) <= 10 * sqrt(eps(T)) * norm(A)
end

# Generators in groups that move no coordinate in common: the evidence can hold the answer along one circle and leave a long arc on another.
function _independent_groups(generators::Vector{Matrix{T}}) where {T}
    groups, supports = Vector{Matrix{T}}[], BitVector[]
    for A in generators
        support = _support(A)
        joined = findall(s -> any(s .& support), supports)
        push!(groups, reduce(vcat, groups[joined]; init = [A]))
        push!(supports, reduce((a, b) -> a .| b, supports[joined]; init = support))
        deleteat!(groups, joined)
        deleteat!(supports, joined)
    end
    return groups
end

# The sets of coordinates that these generators mix: one rotation can turn two circles at once.
function _mixed_coordinates(generators)
    linked = reduce((a, b) -> a .| b, map(A -> .!iszero.(A), generators))
    left, parts = findall(vec(any(linked; dims = 2))), Vector{Int}[]
    while !isempty(left)
        part = [popfirst!(left)]
        for i in part                                              # grows while it is read
            next = filter(j -> linked[i, j], left)
            append!(part, next)
            setdiff!(left, next)
        end
        push!(parts, sort!(part))
    end
    return parts
end

# Does an answer lie on a long arc, so that Laplace's approximation along the orbit is wrong? Its angle under a generator
# has the deviation √(v'Σv)/|v|² for v = Az, times the fastest frequency. At 0.15 the error is a few percent.
_long_arc(m, sol, ρ, ps, st, generators, kept) =
    _any_arc((u, J, width, radius, frequency) -> width * frequency > 0.15 * radius, true, m, sol, ρ, ps, st, generators, kept)
# Strong evidence near the centre of the orbit leaves a wide angle too, but no arc: the energy there is almost quadratic, and Laplace's approximation
# holds. Tested along the arc's direction: two deviations away the field is the linear one up to a fifth.
_straight(m, sol, ρ, ps, st, generators, kept) = !_any_arc(true, m, sol, ρ, ps, st, generators, kept) do u, J, width, _, _
    free = .!isinf.(ρ)
    field(y) = first(implicit_residual(m, y, sol.z, ρ, ps, st))[free]
    expected = 2 * width * dot(u, J, u)
    return any((-1, 1)) do side
        y = float.(copy(sol.z))
        y[free] .+= (2 * side * width) .* u
        abs(side * dot(u, field(y) .- field(sol.z)) - expected) > expected / 5
    end
end
# Does `test` hold for some generator A? `width` is the answer's deviation along the unit vector u of Az and `radius` is |Az|. `unstable` is the result where
# there is no width. An answer at the centre has no such direction: there u is the widest one of those that A moves, and the radius is zero.
# Along the orbits of the generators that the evidence keeps (`kept`) the energy is flat, which says nothing about the others.
function _any_arc(test::F, unstable, m, sol, ρ, ps, st, generators, kept) where {F}
    free = .!isinf.(ρ)
    J = prior_jacobian(m, sol.z, ps, st; coords = free) .+ Diagonal(ρ[free] .^ 2)
    tol = _orbit_tol(m, sol.z, ps)
    x = sol.z[free]
    along = [A[free, free] * x for A in kept if !iszero(A) && _moves(norm(A[free, free] * x) / norm(A), _moved_size(A[free, free], x), tol)]
    U = isempty(along) ? zeros(eltype(x), length(x), 0) : _with_directions(zeros(eltype(x), length(x), 0), along)
    C = LinearAlgebra.cholesky(Symmetric(_lift((J .+ J') ./ 2, U)); check = false)
    LinearAlgebra.issuccess(C) || return unstable
    return any(generators) do A
        AF = A[free, free]
        v = AF * x
        across = v .- U * (U' * v)
        radius = norm(across)
        if !iszero(AF) && _moves(norm(v) / norm(AF), _moved_size(AF, x), tol)
            radius > tol * norm(v) || return false                                 # a kept rotation moves the answer the same way
            u = across ./ radius
        else
            iszero(AF) && return false
            P = AF * LinearAlgebra.pinv(AF; rtol = sqrt(eps(float(eltype(AF)))))   # onto the plane, or planes, that A turns
            P = P .- U * (U' * P)
            norm(P) > tol || return false
            u = LinearAlgebra.eigen(Symmetric(P * (C \ P'))).vectors[:, end]
            radius = zero(radius)
        end
        return test(u, J, sqrt(dot(u, C \ u)), radius, LinearAlgebra.opnorm(A))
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
# the size of a curvature known only as an operator; one probe can lie along an orbit, where it is zero
function _probe_size(S, n, T)
    n == 0 && return one(T)
    rng = Random.Xoshiro(1)
    return T(_lift_size(maximum(_ -> (v = randn(rng, T, n); norm(S(v)) / norm(v)), 1:3)))
end

# Is there a flat direction that no generator gives? For a rotation B that is missing, JBz = Br, so the curvature along Bz is at most |Br|/|Bz| and rounding, with
# either sign: by rounding alone the answer would count as stable, with a wrong weight, or be dropped (F57). B is unknown and |Bz| can be much smaller than |z|, for
# a small circle beside a large fixed part. So the residual is first brought down to rounding, and the bound leaves room for a small |Bz|.
function _check_flat(ls, m, sol, z₀, ρ, ps, st, generators, loose)
    free = .!isinf.(ρ)
    T = float(eltype(sol.z))
    any(free) || return nothing
    ϵ = _arith_eps(m, sol.z, ps)
    z, r = _to_rounding(ls, m, sol, z₀, ρ, ps, st, ϵ)
    x = T.(z[free])
    U = _with_directions(orbit_tangents(m, z, z₀, ρ, ps, st, generators), [T.(A[free, free] * x) for A in loose])
    size(U, 2) == length(x) && return nothing
    λ, σ = _lowest_curvature(ls, m, z, ρ, ps, st, U)
    turning = norm(x) > T(1e-3) * (1 + norm(z)) ? 2 * r / norm(x) : zero(T)
    abs(λ) > turning + max(50 * ϵ, 1e-12) * σ || throw(ArgumentError(
        "an answer can move in a direction that no generator gives, so its weight is unknown: a symmetry is missing from `generators`, " *
        "or a coordinate is not determined by the query"))
    λ > 0 && _check_curvature(ls, m, z, r, σ, ρ, ps, st, U, ϵ)
    return nothing
end
# A curvature gives a weight only if it is constant over the distance by which the answer can be off, residual over curvature. Near the minimum of t⁴
# it is not: there the residual is 4t³ and the curvature 12t², at every t, and the true curvature is zero.
function _check_curvature(ls, m, z, r, σ, ρ, ps, st, U, ϵ)
    free = .!isinf.(ρ)
    v = _flat_direction(ls, m, z, ρ, ps, st, U)
    along(y) = dot(v, _free_operators(m, y, ρ, ps, st).S(v))
    here = along(z)                                            # λ can be that of the lifted tangents
    here > 0 || return nothing
    δ = max(r, 4 * ϵ * σ) / here
    for side in (-1, 1)
        y = float.(copy(z))
        y[free] .+= (side * δ) .* v
        abs(along(y) - here) <= here / 4 || throw(ArgumentError(
            "the curvature of an answer vanishes in some direction, so Laplace's approximation gives it no weight"))
    end
    return nothing
end
# the answer solved on until its residual is rounding, and the residual there; the answer itself if that does not improve it
function _to_rounding(ls, m, sol, z₀, ρ, ps, st, ϵ)
    free = .!isinf.(ρ)
    residual(z) = norm(first(implicit_residual(m, z, z₀, ρ, ps, st))[free])
    better, = _implicit_solve(m, z₀, ρ, ps, st, sol.z, 4 * ϵ, 5, 0.05, ls, :trust_region, nothing)
    r₀, r = residual(sol.z), residual(better.z)
    return r < r₀ ? (better.z, r) : (sol.z, r₀)
end
function _with_directions(U::Matrix{T}, vs) where {T}
    isempty(vs) && return U
    F = LinearAlgebra.svd(hcat(U, _columns([norm(v) > 0 ? v ./ norm(v) : v for v in vs])))
    return F.U[:, F.S .> sqrt(eps(T))]
end
# the smallest curvature across the directions U, and the size of the curvature
function _lowest_curvature(ls::DenseSolve, m, z, ρ, ps, st, U)
    J = prior_jacobian(m, z, ps, st; coords = .!isinf.(ρ)) .+ Diagonal(ρ[.!isinf.(ρ)] .^ 2)
    S = (J .+ J') ./ 2
    return (LinearAlgebra.eigmin(Symmetric(_lift(S, U))), LinearAlgebra.opnorm(S, 1))
end
function _lowest_curvature(ls::KrylovSolve, m, z, ρ, ps, st, U)
    op = _free_operators(m, z, ρ, ps, st)
    σ = _probe_size(op.S, op.n, op.T)
    return (_lambda_min(_lift(op.S, σ, U), op.n, ls, op.T), σ)
end

# The unit vector of the smallest curvature across U. The tangents are lifted above every curvature, so that they are not chosen when all are equal.
function _flat_direction(ls::DenseSolve, m, z, ρ, ps, st, U)
    J = prior_jacobian(m, z, ps, st; coords = .!isinf.(ρ)) .+ Diagonal(ρ[.!isinf.(ρ)] .^ 2)
    S = (J .+ J') ./ 2
    return LinearAlgebra.eigen(Symmetric(S .+ 4 * _lift_size(LinearAlgebra.opnorm(S, 1)) .* (U * U')), 1:1).vectors[:, 1]
end
# matrix-free: three steps of inverse iteration from a random start
function _flat_direction(ls::KrylovSolve, m, z, ρ, ps, st, U)
    op = _free_operators(m, z, ρ, ps, st)
    S = _lift(op.S, 4 * _probe_size(op.S, op.n, op.T), U)
    v = randn(Random.Xoshiro(2), op.T, op.n)
    for _ in 1:3
        v, _ = _cg(S, v ./ norm(v); rtol = 1e-3, maxiters = ls.maxiters)
        v = v .- U * (U' * v)
    end
    return v ./ norm(v)
end

function _across_orbit(ls, m, sol, z₀, ρ, ps, st, generators)
    U = orbit_tangents(m, sol.z, z₀, ρ, ps, st, generators)
    return ImplicitSolution(sol.z, sol.residual, sol.iters, sol.converged, _stable_across(ls, m, sol.z, ρ, ps, st, U))
end

# The adjoint across the orbit: J' λ = b with λ ⟂ U. It exists only for a cotangent b ⟂ U, that is for a
# readout that does not change along the orbit. J need not be symmetric: JU = 0 gives U'λ = 0, so λ is the
# adjoint of the problem on the slice, and the derivative is right wherever the inputs move roots to roots.
# The flag `sol.stable` (across the orbit) and the request `allow_unstable` go on to `_adjoint_solve`, which
# refuses a singular lifted J_FF first and an unstable orbit after it (L35).
function _adjoint_across(ls, m, sol, z₀, ρ, b, ps, st, generators; allow_unstable::Bool = false)
    z = sol.z
    U = orbit_tangents(m, z, z₀, ρ, ps, st, generators)
    tol = _orbit_tol(m, z, ps)
    norm(U' * b) <= tol * norm(b) || throw(ArgumentError(
        "implicit_pullback: the readout changes along the orbit of answers, so its derivative depends on which " *
        "of them is chosen. Pass the cotangent of a readout that is invariant under the generators"))
    λ = _adjoint_solve(ls, m, z, ρ, b, ps, st, U; stable = sol.stable, allow_unstable)
    return λ .- U * (U' * λ)
end

# --- an orbit as one answer (F48) ---

# The orbit of z under the group of the generators, on the free coordinates: `nothing` if z is fixed, a `_Torus` (a closed curve
# if it has one direction), a `_Sphere`, or a `_Body`, which every rotation of space moves.
function _orbit_of(z, free, generators, tol)
    x = z[free]
    all_ = [Matrix{eltype(x)}(A[free, free] ./ norm(A)) for A in generators if !iszero(A)]     # a symmetry has no scale of its own
    moving = [A for A in all_ if _moves(norm(A * x), _moved_size(A, x), tol)]
    isempty(moving) && return nothing
    length(moving) == 1 && length(all_) == 1 && return _torus(moving, x, tol)
    lifts, small = _algebra_on_orbit(all_, x, tol)
    length(lifts) == 1 && return _torus([argmax(A -> norm(A * x), moving)], x, tol)
    all(norm(A * B .- B * A) <= sqrt(tol) for A in small, B in small) && return _torus(lifts, x, tol)
    length(lifts) == 3 || throw(ArgumentError(
        "the generators move this answer over a surface that is neither a torus nor a sphere; an orbit counts as one answer only if it is a closed " *
        "curve, a torus of rotations that commute, or an orbit of the rotations of space"))
    return _sphere(lifts, small, x, tol)
end

# A basis of the span of the generators as they act on the orbit of z: on the smallest subspace that contains the moving part of z and that they
# keep. Two generators that agree there count once. Returns the basis as combinations of the generators, and on that subspace.
function _algebra_on_orbit(As::Vector{Matrix{T}}, z::Vector{T}, tol) where {T}
    Q = _kept_subspace(As, _parts(As, _moving_part(As, z), tol), tol)      # what no generator moves says nothing about them
    acts = [Q' * A * Q for A in As]
    F = LinearAlgebra.svd(_columns(map(vec, acts)))
    r = count(>(tol * F.S[1]), F.S)
    combine(Ms, i) = sum(Ms[j] .* (F.V[j, i] / F.S[i]) for j in eachindex(Ms))
    return ([combine(As, i) for i in 1:r], [combine(acts, i) for i in 1:r])
end
# The parts of z on subspaces that are orthogonal and that every generator keeps, each of length 1. From z alone the subspace would lose a small circle
# beside a large one. Generators that commute have such subspaces by their frequencies, others at least where they move no coordinate in common.
function _parts(As::Vector{Matrix{T}}, z::Vector{T}, tol) where {T}
    parts = _parts_by_frequency(As, z, tol)
    if isempty(parts)
        parts = map(g -> z .* reduce((a, b) -> a .| b, map(_support, g)), _independent_groups([_without_rounding(A, one(T)) for A in As]))
    end
    large = [v ./ norm(v) for v in parts if _moves(norm(v), norm(z), tol)]
    return isempty(large) ? [z ./ norm(z)] : large
end
function _parts_by_frequency(As::Vector{Matrix{T}}, z::Vector{T}, tol) where {T}
    V, H = _common_frequencies(As)
    all(h -> norm(h .- Diagonal(h)) <= sqrt(tol), H) || return Vector{T}[]
    N = T[real(H[j][k, k]) for j in eachindex(H), k in axes(V, 2)]
    left, parts = collect(axes(V, 2)), Vector{T}[]
    while !isempty(left)
        n = N[:, left[1]]
        same = filter(k -> min(norm(N[:, k] .- n), norm(N[:, k] .+ n)) <= min(sqrt(tol), T(1e-3)), left)
        push!(parts, real.(V[:, same] * (V[:, same]' * z)))
        setdiff!(left, same)
    end
    return parts
end
# The eigenvectors V that generators of size 1 have in common, if they commute, and V'(iA)V for each, which is then diagonal
function _common_frequencies(units::Vector{Matrix{T}}) where {T}
    mix = sum(T(cos(j - 1)) .* units[j] for j in eachindex(units))        # a generic combination has the common eigenvectors, if there are any
    V = Matrix(LinearAlgebra.eigen(LinearAlgebra.Hermitian(im .* mix)).vectors)
    return (V, [V' * (im .* A) * V for A in units])
end
function _kept_subspace(As::Vector{Matrix{T}}, basis::Vector{Vector{T}}, tol) where {T}
    k = 1
    while k <= length(basis)
        for A in As
            v = A * basis[k]
            for _ in 1:2, q in basis
                v .-= dot(q, v) .* q
            end
            length(basis) < length(v) && norm(v) > tol * norm(A) && push!(basis, v ./ norm(v))
        end
        k += 1
    end
    return _columns(basis)
end
_columns(vs::Vector{Vector{T}}) where {T} = T[v[i] for i in eachindex(first(vs)), v in vs]

# The torus {g(s) z}, g(s) = V exp(-i Σⱼ sⱼ Nⱼ) V' with every sⱼ in [0, 2π): rotations A[j] that commute, chosen so that every point is met once.
# A row of N holds the frequencies of A[j] on the columns of V; those that occur in z are integers up to `top[j]`. One direction gives a closed curve.
struct _Torus{T<:Real}
    A::Vector{Matrix{T}}
    V::Matrix{Complex{T}}
    N::Matrix{T}
    top::Vector{Int}
end
function _torus(As::Vector{Matrix{T}}, z::Vector{T}, tol) where {T}
    r = length(As)
    units = [A ./ LinearAlgebra.opnorm(A) for A in As]
    V, H = _common_frequencies(units)
    all(h -> norm(h .- Diagonal(h)) <= sqrt(tol), H) || throw(ArgumentError(
        "the generators commute on this answer but not on all free coordinates, so its orbit does not count as one answer"))
    N = T[real(H[j][k, k]) for j in 1:r, k in axes(V, 2)]
    c = abs.(V' * z)
    beside(k) = norm(z[abs.(V[:, k]) .> tol])                  # the size of z where this eigenvector lives
    present = [k for k in eachindex(c) if _moves(c[k], beside(k), tol) && norm(N[:, k]) > tol]
    # frequencies come from the generators alone, to a few eps. Ratios with denominators up to 16 are told apart only below 1/16²,
    # which sqrt(tol) exceeds in Float32
    B = _frequency_lattice(N[:, present], min(sqrt(tol), T(1e-3)))
    C = inv(B)
    M = C * N
    top = [round(Int, maximum(abs, M[j, present])) for j in 1:r]
    turned = [sum(C[i, j] .* units[j] for j in 1:r) for i in 1:r]
    return _Torus(turned, V, M, top)
end

# A basis (the columns) of the lattice that the columns of N span: independent columns first, then the others as fractions of them,
# and the integers over the common denominator by Euclid's algorithm. A common denominator or a frequency above 16 counts as an orbit that does not close.
function _frequency_lattice(N::Matrix{T}, tol) where {T}
    r = size(N, 1)
    F = LinearAlgebra.qr(N, LinearAlgebra.ColumnNorm())
    W = N[:, F.p[1:r]]
    fractions = W \ N
    q = findfirst(q -> all(x -> abs(q * x - round(q * x)) <= q * tol, fractions), 1:16)
    open_ = "the orbit of this answer does not close, or only after more than 16 turns"
    q === nothing && throw(ArgumentError(open_))
    I_ = round.(Int, q .* fractions)
    for row in 1:r
        _clear_row!(I_, row)
    end
    B = _short_basis(W * I_[:, 1:r] ./ q)
    maximum(abs, B \ N) < 16.5 || throw(ArgumentError(open_))
    return B
end
# column steps that keep the lattice, until row k is zero to the right of the diagonal
function _clear_row!(M::Matrix{Int}, k)
    while true
        rest = [l for l in k:size(M, 2) if M[k, l] != 0]
        l = rest[argmin([abs(M[k, i]) for i in rest])]
        M[:, [k, l]] = M[:, [l, k]]
        length(rest) == 1 && return M
        for i in (k + 1):size(M, 2)
            M[:, i] .-= round(Int, M[k, i] / M[k, k]) .* M[:, k]
        end
    end
end
# shorter vectors of the same lattice, by subtracting them from each other: fewer Gaussians along the orbit
function _short_basis(B::Matrix{T}) where {T}
    for _ in 1:100
        changed = false
        for i in axes(B, 2), j in axes(B, 2)
            i == j && continue
            k = round(dot(B[:, i], B[:, j]) / dot(B[:, j], B[:, j]))
            k == 0 && continue
            shorter = B[:, i] .- k .* B[:, j]
            norm(shorter) < (1 - T(1e-3)) * norm(B[:, i]) || continue
            B[:, i] .= shorter
            changed = true
        end
        changed || break
    end
    return B
end

# the points of a grid with n[j] steps in direction j, as columns
function _torus_grid(::Type{T}, n::Vector{Int}) where {T}
    S = zeros(T, length(n), prod(n))
    for k in axes(S, 2)
        rest = k - 1
        for j in eachindex(n)
            rest, digit = divrem(rest, n[j])
            S[j, k] = 2 * T(π) * digit / n[j]
        end
    end
    return S
end

# the distance of y from the orbit of z
function _orbit_distance(C::_Torus{T}, z, y) where {T}
    c = conj.(C.V' * y) .* (C.V' * z)
    f(s) = real(sum(c .* cis.(.-(C.N' * s))))
    r = length(C.top)
    grid = _torus_grid(T, (r == 1 ? 32 : 12) .* max.(C.top, 1))
    best = argmax([f(s) for s in eachcol(grid)])
    s = grid[:, best]
    for _ in 1:8                                               # Newton's method from the best of the grid
        e = c .* cis.(.-(C.N' * s))
        E = LinearAlgebra.eigen(Symmetric(C.N * (real.(e) .* C.N')))
        small = sqrt(eps(T)) * max(E.values[end], eps(T))
        g = E.vectors' * (C.N * imag.(e))
        s = s .+ E.vectors * map((a, λ) -> λ > small ? a / λ : zero(T), g, E.values)
    end
    return sqrt(max(sum(abs2, z) + sum(abs2, y) - 2 * max(f(s), f(grid[:, best])), 0))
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
function _sphere(lifts::Vector{Matrix{T}}, small::Vector{Matrix{T}}, x::Vector{T}, tol) where {T}
    bracket(A, B) = A * B .- B * A
    c = dot(bracket(small[1], small[2]), small[3])
    closed = all(((1, 2, 3), (2, 3, 1), (3, 1, 2))) do (i, j, k)
        norm(bracket(small[i], small[j]) .- c .* small[k]) <= sqrt(tol)
    end
    (closed && abs(c) > sqrt(tol)) || throw(ArgumentError("the generators that move this answer do not form the rotations of space"))
    L = [M ./ c for M in lifts]
    F = LinearAlgebra.svd(_columns([M * x for M in L]))
    z = _moving_part(L, x)                                     # lengths are compared with the size of what the rotations move
    near = min(sqrt(tol), T(1e-3))                             # what is only near is refused in `_orbit_measure`, which knows the width
    F.S[3] <= near * F.S[1] || return _body(L)
    # turn the axes so that the third one keeps z
    R = Matrix(F.V)
    LinearAlgebra.det(R) < 0 && (R[:, 1] .*= -1)
    turned = ntuple(k -> L[1] .* R[1, k] .+ L[2] .* R[2, k] .+ L[3] .* R[3, k], 3)
    E1, E3 = LinearAlgebra.eigen(LinearAlgebra.Hermitian(im .* turned[1])), LinearAlgebra.eigen(LinearAlgebra.Hermitian(im .* turned[3]))
    V1, V3 = Matrix(E1.vectors), Matrix(E3.vectors)
    opposite = _turn(V1, E1.values, T(π)) * z
    return _Sphere(turned, V1, E1.values, V3, E3.values, norm(turned[1] * z), norm(opposite .- z) <= near * norm(z),
                   ceil(Int, maximum(abs, E3.values) - sqrt(tol)))
end
_turn(V, ω, t) = real.((V .* transpose(cis.(-t .* ω))) * V')

# An orbit {g z} of three dimensions: the pose of a body that no rotation about an axis keeps. L as for `_Sphere`. With `spin`, a full turn is -1 (a
# quaternion turns so), and the angles go twice as far. `top` is the largest frequency of a generator, rounded up.
struct _Body{T<:Real}
    L::NTuple{3,Matrix{T}}
    V1::Matrix{Complex{T}}
    ω1::Vector{T}
    V3::Matrix{Complex{T}}
    ω3::Vector{T}
    spin::Bool
    top::Int
end
function _body(L::Vector{Matrix{T}}) where {T}
    E1, E3 = LinearAlgebra.eigen(LinearAlgebra.Hermitian(im .* L[1])), LinearAlgebra.eigen(LinearAlgebra.Hermitian(im .* L[3]))
    ω = E3.values
    spin = any(w -> abs(w - round(w)) > T(0.25), ω)
    return _Body((L[1], L[2], L[3]), Matrix(E1.vectors), E1.values, Matrix(E3.vectors), ω, spin, ceil(Int, maximum(abs, ω) - T(0.1)))
end
# all rotations as products of turns by α, β, γ about the third, first and third axis: the angles, n steps in β
function _euler_angles(B::_Body{T}, n) where {T}
    turns = B.spin ? 4n : 2n
    return [(T(π) * i / n, T(π) * (j + T(0.5)) / n, T(π) * k / n) for i in 0:(2n - 1), j in 0:(n - 1), k in 0:(turns - 1)]
end
# Is the image of z with the displacement Δ, across the orbit, the same point? J is the curvature. Far below one width the two sheets of the orbit are one,
# and several widths apart they are two. In between they overlap, and neither count gives the mass.
function _same_point(J, Δ::Vector{T}, z) where {T}
    d = norm(Δ)
    d <= 100 * eps(T) * norm(z) && return true
    d > T(0.75) * norm(z) && return false
    s = sqrt(max(dot(Δ, J, Δ), zero(T)))
    s < T(0.2) && return true
    s > 4 || throw(ArgumentError(
        "a rotation almost keeps this answer: its image is only $(round(s; sigdigits = 2)) widths away, so the orbit overlaps itself and its weight is " *
        "unknown; if the symmetry is exact, use a smaller `tol`"))
    return false
end
# The number of rotations that keep z: of all g near which |gz - z| is small, Newton's method finds the nearest images.
function _symmetry_order(B::_Body{T}, z, J) where {T}
    half(q, i, a) = _times(q, ntuple(j -> j == 1 ? cos(a / 2) : j == i + 1 ? sin(a / 2) : zero(T), 4))
    one_ = (one(T), zero(T), zero(T), zero(T))
    found, order = [one_], 1
    z = _moving_part(B, z)                                     # lengths are compared with the size of what the rotations move
    n = 4 * B.top + 4
    angles = _euler_angles(B, n)
    first_ = [_turn(B.V3, B.ω3, T(π) * k / n) * z for k in 0:((B.spin ? 4n : 2n) - 1)]
    for j in axes(angles, 2)
        R = _turn(B.V1, B.ω1, angles[1, j, 1][2])
        for k in axes(angles, 3), i in axes(angles, 1)
            α, β, γ = angles[i, j, k]
            w = R * first_[k]
            x = _turned(B, α, w)
            norm(x .- z) <= T(0.75) * norm(z) || continue
            q = _refine(B, half(half(half(one_, 3, α), 1, β), 3, γ), x, z)
            any(p -> _same_rotation(p, q, B.spin), found) && continue
            back = _rotation(B, (q[1], -q[2], -q[3], -q[4])) * z       # z - g⁻¹z is orthogonal to the orbit at z if gz is a nearest point
            _is_nearest(B, z, back) || continue
            push!(found, q)
            order += _same_point(J, z .- back, z)
        end
    end
    return order
end
_moving_part(C::Union{_Sphere,_Body}, z) = _moving_part(C.L, z)
_moving_part(Ls, z) = (L = reduce(vcat, Ls); LinearAlgebra.pinv(L; rtol = sqrt(eps(eltype(L)))) * (L * z))
_turned(B, α, w) = real.(B.V3 * (cis.(-α .* B.ω3) .* (B.V3' * w)))
_times((a, b, c, d), (e, f, g, h)) = (a * e - b * f - c * g - d * h, a * f + b * e + c * h - d * g, a * g - b * h + c * e + d * f, a * h + b * g - c * f + d * e)
function _same_rotation(p, q, spin)
    c = p[1] * q[1] + p[2] * q[2] + p[3] * q[3] + p[4] * q[4]
    return (spin ? c : abs(c)) > oftype(c, 0.999)
end
_quaternion(τ::Vector{T}) where {T} = (a = norm(τ); f = a > 0 ? sin(a / 2) / a : T(0.5); (cos(a / 2), f * τ[1], f * τ[2], f * τ[3]))
function _rotation(B::_Body{T}, q) where {T}
    s = sqrt(q[2]^2 + q[3]^2 + q[4]^2)
    f = s > 0 ? 2 * atan(s, q[1]) / s : zero(T)
    return exp(f * q[2] .* B.L[1] .+ f * q[3] .* B.L[2] .+ f * q[4] .* B.L[3])
end
function _refine(B::_Body, q, x, z)
    for _ in 1:8
        τ = _climb_angle(B, x, z)
        q = _times(_quaternion(τ), q)
        x = _rotation(B, _quaternion(τ)) * x
    end
    return q
end
_is_nearest(B, z, y) = all(M -> abs(dot(M * z, y)) <= oftype(norm(z), 1e-3) * norm(M * z) * norm(z), B.L)
# the distance of y from the orbit of z
function _orbit_distance(B::_Body{T}, z, y) where {T}
    n = 4 * B.top + 4
    best, x = T(-Inf), z
    left = [_turned(B, -T(π) * i / n, y) for i in 0:(2n - 1)]
    right = [_turned(B, T(π) * k / n, z) for k in 0:((B.spin ? 4n : 2n) - 1)]
    for j in 0:(n - 1)
        R = _turn(B.V1, B.ω1, T(π) * (j + T(0.5)) / n)
        for w in right
            v = R * w
            for i in eachindex(left)
                d = dot(left[i], v)
                d > best && ((best, x) = (d, _turned(B, T(π) * (i - 1) / n, v)))
            end
        end
    end
    for _ in 1:8
        x = _climb(B, x, y)
    end
    return min(norm(y .- x), sqrt(max(sum(abs2, z) + sum(abs2, y) - 2best, 0)))
end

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
function _climb(S, x, y)
    τ = _climb_angle(S, x, y)
    return exp(τ[1] .* S.L[1] .+ τ[2] .* S.L[2] .+ τ[3] .* S.L[3]) * x
end
function _climb_angle(S, x::Vector{T}, y) where {T}
    D = _columns([M * x for M in S.L])
    N = _columns([M' * y for M in S.L])
    H = -(N' * D)                                              # -yᵀLᵢLⱼx
    E = LinearAlgebra.eigen(Symmetric((H .+ H') ./ 2))
    g = E.vectors' * (D' * (y .- x))                           # D'x = 0; without it the step loses digits
    small = 100 * eps(T) * max(E.values[3], eps(T))
    return E.vectors * map((a, λ) -> λ > small ? a / λ : zero(T), g, E.values)
end

function _on_known_orbit(roots, z, free, generators, unique_tol, tol)
    C = _orbit_of(z, free, generators, tol)
    C === nothing && return false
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
        tol = _orbit_tol(m, r.z, ps)
        Σ, logmass = _orbit_mass((J .+ J') ./ 2, A, r.z[free])
        T = promote_type(eltype(Σ), eltype(r.z))               # the evidence can have another type than the answer
        _check_decompositions(T)
        comps, shares = _marginal_gaussians([Matrix{T}(G[free, free]) for G in generators], Vector{T}(r.z[free]), Matrix{T}(Σ), pos, T(tol))
        E = _has_energy(m) ? _query_energy(m, r.z, z₀, ρ, ps, st) : zero(logmass)
        # without an energy every answer has the same weight, an orbit too
        return (comps, (_has_energy(m) ? logmass - E : zero(logmass)) .+ shares)
    end
    return (reduce(vcat, map(first, parts)), reduce(vcat, map(last, parts)))
end

# The covariance across the orbit of z, 0 along it, and the log of the orbit's mass relative to e^{-E}, with the factor (2π)^{n/2} left out as for a
# single answer.
function _orbit_mass(J, C, z::Vector{T}) where {T}
    D, logvolume = _orbit_measure(C, z, J)
    F = LinearAlgebra.svd(D)
    U, r = F.U, size(D, 2)
    σ = _lift_size(LinearAlgebra.opnorm(J, 1))
    H = LinearAlgebra.cholesky(Symmetric(J .+ σ .* (U * U')))
    Σ = inv(H) .- (U * U') ./ σ
    return (Matrix(Symmetric(Σ)), logvolume + sum(log, F.S) - (LinearAlgebra.logdet(H) - r * log(σ) + r * log(2 * T(π))) / 2)
end
# tangents at z, and the log volume of the parameters they belong to; J is the curvature
_orbit_measure(C::_Torus{T}, z, J) where {T} = (_columns([A * z for A in C.A]), length(C.A) * log(2 * T(π)))
function _orbit_measure(S::_Sphere{T}, z, J) where {T}
    z = _moving_part(S, z)
    _same_point(J, _ring(S.V3, S.ω3, z), z) || throw(ArgumentError(_ALMOST_A_ROD))
    opposite = _turn(S.V1, S.ω1, T(π)) * z
    _same_point(J, opposite .- z, z) == S.half || throw(ArgumentError(
        "the image of this answer under a half turn is near, but not equal, for the width across the orbit; if the symmetry is exact, use a smaller `tol`"))
    return (_columns([S.L[1] * z, S.L[2] * z]), log(4 * T(π) / (S.half ? 2 : 1)))
end
function _orbit_measure(B::_Body{T}, z, J) where {T}
    z = _moving_part(B, z)
    D = _columns([A * z for A in B.L])
    v = LinearAlgebra.svd(D).V[:, 3]
    E = LinearAlgebra.eigen(LinearAlgebra.Hermitian(im .* (v[1] .* B.L[1] .+ v[2] .* B.L[2] .+ v[3] .* B.L[3])))
    _same_point(J, _ring(Matrix(E.vectors), E.values, z), z) && throw(ArgumentError(_ALMOST_A_ROD))
    return (D, log(8 * T(π)^2 * (B.spin ? 2 : 1) / _symmetry_order(B, z, J)))
end
const _ALMOST_A_ROD = "the rotations about one axis move this answer by less than the width across the orbit, but they do move it, so its weight is unknown; if the symmetry is exact, use a smaller `tol`"
# the largest displacement of z by the turns about one axis
function _ring(V, ω::Vector{T}, z) where {T}
    moves = [_turn(V, ω, T(π) * k / 6) * z .- z for k in 1:6]
    return moves[argmax(map(norm, moves))]
end

# The Gaussians along the orbit on the coordinates `pos` only. What the generators do to these coordinates happens in the smallest subspace that contains them
# and that the generators keep. There the orbit can be smaller: that of one point of a body is a sphere. The rotations that keep the answer there still
# turn the covariance, so it is averaged over them. Mean and covariance of the mixture stay exactly those of the whole orbit.
function _marginal_gaussians(As::Vector{Matrix{T}}, z::Vector{T}, Σ::Matrix{T}, pos, tol) where {T}
    Q = _kept_subspace(As, [T[i == p for i in eachindex(z)] for p in pos], tol)
    x, S = Q' * z, Q' * Σ * Q
    acts = [Q' * A * Q for A in As]
    C = _orbit_of(x, trues(length(x)), acts, tol)
    K = _average_over_kept(acts, x, S, tol)
    C === nothing && return ([LenticulumCore.Gaussian(Q[pos, :] * x, Matrix(Symmetric(Q[pos, :] * K * Q[pos, :]')))], [zero(T)])
    return _gaussians_along(C, x, K, Q[pos, :])
end
# The average of gSg' over the rotations that keep x: over one generator after the other, until nothing changes. How fast that converges depends on the angles between
# the generators, so they are made orthonormal first: of nearly parallel ones 200 rounds are not enough, and the result was that of an unfinished average (LP-134, 3).
function _average_over_kept(As::Vector{Matrix{T}}, x, S, tol; rounds = 200) where {T}
    As = _orthonormal(As)
    isempty(As) && return Matrix(S)
    N = LinearAlgebra.svd(_columns([A * x for A in As]); full = true)
    size_ = maximum(norm, As)
    values = [N.S; zeros(T, length(As) - length(N.S))]
    keep = [k for k in eachindex(As) if !_moves(values[k], norm(_moving_part(As, x)), tol)]
    turns = [LinearAlgebra.eigen(LinearAlgebra.Hermitian(im .* sum(N.V[j, k] .* As[j] for j in eachindex(As)))) for k in keep]
    M = Matrix(S)
    change = zero(T)
    for _ in 1:rounds
        M₀ = M
        for E in turns
            same = [abs(a - b) <= sqrt(tol) * size_ for a in E.values, b in E.values]
            M = real.(E.vectors * ((E.vectors' * M * E.vectors) .* same) * E.vectors')
        end
        length(turns) <= 1 && return M
        change = norm(M .- M₀)
        change <= 10 * eps(T) * norm(M) && return M
    end
    # the rounding of a round grows with the size of the matrices
    change <= 100 * size(M, 1) * eps(T) * norm(M) || throw(ArgumentError(
        "the average of the covariance over the rotations that keep this answer has not converged, so the width of the answer is unknown; give fewer generators, or coordinates on which they act apart"))
    return M
end
# An orthonormal basis of the span of the generators. Of nearly parallel ones a difference below sqrt(eps) is rounding, as in `_separated`.
function _orthonormal(As::Vector{Matrix{T}}) where {T}
    units = [A ./ norm(A) for A in As if !iszero(A)]
    isempty(units) && return units
    F = LinearAlgebra.svd(_columns(map(vec, units)))
    return [sum(units[j] .* (F.V[j, k] / F.S[k]) for j in eachindex(units)) for k in eachindex(F.S) if F.S[k] > sqrt(eps(T)) * F.S[1]]
end
_orbit_components(J, C, z, pos) = ((Σ, logmass) = _orbit_mass(J, C, z); (comps, logw) = _gaussians_along(C, z, Σ, Matrix{eltype(z)}(I, length(z), length(z))[pos, :]); (comps, logmass, logw))
_orbit_tol(z) = 10 * sqrt(eps(eltype(z)))

# the smallest width across the orbit
function _smallest_width(D::Matrix{T}, Σ) where {T}
    size(D, 1) == size(D, 2) && return one(T)
    N = LinearAlgebra.svd(D; full = true).U[:, (size(D, 2) + 1):end]
    return sqrt(max(LinearAlgebra.eigmin(Symmetric(N' * Σ * N)), eps(T)))
end

# A torus or closed curve as Gaussians at equal distances on the coordinates P x, and their log weights (sum 1).
# Each Gaussian has the mean and covariance of an arc (a patch), on which each sⱼ is normal with deviation δⱼ. The average over all of
# them is then the average over the orbit, so the mixture has the orbit's mean and covariance exactly.
function _gaussians_along(C::_Torus{T}, z, Σ, P) where {T}
    r = length(C.A)
    # The arcs overlap with deviation 0.6 of their distance, which leaves a ripple of 0.2 % in each direction. A patch is at most
    # Σⱼ δⱼ²|Aⱼ²z|/2 high; this stays below a tenth of the smallest width across.
    width = _smallest_width(_columns([A * z for A in C.A]), Σ)
    n = [max(8, _degree(C.N, j) + 1, ceil(Int, T(0.6) * 2 * T(π) * sqrt(5 * r * norm(A * (A * z)) / width))) for (j, A) in enumerate(C.A)]
    δN = (T(0.6) * 2 * T(π)) .* C.N ./ n
    ẑ = C.V' * z
    blur = [exp(-sum(abs2, δN[:, k] .- δN[:, l]) / 2) for k in axes(δN, 2), l in axes(δN, 2)]
    mean = [exp(-sum(abs2, δN[:, k]) / 2) for k in axes(δN, 2)] .* ẑ
    K = (ẑ .* ẑ' .+ C.V' * Σ * C.V) .* blur .- mean .* mean'
    grid = _torus_grid(T, n)
    comps = [_on_torus(C, mean, K, grid[:, k], P) for k in axes(grid, 2)]
    return (comps, fill(-log(T(length(comps))), length(comps)))
end
# The highest frequency in the second moments, also of coordinates that vanish at z: with more steps than that their averages are exact.
_degree(N, j) = ceil(Int, 2 * maximum(abs, view(N, j, :)) - 1e-3)
function _on_torus(C::_Torus, mean, K, s, P)
    W = (P * C.V) .* transpose(cis.(.-(C.N' * s)))
    return LenticulumCore.Gaussian(real.(W * mean), Matrix(Symmetric(real.(W * K * W'))))
end

# The same for a sphere. The Gaussians lie on circles of latitude: Gauss' nodes in cos θ, and equal steps in φ, fewer near the poles. With
# their weights every polynomial up to the degree of the second moments has its exact average, so mean and covariance are again exact.
# A patch is the average over small rotations about the axes perpendicular to L₃, whose angle has the deviation δ in each of two directions.
function _gaussians_along(S::_Sphere{T}, z, Σ, P) where {T}
    width = _smallest_width(_columns([S.L[1] * z, S.L[2] * z]), Σ)
    δ = min(sqrt(T(0.2) * width / norm(S.L[1] * (S.L[1] * z))), T(0.5))      # as for a curve
    gap = δ / T(0.6)
    M, mean = _patch(S, z, z * z' .+ Σ, δ)
    K = M .- mean .* mean'
    m = max(S.top + 1, ceil(Int, T(π) / gap), 4)
    nθ = m + (S.half && isodd(m))
    c, wc = _legendre(T, nθ)
    lowest = S.half ? nθ ÷ 2 + 1 : 1
    turns = [(q, max(2 * S.top + 1, ceil(Int, 2 * T(π) * sqrt(max(1 - c[q]^2, 0)) / gap))) for q in lowest:nθ]
    comps = [_turned_gaussian(_turn(S.V3, S.ω3, 2 * T(π) * (k + T(q % 2) / 2) / nφ) * _turn(S.V1, S.ω1, _latitude(c[q])), mean, K, P)
             for (q, nφ) in turns for k in 1:nφ]
    logw = [log(wc[q] * (S.half ? 2 : 1) / nφ) for (q, nφ) in turns for _ in 1:nφ]
    return (comps, logw)
end
_turned_gaussian(G, μ, K, P) = (W = P * G; LenticulumCore.Gaussian(W * μ, Matrix(Symmetric(W * K * W'))))
_legendre(::Type{T}, n) where {T} = _gauss(T, zeros(T, n), [k / sqrt(4 * T(k)^2 - 1) for k in 1:(n - 1)])
_latitude(c) = acos(clamp(c, -one(c), one(c)))

# The same for a body: a product rule in the angles of `_euler_angles`, with Gauss' nodes in cos β. A patch is the average over small rotations about all axes.
function _gaussians_along(B::_Body{T}, z, Σ, P) where {T}
    width = _smallest_width(_columns([A * z for A in B.L]), Σ)
    δ = min(sqrt(T(0.2) * width * 2 / (3 * maximum(A -> norm(A * (A * z)), B.L))), T(0.5))
    gap = δ / T(0.6)
    x, w = _gauss(T, zeros(T, 4), [sqrt(T(k)) for k in 1:3])                   # Gauss and Hermite, for a normal variable
    small = [(w[i] * w[j] * w[k], exp(δ .* (x[i] .* B.L[1] .+ x[j] .* B.L[2] .+ x[k] .* B.L[3]))) for i in 1:4 for j in 1:4 for k in 1:4]
    mean = sum(a .* (G * z) for (a, G) in small)
    K = sum(a .* (G * (z * z' .+ Σ) * G') for (a, G) in small) .- mean .* mean'
    nβ, nα = max(B.top + 1, ceil(Int, T(π) / gap), 4), max(2 * B.top + 1, ceil(Int, 2 * T(π) / gap))
    nγ = B.spin ? 2nα : nα
    c, wc = _legendre(T, nβ)
    R1 = [_turn(B.V1, B.ω1, _latitude(a)) for a in c]
    α, γ = [_turn(B.V3, B.ω3, 2 * T(π) * k / nα) for k in 1:nα], [_turn(B.V3, B.ω3, 2 * T(π) * k / nα) for k in 1:nγ]
    comps = [_turned_gaussian(a * R1[q] * g, mean, K, P) for q in 1:nβ for a in α for g in γ]
    return (comps, [log(wc[q] / (nα * nγ)) for q in 1:nβ for _ in 1:(nα * nγ)])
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
