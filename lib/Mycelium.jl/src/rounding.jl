# ---------------------------------------------------------------------------
# How far rounding can have moved the Gaussian beliefs of one tree sweep (LP-130): an estimate read
# off the stored messages, which decides whether the report may call the marginals exact.
# See `rounding.md`.
# ---------------------------------------------------------------------------

# Above this estimate a tree sweep is not reported as exact: a mean moved by this many of its own
# standard deviations, or a covariance by this fraction.
const _ROUNDING_TOL = 1e-2

# Set while a one-sweep schedule runs: a sweep that sees its own digits go (the parallel chain) says so here.
const _SWEEP_LOST = Base.ScopedValues.ScopedValue{Union{Nothing,Threads.Atomic{Bool}}}(nothing)

# Why rounding forbids calling the sweep exact, or `nothing`. It also warns, once per graph, when digits are estimated to be
# lost; not when a message is of a kind the estimate does not read, which only leaves exactness unknown. `owner` is what
# the one warning belongs to: incremental inference gives itself, since each of its edits makes a new graph.
function _rounding_reason(s::MessageStore, g::FactorGraph, lost::Bool, chain = BitSet(); owner = g)
    mean, cov, v, unread = _rounding(s, g, chain)
    if mean <= _ROUNDING_TOL && cov <= _ROUNDING_TOL
        lost && return "the parallel chain lost digits to rounding"               # it has given its own warning
        unread == 0 && return nothing
        return "the rounding of the messages to variable :$(g.variables[unread].name) is not estimated"
    end
    why = "rounding may have moved the beliefs around variable :$(g.variables[v].name) (estimated error: \
         $(round(mean; sigdigits = 2)) standard deviations in a mean, $(round(cov; sigdigits = 2)) relative in a covariance)"
    @warn "$why. Very small noise beside large uncertainty or large values does this, and so do relations that are nearly \
        blind to the same direction; the marginals are not reported as exact. `kalman_smoother` or a wider number type \
        helps." _id = Symbol(:rounding_, objectid(owner)) maxlog = 1
    return why
end

# One Gaussian in canonical form, in `W`: information, precision, orthonormal bases of its flat and of its hard directions
# (`nothing`: none) with the point `x` the hard ones fix, whether it is an extended Gaussian, eps of its own number type, and
# its own estimates (computed with the split; of a plain Gaussian by `_rounding_own`, where asked for). `W` is Float64, or the type of a message that is wider.
struct _RoundingPart{W}
    η::Vector{W}
    Λ::Matrix{W}
    F::Union{Nothing,Matrix{W}}
    H::Union{Nothing,Matrix{W}}
    x::Vector{W}
    split::Bool
    ε::Float64
    own::NTuple{2,Float64}
end

# The parts of a message, one per component of a mixture. `nothing`: it says nothing about a Gaussian variable; `missing`:
# not read, so its rounding is unknown. Categorical messages are sums of products of nonnegative numbers, which lose nothing.
_rounding_parts(b, W) = missing
_rounding_parts(::Union{Nothing,LenticulumCore.TrivialBelief,LenticulumCore.CategoricalBelief}, W) = nothing
function _rounding_parts(b::LenticulumCore.DiracBelief, W)
    b.value isa Union{Real,AbstractArray{<:Real}} || return nothing                 # a label is not a number
    x = b.value isa Real ? [_primal(b.value)] : _primal_array(b.value)
    ε = _rounding_eps(eltype(x))
    x isa AbstractVector && ε !== nothing || return missing
    n = length(x)
    return [_RoundingPart{W}(zeros(W, n), zeros(W, n, n), nothing, Matrix{W}(LinearAlgebra.I, n, n), _vector(W, x), true, ε, (0.0, 0.0))]
end
function _rounding_parts(b::GaussianBelief, W)
    Λ, η = _primal_array(b.Λ), _primal_array(b.η)
    ε = _rounding_eps(eltype(Λ), eltype(η))
    ε === nothing && return missing
    all(iszero, Λ) && return nothing
    if b.improper
        # its flat directions are not stored; ForwardDiff messages come so
        e = try LenticulumCore.extended(GaussianBelief(η, Λ, true)) catch err; err isa ArgumentError || rethrow(); return missing end
        return _rounding_parts(e, W)
    end
    Λ, η = _matrix(W, Λ), _vector(W, η)
    return [_RoundingPart{W}(η, Λ, nothing, nothing, η, false, ε, (0.0, 0.0))]       # its own: `_rounding_own`
end
function _rounding_parts(b::LenticulumCore.ExtendedGaussian, W)
    Σ0, D0, μ0 = _primal_array(b.Σ), _primal_array(b.D), _primal_array(b.μ)
    ε = _rounding_eps(eltype(Σ0), eltype(μ0))
    ε === nothing && return missing
    Σ, D, μ = _matrix(W, Σ0), _matrix(W, D0), _vector(W, μ0)
    n, k = size(D)
    k == n && return nothing
    F = k == 0 ? nothing : D
    t = LinearAlgebra.tr(Σ)
    if t > 0
        r, H, lost = n - k, nothing, 0.0
        Λ, κ = _rounding_pinv(Σ, F, t, r)
        if !(n * ε <= _ROUNDING_TOL * κ)                  # perhaps a hard direction: as the belief's own type decides it
            H0 = LenticulumCore.hard_directions(LenticulumCore.ExtendedGaussian(Val(:normalised), μ0, Σ0, D0))
            if size(H0, 2) > 0
                H = _matrix(W, H0)
                r -= size(H, 2)
                # a hard direction has a variance of zero up to rounding; more of it is a small variance taken for none
                lost = maximum(j -> abs(LinearAlgebra.dot(view(H, :, j), Σ, view(H, :, j))), axes(H, 2)) > n * ε * t ? Inf : 0.0
                P = H * H'; Σ = Σ - P * Σ - Σ * P + P * Σ * P
                Λ, κ = _rounding_pinv(Σ, k == 0 ? H : hcat(H, D), t, r)
            end
        end
        κ > 0 || return [_RoundingPart{W}(μ, Λ, F, H, μ, true, ε, (Inf, Inf))]
        q = sqrt(maximum(i -> Λ[i, i], 1:n) * sum(abs2, μ))
        own = (Float64(n * ε * q / sqrt(κ)) + lost, Float64(n * ε / κ) + lost)
        return [_RoundingPart{W}(Λ * μ, Λ, F, H, μ, true, ε, own)]
    end
    H = F === nothing ? Matrix{W}(LinearAlgebra.I, n, n) : _matrix(W, LenticulumCore._complement(D))
    return [_RoundingPart{W}(zeros(W, n), zeros(W, n, n), F, H, μ, true, ε, (0.0, 0.0))]
end
function _rounding_parts(b::LenticulumCore.MixtureBelief, W)
    parts = _RoundingPart{W}[]
    for c in b.components
        p = _rounding_parts(c, W)
        p === missing && return missing
        # a component without information: flat in every direction
        p === nothing && return missing
        append!(parts, p)
    end
    return parts
end
# Σ⁺ and κ = 1 / (tr Σ · tr Σ⁺), for Σ of rank r with an orthonormal basis N of its null space (`nothing`: none):
# Σ⁺ = (Σ + sNNᵀ)⁻¹ − NNᵀ/s for any s > 0.
function _rounding_pinv(Σ, N, t, r)
    r == 1 && return Σ ./ t^2, one(t)                     # Σ = t uuᵀ
    s = t / r
    P = N === nothing ? nothing : N * N'
    C = _rounding_cholesky(P === nothing ? Σ : Σ .+ s .* P)
    LinearAlgebra.issuccess(C) || return Σ, zero(t)
    Λ = inv(C)
    P === nothing || (Λ = Λ .- P ./ s)
    return Λ, 1 / (t * LinearAlgebra.tr(Λ))
end
_rounding_cholesky(A::Matrix{Float64}) = LenticulumCore._small_cholesky_sym(A; check = false)
_rounding_cholesky(A) = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(A); check = false)
_primal_array(x) = _host_values(LenticulumCore.stop_gradient(x))
_rounding_eps(Ts...) = (T = promote_type(Ts...); T <: AbstractFloat ? Float64(eps(T)) : nothing)

# The estimates for the Gaussian with information η and precision Λ: the error of its mean, in its own
# standard deviations, and of its covariance, relative. κ is the fraction of a precision that is left
# once the other coordinates are eliminated, 1 / (Λᵢᵢ (Λ⁻¹)ᵢᵢ); read off the inverse, since the pivots of
# one elimination order can be far larger. A sum of precisions rounds each entry against its own
# diagonal. The mean x solves Λx = η with a residual of ε times the size of the terms of Λx: q = (Σᵢ Λᵢᵢ xᵢ²)^½
# measures them, in standard deviations, also where x is long in a direction of little precision and its
# Mahalanobis length is not.
function _rounding_of(η, Λ, ε)
    n = length(η)
    C = _rounding_cholesky(Λ)
    LinearAlgebra.issuccess(C) || return (Inf, Inf)
    S = inv(C)
    κ = 1 / maximum(i -> Λ[i, i] * S[i, i], 1:n)
    x = S * η
    return _rounding_pair(n * ε, sum(i -> Λ[i, i] * abs2(x[i]), 1:n), κ)
end
_rounding_own(p::_RoundingPart) = p.split ? p.own : _rounding_of(p.η, p.Λ, p.ε)
_rounding_pair(nε, q², κ) = (Float64(nε * sqrt(q² / κ)), Float64(nε / κ))

# The same after a product with an extended Gaussian: `hards` are the factors with hard directions, `flats` the bases of the
# flat directions of all factors (empty when one of them is flat nowhere). Such a
# product is split by eigenvalues, which rounds against the largest precision, and there κ is within a factor n of the
# smallest eigenvalue over the largest.
#
# A direction stays flat only if every factor is flat along it. The product decides that by the eigenvalues of Λ, where two
# null spaces at the angle θ leave a precision of θ² only; below θ ≈ √ε it takes them for one. So the angle itself is
# looked at here: of two factors, the stacked projectors have the singular value θ/√2. An angle above 16nε but lost in Λ is a
# lost direction; a smaller one is taken for the rounding of the bases themselves.
function _rounding_split(η::Vector{W}, Λ::Matrix{W}, hards, flats, ε) where {W}
    n = length(η); nε = n * ε
    x0, out, σ = zeros(W, n), nothing, 1.0                # out: directions that are not Gaussian in the product
    any(p -> size(p.H, 2) == n, hards) && return (0.0, 0.0)      # a point, and the product is that point
    if !isempty(hards)
        C, c = mapreduce(p -> Matrix(p.H'), vcat, hards), mapreduce(p -> p.H' * p.x, vcat, hards)
        E = LinearAlgebra.svd(C)
        r = count(>(16nε * E.S[1]), E.S)
        out = E.V[:, 1:r]; σ = Float64(E.S[r] / E.S[1])
        x0 = out * ((E.U[:, 1:r]' * c) ./ E.S[1:r])
    end
    if !isempty(flats) && !_clearly_regular(length(flats) * LinearAlgebra.I - sum(F -> F * F', flats), 1600nε)
        E = LinearAlgebra.svd(mapreduce(F -> LinearAlgebra.I - F * F', vcat, flats))
        small = count(<=(sqrt(16nε) * E.S[1]), E.S); flat = count(<=(16nε / sqrt(2)), E.S)
        small == flat || return (Inf, Inf)
        flat > 0 && (out = out === nothing ? E.V[:, end-flat+1:end] : hcat(out, E.V[:, end-flat+1:end]))
    end
    top = maximum(i -> Λ[i, i], 1:n)
    if out === nothing
        F = _rounding_cholesky(Λ)
        LinearAlgebra.issuccess(F) || return (Inf, Inf)
        S = inv(F)
        return _rounding_pair(nε, top * sum(abs2, S * η), 1 / (top * LinearAlgebra.tr(S)))
    end
    U = _matrix(W, LenticulumCore._complement(out))
    size(U, 2) == 0 && return (0.0, Float64(nε / σ))
    K = U' * Λ * U
    F = _rounding_cholesky((K + K') / 2)
    LinearAlgebra.issuccess(F) || return (Inf, Inf)
    κ = 1 / (top * LinearAlgebra.tr(inv(F)))
    x = x0 + U * (F \ (U' * (η - Λ * x0)))
    return _rounding_pair(nε / σ, top * sum(abs2, x), κ)
end

# Whether the smallest eigenvalue of P, symmetric, is above `tol`: the cheap case, no direction is flat or nearly so.
function _clearly_regular(P, tol)
    C = _rounding_cholesky(P)
    return LinearAlgebra.issuccess(C) && 1 / LinearAlgebra.tr(inv(C)) > tol
end

# The worst estimates over the products formed when the messages `parts`, without the one at `skip`, are
# multiplied one at a time. A sum of plain Gaussians only adds precisions: of those the last sum counts, the one
# that is solved. A product with an extended Gaussian goes through a split, which drops what is below its
# rank tolerance, so each of those counts.
function _rounding_product(parts::AbstractVector{_RoundingPart{W}}, skip::Int) where {W}
    i = skip == 1 ? 2 : 1; last = skip == length(parts) ? skip - 1 : length(parts)
    p = parts[i]
    i == last && return _rounding_own(p)
    n = length(p.η)
    η, Λ, ε, split, count = copy(p.η), copy(p.Λ), p.ε, p.split, 1
    flats, hards = Matrix{W}[], _RoundingPart{W}[]
    p.F === nothing || push!(flats, p.F)
    p.H === nothing || push!(hards, p)
    worst = (0.0, 0.0)
    for k in i+1:last
        k == skip && continue
        p = parts[k]
        length(p.η) == n || return worst                  # the product itself refuses these
        η .+= p.η; Λ .+= p.Λ; ε = max(ε, p.ε); split |= p.split; count += 1
        p.F === nothing || push!(flats, p.F)
        p.H === nothing || push!(hards, p)
        split || k == last || continue
        e = split ? _rounding_split(η, Λ, hards, length(flats) == count ? flats : empty(flats), ε) : _rounding_of(η, Λ, ε)
        worst = _nanmax(worst, e)
    end
    return worst
end

# A first test that forms no product, for a variable that hears proper Gaussian messages only, or mixtures of them. With each
# precision scaled to a unit diagonal, the smallest eigenvalue λ of a sum is at least the smallest among its
# terms, and η'Λ⁻¹η of a sum is at most the sum of the terms' values. For one matrix λ
# is at least det / e (its other eigenvalues sum to at most n). And q² ≤ η'Λ⁻¹η / λ, λ ≤ κ. So `(z², λ)` of
# the messages, z² = η'Λ⁻¹η, bound every product. `nothing`: not such a message.
_rounding_quick(b) = nothing
_rounding_quick(::Union{LenticulumCore.TrivialBelief,LenticulumCore.CategoricalBelief}) = (0.0, 1.0, 0.0)
function _rounding_quick(b::LenticulumCore.MixtureBelief)
    z², κ, nε = 0.0, 1.0, 0.0
    for c in b.components
        q = _rounding_quick(c)
        q === nothing && return nothing
        z² = max(z², q[1]); κ = min(κ, q[2]); nε = max(nε, q[3])
    end
    return z², κ, nε
end
function _rounding_quick(b::GaussianBelief{Vector{T},Matrix{T}}) where {T<:Union{Float32,Float64}}
    b.improper && return nothing
    η, Λ = b.η, b.Λ; n = length(η)
    if n == 1
        λ = Float64(Λ[1, 1])
        λ > 0 || return nothing
        return (abs2(Float64(η[1])) / λ, 1.0, Float64(eps(T)))
    elseif n == 2
        a, c, d = Float64(Λ[1, 1]), Float64(Λ[1, 2]), Float64(Λ[2, 2])
        a > 0 && d > 0 || return nothing
        s = d - c * c / a
        s > 0 || return nothing
        u, w = Float64(η[1]), Float64(η[2])
        return (u * u / a + abs2(w - c * u / a) / s, s / d / 2.0, 2 * Float64(eps(T)))
    end
    C = LenticulumCore._small_cholesky_sym(Λ; check = false)
    LinearAlgebra.issuccess(C) || return nothing
    κ = 1.0
    for (i, p) in enumerate(_cholesky_pivots(C)); κ *= Float64(p) * p / Λ[i, i]; end
    return (Float64(LinearAlgebra.dot(η, C \ η)), κ / ℯ, n * Float64(eps(T)))
end
function _rounding_clear(s::MessageStore, edges)
    z², κ, nε, mixed = 0.0, 1.0, 0.0, false
    for ei in edges
        b = _belief(s.to_variable, ei)
        b === nothing && continue
        q = _rounding_quick(b)::Union{Nothing,NTuple{3,Float64}}
        q === nothing && return false
        mixed |= b isa LenticulumCore.MixtureBelief
        z² += q[1]; κ = min(κ, q[2]); nε = max(nε, q[3])
    end
    return nε * sqrt(z²) <= _ROUNDING_TOL * κ && nε <= _ROUNDING_TOL * κ && (!mixed || nε * z² <= _ROUNDING_TOL * κ)
end

# More products of mixture components than this at one variable are not estimated.
const _ROUNDING_MAXPRODUCTS = 512

# The worst estimates over the variables, `(mean, cov, variable, unread)`. Variables that `_rounding_clear` passes are
# below the tolerance and not listed; `(0, 0, 0, …)` when none is. `unread` is a variable with a message that is not
# read, 0 when all are.
# For a variable it reads the messages themselves (a factor makes one by inverting a covariance, which rounds
# the same way) and the products the sweep formed of them: the marginal, and the message to each factor that
# passes it on, so not to a factor with one edge. Of the edges `chain`, which a parallel chain computes its own way,
# only the marginal: it watches its own digits (`_chain_warn`). Incremental inference can leave messages missing: then only
# the products that were formed are estimated, so the estimate is never above that of the complete store.
function _rounding(s::MessageStore, g::FactorGraph, chain = BitSet())
    worst, unread = (0.0, 0.0, 0), 0
    for v in 1:nvariables(g)
        _pin(s, v) === nothing || continue
        es = g.edges_of_variable[v]
        _rounding_clear(s, es) && continue
        # An estimate does not stop a run: what it cannot compute, such as an SVD in a number type without one, is unread.
        e = try
            W = mapreduce(ei -> _rounding_width(_belief(s.to_variable, ei)), promote_type, es; init = Float64)
            _rounding_at(s, g, es, chain, W)
        catch err
            err isa InterruptException && rethrow()
            missing
        end::Union{Missing,NTuple{2,Float64}}
        e === missing ? (unread = v) : (worst = _worse(worst, e, v))
    end
    return (worst..., unread)
end
_rounding_width(b) = Float64
_rounding_width(b::GaussianBelief) = (T = promote_type(eltype(b.η), eltype(b.Λ)); T <: AbstractFloat ? T : Float64)
_rounding_width(b::LenticulumCore.MixtureBelief) = mapreduce(_rounding_width, promote_type, b.components)

function _rounding_at(s::MessageStore, g::FactorGraph, es, chain, ::Type{W}) where {W}
    gap = [ei for ei in es if emits(g.edges[ei].direction) && !has_to_variable(s, ei)]
    # of what is there, all of it: the marginal, or with one message missing the message to that factor
    whole = isempty(gap) || (length(gap) == 1 && has_to_factor(s, only(gap)))
    parts, from = Vector{_RoundingPart{W}}[], Int[]
    for ei in es
        p = _rounding_parts(_belief(s.to_variable, ei), W)::Union{Missing,Nothing,Vector{_RoundingPart{W}}}
        p === missing && return missing
        p === nothing || (push!(parts, p); push!(from, ei))
    end
    worst = (0.0, 0.0)
    isempty(parts) && return worst
    for (ps, ei) in zip(parts, from), p in ps
        ei in chain || (worst = _nanmax(worst, _rounding_own(p)))
    end
    used = [length(parts) > 1 && isempty(gap) && absorbs(g.edges[ei].direction) && length(g.edges_of_factor[g.edges[ei].factor]) > 1 && !(ei in chain) for ei in from]
    all(ps -> length(ps) == 1, parts) && return _nanmax(worst, _rounding_products(reduce(vcat, parts), used, whole))
    prod(Float64 ∘ length, parts) <= _ROUNDING_MAXPRODUCTS || return missing
    for combination in Iterators.product(parts...)
        ps = collect(_RoundingPart{W}, combination)
        worst = _nanmax(worst, _rounding_products(ps, used, whole))
        # the weight of a component is the exponential of its quadratic form
        weight = sum(p -> length(p.η) * p.ε * Float64(abs(LinearAlgebra.dot(p.split ? p.x : p.Λ \ p.η, p.η))), ps)
        worst = _nanmax(worst, (0.0, weight))
    end
    return worst
end
function _rounding_products(ps, used, whole)
    worst = whole ? _rounding_product(ps, 0) : (0.0, 0.0)
    for k in eachindex(ps)
        used[k] && (worst = _nanmax(worst, _rounding_product(ps, k)))
    end
    return worst
end
# An estimate that is itself not a number counts as lost.
_nanmax(a::Tuple, b::Tuple) = (_nanmax(a[1], b[1]), _nanmax(a[2], b[2]))
_nanmax(a, b) = isnan(b) ? Inf : max(a, b)
_worse(w, e, v) = max(e[1], e[2]) > max(w[1], w[2]) ? (e[1], e[2], v) : w
