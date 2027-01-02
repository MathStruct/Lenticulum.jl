# ---------------------------------------------------------------------------
# A diffusion model as an implicit learner: a relation R_θ ⊂ Z, inference by root-finding on
# a residual field, and backpropagation by the adjoint (implicit function theorem).
#
# The residual on the free coordinates F (those with finite precision ρ_i) is
#
#     r(z) = g_θ(z) + ρ² ⊙ (z - z₀),     g_θ(z) = Σ_k w_k λ_{t_k} (ε_θ(α_k z + σ_k ε_k, t_k) - ε_k)
#
# — RED-Diff's stop-gradient field (Mardani et al., Prop. 2) made DETERMINISTIC by fixing the
# nodes (t_k, ε_k, w_k). Coordinates with ρ_i = ∞ are hard clamps, z_i = z₀_i.
#
# For an exact score, g is the gradient of a smoothed negative log-density, so the root is a
# P²-metric proximal point of that density (`Implicit Diffusion Learners.md` §3). For a learned
# network g need not be a gradient; nothing below assumes it is.
#
# Backward pass (`Backpropagation through Implicit Inference.md`):
#     state     r_F(z★; z₀, ρ, θ) = 0
#     adjoint   J_FFᵀ λ = -∂ℓ/∂z_F,                 J = ∂r/∂z
#     gradient  θ̄ = λᵀ ∂r_F/∂θ,  x̄_C = J_FCᵀ λ,  z̄₀_F = -ρ²⊙λ,  ρ̄_F = 2ρ⊙(z★ - z₀)⊙λ
#
# See `implicit.md`.
# ---------------------------------------------------------------------------

"""
    FieldNodes(t, ε, w)

The fixed quadrature nodes ``(t_k, \\varepsilon_k, w_k)`` that turn RED-Diff's stochastic
gradient into a deterministic vector field. Fixing them is *sample-average approximation*:
the field, its root and its Jacobian become ordinary deterministic objects, which is what the
implicit function theorem needs. Build them with [`field_nodes`](@ref) or
[`noisefree_nodes`](@ref).
"""
struct FieldNodes{T<:Real}
    t::Vector{T}
    ε::Matrix{T}
    w::Vector{T}
    function FieldNodes(t::Vector{T}, ε::Matrix{T}, w::Vector{T}) where {T}
        length(t) == size(ε, 2) == length(w) || throw(DimensionMismatch("one column of ε and one weight per time"))
        # the learner divides by α_t and needs σ_t > 0 and positive weights (Universal Approximation
        # for Implicit Diffusion Learners §1); t = 0 would make λ_t = λσ_t/α_t vanish (Q46)
        all(x -> 0 < x ≤ 1, t) || throw(ArgumentError("every node level must lie in (0, 1], got $t"))
        all(x -> x > 0 && isfinite(x), w) || throw(ArgumentError("every node weight must be positive and finite, got $w"))
        return new{T}(t, ε, w)
    end
end

"""
    field_nodes(rng, n; levels = range(0.002, 0.05; length = 8), samples = 4, antithetic = true,
                orthogonal = false)

`samples` noise draws at each noise level in `levels`, equally weighted. With `antithetic`
each draw ``\\varepsilon`` is paired with ``-\\varepsilon``: the control-variate term
``-\\sum w_k\\lambda_k\\varepsilon_k`` of the field then cancels **exactly**, so the field has
no constant tilt. With `orthogonal = true`, draws within each block of up to `n` samples at a
given noise level are QR-orthogonalised while preserving their radial ``\\chi_n`` norms, reducing
quadrature variance across spatial directions.

The levels matter more than anything else here. A relation is only recovered at noise scales
below its own curvature scale: the default stops at ``t = 0.05`` (``\\sigma_t\\approx0.16``).
RED-Diff's training-time range ``t\\in[t_{\\min},1]`` smooths a unit circle into a blob whose
density peaks at the centre (`Implicit Diffusion Learners.md` §5).

For root queries, [`noisefree_nodes`](@ref)`(n; levels)` is the recommended choice: one network
evaluation per level, no draw, and on the calibration benchmark recall as high or higher in all nine
settings, with less bias on the circle (`examples/nodes_calibration.md`).
"""
function field_nodes(rng::AbstractRNG, n::Integer; levels = range(0.002, 0.05; length = 8),
                     samples::Integer = 4, antithetic::Bool = true, orthogonal::Bool = false)
    ts = Float64[]; cols = Vector{Float64}[]
    for t in levels
        if orthogonal
            rem = samples
            while rem > 0
                b = min(rem, n)
                G = randn(rng, n, b)
                radii = [norm(view(G, :, j)) for j in 1:b]
                F = LinearAlgebra.qr(G)
                # signs of R's diagonal: without them Householder QR biases the directions
                Q = Matrix(F.Q)[:, 1:b] * LinearAlgebra.Diagonal(sign.(LinearAlgebra.diag(F.R)))
                for j in 1:b
                    e = Q[:, j] .* radii[j]
                    push!(ts, t); push!(cols, e)
                    antithetic && (push!(ts, t); push!(cols, -e))
                end
                rem -= b
            end
        else
            for _ in 1:samples
                e = randn(rng, n)
                push!(ts, t); push!(cols, e)
                antithetic && (push!(ts, t); push!(cols, -e))
            end
        end
    end
    return FieldNodes(ts, reduce(hcat, cols), fill(1 / length(ts), length(ts)))
end

"""
    noisefree_nodes(n, t)

One noise level, no noise: ``g(z) = \\lambda_t\\,\\varepsilon_\\theta(\\alpha_t z, t)``. This is the
**deterministic relaxation**: a root satisfies ``\\hat x_0(\\alpha_t z) = z`` on the free
coordinates — a fixed point of the Tweedie denoiser, i.e. a deep equilibrium model whose layer
is the denoiser (`Deterministic Relaxation.md`).
"""
noisefree_nodes(n::Integer, t::Real) = FieldNodes([float(t)], zeros(n, 1), [1.0])

"""
    noisefree_nodes(n; levels = range(0.002, 0.05; length = 8))

No noise at each level in `levels`, equally weighted:
``g(z) = \\frac1L\\sum_k \\lambda_{t_k}\\,\\varepsilon_\\theta(\\alpha_{t_k} z, t_k)``. For an exact noise
predictor this is the gradient of ``\\frac1L\\sum_k \\lambda_{t_k}(\\sigma_k/\\alpha_k)\\,(-\\log p_{t_k}(\\alpha_k z))``:
each level's potential is the density smoothed once, where `field_nodes` also averages that potential
over shifts of size ``\\sigma_k/\\alpha_k`` (to second order a Laplacian term). The levels default to
those of [`field_nodes`](@ref), with one network evaluation per level (unbatched) instead of
`2·samples` with antithetic pairs. On a thin ring, where ``\\sigma_t^2/\\alpha_t^2`` is large against the
ring's width squared, the radial bias is about half that of `field_nodes` at equal levels
(`Implicit Diffusion Learners.md` §5); the two are compared on the calibration benchmark in
`examples/nodes_calibration.md`. Levels must lie in ``(0, 1]``.
"""
function noisefree_nodes(n::Integer; levels = range(0.002, 0.05; length = 8))
    n ≥ 1 || throw(ArgumentError("n must be positive, got $n"))
    ts = collect(Float64, levels)
    isempty(ts) && throw(ArgumentError("levels must not be empty"))
    all(t -> 0 < t ≤ 1, ts) || throw(ArgumentError("every level must lie in (0, 1], got $ts"))
    return FieldNodes(ts, zeros(n, length(ts)), fill(1 / length(ts), length(ts)))
end

"""
    AbstractImplicitRelation

A learned relation that can be queried by root-finding: anything with a field
[`prior_field`](@ref) and its Jacobian [`prior_jacobian`](@ref). [`ImplicitDiffusion`](@ref) is one
diffusion model; [`ProductRelation`](@ref) pools several. The query functions
([`implicit_infer`](@ref), [`implicit_roots`](@ref), [`implicit_laplace`](@ref),
[`implicit_pullback`](@ref)) accept any of them.
"""
abstract type AbstractImplicitRelation end

"""
    ImplicitDiffusion(predictor, nodes; λ = 1.0, batched = false)

The relation ``R_\\theta = \\{z : r(z) = 0\\}`` defined by a noise predictor and a fixed node
set, with RED-Diff's weighting ``\\lambda_t = \\lambda\\sigma_t/\\alpha_t``.

With `batched = true` all nodes of one noise level go through the network in **one call**, as
the columns of an ``n\\times B`` matrix at a scalar time: one call per level instead of one per
node, for the field and for every derivative. The predictor must then accept a matrix input
(a Lux `Chain` of `Dense` layers does, with an `input` function that repeats the time embedding
across columns). The answers are the same either way (`implicit.md` §6).

**Noise blocks.** For a predictor with `blocks` ([`NoisePredictor`](@ref)), `levels` gives each
block's noise level at the nodes: `nothing` for a block annealed with the nodes (at each node's
level), a number for a block held at that level at every node. A clamped block held at the
schedule's `tmin` is a clean condition, so the field on the free blocks is the smoothed
*conditional* score, ``\\nabla\\log p_t(z_F \\mid z_C)``, instead of the joint score at a common
level ([`conditional_levels`](@ref); `implicit.md` §9). The node input is then
``\\alpha_k \\odot z + \\sigma_k \\odot \\varepsilon_k`` with α and σ per coordinate, and the weight of coordinate
``i`` is ``\\lambda\\,(\\sigma_t^2/\\alpha_t^2)\\,\\alpha_i/\\sigma_i``, which is RED-Diff's ``\\lambda\\sigma_t/\\alpha_t`` on the
annealed blocks and keeps the field of an energy network a gradient.
"""
struct ImplicitDiffusion{P<:NoisePredictor,T<:Real,L} <: AbstractImplicitRelation
    predictor::P
    nodes::FieldNodes{T}
    λ::T
    batched::Bool
    levels::L
end
function ImplicitDiffusion(pred::NoisePredictor, nodes::FieldNodes{T}; λ = 1.0, batched::Bool = false,
                           levels = nothing) where {T}
    if levels !== nothing
        pred.blocks === nothing && throw(ArgumentError("levels need a predictor with noise blocks (NoisePredictor(...; blocks))"))
        length(levels) == nblocks(pred) || throw(DimensionMismatch("one level per noise block: $(length(levels)) for $(nblocks(pred))"))
        levels = Union{Nothing,T}[l === nothing ? nothing : T(l) for l in levels]
        all(l -> l === nothing || pred.schedule.tmin ≤ l ≤ 1, levels) ||
            throw(ArgumentError("block levels must lie in [tmin, 1]"))
    end
    return ImplicitDiffusion(pred, nodes, T(λ), batched, levels)
end

"""
    conditional_levels(pred::NoisePredictor, ρ; level = tmin) -> Vector

The block levels ([`ImplicitDiffusion`](@ref)'s `levels`) of a query with precisions `ρ`: every
block whose coordinates are all hard-clamped is held at `level` (by default the schedule's
`tmin`, a clean condition), the others are annealed (`nothing`).
"""
function conditional_levels(pred::NoisePredictor, ρ; level = pred.schedule.tmin)
    pred.blocks === nothing && throw(ArgumentError("conditional_levels needs a predictor with noise blocks"))
    return [all(isinf, ρ[b]) ? float(level) : nothing for b in pred.blocks.blocks]
end

_weight(m::ImplicitDiffusion, t) = m.λ * sigma(m.predictor.schedule, t) / alpha(m.predictor.schedule, t)

# the time of each block at a node of level t: annealed blocks at t, held ones at their level
_node_times(m::ImplicitDiffusion, t) = m.levels === nothing ? t : [l === nothing ? t : l for l in m.levels]

# the node input's α and σ and the field's weight at level t: numbers, or with block levels one
# per coordinate (weight λ σ_t²/α_t² · α_i/σ_i, which is λσ_t/α_t on the annealed blocks)
function _node_coefs(m::ImplicitDiffusion, t)
    s = m.predictor.schedule
    m.levels === nothing && return (alpha(s, t), sigma(s, t), _weight(m, t))
    τ = _node_times(m, t)
    own = m.predictor.blocks.owner
    a, σ = alpha.(Ref(s), τ)[own], sigma.(Ref(s), τ)[own]
    return (a, σ, (m.λ * sigma(s, t)^2 / alpha(s, t)^2) .* a ./ σ)
end

# the weight ⊗ α factor of the Jacobian block on idx: λ_i α_j
_rowcol(λc::Number, a::Number, idx) = λc * a
_rowcol(λc, a, idx) = λc[idx] .* a[idx]'

function _node_input(m::ImplicitDiffusion, z, k)
    a, σ, _ = _node_coefs(m, m.nodes.t[k])
    return a .* z .+ σ .* view(m.nodes.ε, :, k)
end

# The nodes evaluated in one network call: one noise level each when batched, else one node.
function _groups(m::ImplicitDiffusion)
    m.batched || return [[k] for k in eachindex(m.nodes.t)]
    ts = m.nodes.t
    return [findall(==(u), ts) for u in unique(ts)]
end
# a vector for a single node (as the predictor has always been called), an n × B matrix when batched
function _group_input(m::ImplicitDiffusion, z, grp)
    m.batched || return _node_input(m, z, only(grp))
    a, σ, _ = _node_coefs(m, m.nodes.t[first(grp)])
    return a .* z .+ σ .* m.nodes.ε[:, grp]
end

# coordinates as a sorted index vector: `:` (all), a mask, or indices
_coords(::Colon, n) = collect(1:n)
function _coords(c::AbstractVector{Bool}, n)
    length(c) == n || throw(DimensionMismatch("a coordinate mask needs $n entries, got $(length(c))"))
    return findall(c)
end
_coords(c, n) = collect(Int, c)

"""
    prior_field(m, z, ps, st) -> (g, st)

``g_\\theta(z) = \\sum_k w_k\\lambda_{t_k}\\bigl(\\varepsilon_\\theta(\\alpha_k z+\\sigma_k\\varepsilon_k,t_k)-\\varepsilon_k\\bigr)``.
"""
function prior_field(m::ImplicitDiffusion, z, ps, st)
    g = zero(float.(z))
    for grp in _groups(m)
        t = m.nodes.t[first(grp)]
        _, _, λc = _node_coefs(m, t)
        ε̂, st = epsilon(m.predictor, _group_input(m, z, grp), _node_times(m, t), ps, st)
        g = g .+ λc .* ((reshape(ε̂, length(z), :) .- view(m.nodes.ε, :, grp)) * view(m.nodes.w, grp))
    end
    return (g, st)
end

"""
    prior_jacobian(m, z, ps, st; coords = :) -> Matrix

``\\partial g/\\partial z = \\sum_k w_k\\lambda_{t_k}\\alpha_{t_k}\\,\\partial_x\\varepsilon_\\theta``. Symmetric iff
the field is (locally) a gradient.

With `coords` (indices or a mask) only the block ``J_{II}`` on those coordinates is computed, at
a cost that grows with their number, not with the dimension (see
[`epsilon_jacobian_block`](@ref)). The solver, the Laplace approximation and the adjoint only
ever need the block on the free coordinates, so a query with ten free coordinates in a
794-dimensional state costs ten derivative passes per noise level, not 794.
"""
function prior_jacobian(m::ImplicitDiffusion, z, ps, st; coords = Colon())
    idx = _coords(coords, length(z))
    J = zeros(eltype(float(z)), length(idx), length(idx))
    isempty(idx) && return J
    for grp in _groups(m)
        t = m.nodes.t[first(grp)]
        a, _, λc = _node_coefs(m, t)
        J .+= _rowcol(λc, a, idx) .*
              epsilon_jacobian_block(m.predictor, _group_input(m, z, grp), _node_times(m, t), ps, st, idx, m.nodes.w[grp])
    end
    return J
end

"""
    prior_vjp(m, z, w, ps, st) -> Vector

The vector–Jacobian product ``(\\partial g/\\partial z)^\\top w`` of the field, without forming the
Jacobian: one input VJP per noise level ([`epsilon_vjp_input`](@ref)). The adjoint uses it for
the cotangent of the clamped inputs, ``J_{FC}^\\top\\lambda``.
"""
function prior_vjp(m::ImplicitDiffusion, z, w, ps, st)
    v = fill!(similar(z, float(promote_type(eltype(z), eltype(w)))), 0)
    for grp in _groups(m)
        t = m.nodes.t[first(grp)]
        a, _, λc = _node_coefs(m, t)
        W = m.batched ? (λc .* w) * transpose(m.nodes.w[grp]) : (λc .* w) .* m.nodes.w[only(grp)]
        X̄ = epsilon_vjp_input(m.predictor, _group_input(m, z, grp), _node_times(m, t), ps, st, W)
        v .+= a .* vec(sum(reshape(X̄, length(z), :); dims = 2))
    end
    return v
end

# any other relation: through its full Jacobian
prior_vjp(m::AbstractImplicitRelation, z, w, ps, st) = prior_jacobian(m, z, ps, st)' * w

"""
    prior_jvp(m, z, v, ps, st) -> Vector

The Jacobian-vector product ``(\\partial g/\\partial z)\\,v`` of the field, without forming the
Jacobian: one input JVP per noise level ([`epsilon_jvp_input`](@ref)), with every node's column
moved along the same `v`. The matrix-free solver ([`KrylovSolve`](@ref)) is built on it and on
[`prior_vjp`](@ref).
"""
function prior_jvp(m::ImplicitDiffusion, z, v, ps, st)
    out = zero(float.(z))
    for grp in _groups(m)
        t = m.nodes.t[first(grp)]
        a, _, λc = _node_coefs(m, t)
        V = m.batched ? repeat(a .* v, 1, length(grp)) : a .* v
        Ẋ = epsilon_jvp_input(m.predictor, _group_input(m, z, grp), _node_times(m, t), ps, st, V)
        out .+= λc .* (reshape(Ẋ, length(z), :) * view(m.nodes.w, grp))
    end
    return out
end

prior_jvp(m::AbstractImplicitRelation, z, v, ps, st) = prior_jacobian(m, z, ps, st) * v

"""
    implicit_residual(m, z, z₀, ρ, ps, st) -> (r, st)

``r = g_\\theta(z) + \\rho^2\\odot(z - z_0)`` on the free coordinates (finite `ρ`), zero on the
hard-clamped ones (``\\rho_i = \\infty``), where the constraint is ``z_i = z_{0,i}`` instead.
"""
function implicit_residual(m::AbstractImplicitRelation, z, z₀, ρ, ps, st)
    g, st = prior_field(m, z, ps, st)
    free = .!isinf.(ρ)
    r = zero(g)
    r[free] .= g[free] .+ ρ[free] .^ 2 .* (z[free] .- z₀[free])
    return (r, st)
end

"""
    ImplicitSolution

What inference returns: the state `z`, a primal residual diagnostic, the number of iterations,
and two flags. The diagnostic is the free-coordinate residual norm for `implicit_infer` and
the splitting gap for `prox_infer`.

- `converged` — the residual is below tolerance, apart from the rounding of precise evidence that
  `evidence_ulps` of [`implicit_infer`](@ref) allows for; `residual` includes that part. If not, `z` is
  still returned (an *anytime* answer) but the implicit function theorem does not apply at it.
- `stable` — the symmetric part of ``J_{FF}`` is positive definite: a strict local minimum
  of the energy when the field is a gradient. A root that is not stable is a saddle or a
  maximum of the energy — on the zero set of ``r``, but not a member of the relation one wants.
"""
struct ImplicitSolution{V<:AbstractVector,T<:Real}
    z::V
    residual::T
    iters::Int
    converged::Bool
    stable::Bool

    function ImplicitSolution(z::V, residual::Real, iters, converged, stable) where {V<:AbstractVector}
        r = ImplicitSolvers.primal(residual)
        return new{V,typeof(r)}(z, r, iters, converged, stable)
    end
end

function _stable(Jff)
    isempty(Jff) && return true
    return isposdef(Symmetric((Jff .+ Jff') ./ 2))
end

"""
    default_tolerance(m, z, ps) -> Real

The solvers' default tolerance for the relation `m` with parameters `ps` at states like `z`:
``\\max(10^{-9},\\ 30\\,\\epsilon)``, with ``\\epsilon`` the machine epsilon of the arithmetic the field is
computed in. On a device ([`NoisePredictor`](@ref)'s `device`) that is the parameters' type, since
the inputs are converted to it. A Float32 network's field has a rounding floor of 10 to 15 ``\\epsilon``
relative (measured on MNIST with 10 and with 784 free coordinates, `implicit.md` §11), so the
tolerance, about ``3.6\\cdot10^{-6}``, sits a factor of two to three above it. On the CPU, Julia
promotes Float32 parameters against Float64 states to Float64, so the tolerance stays ``10^{-9}``. A Float32 state
has the Float32 tolerance with any parameters.
"""
default_tolerance(m, z, ps) = max(1e-9, 30 * _arith_eps(m, z, ps))

# the machine epsilon of the arithmetic the field is computed in, or of the state if that is coarser: a Float32
# state cannot meet the tolerance of a Float64 field (Q54)
function _arith_eps(m, z, ps)
    Tp = _coarsest_type(ps)
    T = Tp === nothing ? float(eltype(z)) : _ondevice(m) ? Tp : promote_type(Tp, float(eltype(z)))
    return max(Float64(eps(T)), Float64(eps(float(eltype(z)))))
end
_coarsest_type(x::AbstractArray{T}) where {T<:AbstractFloat} = T
_coarsest_type(x::AbstractFloat) = typeof(x)
# the first of the types with the largest eps, folded over the tuple so that it infers (Q25)
_coarsest_type(x::Union{NamedTuple,Tuple}) = foldl(_coarser, map(_coarsest_type, Tuple(values(x))); init = nothing)
_coarser(a, b) = a === nothing ? b : b === nothing ? a : eps(b) > eps(a) ? b : a
_coarsest_type(x) = nothing
_ondevice(m::ImplicitDiffusion) = _ondevice(m.predictor)
_ondevice(m::AbstractImplicitRelation) = false

# The rounding of precise evidence (Q58). A float z_i is known to an ulp, so ρ_i²(z_i - z₀_i) is known to about ε ρ_i²|z_i|, which in Float32 is above
# the tolerance from ρ² ≈ 300. What is left of |r_i| after `u` relative units of the anchor are taken off: zero exactly if moving z₀_i by
# at most u·max(|z_i|, |z₀_i|) makes r_i zero. Each coordinate has its own allowance, and one without evidence has none.
function _beyond_rounding(r, z, z₀, ρ, u)
    p = ImplicitSolvers.primal
    a = abs(p(r))
    return max(a - oftype(a, u * p(ρ)^2 * max(abs(p(z)), abs(p(z₀)))), zero(a))
end
# `ulps` in units of the machine epsilon of the state
function _evidence_rounding(z, ulps)
    isfinite(ulps) && ulps >= 0 || throw(ArgumentError("evidence_ulps must be finite and non-negative, got $ulps"))
    T = typeof(ImplicitSolvers.primal(zero(eltype(z))))
    return T(ulps) * eps(T)
end
const _EVIDENCE_ULPS = 2                                          # with the default tolerance; an explicit one is met by the whole residual

"""
    implicit_infer(m, z₀, ρ, ps, st; z_init = z₀, tol = default_tolerance(m, z₀, ps), maxiters = 200, step = 0.05,
                   linsolve = DenseSolve(), continuation = (), method = :auto,
                   radius = nothing, generators = (), evidence_ulps = 2 by default, 0 with `tol`) -> (ImplicitSolution, st)

Find a stable root of the residual on the free coordinates, warm-started from `z_init`.
Every residual or energy evaluation advances the model state, including at trial points.
Jacobian evaluations hold the state fixed. The solve returns the final state.

The ChainRules pullback differentiates the solution with respect to `z₀`, finite entries
of `ρ`, and `ps`. It treats the relation `m`, model state `st` and solver options as fixed.

Each iteration takes a **Newton** step ``-J_{FF}^{-1}r_F`` with backtracking on ``\\|r\\|`` when the
symmetric part of ``J_{FF}`` is positive definite, and otherwise a **descent** step
``-\\texttt{step}\\cdot r_F`` along the field (energy descent when the field is a gradient). Newton
is only trusted in locally convex regions so that it is not drawn to saddles and maxima.

`z₀` holds the clamp values on hard coordinates and the soft targets elsewhere; `ρ` is the
precision vector, `Inf` for a hard clamp (cf. [`precision_vector`](@ref)).

`linsolve` chooses the linear algebra: [`DenseSolve`](@ref) forms ``J_{FF}``;
[`KrylovSolve`](@ref) takes the Newton step by GMRES or MINRES and tests stability
by Lanczos using matrix-free products.

`continuation = (c₁, c₂, …)` solves first with every node's noise level multiplied by `c₁`
(capped at 1), then by `c₂`, …, each solve started from the previous answer, and last with
`m` itself: a continuation from a smoother relation to the actual one. A smoother field has
fewer, wider basins, so a start far from every basin (a blank image, say) is carried into one
before the sharp field is solved. Each stage takes at most `maxiters` iterations and is used
whether or not it converged; `iters` counts all of them. For an [`ImplicitDiffusion`](@ref).

**Trust region.** `method = :trust_region` replaces the Newton-or-descent iteration by a
trust-region method on a merit function, which converges from far starts and in non-convex
regions where Newton-or-descent stalls (`implicit.md` §11). The default, `method = :auto`, uses
it when the relation has an energy and Newton-or-descent otherwise; `:newton` forces the latter.

- with an energy ([`EnergyNetwork`](@ref), [`GaussianMixtureEps`](@ref), products of them) the merit
  is the query's energy ``Q(z) = U(z) + \\tfrac12\\lVert\\rho_F(z_F - z_{0,F})\\rVert^2``, whose gradient is the
  residual and whose Hessian is ``\\operatorname{sym}J_{FF}``. The model can step along negative
  curvature. Near the rounding floor of the merit, a decrease in the residual decides acceptance.
- without one it is ``\\tfrac12\\lVert r_F\\rVert^2`` with the Gauss–Newton model (Levenberg–Marquardt),
  which can stop at a minimum of the residual that is not a root (then `converged` is false).

Each step minimises the quadratic model within a ball of radius ``\\Delta``: exactly from an
eigendecomposition with [`DenseSolve`](@ref), by Steihaug's truncated conjugate gradients on
Hessian-vector products with [`KrylovSolve`](@ref). ``\\Delta`` starts at `radius` (default
``0.1\\sqrt{|F|}``) and grows or shrinks with the ratio of actual to predicted decrease. `step`
is not used.

`tol` is relative, ``\\lVert r_F\\rVert \\le \\mathrm{tol}\\,(1 + \\lVert z\\rVert)``, and defaults to
[`default_tolerance`](@ref): ``10^{-9}`` in Float64, about ``3.6\\cdot10^{-6}`` for a Float32 network on a device.

**Precise evidence.** The term ``\\rho_i^2(z_i - z_{0,i})`` cannot be brought below the spacing of the floating-point numbers near
``z_i`` times ``\\rho_i^2``, which in Float32 is above the default tolerance from ``\\rho_i^2 \\approx 300``. With the default tolerance the
solver therefore tests ``\\max(|r_i| - u\\,\\epsilon\\,\\rho_i^2\\max(|z_i|, |z_{0,i}|),\\ 0)`` in place of ``r_i``, with ``u`` = `evidence_ulps` and
``\\epsilon`` the machine epsilon of the state: an accepted answer is one, to the tolerance, for targets moved by at most
``u\\,\\epsilon\\max(|z_i|,|z_{0,i}|)``. The allowance of one coordinate hides no error on another, and `residual` is still ``\\lVert r_F\\rVert``. With an
explicit `tol` the default is `evidence_ulps = 0`, the whole residual (`implicit.md` §10).

**Known symmetries.** `generators` is a tuple or vector of skew-symmetric matrices ``A`` on the full state such
that the query does not change under ``z \\mapsto e^{tA}z``. The answers then form orbits, along which ``J_{FF}`` is
singular, and `stable` tests the curvature across the orbit only. The solve itself is unchanged. Throws if a
generator is not a symmetry of the query ([`orbit_tangents`](@ref)).
"""
function implicit_infer(m::AbstractImplicitRelation, z₀, ρ, ps, st;
                        z_init = z₀, tol = nothing, maxiters::Integer = 200, step = 0.05,
                        linsolve::AbstractLinearSolve = DenseSolve(), continuation = (), method::Symbol = :auto,
                        radius = nothing, generators = (), evidence_ulps::Real = tol === nothing ? _EVIDENCE_ULPS : 0)
    sol, st = _implicit_infer(m, z₀, ρ, ps, st, z_init, tol, maxiters, step, linsolve, continuation, method, radius, evidence_ulps)
    isempty(generators) && return (sol, st)
    return (_across_orbit(linsolve, m, sol, z₀, ρ, ps, st, generators), st)
end
function _implicit_infer(m, z₀, ρ, ps, st, z_init, tol, maxiters, step, linsolve, continuation, method, radius, ulps)
    method in (:auto, :newton, :trust_region) ||
        throw(ArgumentError("method must be :auto, :newton or :trust_region, got :$method"))
    method === :auto && (method = _has_energy(m) ? :trust_region : :newton)
    tol === nothing && (tol = default_tolerance(m, z₀, ps))
    isempty(continuation) &&
        return _implicit_solve(m, z₀, ρ, ps, st, z_init, tol, maxiters, step, linsolve, method, radius, ulps)
    z, its = z_init, 0
    for c in continuation
        sc, st = _implicit_solve(_rescaled(m, c), z₀, ρ, ps, st, z, tol, maxiters, step, linsolve, method, radius, ulps)
        z, its = sc.z, its + sc.iters
    end
    sol, st = _implicit_solve(m, z₀, ρ, ps, st, z, tol, maxiters, step, linsolve, method, radius, ulps)
    return (ImplicitSolution(sol.z, sol.residual, sol.iters + its, sol.converged, sol.stable), st)
end

# One stage of `implicit_infer`. A barrier: every variable the closures capture is assigned once,
# so none is boxed (Q25). Residuals and merits update the state, so it lives in a `Ref`.
function _implicit_solve(m, z₀, ρ, ps, st, z_init, tol, maxiters, step, linsolve, method, radius, ulps = 0)
    free = .!isinf.(ρ)
    z = float.(copy(z_init))
    rounding = _evidence_rounding(z, ulps)
    z[.!free] .= z₀[.!free]
    energetic = method === :trust_region && _has_energy(m)
    stref = _state_cell(m, z, z₀, ρ, ps, st, energetic)
    function state(U)
        zz = copy(z)
        zz[free] .= view(U, :, 1)
        return zz
    end
    U0 = reshape(z[free], :, 1)
    scale(U, cols) = [norm(state(U))]
    function residual(U, cols)
        r, stref[] = implicit_residual(m, state(U), z₀, ρ, ps, stref[])
        return reshape(r[free], :, 1)
    end
    stopping_norms(U, R, cols) = [norm(_beyond_rounding.(R[:, 1], U[:, 1], z₀[free], ρ[free], rounding))]
    if method === :newton
        function system(U, cols)
            sys = _newton_system(linsolve, m, state(U), ρ, ps, stref[])
            return ([sys.stable], (sys.solve,))
        end
        problem = (; residual, scale, system, stopping_norms)
        alg = ImplicitSolvers.NewtonDescent(; step)
    else
        function merit(U, R, cols)
            energetic || return [sum(abs2, R[:, 1]) / 2]
            E, stref[] = _query_energy_state(m, state(U), z₀, ρ, ps, stref[])
            return [E]
        end
        model(U, R, cols) = (_tr_model(linsolve, m, state(U), ρ, ps, stref[], R[:, 1], energetic),)
        stable(U, cols) = [_newton_system(linsolve, m, state(U), ρ, ps, stref[]).stable]
        problem = (; residual, scale, merit, model, stable, stopping_norms)
        alg = _trust_region(linsolve, radius, _arith_eps(m, z₀, ps))
    end
    U, reports, flags = ImplicitSolvers.solve_columns(problem, U0, alg;
        tol = ImplicitSolvers.Tolerance(atol = tol, rtol = tol), maxiters)
    report = only(reports)
    return (ImplicitSolution(state(U), report.residual, report.iterations, report.converged, only(flags)), stref[])
end

# A `Ref` of the state's type when the residual is inferred to return the state in that type, so
# that the closures reading it infer; otherwise a `Ref{Any}`, which keeps whatever state the
# relation returns, as the box it replaces did (LP-109). Only the speed depends on inference.
function _state_cell(m, z, z₀, ρ, ps, st, energetic = false)
    R = Base.promote_op(implicit_residual, typeof(m), typeof(z), typeof(z₀), typeof(ρ), typeof(ps), typeof(st))
    E = energetic ? Base.promote_op(implicit_energy, typeof(m), typeof(z), typeof(ps), typeof(st)) : R
    return _state_cell(st, R, E)
end

# The analytic mixture's predictor and energy both return the input state unchanged.
_state_cell(m::ImplicitDiffusion{<:NoisePredictor{<:GaussianMixtureEps}}, z, z₀, ρ, ps, st, energetic = false) =
    Ref(st)

_state_cell(st, R::Type, E::Type) = R <: Tuple{Any,typeof(st)} && E <: Tuple{Any,typeof(st)} ?
    Ref(st) : Ref{Any}(st)

_trust_region(::DenseSolve, radius, precision) = ImplicitSolvers.TrustRegion(; radius, precision)
_trust_region(ls::KrylovSolve, radius, precision) =
    ImplicitSolvers.TrustRegion(; radius, precision, cg_maxiters = ls.maxiters, cg_rtol = ls.rtol)

# the model's gradient and Hessian: a dense matrix, or an operator v ↦ Hv
function _tr_model(::DenseSolve, m, z, ρ, ps, st, rF, energetic)
    free = .!isinf.(ρ)
    J = prior_jacobian(m, z, ps, st; coords = free) .+ Diagonal(ρ[free] .^ 2)
    return _tr_model(J, rF, energetic)
end
function _tr_model(J::AbstractMatrix, rF, energetic)
    energetic && return (rF, Symmetric((J .+ J') ./ 2))
    return (J' * rF, Symmetric(J' * J))
end
function _tr_model(::KrylovSolve, m, z, ρ, ps, st, rF, energetic)
    op = _free_operators(m, z, ρ, ps, st)
    energetic && return (rF, op.S)
    return (op.Jt(rF), v -> op.Jt(op.J(v)))
end

# the relation with every node's level multiplied by c (at most 1): a smoother field
function _rescaled(m::ImplicitDiffusion, c::Real)
    c > 0 || throw(ArgumentError("continuation factors must be positive"))
    nodes = FieldNodes(min.(c .* m.nodes.t, one(eltype(m.nodes.t))), m.nodes.ε, m.nodes.w)
    return ImplicitDiffusion(m.predictor, nodes, m.λ, m.batched, m.levels)
end
_rescaled(m::AbstractImplicitRelation, c) = throw(ArgumentError("continuation is implemented for an ImplicitDiffusion"))

# The linear algebra of one iteration: is sym J_FF positive definite, and d ↦ J_FF⁻¹ d.
function _newton_system(::DenseSolve, m, z, ρ, ps, st)
    free = .!isinf.(ρ)
    Jff = prior_jacobian(m, z, ps, st; coords = free) .+ Diagonal(ρ[free] .^ 2)
    return (stable = _stable(Jff), solve = r -> Jff \ r)
end

function _newton_system(ls::KrylovSolve, m, z, ρ, ps, st)
    alg = _krylov_solver(ls, m, ρ)
    op = _free_operators(m, z, ρ, ps, st)
    apply = alg isa ImplicitSolvers.MINRES ? op.Jt : op.J
    solve(r) = first(ImplicitSolvers.linsolve(apply, r, alg; tol = _linear_tolerance(ls)))
    return (stable = _lambda_min(op.S, op.n, ls, op.T) > 0, solve = solve)
end

# The refusal of a converged root that is not stable (L35): `regular` says whether J_FF was seen to be regular there.
function _unstable_root_error(regular::Bool)
    branch = regular ? "J_FF is regular here, so the roots form a smooth branch through this one; " :
             "if J_FF is regular here, the roots form a smooth branch through this one; "
    return ArgumentError(
        "implicit_pullback at an unstable root: the symmetric part of the free-block Jacobian J_FF is not " *
        "positive definite (a saddle or a maximum of the energy when the field is a gradient), so the answer is " *
        "not a member of the relation and its derivative is refused by default " *
        "(`Backpropagation through Implicit Inference.md` §6). " * branch *
        "pass `allow_unstable = true` to request the derivative of that branch explicitly.")
end

# Is the answer near enough to a root for a gradient (Q70)? The residual accepted by the solver leaves the root off by d = J⁻¹r, and where the relation
# is curved J_FF changes on the way. One Newton step gives z⁺ = z - d, and λ, which solves J(z)ᵀλ = b, misses the system there by q = b - J(z⁺)ᵀλ. The
# relative change of the adjoint is then |J⁻ᵀq|/|λ| to first order. It costs a residual, a vector-Jacobian product at z⁺ and two solves with J(z), no
# second Jacobian. The rounding of r and, without an AD backend, that of the differences in J(z) and J(z⁺) enter in the same way. It cannot see an error
# that both points share. Measured against the alternatives in `implicit.md` ("The root behind a gradient"). `solve(r, λ)` and `solve_t(q, b)` apply J⁻¹ to r
# and J⁻ᵀ to q, or return `nothing` where they cannot; then so does this. The second arguments say to an iterative solver what matters (`_newton_step`).
function _adjoint_change(m, z, z₀, ρ, b, λ, ps, st, U, solve, solve_t)
    # an estimate, not differentiated: duals in the query, the parameters or the seed are stripped
    z, z₀, ρ, b, λ, ps, U = map(LenticulumCore.stop_gradient, (z, z₀, ρ, b, λ, ps, U))
    size_λ = norm(λ)
    iszero(size_λ) && return size_λ
    free = .!isinf.(ρ)
    r, = implicit_residual(m, z, z₀, ρ, ps, st)
    d = solve(r[free], λ)
    d === nothing && return nothing
    z⁺ = float.(z)
    z⁺[free] .-= d
    z⁺ == z && return zero(size_λ)                   # nothing to compare: what is left of q is the rounding of λ, which is the singularity test's part
    u = fill!(similar(z⁺, eltype(λ)), 0)
    u[free] .= λ
    q = b .- prior_vjp(m, z⁺, u, ps, st)[free] .- ρ[free] .^ 2 .* λ
    U === nothing || (q = q .- U * (U' * q))
    change = solve_t(q, b)
    return change === nothing ? nothing : norm(change) / size_λ
end

# Above the first the gradient is reported as approximate, above the second it is refused. By Kantorovich's theorem a root near z is certain only while the
# Jacobian changes by less than half of itself over the Newton step; for z² = c the change is ½(1 - c/z²), which passes ½ exactly where the root is lost.
const _ADJOINT_CHANGE_WARN = 1e-2
const _ADJOINT_CHANGE_REFUSE = 0.25
function _judge_adjoint_change(e)
    if e === nothing
        @warn "implicit_pullback: whether the solution is close enough to a root for this gradient could not be decided, since a linear solve of the check " *
              "stopped short. Give `KrylovSolve` more steps (`maxiters`) or use `DenseSolve`. `check_root = false` skips this check"
        return nothing
    end
    e < _ADJOINT_CHANGE_WARN && return nothing
    said = "implicit_pullback: one Newton step from the solution changes the adjoint by about $(round(100 * e; sigdigits = 2)) %"
    advice = "Solve with a smaller `tol`. Without an AD backend the differences in J_FF have an error that an ill-conditioned block amplifies: give the " *
             "predictor one. `check_root = false` skips this check"
    e < _ADJOINT_CHANGE_REFUSE || throw(ArgumentError(
        "$said, so the solution is not close enough to a root for a derivative; there may be none nearby (a fold). $advice."))
    @warn "$said; the gradient is approximate, with a relative error of about that size. $advice."
    return nothing
end

# The largest power of two that is not above x, and by default not above the root of the largest number either, so that a product of two is finite; 1 for 0, Inf and NaN.
# By `exponent`: `log2` can round up to the next integer.
function _power_below(x::T, most = exponent(floatmax(T)) ÷ 2) where {T<:AbstractFloat}
    iszero(x) || !isfinite(x) ? one(T) : ldexp(one(T), min(exponent(x), most))
end
# The solution of A x = b from a solver of the scaled system (A ./ (c .* c')) y = b ./ c, where x = y ./ c.
# β is 1, except where the right-hand side b ./ c would overflow, though the solution need not
function _solve_scaled(solve, b, scales)
    c = copyto!(similar(b, eltype(scales), length(scales)), scales)
    q = maximum(abs, LenticulumCore.stop_gradient(b) ./ c)
    β = isinf(q) ? _power_below(floatmax(q), typemax(Int)) : one(q)
    return solve((b ./ β) ./ c) ./ c .* β
end
# λ from Jᵀλ = b by way of the scaled J. A barrier too: a closure in the caller, which assigns J twice, would box it
function _scaled_adjoint(ls::DenseSolve, J, b, scales)
    A = _scaled(J, copyto!(similar(b, eltype(scales), length(scales)), scales))'
    return _solve_scaled(v -> _dense_adjoint_solve(ls, A, v), b, scales)
end

# the check with the factors F of J_FF in the scaled coordinates
_check_root(F, c, m, z, z₀, ρ, b, λ, ps, st, U) =
    _judge_adjoint_change(_adjoint_change(m, z, z₀, ρ, b, λ, ps, st, U, (r, λ) -> _solve_scaled(v -> F \ v, r, c), (q, b) -> _solve_scaled(v -> F' \ v, q, c)))

# λ_F from J_FFᵀ λ_F = b
# (with tangents U of an orbit: lifted along them, `orbits.jl`)
#
# `stable` is the solution's flag, `allow_unstable` the caller's request (L35). The order of the
# checks matters: a singular or nearly singular J_FF (a fold or a branch point) is refused as such
# first, whatever the flag and the request, since the implicit function theorem does not apply
# there; only a regular J_FF is then refused for being unstable, unless the branch derivative is
# asked for. With the query's targets as `z₀` the root itself is checked last (Q70). The defaults keep direct
# internal callers as they were.
function _adjoint_solve(ls::DenseSolve, m, z, ρ, b, ps, st, U = nothing; stable::Bool = true, allow_unstable::Bool = false,
                         z₀ = nothing)
    free = .!isinf.(ρ)
    P, D = prior_jacobian(m, z, ps, st; coords = free), ρ[free] .^ 2
    Jff = P .+ Diagonal(D)
    lifted = U === nothing || size(U, 2) == 0 ? 0 : _lift_size(LinearAlgebra.opnorm(Matrix(Jff), 1))      # its rounding error reaches every coordinate
    U === nothing || (Jff = _lift(Jff, U))
    regular = false
    if !isempty(Jff)
        # Both checks run on the primal host copy: duals (a ForwardDiff ρ or seed) are stripped,
        # exact integer/rational Jacobians are promoted to float, and a device matrix is copied
        # to the host before any scalar access.
        raw_primal = LenticulumCore.stop_gradient(Matrix(Jff))
        if eltype(raw_primal) <: Union{AbstractFloat,Integer,Rational}
            primal = float(raw_primal)
            all(isfinite, primal) || throw(ArgumentError(
                "implicit_pullback: the free-block Jacobian has nonfinite entries at the solution"))
            # At a fold or a branch point J_FF is singular and the implicit function theorem does not
            # apply: refuse rather than return Inf/NaN gradients (review of 2026-11-04).
            s = _term_scales(eltype(primal), float(LenticulumCore.stop_gradient(Matrix(P))), LenticulumCore.stop_gradient(Array(D)), LenticulumCore.stop_gradient(lifted))
            κ = _scaled_condition(primal, s)
            _near_singular(κ, eltype(primal)) && throw(ArgumentError(
                "implicit_pullback: the free-block Jacobian is singular or nearly so at the solution (condition number $κ, scaled by its terms; " *
                "a fold or branch point), where the implicit function theorem does not apply"))
            regular = true
            stable = stable && _stable(primal)
            stable || allow_unstable || throw(_unstable_root_error(regular))
            # the solve in the coordinates that the test looked at. The scales are powers of two, so scaling does not round.
            c = _power_below.(s)
            λ = _scaled_adjoint(ls, Jff, b, c)
            z₀ === nothing || _check_root(LinearAlgebra.lu(_scaled(primal, c)), c, m, z, z₀, ρ, b, λ, ps, st, U)
            return λ
        end
    end
    stable || allow_unstable || throw(_unstable_root_error(regular))
    return _dense_adjoint_solve(ls, Jff', b)
end

# The matrix-free solves of the check. An estimate needs few digits, but a small residual does not say that the solution has them: a soft direction can hold
# a small part of the right-hand side and most of the solution. `nothing` where a solve stops short.
const _CHECK_RTOL = 1e-4
function _solve_to(A, v, atol, alg)
    iszero(norm(v)) && return zero(v)
    x, report = ImplicitSolvers.linsolve(A, v, alg; tol = ImplicitSolvers.Tolerance(; atol, rtol = 0))
    return report.converged ? x : nothing
end
# d = J⁻¹r. The adjoint weighs what is left: λ·(r - Jd) is the error of b·d, the part of the step that the seed b sees, and λ·r is b·d itself. So the solve goes on with the
# remainder until that error is a tenth, or the remainder is rounding. Without it a fold beside a larger residual in a stiff coordinate is missed (review of #314).
function _newton_step(J, r, λ, alg)
    d, rest = zero(r), r
    for _ in 1:6
        δ = _solve_to(J, rest, _CHECK_RTOL * norm(rest), alg)
        δ === nothing && return nothing
        d = d .+ δ
        rest = r .- J(d)
        seen = abs(dot(λ, rest)) <= abs(dot(λ, r)) / 10
        (seen || norm(rest) <= 10 * eps(eltype(r)) * norm(r)) && return d
    end
    return nothing
end

# Matrix-free: no singularity test (forming J_FF is what KrylovSolve avoids), so only the
# solution's flag decides on stability. GMRES, and MINRES on a symmetric block, solve a regular indefinite system.
function _adjoint_solve(ls::KrylovSolve, m, z, ρ, b, ps, st, U = nothing; stable::Bool = true, allow_unstable::Bool = false,
                         z₀ = nothing)
    stable || allow_unstable || throw(_unstable_root_error(false))
    alg = _krylov_solver(ls, m, ρ)
    op = _free_operators(m, z, ρ, ps, st)
    σ = U === nothing ? zero(op.T) : _probe_size(op.S, op.n, op.T)
    Jt = U === nothing ? op.Jt : _lift(op.Jt, σ, U)
    λ, report = ImplicitSolvers.adjoint_solve(Jt, b, alg; tol = _linear_tolerance(ls))
    if !report.converged
        method, steps = alg isa ImplicitSolvers.MINRES ? ("MINRES", "Lanczos") : ("GMRES", "Arnoldi")
        @warn "implicit_pullback: $method stopped after $(report.iterations) $steps steps without reaching rtol = $(ls.rtol); the gradient is approximate"
    end
    if z₀ !== nothing && !isempty(b)
        # MINRES has a symmetric block, so the same products serve both ways
        J = alg isa ImplicitSolvers.MINRES ? Jt : U === nothing ? op.J : _lift(op.J, σ, U)
        products = map(A -> (v -> LenticulumCore.stop_gradient(A(v))), (J, Jt))
        _judge_adjoint_change(_adjoint_change(m, z, z₀, ρ, b, λ, ps, st, U, (r, λ) -> _newton_step(products[1], r, λ, alg),
                                              (q, b) -> _solve_to(products[2], q, _CHECK_RTOL * min(norm(q), norm(b)), alg)))
    end
    return λ
end

# ps-shaped arithmetic for the parameter cotangent
_axpy(a, x::NamedTuple, y::NamedTuple) = map((xi, yi) -> _axpy(a, xi, yi), x, y)
_axpy(a, x::AbstractArray, y::AbstractArray) = y .+ a .* x
_axpy(a, x::Real, y::Real) = y + a * x
_zero(x::NamedTuple) = map(_zero, x)
_zero(x::AbstractArray) = zero(x)
_zero(x::Real) = zero(x)
# whether a parameter tree has a leaf to differentiate: `NamedTuple()`, `(layer_1 = NamedTuple(),)`
# (a Lux container of parameter-free layers) and empty arrays have none
_hasparams(ps) = true
_hasparams(::Nothing) = false
_hasparams(ps::Union{NamedTuple,Tuple}) = any(_hasparams, ps)
_hasparams(a::AbstractArray{<:Number}) = !isempty(a)

"""
    implicit_pullback(m, sol, z₀, ρ, z̄, ps, st; linsolve = DenseSolve(), generators = (),
                      allow_unstable = false, check_root = true) -> (z₀ = z̄₀, ρ = ρ̄, ps = ps̄)

Reverse-mode derivative of ``z^\\star(z_0,\\rho,\\theta)`` by the adjoint method. Given the
cotangent `z̄` ``= \\partial\\ell/\\partial z^\\star`` of a downstream loss, solve

```math
J_{FF}^\\top\\lambda = -\\bar z_F
```

once, and read every gradient off ``\\lambda``:

| w.r.t. | cotangent |
|---|---|
| parameters ``\\theta`` | ``\\sum_k w_k\\lambda_{t_k}\\,(\\partial_\\theta\\varepsilon_\\theta(x_k,t_k))^\\top\\lambda`` (via [`epsilon_vjp_params`](@ref)) |
| hard-clamped inputs ``z_{0,C}`` | ``\\bar z_C + J_{FC}^\\top\\lambda`` |
| soft targets ``z_{0,F}`` | ``-\\rho_F^2\\odot\\lambda`` |
| precisions ``\\rho_F`` | ``2\\rho_F\\odot(z^\\star_F - z_{0,F})\\odot\\lambda`` |

**No noise has to be stored from the forward pass**: the nodes are part of the model, and
the Jacobians are evaluated at ``z^\\star`` afresh.

**What it refuses** (`Backpropagation through Implicit Inference.md` §6), each with an `ArgumentError`, in this order:

1. a solution that did not converge (`sol.converged` false), always, even with `allow_unstable = true`: the
   implicit function theorem says nothing about a point that is not a root;
2. with `generators`, an invalid generator or a readout `z̄` that varies along the orbit (checked before the linear
   system is formed);
3. with the dense solver, a free-block Jacobian with nonfinite entries, or one that is singular or nearly so
   (``\\operatorname{cond}_1 J_{FF}\\,\\epsilon \\ge 10^{-2}``): a fold or a branch point, where there is no derivative.
   On the dense path this diagnosis comes before the stability check, whatever `sol.stable` and `allow_unstable` say;
4. an **unstable root**, a converged root where ``\\operatorname{sym}J_{FF}`` is not positive definite (a saddle or a
   maximum of the energy for a gradient field, or a non-dissipative point of a general field): `sol.stable` is false
   or, with the dense solver, ``\\operatorname{sym}J_{FF}`` fails the test at `sol.z` itself. Such a root is not a
   member of the relation. Where ``J_{FF}`` is regular the formula above is still the exact derivative of the branch
   of roots through it, and `allow_unstable = true` asks for that derivative explicitly;
5. a solution that is **too far from a root for a gradient**: one Newton step from it would change the adjoint
   ``\\lambda`` by an estimated quarter or more, as within the solver's tolerance of a fold.

**When it warns.** From an estimated change of 1 % (up to the quarter that is refused) the gradient is returned with a
warning. On a curved relation this happens where ``\\operatorname{cond}(J_{FF})^2`` times the accepted residual is not small, and without an AD
backend also where ``\\operatorname{cond}(J_{FF})`` amplifies the error of the differences. A smaller `tol` of
[`implicit_infer`](@ref) removes the first cause. The estimate costs a residual, one vector-Jacobian product and two more linear solves:
little beside the Jacobian that `DenseSolve` forms, but with `KrylovSolve` two more solves to `rtol` = 1e-4,
which about doubles the products of the pullback. If one of these stops short, a warning says that the check could not decide.
`check_root = false` skips it. It sees only what differs between the solution and the Newton point, and measures the change of
``\\lambda`` as a whole, not of each cotangent (`implicit.md`, "The root behind a gradient").

With `linsolve = KrylovSolve()` the adjoint uses GMRES or MINRES on
vector-Jacobian products and warns if the solver stops short of its tolerance. It forms no ``J_{FF}``, so it has
no singularity test, and only `sol.stable` decides whether a root is unstable; MINRES and GMRES both solve a
regular indefinite system when `allow_unstable = true`.

With `generators`, the known symmetries of the query as in [`implicit_infer`](@ref), the answer is one of an
orbit and ``J_{FF}`` is singular along it. A readout ``\\ell`` that is the same on the whole orbit still has a
gradient, from the adjoint across the orbit. Throws if `z̄` has a part along the orbit: then ``\\ell`` is not
invariant. A `z̄` without one does not prove that it is. The cotangents are derivatives for changes of `z₀`, `ρ`
and the parameters that keep the symmetry. For other changes there is no guarantee that they are, and they can depend on
which point of the orbit `sol` is.

This is the derivative of one branch of answers. For others (of the truncated iteration, of an expectation over several answers, of an observable) see [`implicit_gradient`](@ref).
"""
function implicit_pullback(m::AbstractImplicitRelation, sol::ImplicitSolution, z₀, ρ, z̄, ps, st;
                           linsolve::AbstractLinearSolve = DenseSolve(), generators = (),
                           allow_unstable::Bool = false, check_root::Bool = true)
    # first: a non-root is refused even when an unstable branch is asked for
    sol.converged || throw(ArgumentError(
        "implicit_pullback at a non-converged state (residual $(sol.residual)): the implicit " *
        "function theorem does not apply. Re-solve, or use an unrolled/one-step surrogate."))
    z = sol.z
    free = .!isinf.(ρ)
    λF = isempty(generators) ?
         -_adjoint_solve(linsolve, m, z, ρ, z̄[free], ps, st; stable = sol.stable, allow_unstable, z₀ = check_root ? z₀ : nothing) :
         -_adjoint_across(linsolve, m, sol, z₀, ρ, z̄[free], ps, st, generators; allow_unstable, check_root)
    return _implicit_cotangents(m, z, z₀, ρ, z̄, λF, free, ps, st)
end

# Specialize the buffer writes on the actual adjoint type, including for iterative solves.
function _implicit_cotangents(m, z, z₀, ρ, z̄, λF, free, ps, st)
    clamped = .!free
    T = float(promote_type(eltype(z), eltype(z₀), eltype(z̄), _precision_eltype(ρ), eltype(λF)))
    λ = fill!(similar(z, T), zero(T)); λ[free] .= λF

    ps̄ = _params_cotangent(m, z, λ, ps, st)

    z̄₀ = zero(λ)
    z̄₀[free] .= .-(ρ[free] .^ 2) .* λF
    any(clamped) && (z̄₀[clamped] .= z̄[clamped] .+ prior_vjp(m, z, λ, ps, st)[clamped])   # J_FCᵀλ
    ρ̄ = zero(λ)
    ρ̄[free] .= 2 .* ρ[free] .* (z[free] .- z₀[free]) .* λF
    return (z₀ = z̄₀, ρ = ρ̄, ps = ps̄)
end

# (∂_θ g)ᵀ λ: the parameter part of the adjoint, one VJP per node (per noise level when batched)
function _params_cotangent(m::ImplicitDiffusion, z, λ, ps, st)
    ps̄ = _zero(ps)
    _hasparams(ps) || return ps̄
    for grp in _groups(m)
        t = m.nodes.t[first(grp)]
        X = _group_input(m, z, grp)
        _, _, λc = _node_coefs(m, t)
        τ = _node_times(m, t)
        if m.batched                    # the node weights go into the cotangent, one per column
            g = epsilon_vjp_params(m.predictor, X, τ, ps, st, (λc .* λ) * transpose(m.nodes.w[grp]))
            ps̄ = _axpy(1, g, ps̄)
        else
            g = epsilon_vjp_params(m.predictor, X, τ, ps, st, λc .* λ)
            ps̄ = _axpy(m.nodes.w[only(grp)], g, ps̄)
        end
    end
    return ps̄
end

# --- As a factor's inversion ----------------------------------------------------

"""
    ImplicitProx(nodes; λ = nothing, tol = nothing, maxiters = 200, step = 0.05, message = :point,
                 batched = false, linsolve = DenseSolve(), evidence = :polarity, nstarts = 16, spread = 1.0,
                 generators = [])

The deterministic implicit solver as a [`DiffusionFactor`](@ref)'s inversion, in place of
[`REDDiff`](@ref):

```julia
f = DiffusionFactor((x = 1, y = 1), pred; prox = ImplicitProx(field_nodes(rng, 2)))
```

Inversion is then [`implicit_infer`](@ref) on the factor's state space with the polarity's
precisions (`Inf` = hard clamp). Compared with RED-Diff it is deterministic, it reports
convergence and stability ([`implicit_solution`](@ref)), its free energy is deterministic, and it
has a backward pass ([`implicit_factor_pullback`](@ref)). `nodes` must have the factor's state
dimension.

`message` chooses what `invert` and `factor_message` return on the target channel:
- `:point` — a `DiracBelief` at the answer;
- `:gaussian` — a `GaussianBelief` from the Laplace approximation at the answer
  ([`laplace_belief`](@ref)): the posterior marginal from `invert`, and from `factor_message`
  the same with the target's own anchor divided out, so that a variable does not count its
  incoming belief twice;
- `:mixture` — a `MixtureBelief`, one Laplace component per basin ([`implicit_mixture`](@ref)).

`λ` weights the prior term ([`ImplicitDiffusion`](@ref)). Left at `nothing`, the
[`DiffusionFactor`](@ref) that receives the inversion chooses it from its predictor's schedule:
[`density_lambda`](@ref)`(schedule, nodes)` for `:gaussian` and `:mixture` messages, whose
covariances are then calibrated in data units, and `1` for `:point` messages. A `λ` given
explicitly is kept; a non-point message whose `λ` is more than a factor 2 from `density_lambda`
warns once that its covariances are off by that ratio.

`tol` is the solver's tolerance. Left at `nothing`, every solve uses [`default_tolerance`](@ref) of its own arithmetic,
``10^{-9}`` in Float64 and about ``3.6\\cdot10^{-6}`` in Float32, which could not reach ``10^{-9}``, and allows for the rounding of
precise evidence (`evidence_ulps` of [`implicit_infer`](@ref)). An explicit `tol` is met by the whole residual.

`evidence` chooses where the precision of a channel comes from:
- `:polarity` — from the polarity. In a graph that means a hard clamp at the mean of each incoming
  belief, and an anchor of precision 1 around 0 on every channel without one;
- `:belief` — from the beliefs. A channel without a belief is free, a Gaussian belief counts with its
  own precision, and a `DiracBelief` is a hard clamp (on the target it is only the starting point).
  Precisions written into the polarity are not read. A belief the solver cannot use as evidence throws:
  one without a mean, or one correlated within a channel. A `MixtureBelief` is evidence too if `message = :mixture`
  and the predictor has an energy: the query runs once for each of its components. Answers that are not stable throw as well.

With `:belief` a mixture message may have components that are improper once the target's own evidence
is divided out. Weights are then undefined, and the message is the one of expectation propagation:
the Gaussian with the moments of the mixture, divided by the evidence, possibly improper. An answer
more than `100spread` wide throws, because then the evidence leaves a direction free.

`nstarts` and `spread` are the random starts of a `:mixture` message ([`implicit_roots`](@ref)).

`generators` are known symmetries of the relation, as skew-symmetric matrices on the full state in the order of the
blocks, for `:mixture` messages with a `DenseSolve()`. A query uses those that its evidence does not break, and an orbit
of answers is then sent as Gaussians along it ([`implicit_mixture`](@ref)).

`batched` and `linsolve` are passed on to [`ImplicitDiffusion`](@ref) and to the solver: one
network call per noise level, and the matrix-free [`KrylovSolve`](@ref) for factors with many
free coordinates.
"""
struct ImplicitProx{T<:Real,L<:AbstractLinearSolve}
    nodes::FieldNodes{T}
    λ::Union{T,Nothing}          # nothing: chosen by the DiffusionFactor (`_resolve_lambda`)
    tol::Union{T,Nothing}        # nothing: `default_tolerance` of the arithmetic of the solve
    maxiters::Int
    step::T
    message::Symbol
    batched::Bool
    linsolve::L
    evidence::Symbol
    nstarts::Int
    spread::T
    generators::Vector{Matrix{T}}
    function ImplicitProx(nodes::FieldNodes{T}, λ::Union{T,Nothing}, tol::Union{T,Nothing}, maxiters::Int, step::T, message::Symbol,
                          batched::Bool, linsolve::L, evidence::Symbol, nstarts::Int, spread::T,
                          generators::Vector{Matrix{T}} = Matrix{T}[]) where {T<:Real,L<:AbstractLinearSolve}
        message in (:point, :gaussian, :mixture) ||
            throw(ArgumentError("message must be :point, :gaussian, or :mixture, got :$message"))
        evidence in (:polarity, :belief) ||
            throw(ArgumentError("evidence must be :polarity or :belief, got :$evidence"))
        isempty(generators) || (message === :mixture && linsolve isa DenseSolve) || throw(ArgumentError(
            "generators are for message = :mixture with a DenseSolve: only there an orbit of answers can be sent"))
        return new{T,L}(nodes, λ, tol, maxiters, step, message, batched, linsolve, evidence, nstarts, spread, generators)
    end
end
ImplicitProx(nodes::FieldNodes{T}; λ = nothing, tol = nothing, maxiters::Integer = 200, step = 0.05,
             message::Symbol = :point, batched::Bool = false,
             linsolve::AbstractLinearSolve = DenseSolve(), evidence::Symbol = :polarity,
             nstarts::Integer = 16, spread = 1.0, generators = ()) where {T} =
    ImplicitProx(nodes, λ === nothing ? nothing : T(λ), tol === nothing ? nothing : T(tol), Int(maxiters), T(step), message, batched, linsolve,
                 evidence, Int(nstarts), T(spread), Matrix{T}[Matrix{T}(A) for A in generators])

# The default λ, chosen once the schedule is known (P12): density_lambda for Gaussian and mixture
# messages, so that their covariances are calibrated, and 1 for point messages, whose answers it
# would otherwise change. An explicit λ is returned as it is.
function _resolve_lambda(prox::ImplicitProx{T}, schedule) where {T}
    λ = prox.λ                                   # one read, so that the test narrows it
    λ === nothing || return λ
    return prox.message === :point ? one(T) : T(density_lambda(schedule, prox.nodes))
end
_with_lambda(prox::ImplicitProx, λ) =
    ImplicitProx(prox.nodes, λ, prox.tol, prox.maxiters, prox.step, prox.message, prox.batched, prox.linsolve,
                 prox.evidence, prox.nstarts, prox.spread, prox.generators)

# The tolerance of one solve (Q54): of a concrete type, so that the solver's keywords infer.
function _resolve_tolerance(prox::ImplicitProx{T}, m, z, ps) where {T}
    tol = prox.tol                               # one read, so that the test narrows it
    return tol === nothing ? T(default_tolerance(m, z, ps)) : tol
end
# The solver sees a number in either case, so it is told whether the tolerance was chosen (Q58).
_resolve_ulps(prox::ImplicitProx) = prox.tol === nothing ? _EVIDENCE_ULPS : 0

# the solver's keyword arguments, as the factor configures them
_solver_kwargs(p::ImplicitProx, m, z, ps) = (tol = _resolve_tolerance(p, m, z, ps), evidence_ulps = _resolve_ulps(p), maxiters = p.maxiters, step = p.step, linsolve = p.linsolve)
