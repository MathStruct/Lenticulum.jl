# ---------------------------------------------------------------------------
# Which derivative? (L36)
#
# A query has a start, a solver, one or more answers and a loss on them. "The derivative of the loss" can mean that of
#   branch        ℓ(z★(q)), on the smooth branch of roots through one answer            what `implicit_pullback` computes
#   unrolled      ℓ(z_K(q)), after K steps of an iteration from a fixed start
#   expectation   Σ_k w_k(q) ℓ(z★_k(q)), with the Laplace weights of `implicit_mixture`, which move with the query
#   observable    the value that ℓ has on a whole orbit of answers
# They are derivatives of different functions, and each exists where another does not. Here the caller names one. Every result carries the value of
# the function that was differentiated, so finite differences of `value` are its reference. Definitions and exact values: `derivatives.md`.
# ---------------------------------------------------------------------------

"""
    DerivativePolicy

What a gradient through inference is the derivative of: [`BranchDerivative`](@ref), [`UnrolledDerivative`](@ref),
[`ExpectationDerivative`](@ref) or [`ObservableDerivative`](@ref). Passed to [`implicit_gradient`](@ref).
"""
abstract type DerivativePolicy end

"""
    BranchDerivative(; select = :only, within = 1e-3, allow_unstable = false)

The derivative of ``\\ell(z^\\star(q))`` along the smooth branch of roots through one answer, as [`implicit_pullback`](@ref) computes it.
The other answers, and their weights, do not enter.

`select` says which answer, if [`implicit_gradient`](@ref) is given several:
- `:only`: there must be one; several are refused, since the choice would be silent;
- `:lowest_energy`: the one with the lowest energy of the query (the relation needs an energy);
- `:lowest_loss`: the one with the smallest loss, the usual choice for a target with several valid answers.

The value of a selected answer jumps (`:lowest_energy`) or has a kink (`:lowest_loss`) where two answers tie. The result has the `margin`: the
first-order estimate of the smallest relative change of `z₀`, `ρ` or `ps` (relative to one plus its norm) that changes the selection. Within the solver's tolerance
of a tie the gradient is refused, and below `within` there is a warning. Only the answers given are compared.

`allow_unstable` is that of [`implicit_pullback`](@ref).
"""
struct BranchDerivative <: DerivativePolicy
    select::Symbol
    within::Float64
    allow_unstable::Bool
    function BranchDerivative(; select::Symbol = :only, within::Real = 1e-3, allow_unstable::Bool = false)
        select in (:only, :lowest_energy, :lowest_loss) ||
            throw(ArgumentError("select must be :only, :lowest_energy or :lowest_loss, got :$select"))
        within >= 0 || throw(ArgumentError("within must not be negative, got $within"))
        return new(select, within, allow_unstable)
    end
end

"""
    UnrolledDerivative(steps; step = 0.05)

The derivative of ``\\ell(z_K)``, where ``z_{k+1} = z_k - \\texttt{step}\\cdot r_F(z_k)`` is the descent along the residual, taken `steps` times from a start that
is held fixed. It is exact for this truncated map, root or not, and says nothing about the answer that the map is on its way to: at a fold it is finite and
grows with `steps`. [`implicit_infer`](@ref) takes other steps (Newton or trust region), so this is not the derivative of its iterates.
"""
struct UnrolledDerivative <: DerivativePolicy
    steps::Int
    step::Float64
    function UnrolledDerivative(steps::Integer; step::Real = 0.05)
        steps >= 0 || throw(ArgumentError("steps must not be negative, got $steps"))
        step > 0 && isfinite(step) || throw(ArgumentError("step must be positive and finite, got $step"))
        return new(steps, step)
    end
end

"""
    ExpectationDerivative(; unique_tol = 1e-3)

The derivative of ``\\sum_k w_k\\,\\ell(z_k)`` over the answers given, with the Laplace weights ``w_k \\propto e^{-E(z_k)}\\det(\\Sigma_k)^{1/2}`` of
[`implicit_mixture`](@ref). Both the answers and the weights move:

```math
\\sum_k w_k\\,\\nabla\\ell(z_k)\\cdot dz_k + \\sum_k w_k\\,(\\ell(z_k) - \\bar\\ell)\\;d\\log w_k .
```

The second sum is missing in the average of the branch derivatives. `ℓ` is taken at the answers, not averaged over the Gaussian around each. The sum is
over the answers given ([`implicit_roots`](@ref)): one that is missing changes the value and the gradient, and is not noticed. Two answers that differ by less than `unique_tol` on the free
coordinates (relative to one plus their norm) are refused, since one answer would count twice. The relation needs an energy.

The slope of the determinant comes from central differences. There is a warning if halving their step changes the gradient by more than 1 %, as where the curvature changes
over a small part of the answer's standard deviation.
"""
struct ExpectationDerivative <: DerivativePolicy
    unique_tol::Float64
    function ExpectationDerivative(; unique_tol::Real = 1e-3)
        unique_tol >= 0 && isfinite(unique_tol) || throw(ArgumentError("unique_tol must be finite and not negative, got $unique_tol"))
        return new(unique_tol)
    end
end

"""
    ObservableDerivative(generators; wrt = (:z₀, :ρ, :ps), representatives = 3)

The derivative of a loss that has one value on a whole orbit of answers, under the rotations ``e^{tA}`` of the `generators` (as in [`implicit_infer`](@ref)).
No point of the orbit is selected.

That needs a loss that is invariant on the orbit, and parameters that keep the symmetry when they move. Both are tested at `representatives` other points of the orbit:
the loss must have the same value there, and the cotangents of the inputs in `wrt` must be the same. Otherwise an `ArgumentError` names what
differs. Agreement is no proof. Name in `wrt` only the inputs whose gradient is needed; the others are `nothing` in the result. Soft evidence on a
rotated coordinate, for example, breaks the symmetry when its target moves, so `:z₀` is refused there while `:ps` may be fine.
"""
struct ObservableDerivative{G} <: DerivativePolicy
    generators::G
    wrt::Vector{Symbol}
    representatives::Int
    function ObservableDerivative(generators::G; wrt = (:z₀, :ρ, :ps), representatives::Integer = 3) where {G}
        isempty(generators) && throw(ArgumentError("an observable derivative needs the generators of the orbit; without a symmetry use BranchDerivative()"))
        names = wrt isa Symbol ? [wrt] : collect(Symbol, wrt)
        !isempty(names) && all(in((:z₀, :ρ, :ps)), names) || throw(ArgumentError("wrt must name some of :z₀, :ρ and :ps, got $wrt"))
        representatives >= 1 || throw(ArgumentError("one other representative is needed at least, got $representatives"))
        return new{G}(generators, names, representatives)
    end
end

"""
    implicit_gradient([policy::DerivativePolicy = BranchDerivative()], m, loss, at, z₀, ρ, ps, st; linsolve = DenseSolve(), check_root = true)
        -> (; value, z₀, ρ, ps, …)

The value of a loss of a query's answer and its gradient with respect to the targets and clamps `z₀`, the precisions `ρ` and the parameters `ps`, for the meaning of
"derivative" that `policy` names. `value` is the function whose derivative the others are. `loss(z)` returns ``(\\ell(z), \\nabla\\ell(z))`` on the full state.

| policy | `at` | derivative of | also returned |
|---|---|---|---|
| [`BranchDerivative`](@ref) | an [`ImplicitSolution`](@ref), or several with `select` | ``\\ell(z^\\star)`` on one branch | `selected`, `margin` |
| [`UnrolledDerivative`](@ref) | the start, a vector | ``\\ell(z_K)`` after `K` descent steps | `z`, `residual`, `start` (the gradient in the start) |
| [`ExpectationDerivative`](@ref) | several solutions | ``\\sum_k w_k\\ell(z_k)`` | `weights` |
| [`ObservableDerivative`](@ref) | one solution | ``\\ell`` on its orbit | |

Where the named derivative does not exist, or cannot be told from one that does not, there is an `ArgumentError` and no number: a singular, unstable or non-converged
answer, a tie of the selection, a readout or a parameter that breaks the symmetry, weights without an energy. `linsolve` and `check_root` go
to [`implicit_pullback`](@ref), whose limits hold here too: with [`KrylovSolve`](@ref) a singular Jacobian can pass. The expectation needs `DenseSolve()`,
and the unrolled derivative uses neither.

Without a policy it is the branch derivative, the same numbers as `implicit_pullback`, and several answers are refused.

```julia
roots, st = implicit_roots(m, z₀, ρ, ps, st)
loss(z) = (sum(abs2, z .- y) / 2, z .- y)
g = implicit_gradient(BranchDerivative(select = :lowest_loss), m, loss, roots, z₀, ρ, ps, st)
g = implicit_gradient(ExpectationDerivative(), m, loss, roots, z₀, ρ, ps, st)
```
"""
implicit_gradient(m::AbstractImplicitRelation, loss, at, z₀, ρ, ps, st; kwargs...) =
    implicit_gradient(BranchDerivative(), m, loss, at, z₀, ρ, ps, st; kwargs...)

_answers(sol::ImplicitSolution) = [sol]
_answers(sols::AbstractVector{<:ImplicitSolution}) = isempty(sols) ? throw(ArgumentError("implicit_gradient: no answer was given")) : sols
_answers(at) = throw(ArgumentError("implicit_gradient: this policy needs solutions of `implicit_infer` or `implicit_roots`, got a $(typeof(at))"))

function _loss_at(loss, z)
    ℓ, z̄ = loss(z)
    length(z̄) == length(z) || throw(DimensionMismatch("the loss returned a gradient of length $(length(z̄)) for a state of length $(length(z))"))
    return (float(ℓ), _fresh(z̄))                             # the caller may fill one buffer, and the loss is asked for several answers
end
_fresh(z̄::AbstractArray) = float.(z̄)
_fresh(z̄) = float.(collect(z̄))                                # a tuple

# --- the branch, and its selection ---

function implicit_gradient(policy::BranchDerivative, m::AbstractImplicitRelation, loss, at, z₀, ρ, ps, st;
                           linsolve::AbstractLinearSolve = DenseSolve(), check_root::Bool = true)
    sols = _answers(at)
    policy.select === :only && length(sols) > 1 && throw(ArgumentError(
        "implicit_gradient: $(length(sols)) answers and no rule to select one. Pass one of them, `BranchDerivative(select = :lowest_energy)` or " *
        "`(select = :lowest_loss)`, or `ExpectationDerivative()` for their weighted mean"))
    foreach(s -> _require_root(s, policy.allow_unstable), sols)
    losses = [_loss_at(loss, s.z) for s in sols]
    pull(k, check) = implicit_pullback(m, sols[k], z₀, ρ, last(losses[k]), ps, st; linsolve, check_root = check && check_root, policy.allow_unstable)
    policy.select === :lowest_energy && _require_energy(m, "the answer of lowest energy")
    length(sols) == 1 && return (; value = first(only(losses)), pull(1, true)..., selected = 1, margin = Inf)
    policy.select === :lowest_loss && return _lowest(policy, map(first, losses), losses, pull, (k, g) -> [j == k ? g : pull(j, false) for j in eachindex(sols)],
                                                     m, z₀, ρ, ps)                                  # the other gradients for the margin only
    return _lowest(policy, _root_energies(m, sols, z₀, ρ, ps, st), losses, pull, (_, _) -> [_energy_slope(m, s.z, z₀, ρ, ps, st) for s in sols], m, z₀, ρ, ps)
end
# the answer where `heights` is lowest; `slopes_of(k, g)` are the gradients of the heights, where g is that of the loss at the selected answer k
function _lowest(policy, heights, losses, pull::P, slopes_of::S, m, z₀, ρ, ps) where {P,S}
    k = argmin(heights)
    g = pull(k, true)
    slopes = slopes_of(k, g)
    margin = Inf
    for j in eachindex(heights)
        j == k || (margin = min(margin, _tie_distance(heights[j] - heights[k], slopes[j], slopes[k], z₀, ρ, ps)))
    end
    _judge_margin(margin, 10 * default_tolerance(m, z₀, ps), policy)
    return (; value = first(losses[k]), g..., selected = k, margin)
end

function _require_root(sol, allow_unstable = false)
    sol.converged || throw(ArgumentError("implicit_gradient: an answer did not converge (residual $(sol.residual)), so it is no root and has no branch. " *
                                         "Solve again, or ask for an UnrolledDerivative"))
    sol.stable || allow_unstable || throw(_unstable_root_error(false))
    return nothing
end
_require_energy(m, what) = _has_energy(m) || throw(ArgumentError(
    "implicit_gradient: $what needs a relation with an energy; the field alone gives the answers no relative heights"))

# The relative change of an input after which two answers tie, to first order in the gap; the smallest over the inputs. A gap of zero is a tie even if the slopes agree.
function _tie_distance(gap, a, b, z₀, ρ, ps)
    gap > 0 || return 0.0
    finite = map(r -> isinf(r) ? zero(r) : r, ρ)
    return min(_reach(gap, a.z₀, b.z₀, z₀), _reach(gap, a.ρ, b.ρ, finite), _reach(gap, a.ps, b.ps, ps))
end
function _reach(gap, a, b, x)
    slope = _tree_norm(_axpy(-1, a, b))
    return iszero(slope) ? Inf : Float64(gap) / slope / (1 + _tree_norm(x))
end
function _judge_margin(margin, tie, policy)
    said = "implicit_gradient: a relative change of the query or the parameters by about $(round(margin; sigdigits = 2)) changes the selected answer ($(policy.select))"
    margin > tie || throw(ArgumentError(
        "$said, so two answers tie within the solver's tolerance and the selected answer has no derivative here. ExpectationDerivative() has one, " *
        "and BranchDerivative() with one answer that of its branch"))
    margin < policy.within && @warn "$said; the gradient holds on this side of the change only. `within` sets the distance of this warning"
    return nothing
end

# --- the unrolled iteration ---

function implicit_gradient(policy::UnrolledDerivative, m::AbstractImplicitRelation, loss, at, z₀, ρ, ps, st;
                           linsolve::AbstractLinearSolve = DenseSolve(), check_root::Bool = true)
    at isa AbstractVector{<:Number} || throw(ArgumentError("implicit_gradient: an UnrolledDerivative needs the start of the iteration, a vector, got a $(typeof(at))"))
    length(at) == length(z₀) || throw(DimensionMismatch("the start has $(length(at)) coordinates, the query $(length(z₀))"))
    free = .!isinf.(ρ)
    # the iteration runs in the widest type of the start, the query and the field
    start = Vector{float(promote_type(eltype(at), eltype(z₀), _precision_eltype(ρ)))}(at)
    start[.!free] .= z₀[.!free]                               # before the field is asked: it need not be defined at the clamped part of `at`
    probe, = implicit_residual(m, start, z₀, ρ, ps, st)
    T = promote_type(eltype(start), eltype(probe))
    z = Vector{T}(start)
    s = convert(T, policy.step)
    path = [z]                                                # the state is needed at every step of the way back
    for _ in 1:policy.steps
        r, = implicit_residual(m, path[end], z₀, ρ, ps, st)
        push!(path, path[end] .- s .* r)                      # r is zero on the clamped coordinates
    end
    all(isfinite, path[end]) || throw(ArgumentError("implicit_gradient: the iteration diverged within $(policy.steps) steps; take a smaller `step`"))
    value, z̄ = _loss_at(loss, path[end])
    v = Vector{promote_type(T, eltype(z̄))}(z̄)                                   # the cotangent of the current state; its clamped part is that of z₀
    z̄₀, ρ̄, ps̄ = zero(v), zero(v), _zero(ps)
    for k in policy.steps:-1:1
        zk, λ = path[k], ifelse.(free, .-s .* v, zero(eltype(v)))
        v = v .+ prior_vjp(m, zk, λ, ps, st)
        v[free] .+= ρ[free] .^ 2 .* λ[free]
        z̄₀[free] .-= ρ[free] .^ 2 .* λ[free]
        ρ̄[free] .+= 2 .* ρ[free] .* (zk[free] .- z₀[free]) .* λ[free]
        ps̄ = _axpy(1, _params_cotangent(m, zk, λ, ps, st), ps̄)
    end
    z̄₀[.!free] .= v[.!free]
    residual = norm(first(implicit_residual(m, path[end], z₀, ρ, ps, st)))
    return (; value, z₀ = z̄₀, ρ = ρ̄, ps = ps̄, z = path[end], residual, start = ifelse.(free, v, zero(eltype(v))))
end

# --- the expectation over the answers ---

function implicit_gradient(policy::ExpectationDerivative, m::AbstractImplicitRelation, loss, at, z₀, ρ, ps, st;
                           linsolve::AbstractLinearSolve = DenseSolve(), check_root::Bool = true)
    _require_energy(m, "an expectation over the answers")
    linsolve isa DenseSolve || throw(ArgumentError("implicit_gradient: an ExpectationDerivative needs DenseSolve(): the weights contain determinants"))
    sols = _answers(at)
    foreach(_require_root, sols)
    free = .!isinf.(ρ)
    for j in eachindex(sols), i in 1:(j - 1)
        # on the free coordinates: a large clamp says nothing about how far apart two answers are
        norm(sols[i].z[free] .- sols[j].z[free]) <= policy.unique_tol * (1 + norm(sols[j].z[free])) && throw(ArgumentError(
            "implicit_gradient: answer $j is there twice up to `unique_tol`, so its weight would count twice; `implicit_roots` removes duplicates"))
    end
    factors = [_curvature_factor(m, s.z, ρ, free, ps, st) for s in sols]
    logw = -_root_energies(m, sols, z₀, ρ, ps, st) .- [LinearAlgebra.logdet(C) / 2 for C in factors]
    masses = exp.(logw .- maximum(logw))
    w = masses ./ sum(masses)
    losses = [_loss_at(loss, s.z) for s in sols]
    # Only differences between the answers move the weights. What they share is taken off before it is multiplied: the coefficients below add up to zero with a
    # rounding error only, which a large common slope of the energies would show. The reference is the heaviest answer.
    top = argmax(w)
    above = [first(l) - first(losses[top]) for l in losses]
    mean_above = sum(w .* above)
    value = first(losses[top]) + mean_above
    slopes = [_energy_slope(m, s.z, z₀, ρ, ps, st) for s in sols]
    bends = [_half_logdet_slope(m, s.z, ρ, C, free, ps, st) for (s, C) in zip(sols, factors)]
    parts = map(eachindex(sols)) do k
        c = w[k] * (above[k] - mean_above)                                                      # ∂value/∂log w_k
        bend, slope = bends[k].slope, _axpy(-1, slopes[top], slopes[k])
        b = implicit_pullback(m, sols[k], z₀, ρ, w[k] .* last(losses[k]) .- c .* bend.z, ps, st; linsolve, check_root)
        # the energy is stationary in the free coordinates, so only its explicit dependence on the inputs is left
        direct = _axpy(1, slope, _axpy(-1, _inputs(bends[top].slope), _inputs(bend)))
        _axpy(-c, direct, b)
    end
    g = reduce((a, b) -> _axpy(1, a, b), parts)
    errors = map(eachindex(sols)) do k                                                       # the same with the change of the slope in place of the slope
        c, change = w[k] * (above[k] - mean_above), bends[k].change
        b = implicit_pullback(m, sols[k], z₀, ρ, -c .* change.z, ps, st; linsolve, check_root = false)
        _axpy(-c, _axpy(-1, _inputs(bends[top].change), _inputs(change)), b)
    end
    _judge_differences(g, reduce((a, b) -> _axpy(1, a, b), errors), parts)
    return (; value, g..., weights = w)
end
_inputs(slope) = (z₀ = zero(slope.z), ρ = slope.ρ, ps = slope.ps)

# Is the slope of the determinants good enough? `change` is what halving the step of its differences does to the gradient, about three times the error that is left. Where the
# answers' parts cancel, what is left is rounding, of size eps^(2/3) of them, and raises no alarm.
function _judge_differences(g, change, parts)
    for name in keys(g)
        size_, moved = _tree_norm(getproperty(g, name)), _tree_norm(getproperty(change, name))
        rounding = 4 * eps(float(eltype(g.z₀)))^(2 / 3) * sum(p -> _tree_norm(getproperty(p, name)), parts)
        moved <= max(0.01 * size_, rounding) || @warn "implicit_gradient: the slope of the Laplace weights is not resolved: halving the step of its differences changes the gradient in $name by " *
            "$(round(100 * moved / size_; sigdigits = 2)) %. The curvature changes within a small part of an answer's width; work in Float64. Laplace's weights may mean little there too"
    end
    return nothing
end

function _curvature_factor(m, z, ρ, free, ps, st)
    J = prior_jacobian(m, z, ps, st; coords = free) .+ Diagonal(ρ[free] .^ 2)
    C = LinearAlgebra.cholesky(Symmetric((J .+ J') ./ 2); check = false)
    LinearAlgebra.issuccess(C) || throw(ArgumentError(
        "implicit_gradient: the curvature is not positive definite at an answer, so it has no weight (a fold, or an orbit of answers)"))
    return C
end

# The partial derivatives of the query's energy at z in the inputs, at fixed free coordinates: dE/d(input) at a root.
function _energy_slope(m, z, z₀, ρ, ps, st)
    free = .!isinf.(ρ)
    g, = prior_field(m, z, ps, st)
    d = z .- z₀
    D = ifelse.(free, ρ, zero(eltype(ρ)))
    return (z₀ = ifelse.(free, .-D .^ 2 .* d, g), ρ = D .* d .^ 2, ps = _energy_cotangent(m, z, ps, st))
end

# The derivative of ½ log det H, H = J_FF, in the state, the precisions and the parameters. With H⁻¹ = Σ_i l_i l_iᵀ it is ½ Σ_i l_iᵀ dJ l_i, and since J is the
# Hessian of an energy, ∂(lᵀJl)/∂z is the derivative of J(z)l in the direction l, and ∂(lᵀJl)/∂θ that of ∂(l·g(z))/∂θ. Both are central differences along
# l, whose length is a standard deviation of the answer: the step is a small fraction of it, larger where the rounding of z asks for it. Returned are the slope
# with half that step and its `change` from the whole one, which says whether the step was small enough.
function _half_logdet_slope(m, z, ρ, C, free, ps, st)
    L = Matrix(inv(C.U))
    T = eltype(L)
    whole, half = (z = zeros(T, length(z)), ps = _zero(ps)), (z = zeros(T, length(z)), ps = _zero(ps))
    for l in eachcol(L)
        u = zeros(T, length(z))
        u[free] .= l
        h = min(cbrt(eps(T) * max(one(T), T(norm(z) / norm(u)))), T(0.1))
        whole = _axpy(1, _curvature_slope(m, z, u, h, ps, st), whole)
        half = _axpy(1, _curvature_slope(m, z, u, h / 2, ps, st), half)
    end
    ρ̄ = zeros(T, length(z))
    ρ̄[free] .= ρ[free] .* vec(sum(abs2, L; dims = 2))                                        # exact, so it has no change
    change = _axpy(-1, half, whole)
    return (slope = (z = half.z, ρ = ρ̄, ps = half.ps), change = (z = change.z, ρ = zero(ρ̄), ps = change.ps))
end
# half the derivative of uᵀJu in the state and in the parameters
function _curvature_slope(m, z, u, h, ps, st)
    up, down = z .+ h .* u, z .- h .* u
    return (z = (prior_vjp(m, up, u, ps, st) .- prior_vjp(m, down, u, ps, st)) ./ 4h,
            ps = _scaled_tree(1 / 4h, _axpy(-1, _params_cotangent(m, down, u, ps, st), _params_cotangent(m, up, u, ps, st))))
end
_scaled_tree(a, x) = _axpy(a, x, _zero(x))

# ∂U/∂θ of the relation's energy at fixed z. `prior_vjp` and `_params_cotangent` give derivatives of ∇U only.
function _energy_cotangent(m::AbstractImplicitRelation, z, ps, st)
    _hasparams(ps) && throw(ArgumentError("implicit_gradient: the derivative of the energy of a $(nameof(typeof(m))) in its parameters is not implemented"))
    return _zero(ps)
end
function _energy_cotangent(m::ImplicitDiffusion, z, ps, st)
    ps̄ = _zero(ps)
    _hasparams(ps) || return ps̄
    s = m.predictor.schedule
    for k in eachindex(m.nodes.t)
        t = m.nodes.t[k]
        c = m.nodes.w[k] * m.λ * sigma(s, t)^2 / alpha(s, t)^2                       # as in `_node_energy`
        ps̄ = _axpy(c, _node_energy_cotangent(m, _node_input(m, z, k), t, ps, st), ps̄)
    end
    return ps̄
end
_energy_cotangent(m::ProductRelation, z, ps, st) =
    Tuple(_axpy(m.weights[i], _energy_cotangent(m.relations[i], z[m.coords[i]], ps[i], st[i]), _zero(ps[i])) for i in eachindex(m.relations))

# E = -log p_t(x), whose derivative in μ_j is -γ_j α (x - αμ_j)/v
function _node_energy_cotangent(m::ImplicitDiffusion{<:NoisePredictor{<:GaussianMixtureEps}}, x, t, ps, st)
    p = _mixture_parts(m.predictor.model, x, _mixture_times(m, t), ps.μ)
    return (μ = .-p.a .* p.U .* p.γ',)
end
function _node_energy_cotangent(m::ImplicitDiffusion{<:NoisePredictor{<:EnergyNetwork}}, x, t, ps, st)
    p = m.predictor
    τ = _times(p, x, _node_times(m, t))
    return _ondevice(p) ? _energy_params(p.ad, _local(p), _to(p, x), _to(p, τ), ps, st) : _energy_params(p.ad, p, x, τ, ps, st)
end
_energy_params(ad, p, x, t, ps, st) = _no_energy_ad(ad)          # implemented by the DifferentiationInterface extension

# --- an observable of an orbit ---

function implicit_gradient(policy::ObservableDerivative, m::AbstractImplicitRelation, loss, at, z₀, ρ, ps, st;
                           linsolve::AbstractLinearSolve = DenseSolve(), check_root::Bool = true)
    sols = _answers(at)
    length(sols) == 1 || throw(ArgumentError("implicit_gradient: an ObservableDerivative is that of one orbit; $(length(sols)) answers were given"))
    sol = only(sols)
    _require_root(sol)
    generators = policy.generators
    value, z̄ = _loss_at(loss, sol.z)
    g = implicit_pullback(m, sol, z₀, ρ, z̄, ps, st; linsolve, generators, check_root)
    T = float(eltype(sol.z))
    tol = T(_orbit_tol(m, sol.z, ps))
    rng = Random.Xoshiro(0)
    for _ in 1:policy.representatives
        turn = exp(sum(A -> (T(π) * randn(rng, T) / max(norm(A), eps(T))) .* Matrix{T}(A), generators))
        other = _turned(m, sol, turn, z₀, ρ, ps, st, tol)
        value′, z̄′ = _loss_at(loss, other.z)
        # relative to the loss and to what it takes to move it: a loss has no scale of its own
        abs(value′ - value) <= tol * (abs(value) + max(norm(z̄), norm(z̄′)) * norm(sol.z)) || throw(ArgumentError(
            "implicit_gradient: the loss is $value at the answer and $value′ elsewhere on its orbit, so it is no observable of the orbit: its derivative depends on the point chosen"))
        g′ = implicit_pullback(m, other, z₀, ρ, z̄′, ps, st; linsolve, generators, check_root)
        for name in policy.wrt
            a, b = getproperty(g, name), getproperty(g′, name)
            size_ = max(_tree_norm(a), _tree_norm(b))
            _tree_norm(_axpy(-1, a, b)) <= tol * (size_ + norm(z̄)) || throw(ArgumentError(
                "implicit_gradient: the gradient in $name depends on the point of the orbit, so $name breaks the symmetry when it moves and the observable has no derivative in it. " *
                "Leave it out of `wrt`, or pair the cotangent of `implicit_pullback` with changes that keep the symmetry only"))
        end
    end
    pick(name) = name in policy.wrt ? getproperty(g, name) : nothing
    return (; value, z₀ = pick(:z₀), ρ = pick(:ρ), ps = pick(:ps))
end

# The answer turned along its orbit. It must be a root too: `orbit_tangents` tests the symmetry at one point only.
function _turned(m, sol, turn, z₀, ρ, ps, st, tol)
    z = turn * sol.z
    r, = implicit_residual(m, z, z₀, ρ, ps, st)
    r₀, = implicit_residual(m, sol.z, z₀, ρ, ps, st)
    free = .!isinf.(ρ)
    probe = randn(Random.Xoshiro(1), eltype(z), count(free))
    slope = norm(_free_operators(m, z, ρ, ps, st).J(probe)) / norm(probe)
    norm(r) <= 2 * norm(r₀) + tol * slope * norm(z) || throw(ArgumentError(
        "implicit_gradient: the answer turned by the generators is no root (residual $(norm(r))), so the relation does not have this symmetry"))
    return ImplicitSolution(z, norm(r), sol.iters, sol.converged, sol.stable)
end

# parameter trees of a product are tuples
_axpy(a, x::Tuple, y::Tuple) = map((xi, yi) -> _axpy(a, xi, yi), x, y)
_zero(x::Tuple) = map(_zero, x)
# The norm of a parameter tree. `norm` scales, so squares of small Float32 numbers do not vanish. Not `sum` over the tree, whose recursion does not infer.
_tree_norm(x::Union{NamedTuple,Tuple}) = foldl(hypot, map(_tree_norm, Tuple(values(x))); init = 0.0)
_tree_norm(x::AbstractArray) = Float64(norm(x))
_tree_norm(x::Number) = Float64(abs(x))
