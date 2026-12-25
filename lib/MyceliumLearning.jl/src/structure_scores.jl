# ---------------------------------------------------------------------------
# Scores for comparing structures (S6): the parameters integrated out by Laplace's method, and
# predictions of held-out data.
#
# F(θ) = -log p(D | θ) of a fitted structure falls whenever a part is added. BIC pays for a parameter
# with (log N)/2, whatever the data say about it. Laplace's method reads the curvature of
# J = F - log p(θ) at the fit instead:
#     -log p(D) ≈ J(θ) - ½ gᵀH⁻¹g - (p/2) log 2π + ½ log det H,   g = ∇J, H = ∇²J.
# `predictive_free_energy` needs no prior: F with the targets observed minus F with them free.
#
# See `structure_scores.md`.
# ---------------------------------------------------------------------------

"""
    LaplaceEvidence

What [`laplace_evidence`](@ref) returns. `value` approximates ``-\\log p(D)``, the parameters
integrated out; lower is better. The other fields are its parts: `free_energy` (``F`` at the fit), `logprior`,
`logdet` (of the Hessian of ``F - \\log p(\\theta)``), `nparameters`, `decrement` (``\\frac12 g^\\top H^{-1} g``, the
nats still to be gained by a Newton step; near zero at a fit) and `hessian`.
"""
struct LaplaceEvidence{T<:Real}
    value::T
    free_energy::T
    logprior::T
    logdet::T
    nparameters::Int
    decrement::T
    hessian::Matrix{T}
end
Base.show(io::IO, e::LaplaceEvidence) = print(io, "LaplaceEvidence(", e.value, ": free energy ", e.free_energy,
    ", log prior ", e.logprior, ", ", e.nparameters, " parameters, decrement ", e.decrement, ")")

"""
    laplace_evidence(F, θ; logprior, ad = nothing, ε = nothing, rtol = nothing) -> LaplaceEvidence
    laplace_evidence(g::FactorGraph, ps, st; schedule, logprior, sweeps = 2, ad = nothing, ε = nothing, rtol = nothing)

Laplace's approximation of ``-\\log \\int e^{-F(\\theta)} p(\\theta)\\, d\\theta`` at a fit `θ`: a score for comparing
structures that reads how well the data determine each parameter, where BIC charges ``\\frac12\\log N`` for every one.

The first form takes the free energy `F(θ)` as a function of a vector, the second a graph: its coordinates are the unfrozen
ones of the learnable keys, in the order of `parameter_keys(g)`, and each evaluation runs `sweeps` sweeps of
`schedule` from empty messages. `logprior` is the log density of the prior **with its constants**, of
the vector in the first form and of the tree `ps` in the second. It is required: the evidence does not
exist without a proper prior, and dropping a constant changes the comparison of structures of different sizes.

The Hessian is the central difference (step `ε`) of the gradient, taken with `ad`; for a graph that gradient is the envelope
gradient at messages converged for the changed parameters, so the change of the beliefs is included.
Without `ad` it is a second difference of the values, or for a graph a difference of differences. The default steps follow from
the element type of the parameters, as do the tolerance `rtol` (``\\sqrt{\\epsilon}``) and the accuracy: with ``\\epsilon`` the machine precision,
the relative error of the Hessian is of order ``\\epsilon^{2/3}`` with `ad`, ``\\epsilon^{1/2}`` for second differences and ``\\epsilon^{4/9}`` for a graph without `ad`
(``10^{-3}`` in Float32). Prefer an `ad` in Float32.

`θ` may be a maximum-likelihood fit rather than the mode under the prior: one Newton step is included
(`decrement`). A Hessian that is not positive definite (an eigenvalue at most `rtol` times the largest) is refused: `θ` is not
a minimum, or a direction is undetermined by data and prior. A continuous symmetry of model and prior
together, such as the rotation of two or more factors in factor analysis, is of the second kind; freeze coordinates to fix it. Other
modes are not counted: of ``m`` equivalent ones the value is ``\\log m`` too high.

A graph with nodes that learn a relation not normalised in its data channels is refused, since its ``F`` is no
``-\\log p``; score it by [`predictive_free_energy`](@ref). On a graph with loops ``F`` is the Bethe free energy,
which can prefer a wrong structure for every large amount of data.
"""
function laplace_evidence(F, θ::AbstractVector{<:Real}; logprior, ad = nothing, ε = nothing, rtol = nothing)
    x = float.(θ)
    u = eps(eltype(x))
    J(v) = F(v) - logprior(v)
    H, g = ad === nothing ? _second_differences(J, x, something(ε, u^(1 // 4))) :
        _gradient_differences(v -> LenticulumCore._parameter_gradient(ad, _of_vector, (θ = v,), J).θ, x, something(ε, cbrt(u)))
    return _laplace(F(x), logprior(x), g, H, something(rtol, sqrt(u)))
end
_of_vector(p, J) = J(p.θ)

function laplace_evidence(g::FactorGraph, ps, st; schedule, logprior, sweeps::Int = 2, ad = nothing,
                          ε = nothing, rtol = nothing)
    sweeps >= 1 || throw(ArgumentError("laplace_evidence needs at least one sweep"))
    names = _unnormalised_nodes(g)
    isempty(names) || throw(ArgumentError(
        "laplace_evidence: $(join(first(names, 3), ", ")) learn a relation that is not normalised in its data channels, so the " *
        "free energy is no -log p; freeze the coefficient on the data, or use `predictive_free_energy`"))
    keys_ = parameter_keys(g)
    free = NamedTuple{keys_}(map(k -> _active_indices(_key_node(g, k), _subtree(ps, k)), keys_))
    trained = Tuple(k for k in keys_ if !isempty(free[k]))
    isempty(trained) && throw(ArgumentError("laplace_evidence: the graph has no free parameters"))
    gather(tree) = reduce(vcat, [LenticulumCore._flatten(_subtree(tree, k))[free[k]] for k in trained])
    ends = cumsum([length(free[k]) for k in trained])
    function tree(x)
        subs = map(eachindex(trained)) do i
            k = trained[i]
            r = (i == 1 ? 1 : ends[i - 1] + 1):ends[i]
            return LenticulumCore._unflatten(_replace_coordinates(LenticulumCore._flatten(_subtree(ps, k)), free[k], x[r]), _subtree(ps, k))
        end
        return merge(ps, NamedTuple{trained}(Tuple(subs)))
    end
    function converged(p)
        s = MessageStore(g); stp = st
        for _ in 1:sweeps
            _, stp = sweep!(s, g, schedule, p, stp)
        end
        return s, stp
    end
    x = float.(gather(ps))
    # Without `ad` the gradient is itself a central difference: step δ = u^(1/3), relative error about δ². The outer step
    # balances that error, magnified by 1/h, against its own h².
    u = eps(eltype(x)); δ = cbrt(u)
    prior_gradient(p) = LenticulumCore._parameter_gradient(ad, _of_tree, p, logprior; ε = δ)
    function gradient(x)
        p = tree(x)
        s, stp = converged(p)
        return gather(LenticulumCore.free_energy_gradient(s, g, p, stp; ad, ε = δ)) - gather(prior_gradient(p))
    end
    H, d = _gradient_differences(gradient, x, something(ε, ad === nothing ? u^(2 // 9) : δ))
    p = tree(x)
    s, stp = converged(p)
    return _laplace(first(LenticulumCore.scalar_free_energy(s, g, p, stp)), logprior(p), d, H, something(rtol, sqrt(u)))
end
_of_tree(p, logprior) = logprior(p)

function _gradient_differences(gradient, x, ε)
    n = length(x)
    H = zeros(eltype(x), n, n)
    for i in 1:n
        h = eltype(x)(ε) * max(1, abs(x[i]))
        up, down = copy(x), copy(x)
        up[i] += h; down[i] -= h
        H[:, i] = (gradient(up) - gradient(down)) / (up[i] - down[i])
    end
    return (H + H') / 2, gradient(x)
end
function _second_differences(J, x, ε)
    n = length(x)
    h = [eltype(x)(ε) * max(1, abs(v)) for v in x]
    at(moves...) = (y = copy(x); foreach(((i, δ),) -> y[i] += δ, moves); J(y))
    J0 = J(x)
    H, g = zeros(eltype(x), n, n), zeros(eltype(x), n)
    for i in 1:n
        a, b = at((i, h[i])), at((i, -h[i]))
        H[i, i] = (a - 2J0 + b) / h[i]^2
        g[i] = (a - b) / 2h[i]
        for j in 1:(i - 1)
            H[i, j] = H[j, i] = (at((i, h[i]), (j, h[j])) - at((i, h[i]), (j, -h[j])) -
                                 at((i, -h[i]), (j, h[j])) + at((i, -h[i]), (j, -h[j]))) / (4h[i] * h[j])
        end
    end
    return H, g
end

function _laplace(F, lp, g, H, rtol)
    all(isfinite, H) && isfinite(F) && isfinite(lp) || throw(ArgumentError(
        "laplace_evidence: the free energy, the log prior or a derivative is not finite at the fit"))
    λ, V = LinearAlgebra.eigen(LinearAlgebra.Symmetric(H))
    bad = count(<=(rtol * maximum(abs, λ)), λ)
    bad == 0 || throw(ArgumentError(
        "laplace_evidence: the Hessian has $bad of $(length(λ)) eigenvalues that are not positive (smallest $(first(λ))); the " *
        "parameters are not at a minimum, or data and prior leave a direction undetermined (a symmetry of the model: freeze coordinates to fix it)"))
    p, ld = length(λ), sum(log, λ)
    dec = sum(abs2.(V' * g) ./ λ) / 2
    T = typeof(float(F + lp + ld))
    return LaplaceEvidence{T}(F - lp - dec - p * log(2T(π)) / 2 + ld / 2, F, lp, ld, p, dec, H)
end

"""
    predictive_free_energy(g, ps, st, targets; schedule, sweeps = 2) -> F_joint - F_free

The free energy of `g` with everything observed minus the free energy with the data nodes `targets` removed. Where the graph's free
energies are exact this is ``-\\log p(y \\mid \\text{the other data}, \\theta)`` of the targets' values ``y``, a
**normalised** density in ``y`` also when the factors are not: the second free energy is the normaliser. Given held-out data
(in the state, [`with_data`](@ref Mycelium.with_data), or built into the graph) and parameters
fitted elsewhere, it judges structures without a prior or a parameter count, and it does not reward a relation
that gives up ([LP-022]: with ``A = 0`` the free energy without the targets is ``-\\infty`` or refused).
The plain free energy of held-out data does reward it.

`targets` are names of data nodes or parameter keys (all nodes of a plate that read the key). `schedule` is a function of a graph, such as
[`tree_schedule`](@ref Mycelium.tree_schedule) or [`plate_schedule`](@ref Mycelium.plate_schedule), since the two graphs
differ. The targets of a plate with a weight ([`plate!`](@ref Mycelium.plate!)) must include all its replicas. The variables of the targets must pass messages both ways: connect the factors that predict them
with `Bidirectional()`, not `Absorbing()` (which is refused).
"""
function predictive_free_energy(g::FactorGraph, ps, st, targets; schedule, sweeps::Int = 2)
    wanted = targets isa Symbol ? (targets,) : targets
    nodes = [f for f in g.factors if f.name in wanted || f.params in wanted]
    for t in wanted
        any(f -> f.name === t || f.params === t, nodes) || throw(ArgumentError("predictive_free_energy: no node or key :$t"))
    end
    for f in nodes
        f.factor isa _Observation || throw(ArgumentError("predictive_free_energy: :$(f.name) is not a data node"))
        v = g.edges[only(g.edges_of_factor[f.id])].variable
        for e in g.edges_of_variable[v]
            g.edges[e].factor != f.id && !can_emit(g, e) && throw(ArgumentError(
                "predictive_free_energy: :$(g.factors[g.edges[e].factor].name) only absorbs :$(g.variables[v].name), so it would not " *
                "predict the target; connect it with Bidirectional()"))
        end
    end
    free = _without_factors(g, [f.name for f in nodes])
    return _swept_free_energy(g, ps, st, schedule, sweeps) - _swept_free_energy(free, ps, st, schedule, sweeps)
end
function _swept_free_energy(g, ps, st, schedule, sweeps)
    s, sched = MessageStore(g), schedule(g)
    for _ in 1:sweeps
        _, st = sweep!(s, g, sched, ps, st)
    end
    return first(LenticulumCore.scalar_free_energy(s, g, ps, st))
end
