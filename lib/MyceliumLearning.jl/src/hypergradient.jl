# L9: the derivative of an outer objective through a fitted graph's parameters; see `hypergradient.md`.

"""
    hypergradient(build, ps, λ; outer, schedule, st = NamedTuple(), ad, maxsweeps = 1000, tol = 1e-6, rtol = 1e-10, ε = 1e-6)
        -> (; gradient, response, step)

The gradient with respect to `λ` of ``\\mathcal L(θ^\\star(λ), λ)``, where ``θ^\\star(λ)`` minimises the free energy ``F(θ, λ)`` of the graph `build(λ)` over its learned
parameters, for instance the result of [`fit_em`](@ref): by the implicit function theorem, without repeating the fit.

- `build(λ)` returns the graph for a vector `λ`: prior means and precisions, noise levels, observations. Its structure and parameters must not depend on `λ`. If hyperparameters are
  frozen parameters, it returns `(graph, ps′)` with the tree that replaces those of `ps` in frozen places; the learned entries of `ps′` are ignored.
- `ps` are the parameters at the minimum for this `λ`. The derivative is taken along the entries that are not frozen.
- `outer(ps, λ)` is the outer objective, for example the free energy of held-out data. A graph in it must not freeze a parameter that depends on `λ`: inference stops the derivative there.
- `ad` is a forward-mode backend, `AutoForwardDiff()`, which has to pass through `build`, the inference and `outer`. `nothing` takes central differences with step `ε`.
- `schedule` is run from empty messages until they move by less than `1e-10` (at most `maxsweeps` times), and then as often again, since the derivatives of the messages converge later.

`response` is the matrix ``dθ^\\star/dλ``, a row for each entry of the flat vector of the learned parameters. `step` is the size of the Newton step from `ps` relative to ``1+|θ|``:
how far `ps` is from the minimum, and so the order of the error. Above `tol` it is an error.

Directions that `F` does not depend on (the logits of weights are determined up to a constant) are left out: eigenvalues of the Hessian below `rtol` times the largest. If `outer` depends on such a
direction, or the Hessian has a negative eigenvalue, there is no such derivative, and an `ArgumentError` says so. The Hessian over the parameters is formed, with one inference and
free-energy gradient for every few parameters: this is for tens to hundreds of them.
"""
function hypergradient(build, ps, λ::AbstractVector; outer, schedule, st = NamedTuple(), ad = nothing, maxsweeps::Int = 1000, tol::Real = 1e-6, rtol::Real = 1e-10, ε::Real = 1e-6)
    isempty(λ) && throw(ArgumentError("hypergradient: λ is empty"))
    g, ps = _hyper_graph(build, ps, λ)
    _only_data(g, st) || throw(ArgumentError("hypergradient: factors with a state of their own are not supported"))
    θ0 = LenticulumCore._flatten(ps); active = findall(!iszero, _graph_posmap(g, ps)); n = length(active)
    n > 0 || throw(ArgumentError("hypergradient: the graph has no learned parameters"))
    ctx = (; build, outer, schedule, st, ad, maxsweeps, ε, active, ps, n)
    any(f -> LenticulumCore.isfrozen(f.factor) && !isempty(_subtree(ps, f.params)), g.factors) &&
        throw(ArgumentError("hypergradient: a factor with `isfrozen` and parameters stops their derivative; freeze its node instead"))
    x = [θ0[active]; λ]; T = eltype(x)
    slope = _hyper_slope(x, ps, ctx)                                              # also checks that the messages converge
    D = _hyper_derivative(ad, _hyper_slope, x, ctx); o = vec(_hyper_derivative(ad, _hyper_outer, x, ctx))
    H, B = D[:, 1:n], D[:, n+1:end]; oθ, oλ = o[1:n], o[n+1:end]
    all(isfinite, D) && all(isfinite, o) || throw(ArgumentError("hypergradient: a derivative is not finite"))
    asymmetry = LinearAlgebra.norm(H - H') / max(LinearAlgebra.norm(H), floatmin(T))
    asymmetry <= (ad === nothing ? 1e-3 : max(tol, sqrt(eps(T)))) || throw(ArgumentError("hypergradient: the Hessian is not symmetric (relative $(round(asymmetry; sigdigits = 2))), \
        so the derivatives of the messages have not converged, or the inference is not a stationary point of the free energy. A graph with loops can need damping or another schedule"))
    e = LinearAlgebra.eigen(LinearAlgebra.Symmetric((H + H') / 2)); top = maximum(abs, e.values); cut = max(T(rtol), ad === nothing ? T(1e-6) : zero(T)) * top
    first(e.values) >= -cut || throw(ArgumentError("hypergradient: ps is not a minimum of the free energy: its Hessian has the eigenvalue $(first(e.values)) (largest: $top)"))
    keep = findall(>(cut), e.values); V, N = e.vectors[:, keep], e.vectors[:, setdiff(1:n, keep)]
    loose(M) = LinearAlgebra.norm(N' * M) <= 1e-4 * LinearAlgebra.norm(M)
    loose(oθ) || throw(ArgumentError("hypergradient: outer depends on a direction of the parameters that the free energy does not determine"))
    loose(B) || throw(ArgumentError("hypergradient: the minimum moves without bound along a direction that the free energy does not determine"))
    solve_(M) = V * ((V' * M) ./ e.values[keep])
    step = LinearAlgebra.norm(solve_(slope)) / (1 + LinearAlgebra.norm(θ0[active]))
    step <= tol || throw(ArgumentError("hypergradient: ps is not at the minimum: the Newton step to it is $(round(step; sigdigits = 2)) of 1 + |θ|. Fit to a smaller tolerance (tol = $tol)"))
    response = -solve_(B)
    return (; gradient = oλ + response' * oθ, response, step)
end

# build's graph, and ps with its frozen entries from build
function _hyper_graph(build, ps, λ)
    r = build(λ)
    r isa Tuple || return r, ps
    g, held = r
    LenticulumCore.offset_tree(held) == LenticulumCore.offset_tree(ps) || throw(ArgumentError("hypergradient: the parameters that build returns must have the shape of ps"))
    θ, h = LenticulumCore._flatten(ps), LenticulumCore._flatten(held); T = promote_type(eltype(θ), eltype(h)); learned = findall(!iszero, _graph_posmap(g, ps))
    h = T.(h); h[learned] .= θ[learned]
    return g, LenticulumCore._unflatten(h, ps)
end
# g without its freezes, which stop the derivative inside the inference: here a frozen parameter can depend on λ
function _hyper_thawed(g)
    all(f -> f.freeze == (), g.factors) && return g
    factors = [Mycelium.FactorNode(f.id, f.name, f.factor, (), f.rule, f.params) for f in g.factors]
    return FactorGraph(g.variables, factors, g.edges, g.edges_of_factor, g.edges_of_variable, g.variable_index, g.factor_index, g.plates)
end
# the graph and the parameters at x = (θ, λ)
function _hyper_point(x, ctx)
    λ = x[ctx.n+1:end]; g, p = _hyper_graph(ctx.build, ctx.ps, λ); θ = LenticulumCore._flatten(p); T = promote_type(eltype(x), eltype(θ))
    θ = T.(θ); θ[ctx.active] .= view(x, 1:ctx.n)
    return g, LenticulumCore._unflatten(θ, ctx.ps), λ
end
# ∇_θ F with the beliefs minimised out: at converged messages the envelope gradient
function _hyper_slope(x, _, ctx)
    g, p, _ = _hyper_point(x, ctx); g = _hyper_thawed(g); s = MessageStore(g); sweep() = first(sweep!(s, g, ctx.schedule, p, ctx.st))
    k = findfirst(_ -> sweep() <= 1e-10, 1:ctx.maxsweeps)
    k === nothing && throw(ArgumentError("hypergradient: the messages have not converged after $(ctx.maxsweeps) sweeps"))
    foreach(_ -> sweep(), 1:k)
    return LenticulumCore._flatten(_envelope_gradient(s, g, p, ctx.st; ctx.ad, ctx.ε))[ctx.active]
end
_hyper_outer(x, _, ctx) = ((_, p, λ) = _hyper_point(x, ctx); [ctx.outer(p, λ)])
function _hyper_derivative(ad, f, x, ctx)
    J = LenticulumCore._graph_jacobian(ad, f, x, ctx.ps, ctx; ctx.ε)
    return J === nothing ? zeros(eltype(x), length(f(x, ctx.ps, ctx)), length(x)) : J
end
