# L9: the derivative of an outer objective through a fitted graph's parameters; see `hypergradient.md`.

"""
    hypergradient(build, ps, λ; outer, schedule, st = NamedTuple(), ad, damping = 0.0, maxsweeps = 1000, tol = 1e-6, rtol = 1e-10, ε = 1e-6)
        -> (; gradient, response, step)

The gradient with respect to `λ` of ``\\mathcal L(θ^\\star(λ), λ)``, where ``θ^\\star(λ)`` minimises the free energy ``F(θ, λ)`` of the graph `build(λ)` over its learned
parameters, for instance the result of [`fit_em`](@ref): by the implicit function theorem, without repeating the fit.

- `build(λ)` returns the graph for a vector `λ`: prior means and precisions, noise levels, observations. Its structure and parameters must not depend on `λ`. If hyperparameters are
  frozen parameters, it returns `(graph, ps′)` with the tree that replaces those of `ps` in frozen places; the learned entries of `ps′` are ignored.
- `ps` are the parameters at the minimum for this `λ`. The derivative is taken along the entries that are not frozen.
- `outer(ps, λ)` is the outer objective, for example the free energy of held-out data. A graph in it must not freeze a parameter that depends on `λ`: inference stops the derivative there.
- `ad` is a forward-mode backend, `AutoForwardDiff()`, which has to pass through `build`, the inference and `outer`. `nothing` takes central differences, and needs `Float64`: with step `ε` (times ``1+|x|``) for first derivatives and
  `ε^(2/3)` and twice that for second ones, `1e-4` and `2e-4` by default. `build` is called at `λ` moved by these steps, so a small variance in `λ` needs a smaller `ε`, or `ad`.
- `schedule` is run from empty messages, with `damping`, until they move by less than `1e-10` (in `Float32` `5e-7`), and then until doubling the number of further sweeps no longer changes the derivatives, since these
  converge later than the messages. More than `maxsweeps` sweeps are an error in either part.

`response` is the matrix ``dθ^\\star/dλ``, a row for each learned entry of the flat vector of `ps`. `step` is the Newton step from `ps`, the largest of its entries relative to ``1+|θ_i|``:
how far `ps` is from the minimum, and so the order of the error. Above `tol` it is an error.

Directions that `F` does not depend on (the logits of weights are determined up to a constant) are left out: eigenvalues below `rtol` (at least `10n` rounding units; by differences at least `1e-6`) of the largest, or below ten times the measured error of the Hessian (which by differences must then be below `1e-5` of the largest), after the Hessian is scaled to a diagonal of ones, so that parameters
of different size do not hide each other. A parameter whose own curvature is below that part of the largest (in `Float32` 4 rounding units, `5e-7`) is not scaled and so left out. If `outer` or `F` has a slope along such a
direction, or the Hessian has an eigenvalue further below zero than that, there is no such derivative, and an `ArgumentError` says so. The slope of `F` is
compared with `tol` itself, in units of `F` per unit of the parameter, so a slope below it passes: pass a smaller `tol` for a free energy on a small scale. How `λ` tilts `F` along such a direction is compared with all that this entry of `λ` does to the slope, and passes below
about `1e-8` of it (by differences `1e-4`). Refused are also graphs with a [`StraightThroughFactor`](@ref), whose derivative is not that of its value, and factors whose term is taken at fixed messages (`held` in
[`gradient_semantics`](@ref)). Detached edges and frozen parameters stop no derivative here. The Hessian over the parameters is formed, with one inference and
free-energy gradient for every few parameters: this is for tens to hundreds of them.
"""
function hypergradient(build, ps, λ::AbstractVector; outer, schedule, st = NamedTuple(), ad = nothing, damping::Real = 0.0, maxsweeps::Int = 1000, tol::Real = 1e-6, rtol::Real = 1e-10, ε::Real = 1e-6)
    isempty(λ) && throw(ArgumentError("hypergradient: λ is empty"))
    g, ps = _hyper_graph(build, ps, λ)
    _only_data(g, st) || throw(ArgumentError("hypergradient: factors with a state of their own are not supported"))
    θ0 = LenticulumCore._flatten(ps); active = findall(!iszero, _graph_posmap(g, ps)); n = length(active)
    n > 0 || throw(ArgumentError("hypergradient: the graph has no learned parameters"))
    T = argmax(eps, (float(eltype(θ0)), float(eltype(λ))))                          # the coarser of the two
    ad === nothing && eps(T) > 1e-12 && throw(ArgumentError("hypergradient: second derivatives by differences need Float64, not $T; pass ad = AutoForwardDiff()"))
    S = float(promote_type(eltype(θ0), eltype(λ)))
    S <: AbstractFloat && !(S <: Union{Float16,Float32,Float64}) && !hasmethod(LinearAlgebra.eigen!, Tuple{LinearAlgebra.Symmetric{S,Matrix{S}}}) &&
        throw(ArgumentError("hypergradient: the Hessian needs an eigendecomposition, which $S does not have; use Float64 for ps and λ, or load GenericLinearAlgebra.jl"))
    any(f -> f.factor isa StraightThroughFactor, g.factors) &&
        throw(ArgumentError("hypergradient: the derivative of a StraightThroughFactor is not that of its value, so the response of the fit would be wrong"))
    Mycelium._check_energy_edges(g; what = "hypergradient")
    ctx = (; build, outer, schedule, st, ad, damping, maxsweeps, ε, active, ps, n, still = max(1e-10, 4 * eps(T)))
    any(f -> LenticulumCore.isfrozen(f.factor) && !isempty(_subtree(ps, f.params)), g.factors) &&
        throw(ArgumentError("hypergradient: a factor with `isfrozen` and parameters stops their derivative; freeze its node instead"))
    x = float.([θ0[active]; λ])
    s, gx, p, _, k = _hyper_messages(x, ctx); slope = _hyper_envelope(s, gx, p, ctx)
    held = _held_factors(s, g, p, st)
    isempty(held) || throw(ArgumentError("hypergradient: the terms of $(join(held, ", ")) have no belief of their own and are taken at fixed messages, so their gradient is not that of the free energy"))
    size_ = ad === nothing ? abs(first(LenticulumCore.scalar_free_energy(s, gx, p, st))) : zero(T)      # the rounding of a difference is that of the free energy
    D, E = _hyper_second_derivatives(x, ctx, k, T, size_); o = vec(_hyper_derivative(ad, _hyper_outer, x, ctx))
    H, B = D[:, 1:n], D[:, n+1:end]; oθ, oλ = o[1:n], o[n+1:end]
    all(isfinite, D) && all(isfinite, o) || throw(ArgumentError("hypergradient: a derivative is not finite"))
    asymmetry = LinearAlgebra.norm(H - H') / max(LinearAlgebra.norm(H), floatmin(T))
    asymmetry <= (ad === nothing ? 1e-3 : max(tol, 10 * sqrt(eps(T)))) || throw(ArgumentError("hypergradient: the Hessian is not symmetric (relative $(round(asymmetry; sigdigits = 2))), \
        so the inference is not a stationary point of the free energy, or a factor stops a derivative"))
    # In units in which every curvature is 1: beside a curvature of 1 one of 1e-6 is no rounding in Float32. A curvature that may be rounding keeps the unit of the largest.
    c = abs.(LinearAlgebra.diag(H)); big = maximum(c); floor_ = max(rtol, ad === nothing ? 1e-6 : 4 * eps(T)) * big
    d = [c[i] > max(floor_, 10 * E[i, i]) ? sqrt(c[i]) : big > 0 ? sqrt(big) : one(big) for i in 1:n]
    e = LinearAlgebra.eigen(LinearAlgebra.Symmetric((H + H') ./ (2 .* d .* d'))); top = maximum(abs, e.values)
    # An eigenvalue is off by at most the norm of the error of the matrix (Weyl). What is measured of that error, E and the asymmetry, is an estimate and no bound: ten times that is not told from zero.
    err = max(LinearAlgebra.opnorm(E ./ (d .* d')), LinearAlgebra.opnorm((H - H') ./ (2 .* d .* d'))); cut = max(max(rtol, ad === nothing ? 1e-6 : 10n * eps(T)) * top, 10 * err)
    first(e.values) >= -cut || throw(ArgumentError("hypergradient: ps is not a minimum of the free energy: its Hessian, scaled to a diagonal of ones, has the eigenvalue $(first(e.values)) (largest: $top)"))
    keep = findall(>(cut), e.values); V, N = e.vectors[:, keep], e.vectors[:, setdiff(1:n, keep)]
    free = Matrix(LinearAlgebra.qr(N ./ d).Q)[:, 1:size(N, 2)]                       # the free directions in the units of the parameters
    # What rounding leaves along a free direction. By differences the error of H can turn the direction by more, by that error over the gap to the others: up to there it is undecided.
    turn = isempty(keep) ? zero(T) : max(100 * eps(T) * top, 10 * err) / e.values[first(keep)]
    small = ad === nothing ? 1e-4 : clamp(turn, sqrt(eps(T)), max(1e-4, sqrt(eps(T))))
    function loose(v, what, noise = 0)
        along, whole = LinearAlgebra.norm(N' * (v ./ d)), LinearAlgebra.norm(v ./ d) + noise
        along <= small * whole && return nothing
        ad === nothing && along <= turn * whole && throw(ArgumentError("hypergradient: the error of the second derivatives does not decide whether $what; pass ad = AutoForwardDiff()"))
        throw(ArgumentError("hypergradient: $what"))
    end
    steep = LinearAlgebra.norm(free' * slope); blur = ad === nothing ? 10 * eps(T) * size_ / ε : zero(T)         # and what the rounding of the free energy leaves of a slope
    steep <= max(tol, (ad === nothing ? 1e-9 : 100 * eps(T)) * big) || throw(ArgumentError(steep <= blur ?
        "hypergradient: the derivatives are too inaccurate: a slope of $(round(steep; sigdigits = 2)) along a direction without curvature can be the rounding of a free energy of $(round(size_; sigdigits = 2)); pass ad = AutoForwardDiff()" :
        "hypergradient: ps is not a minimum of the free energy: it has a slope of $(round(steep; sigdigits = 2)) along a direction without curvature"))
    # Whether a direction is free, falls or rises slowly is told only down to 10 err. So where one is left out, err has to be small; for a mixture it is about 1e-7.
    err <= (ad === nothing && !isempty(N) ? 1e-5 : 1e-3) * top || throw(ArgumentError("hypergradient: the second derivatives are too inaccurate (relative error about $(round(err / top; sigdigits = 2)))\
        $(isempty(N) ? "" : " to tell a direction that the free energy does not determine from a saddle or a small curvature"); pass ad = AutoForwardDiff()$(ad === nothing ? " or another step ε" : "")"))
    loose(oθ, "outer depends on a direction of the parameters that the free energy does not determine")
    # By differences an entry has the rounding of the largest ones. With ForwardDiff only that of sums in which they cancel, and a weak λ is judged by its own column (LP-134, 8).
    noise = LinearAlgebra.norm(D ./ d) * (ad === nothing ? one(T) / 1000 : 100n * eps(T) / small); foreach(b -> loose(b, "the minimum moves without bound along a direction that the free energy does not determine", noise), eachcol(B))
    solve_(M) = (R = (V * ((V' * (M ./ d)) ./ e.values[keep])) ./ d; R - free * (free' * R))        # the shortest solution
    step = maximum(abs.(solve_(slope)) ./ (1 .+ abs.(θ0[active])))
    step <= tol || throw(ArgumentError("hypergradient: ps is not at the minimum: the Newton step to it is $(round(step; sigdigits = 2)) of 1 + |θ| in one of the parameters. Fit to a smaller tolerance (tol = $tol)"))
    response = -solve_(B)
    return (; gradient = eltype(x).(oλ + response' * oθ), response = eltype(x).(response), step)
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
# g without its freezes and detached edges, which stop the derivative inside the inference: here a frozen parameter or a datum can depend on λ
function _hyper_thawed(g)
    all(f -> f.freeze == (), g.factors) && !any(e -> e.detach, g.edges) && return g
    edges = [e.detach ? Mycelium.Edge(e.factor, e.channel, e.variable, e.direction, e.coupling) : e for e in g.edges]
    factors = [Mycelium.FactorNode(f.id, f.name, f.factor, (), f.rule, f.params) for f in g.factors]
    return FactorGraph(g.variables, factors, edges, g.edges_of_factor, g.edges_of_variable, g.variable_index, g.factor_index, g.plates)
end
# the graph and the parameters at x = (θ, λ)
function _hyper_point(x, ctx)
    λ = x[ctx.n+1:end]; g, p = _hyper_graph(ctx.build, ctx.ps, λ); θ = LenticulumCore._flatten(p); T = promote_type(eltype(x), eltype(θ))
    θ = T.(θ); θ[ctx.active] .= view(x, 1:ctx.n)
    return g, LenticulumCore._unflatten(θ, ctx.ps), λ
end
# the graph at x without its freezes, its parameters, converged messages and the number of sweeps they took
function _hyper_messages(x, ctx)
    g, p, _ = _hyper_point(x, ctx); g = _hyper_thawed(g); s = MessageStore(g); sweep() = first(sweep!(s, g, ctx.schedule, p, ctx.st; ctx.damping))
    k = findfirst(_ -> sweep() <= ctx.still, 1:ctx.maxsweeps)
    k === nothing && throw(ArgumentError("hypergradient: the messages have not converged after $(ctx.maxsweeps) sweeps; a graph with loops can need `damping` or another schedule"))
    return s, g, p, sweep, k
end
# ∇_θ F with the beliefs minimised out: at converged messages the envelope gradient. Its keys are in the graph's order, the coordinates here in that of ps (LP-124, 81).
function _hyper_envelope(s, g, p, ctx)
    G = _envelope_gradient(s, g, p, ctx.st; ctx.ad, ctx.ε)
    return reduce(vcat, [haskey(G, key) ? LenticulumCore._flatten(G[key]) : zeros(LenticulumCore._flatlen(p[key])) for key in keys(p)])[ctx.active]
end
# the slope after `more` further sweeps and after twice as many
function _hyper_slopes(x, _, ctx)
    s, g, p, sweep, _ = _hyper_messages(x, ctx)
    foreach(_ -> sweep(), 1:ctx.more); a = _hyper_envelope(s, g, p, ctx)
    foreach(_ -> sweep(), 1:ctx.more); return [a; _hyper_envelope(s, g, p, ctx)]
end
# Its derivative. That of the messages converges later than they do, and nothing in a sweep shows it: at messages of zero, m ← 0.99m + λ has converged at once, with the derivative 1
# instead of 100 (LP-124, 85). If the slowest part shrinks as ρ^k, the two halves differ by δ = ρ^k − ρ^2k and the second is off by about δ².
# With ForwardDiff each column is compared with itself alone: next to the Hessian a weak λ would look converged after the first sweeps. A difference has rounding of the size of the others.
function _hyper_slope_derivative(x, ctx, k, tol)
    more = k; n = ctx.n
    while true
        D = _hyper_derivative(ctx.ad, _hyper_slopes, x, (; ctx..., more)); A, B = D[1:n, :], D[n+1:end, :]; noise = ctx.ad === nothing ? LinearAlgebra.norm(B) / 1000 : 0.0
        all(j -> !(LinearAlgebra.norm(A[:, j] - B[:, j]) > tol * (LinearAlgebra.norm(B[:, j]) + noise)), axes(B, 2)) && return B      # what is not finite is refused by the caller
        more >= ctx.maxsweeps && throw(ArgumentError("hypergradient: the derivatives of the messages have not converged after $(2more) sweeps; a graph with loops can need `damping` or another schedule"))
        more = min(2more, ctx.maxsweeps)
    end
end
# The derivative of the slope, and an estimate of the error of its first n columns, the Hessian (LP-124, 93). By differences the slope is itself a difference, so its rounding, eps·F/ε, is divided by a step
# again: at the step ε = 1e-6 of a first derivative that leaves 1e-4 of the Hessian and more. The step here is ε^(2/3), 1e-4 by default, near the eps^(1/4) at which rounding, eps·F/ε², and truncation, ε², balance.
# Both change with the step, so the change from a step twice as long measures them; the rounding of the free energy, whose size is `size_`, is the least, below which that change is chance.
# Two steps cannot show an error that is the same at both.
function _hyper_second_derivatives(x, ctx, k, T, size_)
    n = ctx.n
    ctx.ad === nothing || return _hyper_slope_derivative(x, ctx, k, sqrt(eps(T))), zeros(T, n, n)
    ε = ctx.ε^(2 / 3); D, C = (_hyper_slope_derivative(x, (; ctx..., ε = m * ε), k, 1e-3) for m in (1, 2)); h = ε .* (1 .+ abs.(x[1:n]))
    return D, max.(abs.(D[:, 1:n] .- C[:, 1:n]), eps(T) * size_ ./ (h .* h'))
end
_hyper_outer(x, _, ctx) = ((_, p, λ) = _hyper_point(x, ctx); [ctx.outer(p, λ)])
function _hyper_derivative(ad, f, x, ctx)
    J = LenticulumCore._graph_jacobian(ad, f, x, ctx.ps, ctx; ctx.ε)
    return J === nothing ? zeros(eltype(x), length(f(x, ctx.ps, ctx)), length(x)) : J
end
