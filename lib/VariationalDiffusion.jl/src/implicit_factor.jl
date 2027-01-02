# ---------------------------------------------------------------------------
# A DiffusionFactor whose inversion is the deterministic implicit solver (`ImplicitProx`).
#
# `invert`, `factor_message` and `local_free_energy` in `factor.jl` already route through
# `_run_prox`, which dispatches here. This file adds what RED-Diff could not offer: the solver's
# report, and the factor-level backward pass. See `implicit_factor.md`.
# ---------------------------------------------------------------------------


"""
    implicit_solution(f::DiffusionFactor, polarity, inputs, π, ps, st) -> (ImplicitSolution, st)

Run the factor's implicit inversion and return the whole [`ImplicitSolution`](@ref): the full
state, the residual, and the `converged` / `stable` flags. `invert` and `factor_message` return
the unobserved blocks jointly (`invert`) or one target (`factor_message`) as a belief; this is the call to make when the report matters.

The reference configuration is [`assemble_state`](@ref)`(f, inputs, π)`: inputs on their
channels, and the prior `π`'s point (if any) on the others. It doubles as the **warm start**,
which is how a message schedule reuses the previous belief: as in `ImplicitLayers`' DEQ factor,
the prior seeds the solver. Whether it also *pulls* the solution is decided by the polarity's
precision on the unobserved channels — `default_precision(Unobserved()) == 1`, an anchor; set it
to 0 for a pure conditional. With `ImplicitProx(…; evidence = :belief)` the precisions come from the
beliefs instead, and a channel without one is free.

For a [`ProxDM`](@ref) inversion the solver is [`prox_infer`](@ref) instead, with the same
problem and warm start.
"""
function implicit_solution(f::DiffusionFactor, p::LenticulumCore.Polarity, inputs, π, ps, st)
    _require_implicit(f)
    z₀, ρ = _implicit_problem(f, p, inputs, π)
    return _factor_solve(f.prox, f, z₀, ρ, ps, st)
end

_factor_solve(prox::ImplicitProx, f::DiffusionFactor, z₀, ρ, ps, st) =
    _implicit_solve_factor(prox, _implicit_model(f), z₀, ρ, ps, st)
_implicit_solve_factor(prox, m, z₀, ρ, ps, st) =
    implicit_infer(m, z₀, ρ, ps, st; z_init = z₀, _solver_kwargs(prox, m, z₀, ps)...)

function _implicit_model(f::DiffusionFactor)
    _warn_uncalibrated(f.prox, f.predictor)
    return ImplicitDiffusion(f.predictor, f.prox.nodes; λ = _resolve_lambda(f.prox, f.predictor.schedule),
                             batched = f.prox.batched)
end

# A Gaussian or mixture message is a calibrated belief only when the prior term is a negative
# log-density, i.e. for λ = density_lambda(schedule, nodes) (`answers.jl`), the default (P12). With
# another λ given explicitly its covariance is off by the ratio, which a graph receiving the belief
# cannot see.
function _warn_uncalibrated(prox::ImplicitProx, pred)
    prox.message === :point && return nothing
    λd = density_lambda(pred.schedule, prox.nodes)
    λ = _resolve_lambda(prox, pred.schedule)
    0.5 <= λ / λd <= 2 || @warn "DiffusionFactor: message = :$(prox.message) with λ = $(λ), but the density \
        scale of these nodes is density_lambda = $(round(λd; sigdigits = 3)); the belief's covariance is off by that \
        ratio. Build the ImplicitProx with λ = density_lambda(schedule, nodes)." maxlog = 1
    return nothing
end
_warn_uncalibrated(prox, pred) = nothing

_require_implicit(f::DiffusionFactor) = f.prox isa Union{ImplicitProx,ProxDM} || throw(ArgumentError(
    "this DiffusionFactor inverts with $(typeof(f.prox)); construct it with prox = ImplicitProx(nodes) or ProxDM(prox)"))

_from_beliefs(prox) = false
_from_beliefs(prox::ImplicitProx) = prox.evidence === :belief
_is_evidence(prox::ImplicitProx, b::LenticulumCore.GaussianBelief) = _point(b) !== nothing || (_from_beliefs(prox) && !iszero(b.Λ))

# `message = true`: the target's own evidence is divided out again, so its diagonal is enough
_implicit_problem(f::DiffusionFactor, p::LenticulumCore.Polarity, inputs, π; message::Bool = false) =
    _from_beliefs(f.prox) ? _belief_problem(f, p, inputs, π; message) : _polarity_problem(f, p, inputs, π)

# The precisions of `evidence = :belief` (F33). A precision Λᵢᵢ enters the clamp ½(ρᵢ(z-z₀)ᵢ)² as ρᵢ = √Λᵢᵢ.
function _belief_problem(f::DiffusionFactor{names}, p::LenticulumCore.Polarity, inputs, π; message::Bool) where {names}
    points, prior_point = _points(f.prox, inputs, π)
    z₀ = assemble_state(f, points, prior_point, p)
    ρ = zero(z₀)
    unobs = LenticulumCore.unobserved_channels(p)
    prior_ranges = _prior_ranges(f, unobs, _point(prior_point))
    for nm in names
        r = getfield(blockranges(f), nm)
        b = _get(inputs, nm)
        if p[nm] isa LenticulumCore.Observed
            _point(_get(points, nm)) === nothing && throw(ArgumentError(
                "channel :$nm is observed, but its $(nameof(typeof(b))) has no mean to use as evidence"))
            ρ[r] .= _root_precision(b, eachindex(r), nm, false)
        elseif nm in unobs
            s, point = eachindex(r), _point(_get(points, nm))
            if point === nothing                           # as in assemble_state, the prior fills the gap
                b, s, point = π, getfield(prior_ranges, nm), _point(prior_point)
            end
            point === nothing || b isa LenticulumCore.DiracBelief || (ρ[r] .= _root_precision(b, s, nm, message))
        end
    end
    return (z₀, ρ)
end
_root_precision(::LenticulumCore.DiracBelief, s, nm, diagonal_only) = Inf
function _root_precision(b, s, nm, diagonal_only)
    Λ = Matrix(b.Λ)
    w = sqrt.(max.(LinearAlgebra.diag(Λ), 0))              # `_anchor` refuses negative precisions
    tol = 100 * eps(float(eltype(Λ)))
    # without a division, since a flat coordinate has w = 0
    diagonal_only || all(i == j || abs(Λ[i, j]) <= tol * w[i] * w[j] for i in s, j in axes(Λ, 2)) || throw(ArgumentError(
        "the belief on channel :$nm is correlated; the solver takes one precision per coordinate"))
    return w[s]
end

# what `assemble_state` reads: with `evidence = :belief` an improper Gaussian has a point too
_points(prox, inputs, π) = _from_beliefs(prox) ? (map(_anchor, inputs), _anchor(π)) : (inputs, π)

# The belief as a point for `assemble_state`. A Gaussian that is flat in some direction has no mean, but it is
# evidence: each coordinate is centred at ηᵢ/Λᵢᵢ, and at 0 where it is flat, where its precision 0 multiplies it.
_anchor(b) = b
function _anchor(b::LenticulumCore.GaussianBelief)
    mean = _mean_or_nothing(b)
    mean === nothing || return LenticulumCore.DiracBelief(mean)
    d = LinearAlgebra.diag(Matrix(b.Λ))
    all(>=(0), d) || throw(ArgumentError("a belief with a negative precision cannot be used as evidence"))
    all(i -> d[i] > 0 || iszero(b.η[i]), eachindex(d)) || throw(ArgumentError(
        "a belief that is linear in a coordinate, without a precision, cannot be used as evidence"))
    return LenticulumCore.DiracBelief(map((h, l) -> l > 0 ? h / l : zero(h / one(l)), b.η, d))
end

function _polarity_problem(f::DiffusionFactor, p::LenticulumCore.Polarity, inputs, π)
    z₀ = assemble_state(f, inputs, π, p)
    ρ, hard = precision_vector(f, p)
    ρ = _precisions_as(eltype(z₀), promote_type(eltype(ρ), eltype(z₀)).(ρ), hard)
    ρ[hard] .= Inf
    return (z₀, ρ)
end
# Float32 beliefs stay Float32 (Q54). The solver uses ρ², and an infinite one would clamp the coordinate.
function _precisions_as(::Type{T}, wide, hard) where {T}
    ρ = _narrow(T, wide)
    all(i -> hard[i] || !isfinite(wide[i]) || isfinite(ρ[i]^2), eachindex(ρ)) || throw(ArgumentError(
        "a precision is too large for $(eltype(ρ)); use Inf, or `Observed()` without a number, to clamp a channel"))
    return ρ
end

"""
    implicit_factor_pullback(f, polarity, inputs, π, z̄, ps, st)
        -> (inputs = NamedTuple, prior = π̄, ps = ps̄, precisions = NamedTuple)

The backward pass of the factor's inversion, by the adjoint of
[`implicit_pullback`](@ref). `z̄` is the cotangent of a downstream loss with respect to the
inferred state, given **per channel** as a `NamedTuple` (e.g. `(y = ȳ,)`; channels left out
have zero cotangent).

Returns the cotangents with respect to
- each channel's incoming point (`inputs`): the clamped value for an observed channel, the
  anchor for a soft one. A channel without an incoming point has cotangent `nothing`;
- the prior's point (`prior`): fills the corresponding ranges for a joint prior point,
  sums the blocks for a shared-block point, zero when incoming points override it, and
  `nothing` if `π` carries no point;
- the predictor's parameters (`ps`);
- each channel's precision (`precisions`, for the ``\\rho`` in ``\\tfrac12\\|\\rho(z-z_0)\\|^2``; zero for hard-clamped channels, whose precision is
  infinite and not a differentiable quantity).

Throws if the solve did not converge or reached an unstable root, as `implicit_pullback` does
(for [`ImplicitProx`](@ref)). For a [`ProxDM`](@ref)
inversion the adjoint is [`prox_pullback`](@ref), and `ps` is `(predictor = 0, prox = ps̄)`: the
inversion does not read the prior's parameters.
"""
function implicit_factor_pullback(f::DiffusionFactor{names}, p::LenticulumCore.Polarity,
                                  inputs, π, z̄::NamedTuple, ps, st) where {names}
    _require_implicit(f)
    z₀, ρ = _implicit_problem(f, p, inputs, π)
    sol, st = _factor_solve(f.prox, f, z₀, ρ, ps, st)
    rs = blockranges(f)
    T = foldl(promote_type, map(v -> eltype(_vec(v)), Tuple(z̄)); init = eltype(sol.z))
    zbar = zeros(T, statedim(f))
    for (k, v) in pairs(z̄)
        haskey(rs, k) || throw(ArgumentError("channel :$k is not a channel of this DiffusionFactor"))
        zbar[getfield(rs, k)] .= _vec(v)
    end
    b = _factor_pullback(f.prox, f, sol, z₀, ρ, zbar, ps, st)
    points, prior = _points(f.prox, inputs, π)
    blocks_in = NamedTuple{names}(map(names) do nm
        _point(_get(points, nm)) === nothing ? nothing : b.z₀[getfield(rs, nm)]
    end)
    blocks_ρ = NamedTuple{names}(map(nm -> sum(b.ρ[getfield(rs, nm)]), names))   # one precision per channel
    unobs = LenticulumCore.unobserved_channels(p)
    prior_point = _point(prior)
    prior_cot = prior_point === nothing ? nothing : zeros(eltype(b.z₀), length(prior_point))
    if prior_cot !== nothing
        prior_ranges = _prior_ranges(f, unobs, prior_point)
        for nm in unobs
            # assemble_state reads π only when this channel has no incoming point.
            getfield(blocks_in, nm) === nothing || continue
            prior_cot[getfield(prior_ranges, nm)] .+= b.z₀[getfield(rs, nm)]
        end
    end
    return (inputs = blocks_in, prior = prior_cot, ps = b.ps, precisions = blocks_ρ)
end

_factor_pullback(prox::ImplicitProx, f::DiffusionFactor, sol, z₀, ρ, z̄, ps, st) =
    implicit_pullback(_implicit_model(f), sol, z₀, ρ, z̄, ps, st; linsolve = prox.linsolve)

# --- Gaussian messages --------------------------------------------------------------------

# The Laplace posterior on the selected target blocks; as a message (`likelihood = true`) their
# own anchor N(z₀, ρ⁻²), which the solver multiplied in, is divided out again. In canonical form
# that is a subtraction, Λ - diag(ρ²) and η - ρ²z₀, exact for the Laplace approximation, and the
# result may be improper (a likelihood that constrains only some directions). The diffusion
# model's own prior cannot be divided out (`implicit_factor.md` §5).
function _target_belief(prox::ImplicitProx, f::DiffusionFactor, p, inputs, π, ps, st, target; likelihood::Bool, rng = nothing)
    beliefs = _from_beliefs(prox)
    prox.message === :point && !beliefs &&
        return invoke(_target_belief, Tuple{Any,DiffusionFactor,Any,Any,Any,Any,Any,Any},
                      prox, f, p, inputs, π, ps, st, target; likelihood)
    if beliefs
        mixed = _mixture_channels(p, inputs)
        own = !likelihood && π isa LenticulumCore.MixtureBelief     # a message leaves the target's own evidence out
        (isempty(mixed) && !own) || return _mixture_evidence(prox, f, p, inputs, π, ps, st, target, mixed, own; likelihood)
    end
    z₀, ρ = _implicit_problem(f, p, inputs, π; message = likelihood)
    m = _implicit_model(f)
    r = _target_ranges(f, target)
    if prox.message === :mixture
        comps, logw, st = _factor_components(prox, m, z₀, ρ, ps, st, r)
        mix = _weighted(comps, logw)
        beliefs && _check_width(mix.components, prox.spread)
        likelihood || return (mix, st)
        return (_divide_evidence(mix, z₀[r], ρ[r] .^ 2, beliefs), st)
    end
    sol, st = _implicit_solve_factor(prox, m, z₀, ρ, ps, st)
    (sol.converged && sol.stable) || throw(ArgumentError(
        "this message needs a converged, stable answer (converged = $(sol.converged), stable = $(sol.stable))"))
    prox.message === :point && return (LenticulumCore.DiracBelief(sol.z[r]), st)
    post = laplace_belief(m, sol, ρ, ps, st; coords = r, linsolve = prox.linsolve)
    beliefs && _check_width((post,), prox.spread)
    likelihood || return (post, st)
    return (_divide_evidence(post, z₀[r], ρ[r] .^ 2), st)
end

# The Gaussians of all answers to a factor's query and their log masses, not normalised. Known symmetries that the
# evidence breaks too weakly to select a point go through the orbit without that evidence (F50, `orbits.md` §5).
function _factor_components(prox, m, z₀, ρ, ps, st, r)
    generators, broken = _split_generators(prox.generators, z₀, ρ)
    roots, st = _factor_roots(prox, m, z₀, ρ, ps, st, generators, broken)
    if !isempty(broken)
        through = _without_evidence(prox, m, z₀, ρ, ps, st, r, broken, roots, generators)
        through === nothing || return through
    end
    comps, logw = _answer_components(m, _some_answer(roots), z₀, ρ, ps, st, r, prox.linsolve, generators)
    return (comps, logw, st)
end
# The answer through the orbits, for the groups of rotations along which the roots are long arcs; `nothing` if each root is one Gaussian.
function _without_evidence(prox, m, z₀, ρ, ps, st, r, broken, roots, kept)
    long = filter(g -> isempty(roots) || any(s -> _long_arc(m, s, ρ, ps, st, g, kept), roots), _independent_groups(broken))
    isempty(long) && return nothing
    comps, logw, moves, st′ = _components_through_orbit(prox, m, z₀, ρ, ps, st, r, broken, long)
    through = [g for (g, move) in zip(long, moves) if _through_orbit(g, move, m, roots, ρ, ps, st, kept)]
    isempty(through) && return nothing
    if length(through) < length(long)
        comps, logw, _, st′ = _components_through_orbit(prox, m, z₀, ρ, ps, st, r, broken, through)
    end
    return (comps, logw, st′)
end
# Is the answer a multiple of the Gaussians along the orbit of these generators, or one Gaussian? Those along the orbit know the energy only near it.
function _through_orbit(generators, (; pull, shift, orbit), m, roots, ρ, ps, st, kept)
    orbit || return false                                         # without the evidence there is only a fixed point
    (pull <= 0.5 || shift <= 0.1) && return true
    !isempty(roots) && all(s -> _straight(m, s, ρ, ps, st, generators, kept), roots) && return false
    shift <= 0.2 && return true
    _some_answer(roots)                                           # none was found with the evidence: another reason to refuse
    throw(ArgumentError(
        "the evidence pulls the answer off its orbit but is too weak to hold it at one point: neither the orbit nor a single Gaussian describes it"))
end
_factor_roots(prox, m, z₀, ρ, ps, st, generators, broken = ()) =
    _implicit_roots(m, z₀, ρ, ps, st, broken; linsolve = prox.linsolve, tol = _resolve_tolerance(prox, m, z₀, ps), maxiters = prox.maxiters,
                   evidence_ulps = _resolve_ulps(prox), step = prox.step, nstarts = prox.nstarts, spread = prox.spread, generators)
_some_answer(roots) = isempty(roots) ? throw(ArgumentError(
    "no stable answer found, so the weights of the message are unknown; try more starts or a larger spread")) : roots

# The answer without the evidence on the coordinates that the groups `loosed` of broken generators move, times that evidence. Also by how much
# the evidence moves the Gaussians, for each group.
function _components_through_orbit(prox, m, z₀, ρ, ps, st, r, broken, loosed)
    supports = map(g -> vec(any(!iszero, reduce(hcat, g); dims = 2)), loosed)
    moved = reduce((a, b) -> a .| b, supports)
    ρ₀ = ifelse.(moved, zero(eltype(ρ)), ρ)                       # a broken generator moves no clamped coordinate
    generators, = _split_generators(prox.generators, z₀, ρ₀)
    roots, st = _factor_roots(prox, m, z₀, ρ₀, ps, st, generators, filter(A -> !any(g -> A in g, loosed), broken))
    sensors = findall(i -> moved[i] && !isinf(ρ[i]) && ρ[i] > 0, eachindex(ρ))
    asked = [r; setdiff(sensors, r)]                              # fewer coordinates can need fewer Gaussians
    parts = map(q -> _answer_components(m, [q], z₀, ρ₀, ps, st, asked, prox.linsolve, generators), _some_answer(roots))
    circles = map(_mixed_coordinates, loosed)
    radii = map(q -> [[_radius(g, q.z, c, _orbit_tol(m, q.z, ps)) for c in cs] for (g, cs) in zip(loosed, circles)], roots)
    position(is) = [findfirst(==(i), asked)::Int for i in is]
    groups = [(is = filter(i -> s[i], sensors); ((position(is), z₀[is], ρ[is]), [findall(in(c), is) for c in cs])) for (s, cs) in zip(supports, circles)]
    return (_all_times_evidence(parts, radii, (position(sensors), z₀[sensors], ρ[sensors]), groups, 1:length(r))..., st)
end
# the size of the orbit of z on the coordinates `on`, zero for a fixed point
function _radius(generators, z, on, tol)
    size_ = maximum(A -> iszero(A[on, on]) ? zero(eltype(z)) : norm(A[on, on] * z[on]) / norm(A[on, on]), generators)
    return _moves(size_, norm(z[on]), tol) ? sqrt(oftype(size_, 2)) * size_ : zero(size_)
end
# The largest displacement |d| in units of the orbit's size, over the circles that one rotation turns together: a small one is not measured by a large
# one. A circle of size 0 has no unit: there the shift counts as large if it is more than one width. Σ is the covariance before the evidence.
_relative_shift(d, circles, sizes, Σ) = maximum(zip(circles, sizes)) do (c, a)
    a > 0 && return norm(d[c]) / a
    (isempty(c) || iszero(d[c])) && return zero(a)
    return oftype(a, dot(d[c], LinearAlgebra.pinv(Symmetric(Σ[c, c])) * d[c]) > 1)
end
# A barrier: the roots, and so the Gaussians, are not inferred. The averages over the weights of ½ d'Σ⁻¹d and of `_relative_shift`, for the displacement
# d by the evidence of one group. A fixed point beside the orbits has no size: there only the first one counts.
function _all_times_evidence(parts, radii, (s, z, ρ), groups, pos)
    comps = reduce(vcat, map(first, parts))
    out = map(c -> _times_evidence(c, s, z, ρ, pos), comps)
    logw = reduce(vcat, map(last, parts)) .+ map(q -> q[2], out)
    w = exp.(logw .- maximum(logw))
    w = w ./ sum(w)
    moves = map(eachindex(groups)) do j
        evidence, circles = groups[j]
        sizes = reduce(vcat, map((p, q) -> fill(q[j], length(first(p))), parts, radii))
        by = map(c -> _times_evidence(c, evidence..., pos), comps)
        pulls = map(q -> q[3], by)
        s_ = first(evidence)
        shifts = map((q, a, c) -> any(>(0), a) ? _relative_shift(q[4], circles, a, LenticulumCore.belief_cov(c)[s_, s_]) : oftype(q[3], q[3] > 0.5), by, sizes, comps)
        (pull = sum(w .* pulls), shift = sum(w .* shifts), orbit = any(a -> any(>(0), a), sizes))
    end
    return (map(first, out), logw, moves)
end

# N(μ, Λ⁻¹) times exp(-½|ρ(x - z)ₛ|²), on the coordinates `pos`, the log of its mass, and by how much the mean moves: ½ d'Λd and dₛ.
# The covariance is the inverse of Λ + D. As Σ minus what the evidence takes away it is a difference of nearly equal numbers once the evidence is precise (LP-134, 1).
# Nor does a root of Σ help, C(I + Cₛ'ρ²Cₛ)⁻¹C': for correlated coordinates that matrix is a large one of low rank plus I, and its factorisation loses the I.
function _times_evidence(b, s, z, ρ, pos)
    μ, Σ = LenticulumCore.belief_mean(b), LenticulumCore.belief_cov(b)
    F = LinearAlgebra.cholesky(Symmetric(I + ρ .* Σ[s, s] .* ρ'))
    d = ρ .* (z .- μ[s])
    e = F.L \ d
    P = b.Λ .* one(eltype(d))                                    # in the type of the result
    P[s, s] += Diagonal(ρ .^ 2)
    cov = inv(LinearAlgebra.cholesky(Symmetric(P)))
    move = cov[:, s] * (ρ .* d)
    return (LenticulumCore.Gaussian((μ .+ move)[pos], Matrix(Symmetric(cov[pos, pos]))), -(LinearAlgebra.logdet(F) + sum(abs2, e)) / 2,
            (sum(abs2, e) - sum(abs2, F.L' \ e)) / 2, move[s])
end

# --- mixtures as evidence (F47) ---

_mixture_channels(p, inputs::NamedTuple) = filter(keys(inputs)) do nm
    inputs[nm] isa LenticulumCore.MixtureBelief && !(p[nm] isa LenticulumCore.Latent)
end
_mixture_channels(p, inputs) = ()

# With evidence Σₖ wₖ Eₖ the answer is Σₖ wₖ Zₖ pₖ, where pₖ is the answer to Eₖ alone and Zₖ its evidence. So the query runs
# once for every choice of components, and the Laplace masses of all answers are compared, each with the normaliser of
# its Eₖ. A barrier, since the types of the beliefs in a mixture are not known in the caller.
function _mixture_evidence(prox, f, p, inputs, π, ps, st, target, mixed, own; likelihood)
    prox.message === :mixture || throw(ArgumentError(
        "a mixture as evidence has several answers: it needs an ImplicitProx with message = :mixture, got :$(prox.message)"))
    m = _implicit_model(f)
    _has_energy(m) || throw(ArgumentError(
        "a mixture as evidence needs a predictor with an energy: without one its components cannot be weighed against each other"))
    r = _target_ranges(f, target)
    choices = Iterators.product(map(nm -> _alternatives(inputs[nm], nm), mixed)..., own ? _alternatives(π, :prior) : ((π, false),))
    parts = map(vec(collect(choices))) do choice
        parts_in = merge(inputs, NamedTuple{mixed}(map(first, Base.front(choice))))
        z₀, ρ = _belief_problem(f, p, parts_in, first(last(choice)); message = likelihood)
        comps, logw, _ = _factor_components(prox, m, z₀, ρ, ps, st, r)
        (; comps, logw = logw .+ sum(last, choice), z₀, ρ)
    end
    logw = reduce(vcat, map(q -> q.logw, parts))
    mix = _weighted(reduce(vcat, map(q -> q.comps, parts)), logw)
    _check_width(mix.components, prox.spread)
    likelihood || return (mix, st)
    q = first(parts)                                       # the target's own evidence is the same in all of them
    return (_divide_evidence(mix, q.z₀[r], q.ρ[r] .^ 2, true), st)
end
_alternatives(b, nm) = [(c, w + _log_normaliser(c, nm)) for (c, w) in zip(b.components, b.logw) if w > -Inf]
# log of the density's normaliser, without the factors 2π, which cancel against those of the Laplace mass
_log_normaliser(b::LenticulumCore.DiracBelief, nm) = zero(float(eltype(b.value)))
function _log_normaliser(b::LenticulumCore.GaussianBelief, nm)
    LenticulumCore.isproper(b) || throw(ArgumentError("a component of the mixture on :$nm is improper and has no weight"))
    return LinearAlgebra.logdet(LinearAlgebra.cholesky(Symmetric(Matrix(b.Λ)))) / 2
end
_log_normaliser(b, nm) = throw(ArgumentError("a component of the mixture on :$nm is a $(nameof(typeof(b))); only Gaussians and points can be evidence"))

# The mixture with the evidence N(z, D⁻¹) divided out of every component. A barrier: the mixture's type is
# not inferred in the caller.
function _divide_evidence(mix, z, D, beliefs)
    all(iszero, D) && return mix
    comps = map(c -> _divide_evidence(c, z, D), mix.components)
    if !all(LenticulumCore.isproper, comps)
        beliefs && return _divide_evidence(_moment_match(mix), z, D)
        throw(ArgumentError(
            "anchor removal produced an improper mixture component; normalized mixture weights are undefined"))
    end
    logw = map((w, msg, post) -> w + LenticulumCore.logpartition(msg) - LenticulumCore.logpartition(post),
               mix.logw, comps, mix.components)
    return _weighted(comps, logw)
end
# the mixture of `comps` with these log weights, normalised, in the components' type
# The logarithms are kept: a weight too small for the type can become large again when evidence is divided out.
function _weighted(comps, logw)
    top = maximum(logw)
    isfinite(top) || throw(ArgumentError("the weights of the answers are not finite"))
    l = logw .- top
    return LenticulumCore.MixtureBelief(Val(:log), [c for c in comps], _narrow(eltype(first(comps).η), l .- log(sum(exp, l))))
end
# to T where both are plain floats; a dual number stays one
_narrow(::Type{T}, x::AbstractArray{<:AbstractFloat}) where {T<:AbstractFloat} = T.(x)
_narrow(::Type, x) = x

_divide_evidence(b::LenticulumCore.GaussianBelief, z, D) =
    LenticulumCore.GaussianBelief(b.η .- D .* z, Matrix(b.Λ) .- Diagonal(D))

# An answer far wider than the region of the starts: nothing holds it in some direction.
function _check_width(components, spread)
    widest = maximum(c -> sqrt(maximum(LinearAlgebra.diag(LenticulumCore.belief_cov(c)))), components)
    widest <= 100spread || throw(ArgumentError(
        "an answer has standard deviation $widest: the evidence leaves a direction of the target free"))
    return nothing
end

# the Gaussian with the mean and covariance of the mixture
function _moment_match(mix)
    w = LenticulumCore.mixture_weights(mix)
    μs = map(LenticulumCore.belief_mean, mix.components)
    μ = sum(w .* μs)
    Σ = sum(wi .* (LenticulumCore.belief_cov(c) .+ (m .- μ) .* (m .- μ)') for (wi, m, c) in zip(w, μs, mix.components))
    return LenticulumCore.Gaussian(μ, Matrix(Symmetric(Σ)))
end
