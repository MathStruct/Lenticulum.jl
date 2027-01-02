# ---------------------------------------------------------------------------
# Many queries at once: B independent queries with the same polarity, solved together so that
# every network call evaluates all of them (one call per noise level per iteration, with
# `batched = true`), instead of B solves that each call the network on their own.
#
# Each query keeps its own Newton iteration, step size, stability test and stopping rule; the
# answers are the ones `implicit_infer` gives query by query. What is shared is the network
# call. The free-coordinate Jacobian blocks come from |F| input JVPs (or VJPs) of the whole
# batch per noise level, one per free coordinate, so the cost grows with the number of free
# coordinates, not with the dimension: the shape of classification (ten free label coordinates,
# 784 clamped pixels).
#
# See `implicit.md` §7.
# ---------------------------------------------------------------------------

# the node inputs of one noise level for every column of Z: n × (B·|grp|), query-major blocks
function _many_inputs(m::ImplicitDiffusion, Z, grp)
    α, σ, _ = _node_coefs(m, m.nodes.t[first(grp)])
    n, B = size(Z)
    X = similar(float.(Z), n, B * length(grp))
    for (a, k) in enumerate(grp)
        X[:, ((a - 1) * B + 1):(a * B)] .= α .* Z .+ σ .* view(m.nodes.ε, :, k)
    end
    return X
end

_levels(m::ImplicitDiffusion) = (ts = m.nodes.t; [findall(==(u), ts) for u in unique(ts)])

# the field of every column of Z
function _field_many(m::ImplicitDiffusion, Z, ps, st)
    G = zero(float.(Z))
    B = size(Z, 2)
    for grp in _levels(m)
        t = m.nodes.t[first(grp)]
        _, _, λc = _node_coefs(m, t)
        E, st = _eps_columns(m, _many_inputs(m, Z, grp), _node_times(m, t), ps, st)
        for (a, k) in enumerate(grp)
            G .+= (m.nodes.w[k] .* λc) .* (view(E, :, ((a - 1) * B + 1):(a * B)) .- view(m.nodes.ε, :, k))
        end
    end
    return (G, st)
end

# directional derivatives of ε for every column: one network derivative call when batched
function _eps_dir_columns(m::ImplicitDiffusion, X, t, ps, st, V; transpose::Bool)
    p = m.predictor
    f(x, v) = transpose ? epsilon_vjp_input(p, x, t, ps, st, v) : epsilon_jvp_input(p, x, t, ps, st, v)
    m.batched && return reshape(f(X, V), size(X))
    out = similar(float.(X))
    for b in axes(X, 2)
        out[:, b] .= vec(f(X[:, b], V[:, b]))
    end
    return out
end

_jacobian_rows(ad) = ad !== nothing

# the free-coordinate Jacobian block of every column: |F| × |F| × B. Column j of each block is a
# JVP along e_j; with a reverse-mode backend the VJP along e_j gives row j. With
# `batched` the |F| directions go into one derivative call per noise level, as |F| copies of the
# inputs side by side: one call of |F| times the width instead of |F| calls, which is what an
# accelerator wants (a call costs little more than its transfer).
function _jacobian_many(m::ImplicitDiffusion, Z, free, ps, st)
    idx = findall(free)
    nF, B = length(idx), size(Z, 2)
    J = zeros(eltype(float(Z)), nF, nF, B)
    nF == 0 && return J
    rows = _jacobian_rows(m.predictor.ad)             # VJPs give rows
    for grp in _levels(m)
        t = m.nodes.t[first(grp)]
        α, _, λc = _node_coefs(m, t)
        c = _rowcol(λc, α, idx)                       # λ_i α_j on the free block
        τ = _node_times(m, t)
        X = _many_inputs(m, Z, grp)
        N = size(X, 2)                                # B·|grp| columns per direction
        if m.batched
            V = zeros(eltype(X), size(X, 1), N * nF)
            for (a, j) in enumerate(idx)
                V[j, ((a - 1) * N + 1):(a * N)] .= 1
            end
            Dall = _eps_dir_columns(m, repeat(X, 1, nF), τ, ps, st, V; transpose = rows)
        end
        for (a, j) in enumerate(idx)
            D = if m.batched
                view(Dall, :, ((a - 1) * N + 1):(a * N))
            else
                V = zero(X); V[j, :] .= 1
                _eps_dir_columns(m, X, τ, ps, st, V; transpose = rows)
            end
            for (g, k) in enumerate(grp), b in 1:B
                col = view(D, idx, (g - 1) * B + b)
                rows ? (J[a, :, b] .+= m.nodes.w[k] .* _crow(c, a) .* col) : (J[:, a, b] .+= m.nodes.w[k] .* _ccol(c, a) .* col)
            end
        end
    end
    return J
end
# the factor λ_i α_j of row a (from a VJP) or of column a (from a JVP) of the block
_crow(c::Number, a) = c
_crow(c, a) = view(c, a, :)
_ccol(c::Number, a) = c
_ccol(c, a) = view(c, :, a)

"""
    implicit_infer_many(m::ImplicitDiffusion, Z₀::AbstractMatrix, ρ, ps, st; Z_init = Z₀,
                        tol = default_tolerance(m, Z₀, ps), maxiters = 200, step = 0.05, method = :auto,
                        radius = nothing, evidence_ulps = 2 by default, 0 with `tol`) -> (Vector{ImplicitSolution}, st)

[`implicit_infer`](@ref) for many queries at once: column `b` of `Z₀` is a query (its clamps
and soft targets), all with the same precisions `ρ`, warm-started from column `b` of `Z_init`.
Returns one solution per column, the same ones `implicit_infer` returns query by query (to
the solver's tolerance).

Every iteration evaluates the field of all unfinished queries in one network call per noise
level (with `m.batched`; otherwise one call per node input), and their free-coordinate
Jacobian blocks with one input JVP per free coordinate and noise level (a VJP when the
predictor uses reverse mode). Each query takes its own Newton or descent step, backtracks on its
own residual, and leaves the batch when it converges. The Jacobian blocks are dense, so this is
for queries with few free coordinates, such as classification (the image clamped, ten label
coordinates free); for many free coordinates solve the queries one by one with
[`KrylovSolve`](@ref).

`method` is that of [`implicit_infer`](@ref): by default (`:auto`) the trust-region method for a
relation with an energy, each query with its own radius and acceptance test, and
Newton-or-descent otherwise. The trial points of all queries are evaluated together as well
(residual and energy, one call per noise level each). Every residual or energy
evaluation advances the model state, including trials. Jacobians hold it fixed.
The solve returns the final state.
"""
function implicit_infer_many(m::ImplicitDiffusion, Z₀::AbstractMatrix, ρ, ps, st; Z_init = Z₀,
                             tol = nothing, maxiters::Integer = 200, step = 0.05, method::Symbol = :auto,
                             radius = nothing, evidence_ulps::Real = tol === nothing ? _EVIDENCE_ULPS : 0)
    method in (:auto, :newton, :trust_region) ||
        throw(ArgumentError("method must be :auto, :newton or :trust_region, got :$method"))
    method === :auto && (method = _has_energy(m) ? :trust_region : :newton)
    tol === nothing && (tol = default_tolerance(m, Z₀, ps))
    size(Z_init) == size(Z₀) || throw(DimensionMismatch("Z_init is $(size(Z_init)), Z₀ is $(size(Z₀))"))
    length(ρ) == size(Z₀, 1) || throw(DimensionMismatch("ρ has $(length(ρ)) entries for $(size(Z₀, 1)) coordinates"))
    free = .!isinf.(ρ)
    ρF = ρ[free]
    P = Diagonal(ρF .^ 2)
    Z = float.(copy(Z_init))
    Z[.!free, :] .= Z₀[.!free, :]
    stref = _many_state_cell(m, Z, ps, st, method === :trust_region && _has_energy(m))
    function states(U, cols)
        Zs = Z[:, cols]
        Zs[free, :] .= U
        return Zs
    end
    function residual(U, cols)
        G, stref[] = _field_many(m, states(U, cols), ps, stref[])
        return G[free, :] .+ P.diag .* (U .- Z₀[free, cols])
    end
    residual_norms(R) = vec(sqrt.(sum(abs2, R; dims = 1)))
    rounding = _evidence_rounding(Z, evidence_ulps)
    stopping_norms(U, R, cols) = residual_norms(_beyond_rounding.(R, U, Z₀[free, cols], ρF, rounding))
    if method === :newton
        scale(U, cols) = map(norm, eachcol(states(U, cols)))
        function system(U, cols)
            Jb = _jacobian_many(m, states(U, cols), free, ps, stref[])   # not `J`: that is the trust region's Ref, and would be boxed (Q25)
            blocks = [Jb[:, :, b] .+ P for b in eachindex(cols)]
            return (map(_stable, blocks), map(A -> r -> A \ r, blocks))
        end
        problem = (; residual, scale, system, residual_norms, stopping_norms, round_steps = true)
        alg = ImplicitSolvers.NewtonDescent(; step)
    else
        energetic = _has_energy(m)

        # The Jacobian at the current points is shared by the final stability checks
        # and the models for continuing queries. Keep its original evaluation batch.
        active = Ref{Vector{Int}}()
        J = Ref{Array{eltype(Z),3}}()
        function trust_scale(U, cols)
            Za = states(U, cols)
            active[] = cols
            J[] = _jacobian_many(m, Za, free, ps, stref[])
            return map(norm, eachcol(Za))
        end
        block(q) = J[][:, :, searchsortedfirst(active[], q)] .+ P
        stable(U, cols) = [_stable(block(q)) for q in cols]
        model(U, R, cols) = [_tr_model(block(q), R[:, b], energetic) for (b, q) in enumerate(cols)]
        function merit(U, R, cols)
            energetic || return vec(sum(abs2, R; dims = 1)) ./ 2
            E, stref[] = _energy_many(m, states(U, cols), ps, stref[])
            return E .+ vec(sum(abs2, ρF .* (U .- Z₀[free, cols]); dims = 1)) ./ 2
        end
        problem = (; residual, scale = trust_scale, merit, model, stable, residual_norms, stopping_norms, round_steps = true)
        alg = _trust_region(DenseSolve(), radius, _arith_eps(m, Z₀, ps))
    end
    U, reports, flags = ImplicitSolvers.solve_columns(problem, Z[free, :], alg;
        tol = ImplicitSolvers.Tolerance(atol = tol, rtol = tol), maxiters)
    Z[free, :] .= U
    T = eltype(Z)
    Rtype = typeof(ImplicitSolvers.primal(zero(T)))
    sols = ImplicitSolution{Vector{T},Rtype}[
        ImplicitSolution(Z[:, b], r.residual, r.iterations, r.converged, flags[b])
        for (b, r) in enumerate(reports)]
    return (sols, stref[])
end

function _many_state_cell(m, Z, ps, st, energetic)
    R = Base.promote_op(_field_many, typeof(m), typeof(Z), typeof(ps), typeof(st))
    E = energetic ? Base.promote_op(_energy_many, typeof(m), typeof(Z), typeof(ps), typeof(st)) : R
    return _state_cell(st, R, E)
end

_many_state_cell(m::ImplicitDiffusion{<:NoisePredictor{<:GaussianMixtureEps}}, Z, ps, st, energetic) =
    Ref(st)

# the relation's energy U of every column of Z, one network call per noise level when batched
function _energy_many(m::ImplicitDiffusion, Z, ps, st)
    s = m.predictor.schedule
    B = size(Z, 2)
    U = zeros(eltype(float(Z)), B)
    for grp in _levels(m)
        t = m.nodes.t[first(grp)]
        _, _, λc = _node_coefs(m, t)
        E, st = _energy_columns(m, _many_inputs(m, Z, grp), t, ps, st)
        for (a, k) in enumerate(grp)
            Ek = view(E, ((a - 1) * B + 1):(a * B))
            U .+= m.nodes.w[k] .* ((m.λ * sigma(s, t)^2 / alpha(s, t)^2) .* Ek .- vec((λc .* view(m.nodes.ε, :, k))' * Z))
        end
    end
    return (U, st)
end

_energy_columns(m::ImplicitDiffusion{<:NoisePredictor{<:GaussianMixtureEps}}, X, t, ps, st) =
    ([-mixture_logdensity(m.predictor.model, x, _mixture_times(m, t), ps) for x in eachcol(X)], st)
function _energy_columns(m::ImplicitDiffusion{<:NoisePredictor{<:EnergyNetwork}}, X, t, ps, st)
    p = m.predictor
    t = _node_times(m, t)
    m.batched && return energy_columns(p, X, t, ps, st)
    E = zeros(eltype(float(X)), size(X, 2))
    for b in axes(X, 2)
        E[b], st = energy(p, X[:, b], t, ps, st)
    end
    return (E, st)
end

"""
    implicit_classify(m::ImplicitDiffusion, Z₀::AbstractMatrix, ρ, ps, st; label, classes,
                      labels = nothing, radius = nothing, unique_tol = 1e-3, kwargs...)
        -> (Vector{answer}, st)

[`implicit_classify`](@ref) for many queries at once, the columns of `Z₀` (all with the same
`ρ`). Every query is started from every class code, and all starts of all queries are solved
together by [`implicit_infer_many`](@ref) (`kwargs` go to it); the Laplace covariances and the
energies are computed in batches after filtering for converged, stable, distinct roots. Each answer is what the single-query
method returns: the same roots, weights and class probabilities.
"""
function implicit_classify(m::ImplicitDiffusion, Z₀::AbstractMatrix, ρ, ps, st; label, classes::AbstractMatrix,
                           labels = nothing, radius = nothing, temperature = nothing, cov_scale = 1, unique_tol = 1e-3,
                           kwargs...)
    idx = _indices(label)
    length(idx) == size(classes, 1) || throw(DimensionMismatch(
        "$(length(idx)) label coordinates, class codes of length $(size(classes, 1))"))
    all(!isinf, ρ[idx]) || throw(ArgumentError("the label coordinates must not be hard-clamped"))
    free = .!isinf.(ρ)
    B, K = size(Z₀, 2), size(classes, 2)
    starts = repeat(float.(Z₀), 1, K)                                  # start (b, k) is column (k - 1)B + b
    for k in 1:K
        starts[idx, ((k - 1) * B + 1):(k * B)] .= classes[:, k]
    end
    sols, st = implicit_infer_many(m, repeat(Z₀, 1, K), ρ, ps, st; Z_init = starts, kwargs...)
    kept = map(1:B) do b
        keep = Int[]
        for k in 1:K
            c = (k - 1) * B + b
            sol = sols[c]
            (sol.converged && sol.stable) || continue
            _known_answer(DenseSolve(), m, view(sols, keep), sol.z, Z₀[:, b], ρ, ps, st, (), unique_tol) == 0 || continue
            push!(keep, c)
        end
        isempty(keep) && throw(ArgumentError("query $b: no stable answer found"))
        keep
    end
    Zr = reduce(hcat, [sols[c].z for keep in kept for c in keep])
    J = _jacobian_many(m, Zr, free, ps, st)
    energetic = _has_energy(m)
    U = energetic ? first(_energy_many(m, Zr, ps, st)) : zeros(size(Zr, 2))
    offsets = cumsum(vcat(0, length.(kept)))
    pos = cumsum(free)[idx]                                            # the label among the free coordinates
    answers = map(1:B) do b
        comps = map((offsets[b] + 1):offsets[b + 1]) do c
            C = LinearAlgebra.cholesky(Symmetric((J[:, :, c] .+ J[:, :, c]') ./ 2 .+ Diagonal(ρ[free] .^ 2)); check = false)
            LinearAlgebra.issuccess(C) ||
                throw(ArgumentError("query $b: the symmetric part of J_FF is not positive definite at the solution"))
            Σ = inv(C)
            hld = energetic ? -LinearAlgebra.logdet(C) / 2 : 0.0
            E = U[c] + sum(abs2, ρ[free] .* (Zr[free, c] .- Z₀[free, b])) / 2
            (LenticulumCore.Gaussian(Zr[idx, c], Matrix(Symmetric(Σ[pos, pos]))), energetic ? -E + hld : 0.0)
        end
        logw = [c[2] for c in comps]
        mix = LenticulumCore.MixtureBelief([c[1] for c in comps], exp.(logw .- maximum(logw)))
        (categorical_answer(mix, classes; labels, radius, temperature, cov_scale)..., mixture = mix)
    end
    return (answers, st)
end
