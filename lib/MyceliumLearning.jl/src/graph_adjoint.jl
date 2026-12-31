# Fixed points live in message coordinates, not factor solver coordinates. No
# dependency on ImplicitLayers is needed. All reference contexts are outside AD.

_message_coordinates(::LenticulumCore.TrivialBelief) = Float64[]
function _message_coordinates(b::GaussianBelief)
    b.η isa Vector{<:AbstractFloat} && (b.Λ isa Matrix{<:AbstractFloat} ||
        b.Λ isa LinearAlgebra.Diagonal{<:AbstractFloat,<:Vector}) ||
        throw(ArgumentError("implicit graph adjoints require CPU real floating Gaussian messages"))
    # Full precision coordinates avoid triangular packing conventions. Antisymmetric
    # directions are redundant but do not make I-DT singular by themselves.
    return _pack_message(b)
end
function _message_coordinates(b::LenticulumCore.DiracBelief)
    x = b.value
    x isa AbstractFloat && return [x]
    x isa Array{<:AbstractFloat} && return vec(x)
    throw(ArgumentError("implicit graph adjoints require numeric CPU real floating Dirac messages"))
end
_message_coordinates(b) = throw(ArgumentError("implicit graph adjoint has no coordinates for $(typeof(b)); use Gaussian/Dirac messages"))

_pack_message(::LenticulumCore.TrivialBelief) = Float64[]
_precision_coordinates(Λ) = vec(Λ)
_precision_coordinates(Λ::LinearAlgebra.Diagonal) = Λ.diag
_pack_message(b::GaussianBelief) = vcat(b.η, _precision_coordinates(b.Λ))
_pack_message(b::LenticulumCore.DiracBelief) = b.value isa Number ? [b.value] : vec(b.value)
_restore_precision(x, Λ) = reshape(x,size(Λ))
_restore_precision(x, Λ::LinearAlgebra.Diagonal) = LinearAlgebra.Diagonal(x)
_restore_message(x, b::GaussianBelief) = GaussianBelief(x[1:length(b.η)], _restore_precision(x[length(b.η)+1:end], b.Λ), b.improper)
_restore_message(x, b::LenticulumCore.DiracBelief) = LenticulumCore.DiracBelief(b.value isa Number ? only(x) : reshape(x, size(b.value)))
_restore_message(x, b::LenticulumCore.TrivialBelief) = b
_stored_belief(s, t) = Mycelium._belief(t.kind === :to_factor ? s.to_factor : s.to_variable, t.edge)

_same_message_layout(a, b) = false
_same_message_layout(::LenticulumCore.TrivialBelief, ::LenticulumCore.TrivialBelief) = true
_same_message_layout(a::GaussianBelief, b::GaussianBelief) =
    size(a.η) == size(b.η) && size(a.Λ) == size(b.Λ) &&
    (a.Λ isa LinearAlgebra.Diagonal) == (b.Λ isa LinearAlgebra.Diagonal)
_same_message_layout(a::LenticulumCore.DiracBelief, b::LenticulumCore.DiracBelief) =
    a.value isa Union{Real,AbstractArray{<:Real}} && size(a.value) == size(b.value)

# Coordinate stores are immutable so independent reads under AD have independent cotangents.
struct _CoordinateStore <: AbstractMessageStore
    to_variable::Vector{Any}
    to_factor::Vector{Any}
    iteration::Int
end
Mycelium._has_pins(::_CoordinateStore) = false
Mycelium._local_messages(s::_CoordinateStore, reads) = Mycelium._message_slices(s, reads)

function _coordinate_store(x, ctx)
    tv = Vector{Any}(nothing, nedges(ctx.g))
    tf = similar(tv)
    fill!(tf, nothing)
    for (i, t) in enumerate(ctx.ts)
        slots = t.kind === :to_factor ? tf : tv
        slots[t.edge] = Message(_restore_message(x[ctx.ranges[i]], ctx.beliefs[i]), i)
    end
    return _CoordinateStore(tv, tf, length(ctx.ts))
end

_task_reads_of(g, ts) = map(t -> _task_reads(g, t), ts)
_task_nodes(g, ts) = [g.factors[g.edges[t.edge].factor] for t in ts]
# A cut row's coordinates, constant (`nothing` for a row that is updated).
_fixed_parts(ctx) = Any[(e = ctx.g.edges[t.edge]; e.detach || e.coupling isa DiagonalCoupling ? ctx.x[ctx.ranges[i]] : nothing)
    for (i, t) in enumerate(ctx.ts)]

function _update_part(g, t, ref, sl, p, state, fixed, damping, ad)
    fixed === nothing || return fixed
    e = g.edges[t.edge]
    b, _ = _damped_candidate(sl, g, t, p, state, damping, ad)
    e.coupling isa LenticulumCore.PathwiseCoupling && _check_pathwise(b)
    _same_message_layout(b, ref) || throw(ArgumentError(
        "implicit BP update must preserve message family, shape and precision structure"))
    return _pack_message(b)
end

# Synchronous BP defines the fixed-point equation even when another schedule was
# used to find its root. Damping follows step!: only factor -> variable messages.
# I30, step 6: `ps` arrives boxed (`_Erased`) and already pinned — the pinning is applied in flat
# coordinates at the boundary of `_graph_parameter_gradient` (`_graph_pin`), not here.
function _graph_update(x, ps::LenticulumCore._Erased, ctx)
    s = _coordinate_store(x, ctx)
    g = ctx.g
    nodes = _task_nodes(g, ctx.ts)
    params = Mycelium._subtrees(ps, nodes)
    states = Mycelium._states(ctx.st, nodes, NamedTuple())
    locals = Mycelium._local_stores(s, _task_reads_of(g, ctx.ts))
    # The closure captures `g`, the damping and the backend only, not `ctx`: its type holds the type of
    # `ps` (a field per factor), and each task's dynamically dispatched call cost O(keys) with it, so the
    # Krylov product's forward pass was O(tasks × keys) (I17, `bench/coupled_scaling.jl`).
    damping, ad = ctx.damping, ctx.ad
    parts = map((t, ref, sl, p, state, fixed) -> _update_part(g, t, ref, sl, p, state, fixed, damping, ad),
        ctx.ts, ctx.beliefs, locals, params, states, _fixed_parts(ctx))
    return reduce(vcat, parts)
end
_graph_state_map(x, ps, ctx) = _graph_update(x, ps, ctx)
_graph_loss(x, ps::LenticulumCore._Erased, ctx) = _graph_scalar(_coordinate_store(x, ctx), ctx.g,
    ps, ctx.st, ctx.frozen)
_graph_map_dot(x, ps::LenticulumCore._Erased, ctx, v) = LinearAlgebra.dot(v, _graph_update(x, ps, ctx))
_graph_adjoint_loss(ps::LenticulumCore._Erased, ctx, λ) = _graph_loss(ctx.x, ps, ctx) +
    LinearAlgebra.dot(λ, _graph_update(ctx.x, ps, ctx))
# Unboxed parameters are boxed for the call (callers outside the differentiated region keep passing
# trees; the pinning is applied at the boundary of `_graph_parameter_gradient`, not here).
_graph_update(x, ps, ctx) = _graph_update(x, LenticulumCore._Erased(ps), ctx)
_graph_loss(x, ps, ctx) = _graph_loss(x, LenticulumCore._Erased(ps), ctx)
_graph_map_dot(x, ps, ctx, v) = _graph_map_dot(x, LenticulumCore._Erased(ps), ctx, v)
_graph_adjoint_loss(ps, ctx, λ) = _graph_adjoint_loss(LenticulumCore._Erased(ps), ctx, λ)

struct _GraphAdjointOperator{T,C} <: AbstractMatrix{T}
    ctx::C
end
Base.size(A::_GraphAdjointOperator) = (length(A.ctx.x), length(A.ctx.x))
Base.size(A::_GraphAdjointOperator, d::Int) = d <= 2 ? length(A.ctx.x) : 1
_graph_adjoint_product(ctx, v) =
    LenticulumCore._graph_gradient(ctx.ad, _graph_map_dot, ctx.x, ctx.ps, ctx, v; ε=ctx.ε)

function Base.:*(A::_GraphAdjointOperator, v::AbstractVector)
    product = _graph_adjoint_product(A.ctx, v)
    return product === nothing ? copy(v) : v - product
end

_graph_solver_tolerance(tol) = ImplicitSolvers.Tolerance(; atol=tol/2, rtol=tol/2)

# In the type of the system, not of the messages: the right-hand side of Float32 messages can be Float64, and a difference
# with ε = 1e-6 in Float32 is mostly rounding (Q59).
function _message_jacobian(ctx, rhs)
    T = promote_type(eltype(ctx.x), eltype(rhs))
    c = T === eltype(ctx.x) ? ctx : merge(ctx, (; x = T.(ctx.x)))
    return LenticulumCore._graph_jacobian(c.ad, _graph_state_map, c.x, c.ps, c; ε=c.ε)
end
# Backends that differentiate the message map column by column: reference differences and ForwardDiff. For them one
# product v -> J'v takes as many evaluations of the map as all of J (Q59).
_columnwise(ad) = ad === nothing || nameof(typeof(ad)) === :AutoForwardDiff

function _graph_linear_solve(::Val{:dense}, A, rhs, ctx, tol, maxiter)
    J = _message_jacobian(ctx, rhs)
    J === nothing && return copy(rhs)
    M = Matrix{eltype(J)}(LinearAlgebra.I, size(J)...) - J'
    λ, report = ImplicitSolvers.linsolve(M, rhs, ImplicitSolvers.DenseSolve(); tol=_graph_solver_tolerance(tol))
    (report.reason === :nonfinite || !all(isfinite, λ)) &&
        throw(ArgumentError("implicit graph adjoint produced nonfinite values"))
    # For a nonempty system, a finite dense report with zero iterations means LU failed,
    # even if the zero vector meets the residual tolerance. The graph checks the residual
    # separately after a successful factorization.
    report.iterations > 0 || throw(ArgumentError("implicit graph adjoint: I-DT is singular"))
    return λ
end

function _graph_linear_solve(::Union{Val{:gmres},Val{:krylov}}, A, rhs, ctx, tol, maxiter)
    if _columnwise(ctx.ad)
        J = _message_jacobian(ctx, rhs)     # once, instead of the same work in every GMRES product
        J === nothing && return copy(rhs)
        return _graph_gmres(J', rhs, tol, maxiter)
    end
    return _graph_gmres(v -> @something(_graph_adjoint_product(ctx, v), zero(v)), rhs, tol, maxiter)
end

function _graph_gmres(vjp, rhs, tol, maxiter)
    alg = ImplicitSolvers.GMRES(; restart=min(length(rhs), 30), maxiters=maxiter)
    λ, report = ImplicitSolvers.fixed_point_adjoint(vjp, rhs, alg; tol=_graph_solver_tolerance(tol))
    report.converged || throw(ArgumentError("implicit graph GMRES did not converge: $(report.reason)"))
    return λ
end

# The messages the implicit adjoint is taken at, from empty ones. Do not trust TreeSchedule's one-sweep report when damping or a
# hand-built task list is involved: iterate, and the caller verifies all message coordinates.
function _converged_reference(g, schedule, ps, st; damping, maxsweeps, tol)
    store = MessageStore(g)
    for _ in 1:maxsweeps
        res, nextstate = sweep!(store, g, schedule, ps, st; damping)
        _only_data(g, nextstate) || throw(ArgumentError(
            "implicit graph messages must preserve empty factor state"))
        res <= tol && return store
    end
    throw(ArgumentError("implicit graph reference inference did not converge within maxsweeps"))
end

function _implicit_graph_gradient(g, ps, st; ad, ε, schedule, damping, maxsweeps, tol,
        linear_solver, linear_tol, linear_maxiter, rng, nsamples, return_state)
    _check_schedule_ad(ad)
    _only_data(g, st) || throw(ArgumentError("implicit graph adjoints require empty factor state; evolving Lux state is not part of this fixed-point equation"))
    LenticulumCore._flatten(ps) isa Vector{<:AbstractFloat} || throw(ArgumentError(
        "implicit graph adjoints require CPU real floating parameters; device coordinate packing is unsupported"))
    schedule isa Union{SequentialSchedule,TreeSchedule,ForwardBackwardSchedule,FloodingSchedule,ResidualSchedule} ||
        throw(ArgumentError("implicit graph adjoint requires a supported schedule=... for reference convergence"))
    all(e -> e.detach || e.coupling isa Union{DiagonalCoupling,LenticulumCore.ExactCoupling,LenticulumCore.PathwiseCoupling}, g.edges) ||
        throw(ArgumentError("implicit graph adjoints support Exact/Pathwise couplings and diagonal/detach cuts; score estimators are unsupported"))
    rng === nothing && nsamples === nothing || throw(ArgumentError("implicit graph adjoints do not sample; omit rng/nsamples"))
    linear_solver in (:dense, :gmres, :krylov) ||
        throw(ArgumentError("linear_solver must be :dense, :gmres, or :krylov"))
    maxsweeps isa Int && maxsweeps > 0 && isfinite(tol) && tol > 0 || throw(ArgumentError("maxsweeps and tol must be positive"))
    isfinite(linear_tol) && linear_tol > 0 && linear_maxiter isa Int && linear_maxiter > 0 || throw(ArgumentError("linear_tol and linear_maxiter must be positive"))
    0 <= damping < 1 || throw(ArgumentError("damping must be in [0, 1)"))
    psi, sti = _indexed(ps), _indexed(st)
    for f in g.factors
        LenticulumCore._check_factor_ad(ad, f.factor, _subtree(sti, f.params))
    end
    ts = all_tasks(g)
    isempty(ts) && throw(ArgumentError("implicit graph adjoints need message tasks"))
    if !(schedule isa ResidualSchedule)
        chosen = tasks(schedule)
        all(t -> 1 <= t.edge <= nedges(g) && t.kind in (:to_factor, :to_variable) && islegal(g,t), chosen) ||
            throw(ArgumentError("implicit graph reference schedule contains an illegal message task"))
        all(t -> any(u -> u.edge == t.edge && u.kind == t.kind, chosen), ts) ||
            throw(ArgumentError("implicit graph reference schedule must cover every legal message task"))
    else
        schedule.maxtasks > 0 || throw(ArgumentError("ResidualSchedule.maxtasks must be positive"))
    end
    store = _converged_reference(g, schedule, ps, st; damping, maxsweeps, tol)
    all(t -> (t.kind === :to_factor ? store.to_factor[t.edge] : store.to_variable[t.edge]) !== nothing, ts) ||
        throw(ArgumentError("implicit graph reference did not populate every legal message"))
    _check_finite_free_energy(store, g, ps, st)          # I27, at the converged fixed point
    # Check the full, uncut update too: a detached row must still be at a BP root.
    residual = maximum(ts) do t
        f = g.factors[g.edges[t.edge].factor]
        b, _ = _damped_candidate(store, g, t, _subtree(psi, f.params), _subtree(sti, f.params), damping)
        belief_distance(_stored_belief(store,t), b)
    end
    isfinite(residual) && residual <= 10tol || throw(ArgumentError("implicit graph reference fails the full BP fixed-point check (residual=$residual)"))
    # LP-021, option 3: on a mixed graph the cut messages would make the implicit derivative another
    # quantity; at this converged fixed point the free-energy gradient is the envelope one.
    if _mixed_cuts(g)
        gradient = _envelope_gradient(store, g, ps, st; ad, ε)
        return return_state ? (gradient, last(factor_free_energies(store, g, ps, st))) : gradient
    end
    beliefs = map(t -> _stored_belief(store,t), ts)
    parts = map(_message_coordinates, beliefs)
    lengths = length.(parts)
    starts = cumsum(vcat(1, lengths[1:end-1]))
    ranges = map((i,n) -> i:i+n-1, starts, lengths)
    x = reduce(vcat, parts)
    isempty(x) && throw(ArgumentError("implicit graph message state has no numeric coordinates"))
    frozen = _frozen_beliefs(store, g, ps, st)          # LP-021: fully cut factors at fixed beliefs
    # I30, step 6: the trees in the context are boxed, so no type Zygote transforms depends on the
    # structure; the pinning of `ps` is applied in flat coordinates at the boundary below.
    ctx = (; g, ps = LenticulumCore._Erased(ps), st = LenticulumCore._Erased(st), ts, beliefs, ranges, x, ad, damping, ε, frozen)
    rhs = LenticulumCore._graph_gradient(ad, _graph_loss, x, ctx.ps, ctx; ε)
    rhs = rhs === nothing ? zero(x) : rhs
    # The scalar objective can promote its message cotangent (e.g. CPU Gaussian
    # entropy constants with Float32 messages). GMRES vectors follow that RHS.
    A = _GraphAdjointOperator{eltype(rhs),typeof(ctx)}(ctx)
    λ = _graph_linear_solve(Val(linear_solver), A, rhs, ctx, linear_tol, linear_maxiter)
    residual_linear = LinearAlgebra.norm(A * λ - rhs)
    residual_linear <= linear_tol * max(one(residual_linear), LinearAlgebra.norm(rhs)) ||
        throw(ArgumentError("implicit graph adjoint linear solve failed residual check ($residual_linear)"))
    pin = _graph_pin(g, ps)                             # I30, step 3: outside AD, in flat coordinates
    gradient = LenticulumCore._graph_parameter_gradient(ad, _graph_adjoint_loss, ps, ctx, λ; ε, pin)
    state = return_state ? last(factor_free_energies(store,g,ps,st)) : nothing
    return return_state ? (gradient, state) : gradient
end
