# The typed execution plan of `bench/execution_plan.jl` (I2): a prototype that was measured and not put into the library.
#
# Each message of a static schedule gets a kernel whose type holds the factor, its rule, the polarity and the belief types of its inputs
# and of the cavity, as they were when the message was last computed. `sweep!` runs consecutive kernels of one type behind one function
# barrier, in the schedule's order; a flooding sweep, which commits at its end, groups all of them. A kernel checks the types of what
# it reads and otherwise leaves the message to `Mycelium._step!`, after which the message gets a kernel for the new types, at most
# three times. Only belief propagation without pins, detached edges and blocks; absolute residuals.
# A plan belongs to one graph and one task list: an edited graph is another `FactorGraph` and is refused. Parameters are read anew.
module TypedPlans
using Mycelium, LenticulumCore
using Mycelium: MessageTask, _EmitPlan, _IndexedTree, _StateBuffer, _belief, _put!, _emit_plan, _rule_message, _indexed, _statebuffer,
    _tree, _subtree, _stored, _writeback, _factor_parameters, _pin, _step!, can_absorb, can_emit

struct Generic end
struct Absorb{C}                        # C: the type of every message in the cavity
    edge::Int
    others::Vector{Int}
end
struct Emit{P,I,C,PS}                   # I: the types of the inputs, PS: of the parameters
    edge::Int
    key::Symbol
    plan::P
    others::Vector{Int}
    quiet::Vector{Int}                  # the factor's edges without an informative message
end
mutable struct TypedPlan
    const graph::FactorGraph
    const tasks::Vector{MessageTask}
    const flooding::Bool
    const kernels::Vector{Any}
    const tries::Vector{Int}
    groups::Vector{Any}                 # (kernels of one type, their positions)
    stale::Bool
end
TypedPlan(g, sched) = (ts = tasks(sched);
    TypedPlan(g, ts, sched isa FloodingSchedule, Any[Generic() for _ in ts], zeros(Int, length(ts)), Any[], true))

struct Run
    s::MessageStore
    ps::_IndexedTree
    st::_StateBuffer
    out::Union{Nothing,Vector{Any}}
end

function common_type(s, es)             # `nothing` while a message is missing
    T = Union{}
    for e in es
        b = _belief(s.to_variable, e)
        b === nothing && return nothing
        T = T === Union{} || T === typeof(b) ? typeof(b) : Any
    end
    return T === Union{} ? Any : T
end
function kernel(s, g, t, ps)
    e = g.edges[t.edge]
    others = [x for x in g.edges_of_variable[e.variable] if x != t.edge]
    (_pin(s, e.variable) !== nothing || e.detach || any(x -> g.edges[x].detach, others)) && return Generic()
    C = common_type(s, others)
    C === nothing && return nothing
    t.kind === :to_factor && return can_absorb(g, t.edge) ? Absorb{C}(t.edge, others) : Generic()
    fn = g.factors[e.factor]; es = g.edges_of_factor[e.factor]
    fn.rule isa BeliefPropagation && can_emit(g, t.edge) && length(es) <= 64 || return Generic()
    plan = _emit_plan(s, g, e.factor, t.edge)
    plan === nothing && return Generic()
    I = Tuple{map(x -> typeof(_belief(s.to_factor, x)), plan.edges)...}
    return Emit{typeof(plan),I,C,typeof(_factor_parameters(fn, _subtree(ps, fn.params)))}(
        t.edge, fn.params, plan, others, [x for x in es if x != t.edge && !(x in plan.edges)])
end

@inline function cavity(s, others, ::Type{C}) where {C}
    acc = TrivialBelief()
    isempty(others) && return acc
    first = _belief(s.to_variable, others[1])
    first isa C && first !== nothing || return nothing
    acc = first
    for j in 2:length(others)
        b = _belief(s.to_variable, others[j])
        b isa C && b !== nothing || return nothing
        acc = combine(acc, b)
    end
    return acc
end
@generated function typed_inputs(s, es::NTuple{N,Int}, ::Type{I}) where {N,I}
    b(i) = Symbol(:b, i)
    reads = [:($(b(i)) = _belief(s.to_factor, es[$i]);
               $(b(i)) isa $(I.parameters[i]) && !LenticulumCore.isuninformative($(b(i))) || return nothing) for i in 1:N]
    return Expr(:block, reads..., :(return ($((b(i) for i in 1:N)...),)))
end
@inline commit!(r, m, i, e, b) = (r.out === nothing ? _put!(m, e, b, r.s.iteration) : (r.out[i] = b); nothing)
@inline distance(old, b::B) where {B} = old isa B ? belief_distance(old, b) : belief_distance(old, b)   # the first is a static call

# the residual, or `nothing` if the kernel does not fit
function run_kernel(k::Absorb{C}, r, i) where {C}
    b = cavity(r.s, k.others, C)
    b === nothing && return nothing
    d = distance(_belief(r.s.to_factor, k.edge), b)
    commit!(r, r.s.to_factor, i, k.edge, b)
    return d
end
function run_kernel(k::Emit{P,I,C,PS}, r, i) where {N,P<:_EmitPlan{N},I,C,PS}
    inputs = typed_inputs(r.s, k.plan.edges, I)
    inputs === nothing && return nothing
    for x in k.quiet
        b = _belief(r.s.to_factor, x)
        b === nothing || LenticulumCore.isuninformative(b) || return nothing
    end
    psf = _subtree(r.ps, k.key)
    psf isa PS && _stored(r.st, k.key) === NamedTuple() || return nothing
    prior = cavity(r.s, k.others, C)
    prior === nothing && return nothing
    b, st = _rule_message(k.plan.rule, k.plan.factor, k.plan.target, k.plan.polarity, NamedTuple{N}(inputs), prior, psf, NamedTuple())
    d = distance(_belief(r.s.to_variable, k.edge), b)
    commit!(r, r.s.to_variable, i, k.edge, b)
    st === NamedTuple() || _writeback(r.st, k.key, NamedTuple(), st)
    return d
end
@noinline function generic(p, r, i)
    t = p.tasks[i]
    if p.tries[i] < 3 && (k = kernel(r.s, p.graph, t, r.ps)) !== nothing
        p.tries[i] += 1; p.kernels[i] = k; p.stale = true
    end
    b, d, _, _ = _step!(r.s, p.graph, t, r.ps, r.st; commit = false)
    commit!(r, t.kind === :to_factor ? r.s.to_factor : r.s.to_variable, i, t.edge, b)
    return d
end
function run_group(ks::Vector{K}, is, p, r) where {K}
    worst = 0.0
    for (k, i) in zip(ks, is)
        d = K === Generic ? nothing : run_kernel(k, r, i)
        worst = max(worst, d === nothing ? generic(p, r, i) : d)
    end
    return worst
end

function regroup!(p)
    n = length(p.tasks)
    empty!(p.groups)
    if p.flooding
        byT = Dict{DataType,Vector{Int}}()
        foreach(i -> push!(get!(byT, typeof(p.kernels[i]), Int[]), i), 1:n)
        for (T, is) in byT; push!(p.groups, (Vector{T}(p.kernels[is]), is)); end
    else
        a = 1
        while a <= n
            T = typeof(p.kernels[a]); b = a
            while b < n && typeof(p.kernels[b + 1]) === T; b += 1; end
            push!(p.groups, (Vector{T}(p.kernels[a:b]), collect(a:b))); a = b + 1
        end
    end
    p.stale = false
end
function typed_sweep!(s, g, p::TypedPlan, @nospecialize(ps), @nospecialize(st))
    p.graph === g || throw(ArgumentError("the plan is of another graph"))
    p.stale && regroup!(p)
    s.iteration += 1
    r = Run(s, _indexed(ps), _statebuffer(st), p.flooding ? Vector{Any}(undef, length(p.tasks)) : nothing)
    worst = 0.0
    for (ks, is) in p.groups; worst = max(worst, run_group(ks, is, p, r)); end
    p.flooding && for (i, t) in enumerate(p.tasks)
        _put!(t.kind === :to_factor ? s.to_factor : s.to_variable, t.edge, r.out[i], s.iteration)
    end
    return worst, _tree(r.st)
end
end # module
