# ---------------------------------------------------------------------------
# Evidence provenance (I56): what a factor's message means, declared per channel, and a check
# that compares the declarations of the factors that meet in a graph before it is run.
#
# Nothing here is called by inference: a graph without declarations runs as before. The check
# reads names and priors, never messages. A field nobody declared is `:unknown`, and conditional
# independence is never `:verified`. See `provenance.md` and `Evidence Provenance in Composition.md`.
# ---------------------------------------------------------------------------

"""
    Provenance(meaning = nothing; coordinates = nothing, reference = nothing, prior = nothing, evidence = nothing)

What the message of one factor on one channel means (I56), for [`check_composition`](@ref). With ``y`` the
variable, ``e`` the observations the message holds and ``a(y)`` the prior it was formed under:

| field | content |
|---|---|
| `meaning` | `:likelihood` (``p(e \\mid y)``), `:posterior` (``a(y)\\,p(e \\mid y)`` up to scale) or `:joint` (the same with its scale). The last two carry their prior. A prior is a `:posterior` with `evidence = ()` |
| `coordinates` | an identity of the coordinates of ``y``, compared with `isequal`: a name, or the state labels in order |
| `reference` | an identity of the measure the density is relative to, such as `:lebesgue` or `:counting`; for a likelihood only needed to read its `prior` |
| `prior` | ``a``: a `CategoricalBelief` or `GaussianBelief`, or another value that is compared by identity only. For a likelihood the prior that was divided out, or `:none` if ``p(e \\mid y)`` is given directly |
| `evidence` | the identities of the observations ``e``, any values in a tuple, vector or set (`((:scans, 3),)` is one, `(:scans, 3)` two); `()` for none, and a single `Symbol` for one |

`nothing` is *not declared*, which the check reports as `:unknown`. An unknown `meaning`, or a `:posterior` or
`:joint` with the prior `:none`, throws an `ArgumentError`.
"""
struct Provenance{C,R,P,E<:Union{Nothing,Vector}}
    meaning::Union{Nothing,Symbol}
    coordinates::C
    reference::R
    prior::P
    evidence::E
    function Provenance(meaning::Union{Nothing,Symbol} = nothing; coordinates = nothing, reference = nothing,
                        prior = nothing, evidence = nothing)
        meaning in (nothing, :likelihood, :posterior, :joint) || throw(ArgumentError(
            "Provenance: the meaning is :likelihood, :posterior, :joint or nothing; got :$meaning"))
        prior === :none && meaning !== :likelihood && throw(ArgumentError(
            "Provenance: only a :likelihood can have the prior :none; leave the prior out if it is not known"))
        ids = _evidence_ids(evidence)
        return new{typeof(coordinates),typeof(reference),typeof(prior),typeof(ids)}(meaning, coordinates, reference, prior, ids)
    end
end

_evidence_ids(::Nothing) = nothing
_evidence_ids(id::Symbol) = [id]
_evidence_ids(ids::Union{Tuple,AbstractVector,AbstractSet}) = unique(collect(ids))
_evidence_ids(x) = throw(ArgumentError(
    "Provenance: give the evidence as a tuple, vector or set of identities, or one Symbol; got $(typeof(x))"))

"""
    declared_provenance(factor, channel::Symbol) -> Union{Nothing,Provenance}

What `factor` declares about its message on `channel`, a [`Provenance`](@ref). The default is `nothing`: not
declared. Add a method for a factor type that knows; for one frozen model, pass `declarations` to
[`check_composition`](@ref) instead. Inference never calls this.
"""
declared_provenance(factor, channel::Symbol) = nothing

"""
    CompositionReport

What [`check_composition`](@ref) found: `checks`, a vector of `PropertyCheck`s, and `subjects`, for each check the
variable it is about, or `:graph`. `property_status`, `has_violations`, `all_verified` and the other queries of
`LenticulumCore` read it, and combine the checks of one property over all variables, the worst first;
`property_checks(report, variable)` gives the checks of one variable.
"""
struct CompositionReport
    checks::Vector{PropertyCheck}
    subjects::Vector{Symbol}
end
CompositionReport() = CompositionReport(PropertyCheck[], Symbol[])

LenticulumCore.property_checks(r::CompositionReport) = r.checks
LenticulumCore.property_checks(r::CompositionReport, subject::Symbol) = r.checks[r.subjects .== subject]

function Base.show(io::IO, ::MIME"text/plain", r::CompositionReport)
    print(io, "CompositionReport with ", length(r.checks), " checks")
    for s in unique(r.subjects)
        print(io, "\n  ", s)
        for c in property_checks(r, s)
            print(io, "\n")
            _show_check_line(io, c; indent = "    ")
        end
    end
    return nothing
end

function _record!(r::CompositionReport, subject::Symbol, property::Symbol, status::Symbol, reason::AbstractString;
                  tolerance = nothing, assumptions::AbstractString = "")
    push!(r.checks, PropertyCheck(property, status; method = :declaration_comparison, tolerance,
        evidence = property === :acyclic_interfaces ? :graph_structure : :declarations, assumptions, reason))
    push!(r.subjects, subject)
    return r
end

# One declared message: the name to report it by, and what was declared (all `nothing` if nothing was).
struct _Declared
    name::Symbol
    provenance::Provenance
end

_carries_prior(d::_Declared) = d.provenance.meaning === :posterior || d.provenance.meaning === :joint
_names(ds) = join((string(':', d.name) for d in ds), ", ")

# =========================================================================== #
# Priors as functions
# =========================================================================== #

# Priors are compared as functions, on host `Float64` values without derivatives.
_prior_logs(p::LenticulumCore.CategoricalBelief) = Vector{Float64}(LenticulumCore.stop_gradient(_host_values(p.logp)))
_prior_eta(p::GaussianBelief) = Vector{Float64}(LenticulumCore.stop_gradient(_host_values(p.η)))
_prior_precision(p::GaussianBelief) = Matrix{Float64}(LenticulumCore.stop_gradient(Matrix(_host_values(p.Λ))))

const _ComparablePrior = Union{LenticulumCore.CategoricalBelief,GaussianBelief}

# Whether two priors are visibly on different spaces.
_different_spaces(a, b) = false
_different_spaces(a::GaussianBelief, b::GaussianBelief) = dimension(a) != dimension(b)
_different_spaces(::GaussianBelief, ::LenticulumCore.CategoricalBelief) = true
_different_spaces(::LenticulumCore.CategoricalBelief, ::GaussianBelief) = true
_different_spaces(a::LenticulumCore.CategoricalBelief, b::LenticulumCore.CategoricalBelief) =
    length(a.logp) != length(b.logp) || (a.labels !== nothing && b.labels !== nothing && !isequal(a.labels, b.labels))

# Whether the product of `priors` is proportional to `target` (`nothing`: to a constant, on the
# support of the product). `nothing` if that cannot be decided.
function _proportional(priors, target, tol::Float64)
    for p in priors
        (_different_spaces(p, first(priors)) || _different_spaces(p, target)) && return nothing
    end
    all(p -> p isa LenticulumCore.CategoricalBelief, priors) &&
        (target === nothing || target isa LenticulumCore.CategoricalBelief) &&
        return _proportional_tables(Vector{Float64}[_prior_logs(p) for p in priors], target === nothing ? nothing : _prior_logs(target), tol)
    all(p -> p isa GaussianBelief, priors) && (target === nothing || target isa GaussianBelief) &&
        return _proportional_gaussians(Tuple{Vector{Float64},Matrix{Float64}}[(_prior_eta(p), _prior_precision(p)) for p in priors],
            target === nothing ? nothing : (_prior_eta(target), _prior_precision(target)), tol)
    return nothing
end

function _proportional_tables(logs::Vector{Vector{Float64}}, target::Union{Nothing,Vector{Float64}}, tol::Float64)
    n = target === nothing ? length(first(logs)) : length(target)
    lo, hi = Inf, -Inf
    for k in 1:n
        s = 0.0
        for l in logs
            s += l[k]
        end
        t = target === nothing ? 0.0 : target[k]
        (isnan(s) || isnan(t)) && return nothing
        s == -Inf && (target === nothing || t == -Inf) && continue   # no mass on either side
        (s == -Inf || t == -Inf) && return false                     # the supports differ
        lo, hi = min(lo, s - t), max(hi, s - t)
    end
    return hi - lo <= tol
end

# Entry by entry, in units of the precisions' diagonals: the verdict does not depend on the units of the coordinates.
function _proportional_gaussians(priors::Vector{Tuple{Vector{Float64},Matrix{Float64}}},
                                 target::Union{Nothing,Tuple{Vector{Float64},Matrix{Float64}}}, tol::Float64)
    n = length(first(target === nothing ? first(priors) : target))
    η, Λ, ηscale, d = zeros(n), zeros(n, n), zeros(n), zeros(n)
    function add!(sign, (e, P))
        η .+= sign .* e
        Λ .+= sign .* P
        ηscale .+= abs.(e)
        d .+= abs.(LinearAlgebra.diag(P))
    end
    foreach(p -> add!(1, p), priors)
    target === nothing || add!(-1, target)
    all(isfinite, η) && all(isfinite, Λ) || return nothing
    d .= sqrt.(d)
    # a bound that overflowed would accept any difference (review of #307)
    ηbound, Λbound = tol .* (ηscale .+ d), (tol .* d) .* d'
    all(isfinite, ηbound) && all(isfinite, Λbound) || return nothing
    return all(abs(η[i]) <= ηbound[i] for i in 1:n) && all(abs(Λ[i, j]) <= Λbound[i, j] for i in 1:n, j in 1:n)
end

# Whether two declared priors are the same function up to scale; `nothing` if that cannot be decided.
function _same_prior(a, b, tol::Float64)
    a isa _ComparablePrior && b isa _ComparablePrior && return _proportional((a,), b, tol)
    return isequal(a, b) ? true : nothing
end

# Whether `wanted` has mass only where `prior` has: `nothing` if that cannot be decided.
function _covers(prior, wanted)
    _different_spaces(prior, wanted) && return nothing
    if prior isa LenticulumCore.CategoricalBelief && wanted isa LenticulumCore.CategoricalBelief
        a, b = _prior_logs(prior), _prior_logs(wanted)
        any(isnan, a) || any(isnan, b) ? nothing : all(k -> a[k] > -Inf || b[k] == -Inf, eachindex(a, b))
    elseif prior isa GaussianBelief && wanted isa GaussianBelief
        # a finite precision has a density that is positive everywhere
        all(isfinite, _prior_precision(prior)) && all(isfinite, _prior_precision(wanted)) ? true : nothing
    else
        isequal(prior, wanted) ? true : nothing
    end
end

# =========================================================================== #
# One variable
# =========================================================================== #

# `field` of the declarations must be the same everywhere: (status, reason).
function _compare_field(ds::Vector{_Declared}, field::Symbol, what::String)
    known = [d for d in ds if getfield(d.provenance, field) !== nothing]
    for d in known
        isequal(getfield(d.provenance, field), getfield(first(known).provenance, field)) || return (:violated,
            ":$(first(known).name) declares $what $(repr(getfield(first(known).provenance, field))), :$(d.name) $(repr(getfield(d.provenance, field)))")
    end
    missing_ones = [d for d in ds if getfield(d.provenance, field) === nothing]
    isempty(missing_ones) || return (:unknown, "no $what declared for $(_names(missing_ones))")
    length(ds) < 2 && return (:inapplicable, "only one message to compare")
    return (:verified, "all declare the same $what")
end

function _coordinates(ds::Vector{_Declared})
    for i in eachindex(ds), j in 1:(i - 1)
        _different_spaces(ds[j].provenance.prior, ds[i].provenance.prior) && return (:violated,
            "the priors of :$(ds[j].name) and :$(ds[i].name) are on different spaces")
    end
    return _compare_field(ds, :coordinates, "coordinates")
end

function _priors_agree(carriers::Vector{_Declared}, unclear::Vector{_Declared}, decided::Bool, tol::Float64)
    known = [d for d in carriers if d.provenance.prior !== nothing]
    undecided = ""
    for i in eachindex(known), j in 1:(i - 1)
        same = _same_prior(known[j].provenance.prior, known[i].provenance.prior, tol)
        pair = ":$(known[j].name) and :$(known[i].name)"
        same === false && return decided ?
            (:inapplicable, "the priors of $pair differ, and the target says which prior the result has") :
            (:violated, "the priors of $pair differ, so no joint law has both models as marginals; give a target to keep one of them")
        same === nothing && (undecided = "the priors of $pair cannot be compared")
    end
    isempty(undecided) || return (:unknown, undecided)
    isempty(unclear) || return (:unknown, "$(_names(unclear)) may carry a prior: no meaning declared")
    length(known) < length(carriers) &&
        return (:unknown, "no prior declared for $(_names(d for d in carriers if d.provenance.prior === nothing))")
    length(carriers) < 2 && return (:inapplicable, "at most one message carries a prior")
    return (:verified, "$(_names(carriers)) carry the same prior")
end

function _prior_counted(carriers::Vector{_Declared}, unclear::Vector{_Declared}, target, agree::Symbol, tol::Float64)
    known = [d for d in carriers if d.provenance.prior !== nothing]
    complete = isempty(unclear) && length(known) == length(carriers)
    gap = "the meaning or the prior of $(_names([unclear; [d for d in carriers if d.provenance.prior === nothing]])) is not declared"
    if target !== nothing
        complete || return (:unknown, gap)
        ok = _proportional([d.provenance.prior for d in known], target, tol)
        # a prior known by its identity only can still be the target itself, carried once
        ok === nothing && length(known) == 1 && isequal(known[1].provenance.prior, target) && (ok = true)
        ok === nothing && return (:unknown, "the carried priors cannot be compared with the target prior")
        ok && return (:verified, "the carried priors multiply to the target prior")
        isempty(known) && return (:violated, "no message carries a prior, and the target prior is not constant")
        return (:violated, "the priors carried by $(_names(known)) do not multiply to the target prior")
    end
    isempty(carriers) && return isempty(unclear) ?
        (:unknown, "no message carries a prior: the product is a likelihood, and no target says which prior is missing") : (:unknown, gap)
    if agree === :violated
        return (:unknown, "the carried priors differ and no target says which one the result should have")
    end
    # Two copies of one prior. What is not declared cannot mend that: a third carrier with another
    # prior leaves no joint law at all.
    for i in eachindex(known)
        a = known[i].provenance.prior
        copies = [d for d in known if _same_prior(a, d.provenance.prior, tol) === true]
        n = length(copies)
        n >= 2 || continue
        flat = _proportional((a,), nothing, tol)
        flat === false && return (:violated, "the prior of $(_names(copies)) is counted $n times; divide by it $(n == 2 ? "once" : "$(n - 1) times")")
        flat === nothing && return (:unknown, "the prior of $(_names(copies)) is counted $n times, and whether it is constant cannot be seen")
        complete && agree === :verified && return (:verified, "the prior is constant on its support, so counting it $n times changes nothing")
    end
    complete || return (:unknown, gap)
    length(known) == 1 && return (:verified, "only :$(known[1].name) carries a prior")
    return (:unknown, "the carried priors cannot be compared")
end

function _prior_support(ds::Vector{_Declared}, wanted)
    concerned = [d for d in ds if d.provenance.prior !== :none]
    isempty(concerned) && return (:inapplicable, "every message is a likelihood given directly")
    wanted === nothing && return (:unknown, "the prior of the result is not known")
    unclear = _Declared[]
    for d in concerned
        ok = d.provenance.prior === nothing ? nothing : _covers(d.provenance.prior, wanted)
        ok === false && return (:violated,
            "the prior of :$(d.name) has no mass at a state where the prior of the result has some; its likelihood is not determined there")
        ok === nothing && push!(unclear, d)
    end
    isempty(unclear) || return (:unknown, "the support of the prior of $(_names(unclear)) is not declared or cannot be compared")
    return (:verified, "every prior has mass wherever the prior of the result has")
end

function _stable_conditionals(ds::Vector{_Declared}, wanted, tol::Float64)
    concerned = [d for d in ds if d.provenance.prior !== :none]
    isempty(concerned) && return (:inapplicable, "every message is a likelihood given directly")
    wanted === nothing && return (:unknown, "the prior of the result is not known")
    for d in concerned
        d.provenance.prior === nothing && return (:unknown, "no prior declared for :$(d.name)")
        _same_prior(d.provenance.prior, wanted, tol) === true || return (:unknown,
            ":$(d.name) was formed under another prior than that of the result; that its p(e | y) still holds is an assumption")
    end
    return (:verified, "every model was formed under the prior of the result")
end

# Priors are compared as arrays, which says nothing in different coordinates or measures (`basis`, their statuses).
function _record_prior!(r::CompositionReport, subject::Symbol, property::Symbol, (status, reason)::Tuple{Symbol,String},
                        basis::Tuple{Symbol,Symbol}, tol::Union{Nothing,Float64})
    if status in (:verified, :violated) && :violated in basis
        status, reason = :unknown, "the priors cannot be compared: the coordinates or the reference measures differ"
    elseif status === :verified && :unknown in basis
        status, reason = :unknown, "$reason, but only if the coordinates and reference measures that are not declared are the same"
    end
    # models formed under the prior of the result need no assumption, and none was verified
    property === :stable_conditionals && status === :verified && (status = :inapplicable)
    return _record!(r, subject, property, status, reason; tolerance = tol,
        assumptions = "the declared priors are the ones the messages were formed under")
end

function _check_variable!(r::CompositionReport, subject::Symbol, ds::Vector{_Declared}, target::Union{Nothing,Provenance}, tol::Float64)
    unclear = [d for d in ds if d.provenance.meaning === nothing]
    carriers = [d for d in ds if _carries_prior(d)]
    isempty(unclear) ? _record!(r, subject, :message_meaning, :verified, "every meaning is declared") :
        _record!(r, subject, :message_meaning, :unknown, "no meaning declared for $(_names(unclear))")

    # the target takes part where it declares something; what it leaves out is not a gap
    coordinates, reason = _coordinates(_with_target(ds, target, :coordinates))
    wanted = target === nothing ? nothing : target.prior
    if wanted !== nothing && coordinates !== :violated
        i = findfirst(d -> _different_spaces(d.provenance.prior, wanted), ds)
        i === nothing || ((coordinates, reason) = (:violated, "the prior of :$(ds[i].name) and the target prior are on different spaces"))
    end
    _record!(r, subject, :coordinates, coordinates, reason; assumptions = "equal names mean equal coordinates")

    reference, reason = _reference(_with_target([carriers; unclear], target, :reference))
    _record!(r, subject, :reference_measure, reference, reason; assumptions = "equal names mean equal measures")

    basis = (coordinates, reference)
    agree = _priors_agree(carriers, unclear, wanted !== nothing, tol)
    _record_prior!(r, subject, :priors_agree, agree, basis, tol)
    _record_prior!(r, subject, :prior_counted_once, _prior_counted(carriers, unclear, wanted, agree[1], tol), basis, tol)
    # the prior of the result: the target's, else the one the carriers agree on
    if wanted === nothing && isempty(unclear) && agree[1] in (:verified, :inapplicable) && !isempty(carriers)
        wanted = first(carriers).provenance.prior
    end
    # here the priors that likelihoods were divided by are read too, and those have a measure
    read = [d for d in ds if _carries_prior(d) || !(d.provenance.prior in (nothing, :none))]
    basis = (coordinates, _reference(_with_target(read, target, :reference))[1])
    _record_prior!(r, subject, :prior_support, _prior_support(ds, wanted), basis, nothing)
    _record_prior!(r, subject, :stable_conditionals, _stable_conditionals(ds, wanted, tol), basis, tol)
    return r
end

_with_target(ds::Vector{_Declared}, target::Union{Nothing,Provenance}, field::Symbol) =
    target === nothing || getfield(target, field) === nothing ? ds : [ds; _Declared(:target, target)]
_reference(ds::Vector{_Declared}) = isempty(ds) ? (:inapplicable, "likelihoods have no reference measure") :
    _compare_field(ds, :reference, "reference measure")

# =========================================================================== #
# One connected part of the graph
# =========================================================================== #

# A factor's evidence over all its channels: `ids` declared on some, `complete` if declared on all.
# `meets`: two of its channels send to one variable, where their messages are multiplied; `twice` are
# the observations that both of them hold.
struct _FactorEvidence
    name::Symbol
    ids::Vector{Any}
    complete::Bool
    arity::Int
    meets::Bool
    twice::Vector{Any}
end
function _FactorEvidence(name::Symbol, declared::Vector{_Declared}, senders::Vector{Pair{Int,_Declared}} = Pair{Int,_Declared}[])
    ids = Any[]
    foreach(d -> d.provenance.evidence === nothing || append!(ids, d.provenance.evidence), declared)
    return _FactorEvidence(name, unique(ids), all(d -> d.provenance.evidence !== nothing, declared), length(declared),
        !allunique(first.(senders)), _met_twice(senders))
end
function _met_twice(senders::Vector{Pair{Int,_Declared}})
    seen, twice = Set{Any}(), Any[]
    for (variable, d) in senders
        d.provenance.evidence === nothing && continue
        for id in d.provenance.evidence          # unique within one declaration
            (variable, id) in seen ? push!(twice, id) : push!(seen, (variable, id))
        end
    end
    return unique!(twice)
end

function _check_evidence!(r::CompositionReport, subject::Symbol, fs::Vector{_FactorEvidence})
    seen = Dict{Any,Symbol}()
    status, reason = length(fs) < 2 && !any(f -> f.meets, fs) ? (:inapplicable, "no two factors are connected") : (:verified, "no observation is declared twice")
    for f in fs, id in f.ids
        other = get!(seen, id, f.name)
        other === f.name || ((status, reason) = (:violated, "the observation $(repr(id)) is in :$other and in :$(f.name)"); break)
    end
    for f in fs
        isempty(f.twice) || ((status, reason) = (:violated,
            "the observation $(repr(first(f.twice))) is in two messages of :$(f.name) to one variable"); break)
    end
    open_ones = [f.name for f in fs if !f.complete]
    status === :verified && !isempty(open_ones) &&
        ((status, reason) = (:unknown, "no evidence declared for $(join(repr.(open_ones), ", "))"))
    _record!(r, subject, :evidence_distinct, status, reason; assumptions = "one observation has one name in all declarations")

    holders = count(f -> f.arity > 1 || !f.complete || !isempty(f.ids), fs)
    i = findfirst(f -> f.meets, fs)
    i !== nothing && holders < 2 ?
        _record!(r, subject, :conditional_independence, :unknown,
            "two messages of :$(fs[i].name) meet in one variable; declarations cannot show that they are independent given it") :
    holders < 2 ?
        _record!(r, subject, :conditional_independence, :inapplicable, "at most one factor brings evidence or further variables") :
        _record!(r, subject, :conditional_independence, :unknown,
            "$holders factors bring evidence or further variables; declarations cannot show that these are independent given the shared variables")
    return r
end

function _component_labels(nv::Int, nf::Int, edges)
    label = collect(1:(nv + nf))
    root(i) = (while label[i] != i; i = label[i]; end; i)
    for e in edges
        a, b = root(e.variable), root(nv + e.factor)
        label[max(a, b)] = min(a, b)
    end
    return [root(i) for i in 1:(nv + nf)]
end

# =========================================================================== #
# Entry points
# =========================================================================== #

function _check_target(name, t)
    t isa Provenance || throw(ArgumentError("check_composition: the target of :$name must be a Provenance; got $(typeof(t))"))
    t.meaning === :likelihood && throw(ArgumentError("check_composition: the target of :$name is a posterior or a joint, not a likelihood"))
    return t
end
_check_tol(tol::Real) = isfinite(tol) && tol >= 0 ? Float64(tol) :
    throw(ArgumentError("check_composition: tol must be finite and not negative; got $tol"))
_declared(name::Symbol, ::Nothing) = _Declared(name, Provenance())
_declared(name::Symbol, p::Provenance) = _Declared(name, p)
_declared(name::Symbol, p) = throw(ArgumentError("the declaration of :$name must be a Provenance or nothing; got $(typeof(p))"))

"""
    check_composition(g::Union{FactorGraph,GraphBuilder}; declarations = (;), targets = (;), tol = 1e-8) -> CompositionReport
    check_composition(messages::AbstractVector{<:Pair{Symbol}}; target = nothing, tol = 1e-8) -> CompositionReport

Compare what the factors declare about their messages ([`Provenance`](@ref)), before inference is run and, on a
`GraphBuilder`, before the graph is built (I56). The second form takes the declarations of the messages that meet in
one variable, `[:parser => Provenance(…), :entity => Provenance(…)]`; `nothing` stands for one that is not declared.

A factor's declaration is [`declared_provenance`](@ref)`(factor, channel)`; `declarations`, by factor and channel name,
`(parser = (y = Provenance(…),),)`, takes precedence. `targets`, by variable name, says what the product at a
variable should be: a `Provenance` with its prior, coordinates and reference measure, each optional.

For each variable that receives two messages or more, or has a target:

- `:message_meaning`: every meaning is declared.
- `:coordinates`, `:reference_measure`: declared and the same. Likelihoods have no reference measure.
- `:priors_agree`: the messages that carry a prior carry the same. If not, no joint law has all models as marginals.
- `:prior_counted_once`: the product of the carried priors is proportional to the target prior, or without a target
  to their common prior. A prior that is constant on its support can be counted twice.
- `:prior_support`: every model's prior has mass where that of the result has.
- `:stable_conditionals`: `:unknown` if a model was formed under another prior than that of the result, else `:inapplicable`.

For each connected part of the graph with two factors or more, or with a cycle:

- `:evidence_distinct`: no two factors declare the same observation, nor two messages of one factor to one variable.
- `:conditional_independence`: never `:verified`; `:unknown` once two factors bring evidence or further variables, or
  two messages of one factor meet in a variable.
- `:acyclic_interfaces`: the part is a tree. On a cycle `:unknown`, since agreement of neighbours is not enough.

What is not declared is `:unknown`. `:violated` says that a condition fails and that the product is not the joint
answer for likelihoods in general position; for particular ones it can still be right. Priors are compared if they are
`CategoricalBelief`s (log-probabilities up to `tol`) or `GaussianBelief`s (each entry relative to the precisions'
diagonals, up to `tol`); any others only by identity.

```julia
r = check_composition([:parser => Provenance(:posterior; coordinates = :class, reference = :counting, prior = a, evidence = (:x,)),
                       :entity => Provenance(:posterior; coordinates = :class, reference = :counting, prior = a, evidence = (:y,))])
property_status(r, :prior_counted_once)    # :violated, unless `a` is constant: divide one of them by `a`
```
"""
function check_composition(messages::AbstractVector{<:Pair{Symbol}}; target = nothing, tol::Real = 1e-8)
    tolerance = _check_tol(tol)
    ds = _Declared[_declared(first(m), last(m)) for m in messages]
    isempty(ds) && throw(ArgumentError("check_composition: no messages"))
    allunique(d.name for d in ds) || throw(ArgumentError("check_composition: two messages have the same name"))
    r = CompositionReport()
    _check_variable!(r, :interface, ds, target === nothing ? nothing : _check_target(:interface, target), tolerance)
    return _check_evidence!(r, :interface, [_FactorEvidence(d.name, [d]) for d in ds])
end

function check_composition(g::Union{FactorGraph,GraphBuilder}; declarations = (;), targets = (;), tol::Real = 1e-8)
    tolerance = _check_tol(tol)
    for (name, channels) in pairs(declarations)
        haskey(g.factor_index, name) || throw(ArgumentError("check_composition: no factor :$name"))
        for c in keys(channels)
            any(e -> e.factor == g.factor_index[name] && e.channel === c, g.edges) ||
                throw(ArgumentError("check_composition: channel :$c of factor :$name is not connected"))
        end
    end
    for name in keys(targets)
        haskey(g.variable_index, name) || throw(ArgumentError("check_composition: no variable :$name"))
    end

    at_variable = [_Declared[] for _ in g.variables]
    of_factor = [_Declared[] for _ in g.factors]
    senders = [Pair{Int,_Declared}[] for _ in g.factors]      # the same, by the variable they are sent to
    for e in g.edges
        f = g.factors[e.factor]
        own = get(get(declarations, f.name, (;)), e.channel, nothing)
        d = _declared(f.name, own === nothing ? declared_provenance(f.factor, e.channel) : own)
        push!(of_factor[e.factor], d)
        emits(e.direction) || continue   # an absorbing edge sends the variable nothing
        push!(at_variable[e.variable], d)
        push!(senders[e.factor], e.variable => d)
    end

    r = CompositionReport()
    for v in g.variables
        target = get(targets, v.name, nothing)
        ds = at_variable[v.id]
        length(ds) >= 2 || (target !== nothing && !isempty(ds)) || continue
        _check_variable!(r, v.name, ds, target === nothing ? nothing : _check_target(v.name, target), tolerance)
    end

    nv = length(g.variables)
    labels = _component_labels(nv, length(g.factors), g.edges)
    members = Dict{Int,Vector{Int}}()
    foreach(i -> push!(get!(() -> Int[], members, labels[nv + i]), i), eachindex(g.factors))
    nvars = zeros(Int, length(labels))
    foreach(i -> nvars[labels[i]] += 1, 1:nv)
    for l in sort!(collect(keys(members)))
        fs = members[l]
        tree = sum(i -> length(of_factor[i]), fs) == length(fs) + nvars[l] - 1
        length(fs) >= 2 || !tree || continue      # one factor can close a cycle with itself
        _check_evidence!(r, :graph, [_FactorEvidence(g.factors[i].name, of_factor[i], senders[i]) for i in fs])
        tree ? _record!(r, :graph, :acyclic_interfaces, :verified, "the factors $(_first_names(g, fs)) form a tree") :
            _record!(r, :graph, :acyclic_interfaces, :unknown,
                "the factors $(_first_names(g, fs)) close a cycle, where agreement of neighbours does not give a joint law")
    end
    # no two factors are connected and none meets itself: nothing is composed
    if !any(==(:graph), r.subjects)
        _check_evidence!(r, :graph, _FactorEvidence[])
        _record!(r, :graph, :acyclic_interfaces, :inapplicable, "no two factors are connected, and there is no cycle")
    end
    return r
end
_first_names(g, fs) = join((repr(g.factors[i].name) for i in first(fs, 4)), ", ") * (length(fs) > 4 ? ", …" : "")
