# Fields of a package's struct types whose declared type is not concrete, or is a container with
# an abstract element type (`Vector{Any}`, `Dict{K,Any}`, `Ref{Any}`, `Vector{FactorNode}` with
# `FactorNode` a `UnionAll`), found by reflection. A field typed by one of its struct's own type
# parameters is fine and not listed, and so is a small union (at most four members) of concrete
# types, which the compiler splits. Closure types (names starting with `#`) are listed too: an
# `Any` there is a captured variable whose type inference lost.
#
#   julia --project=lib/Mycelium.jl tools/type_audit.jl Mycelium           # list
#   julia --project=lib/Mycelium.jl tools/type_audit.jl --check Mycelium   # the gate (Q2)
#
# `--check` compares the list with the package's table in `tools/type_audit_exceptions.toml`,
# where each field that stays erased on purpose has its reason. It fails on a listed field
# without an exception and on an exception whose field is no longer listed, so the table stays
# exact. Q2 of `vault/Project/Feature Backlog/Backlog Q Quality and Engineering.md`; the
# criterion is C1 of `vault/Design/Engineering Standard.md`.
using TOML

const CHECK = "--check" in ARGS
const PKG = Symbol(only(filter(!=("--check"), ARGS)))
@eval using $PKG
const MOD = getfield(Main, PKG)

# Whether a field type mentions one of its struct's own type variables `vs`.
mentions(t, vs) = t isa TypeVar ? any(v -> v === t, vs) :
    t isa Core.TypeofVararg ? ((isdefined(t, :T) && mentions(t.T, vs)) || (isdefined(t, :N) && mentions(t.N, vs))) :
    t isa UnionAll ? mentions(t.body, vs) :
    t isa Union ? (mentions(t.a, vs) || mentions(t.b, vs)) :
    t isa DataType ? any(p -> mentions(p, vs), t.parameters) : false

small_union(t) = t isa Union && length(Base.uniontypes(t)) <= 4 &&
    all(u -> isconcretetype(u) && !abstract_parameter(u), Base.uniontypes(t))
fine(t) = (isconcretetype(t) && !abstract_parameter(t)) || small_union(t)
# A concrete container whose parameters are abstract types: `Vector{Any}`, `Dict{Int,Any}`.
abstract_parameter(t) = t isa DataType && !(t <: Type) && !(t <: Function) &&
    any(p -> p isa Type && !fine(p), t.parameters)

# A field type that mentions the struct's type variables `vs` is fine when it is concrete once they
# are: each part is one of `vs`, a concrete type, or a concrete container of such parts. Mentioning
# one of `vs` is not enough: `Dict{T,Any}`, `Tuple{T,Any}` and `Vector{<:T}` are listed (INF-H2,
# LP-113); a union of such parts is fine up to four members, as `small_union` is.
typed_by(t, vs) = t isa TypeVar ? any(v -> v === t, vs) :
    t isa Core.TypeofVararg ? (isdefined(t, :T) && typed_by(t.T, vs)) :
    t isa UnionAll ? false :
    t isa Union ? (length(Base.uniontypes(t)) <= 4 && all(u -> typed_by(u, vs), Base.uniontypes(t))) :
    t isa DataType ? (mentions(t, vs) ? (!isabstracttype(t) &&
        ((t <: Type || t <: Function) || all(p -> !(p isa Type || p isa TypeVar || p isa Core.TypeofVararg) || typed_by(p, vs), t.parameters))) :
        fine(t)) : false

# A closure's name carries a counter that changes when its file changes (`#probe#215`); it is
# listed by the function it is in: `closure probe.ps`.
function rowname(n::Symbol, f::Symbol)
    s = string(n)
    startswith(s, '#') || return "$s.$f"
    fn = first(x for x in split(s, '#') if !isempty(x) && !all(isdigit, x))
    return "closure $fn.$f"
end

function audit(mod)
    out = Dict{String,Any}()
    for n in names(mod; all = true)
        isdefined(mod, n) || continue
        T = getfield(mod, n)
        T isa Type || continue
        D = Base.unwrap_unionall(T)
        D isa DataType || continue
        (parentmodule(D) === mod && !isabstracttype(D) && isstructtype(D) && D.name.name === n) || continue
        vs = Any[D.parameters...]
        for (f, ft) in zip(fieldnames(D), fieldtypes(D))
            (mentions(ft, vs) ? typed_by(ft, vs) : fine(ft)) || (out[rowname(n, f)] = ft)
        end
    end
    return out
end

types = audit(MOD)
found = sort!(collect(keys(types)))
if !CHECK
    println(PKG, ": ", length(found), " fields with a non-concrete or abstract-element type")
    foreach(r -> println("  ", r, "::", types[r]), found)
else
    table = get(TOML.parsefile(joinpath(@__DIR__, "type_audit_exceptions.toml")), string(PKG), Dict{String,Any}())
    missing_reason = [r for r in found if !haskey(table, r)]
    stale = [r for r in keys(table) if !(r in found)]
    for r in missing_reason
        println("not concrete and not an exception: ", r, "::", types[r])
    end
    for r in sort(stale)
        println("exception for a field that is concrete now (or gone): ", r)
    end
    ok = isempty(missing_reason) && isempty(stale)
    println(PKG, ": ", length(found), " erased fields, all listed with a reason: ", ok)
    ok || exit(1)
end
