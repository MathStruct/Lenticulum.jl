# Fields of a package's struct types whose declared type is not concrete, or is a container with
# an abstract element type (`Vector{Any}`, `Dict{K,Any}`, `Ref{Any}`, `Vector{FactorNode}` with
# `FactorNode` a `UnionAll`), found by reflection. A field typed by one of its struct's own type
# parameters is fine and not listed, and so is a small union (at most four members) of concrete
# types, which the compiler splits. Closure types (names starting with `#`) are listed too: an
# `Any` there is a captured variable whose type inference lost.
#
#   julia --project=lib/Mycelium.jl/test tools/type_audit.jl Mycelium           # list
#   julia --project=lib/Mycelium.jl/test tools/type_audit.jl --check Mycelium   # the gate (Q2)
#
# Submodules of the package are audited, and so is every extension whose triggers are present in
# the active environment's Manifest (including indirect dependencies resolved via the package's
# `[weakdeps]`/`[deps]` UUIDs, Q49). Triggers absent from the active environment are skipped and
# printed. Flags:
#   --check                     verify listed fields against `tools/type_audit_exceptions.toml`
#                               (exceptions prefixed by a skipped extension name are not flagged
#                               as stale in that partial environment)
#   --require-all-extensions    exit nonzero if any declared extension is skipped (unless listed
#                               with `--allow-skip NAME`)
#   --allow-skip NAME           permit extension NAME to be skipped under `--require-all-extensions`
#                               (repeatable)
#   --require-extension NAME    exit nonzero if extension NAME is skipped (repeatable)
#
# `--check` compares the list with the package's table in `tools/type_audit_exceptions.toml`,
# where each field that stays erased on purpose has its reason. It fails on a listed field
# without an exception and on an exception whose field is no longer listed, so the table stays
# exact. Q2 of `vault/Project/Feature Backlog/Backlog Q Quality and Engineering.md`; the
# criterion is C1 of `vault/Design/Engineering Standard.md`.
using TOML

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
abstract_parameter(t) = t isa DataType && !(t <: Type) &&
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
        (t <: Type || all(p -> !(p isa Type || p isa TypeVar || p isa Core.TypeofVararg) || typed_by(p, vs), t.parameters))) :
        fine(t)) : false

# Label closures by enclosing function. Number rows by generated symbol when the
# label is ambiguous within the module.
function rowname(n::Symbol, f::Symbol)
    s = string(n)
    startswith(s, '#') || return "$s.$f"
    parts = filter(x -> !isempty(x) && !all(isdigit, x), split(s, '#'))
    fn = isempty(parts) ? "anonymous" : first(parts)
    return "closure $fn.$f"
end

# Order generated names by their counters as numbers (`#probe#9` before `#probe#10`), so the
# numbering of like-named closures keeps their source order when a counter gains a digit.
counter_order(n::Symbol) = (parse.(Int, [m.match for m in eachmatch(r"\d+", string(n))]), string(n))

function audit(mod, out = Dict{String,Any}(), prefix = "")
    rows = Dict{String,Vector{Pair{Symbol,Any}}}()
    for n in names(mod; all = true)
        isdefined(mod, n) || continue
        T = getfield(mod, n)
        if T isa Module && T !== mod && parentmodule(T) === mod && nameof(T) === n
            audit(T, out, prefix * string(n) * ".")
        end
        T isa Type || continue
        D = Base.unwrap_unionall(T)
        D isa DataType || continue
        (parentmodule(D) === mod && !isabstracttype(D) && isstructtype(D) && D.name.name === n) || continue
        vs = Any[D.parameters...]
        for (f, ft) in zip(fieldnames(D), fieldtypes(D))
            (mentions(ft, vs) ? typed_by(ft, vs) : fine(ft)) || push!(get!(rows, rowname(n, f), Pair{Symbol,Any}[]), n => ft)
        end
    end
    for (label, fields) in rows
        for (i, (_, type)) in enumerate(sort!(fields; by = counter_order ∘ first))
            key = length(fields) == 1 ? label : "$label [$i]"
            out[prefix * key] = type
        end
    end
    return out
end

function parse_args(args::AbstractVector{<:AbstractString})
    check = false
    require_all_extensions = false
    allow_skip = String[]
    require_extensions = String[]
    pkgs = String[]
    i = firstindex(args)
    while i <= lastindex(args)
        arg = String(args[i])
        if arg == "--check"
            check = true
        elseif arg == "--require-all-extensions"
            require_all_extensions = true
        elseif arg == "--allow-skip"
            i < lastindex(args) || error("Missing extension name after --allow-skip")
            i += 1
            val = String(args[i])
            startswith(val, "--") && error("Missing extension name after --allow-skip")
            push!(allow_skip, val)
        elseif startswith(arg, "--allow-skip=")
            val = arg[(length("--allow-skip=") + 1):end]
            isempty(val) && error("Empty extension name in --allow-skip=")
            push!(allow_skip, val)
        elseif arg == "--require-extension"
            i < lastindex(args) || error("Missing extension name after --require-extension")
            i += 1
            val = String(args[i])
            startswith(val, "--") && error("Missing extension name after --require-extension")
            push!(require_extensions, val)
        elseif startswith(arg, "--require-extension=")
            val = arg[(length("--require-extension=") + 1):end]
            isempty(val) && error("Empty extension name in --require-extension=")
            push!(require_extensions, val)
        elseif startswith(arg, "-")
            error("Unknown option: $arg")
        else
            push!(pkgs, arg)
        end
        i += 1
    end
    length(pkgs) == 1 || error("Expected exactly one package name, got $(length(pkgs))")
    !isempty(allow_skip) && !require_all_extensions &&
        error("--allow-skip requires --require-all-extensions")
    overlap = intersect(allow_skip, require_extensions)
    isempty(overlap) || error("Extension(s) listed in both --allow-skip and --require-extension: $(join(sort!(overlap), ", "))")
    return (;
        pkg = Symbol(only(pkgs)),
        check,
        require_all_extensions,
        allow_skip = unique(allow_skip),
        require_extensions = unique(require_extensions),
    )
end

trigger_list(triggers) = triggers isa AbstractString ? String[String(triggers)] : String[String(t) for t in triggers]

function package_uuids(project::AbstractDict)
    uuids = Dict{String,String}()
    for section in ("deps", "weakdeps")
        for (k, v) in get(project, section, Dict{String,Any}())
            uuids[String(k)] = String(v)
        end
    end
    return uuids
end

# Resolve a trigger by UUID from the target package's `[weakdeps]`/`[deps]` so indirect
# dependencies in the active Manifest are found, not only direct `[deps]` of the active Project.
# When a UUID is declared, do not fall back to name lookup (a same-named package with a different
# UUID cannot activate the extension).
function trigger_pkgid(trigger::AbstractString, uuids::AbstractDict)
    uuid = get(uuids, trigger, nothing)
    if uuid !== nothing
        pkgid = Base.PkgId(Base.UUID(uuid), String(trigger))
        return (haskey(Base.loaded_modules, pkgid) || Base.locate_package(pkgid) !== nothing) ? pkgid : nothing
    end
    pkgid = Base.identify_package(String(trigger))
    return pkgid !== nothing && (haskey(Base.loaded_modules, pkgid) || Base.locate_package(pkgid) !== nothing) ? pkgid : nothing
end

function validate_extension_options(pkg::Symbol, extensions::AbstractDict, allow_skip, require_extensions)
    declared = Set(String.(keys(extensions)))
    for (flag, names) in (("--allow-skip", allow_skip), ("--require-extension", require_extensions))
        unknown = sort!([n for n in names if !(n in declared)])
        isempty(unknown) || error("Unknown extension(s) in $flag for $pkg: $(join(unknown, ", "))")
    end
    return nothing
end

function evaluate_check(found::AbstractVector{<:AbstractString}, table::AbstractDict, skipped::AbstractVector{<:AbstractString};
                        require_all_extensions::Bool = false,
                        allow_skip::AbstractVector{<:AbstractString} = String[],
                        require_extensions::AbstractVector{<:AbstractString} = String[])
    found_set = Set(String.(found))
    skipped_prefixes = [String(s) * "." for s in skipped]
    in_skipped_ext(r) = any(p -> startswith(r, p), skipped_prefixes)

    missing_reason = sort!([String(r) for r in found if !haskey(table, r)])
    stale = sort!([String(r) for r in keys(table) if !(r in found_set) && !in_skipped_ext(r)])

    allow_set = Set(String.(allow_skip))
    disallowed_skipped = require_all_extensions ? sort!([String(s) for s in skipped if !(s in allow_set)]) : String[]
    skipped_set = Set(String.(skipped))
    missing_required = sort!([String(r) for r in require_extensions if r in skipped_set])

    ok = isempty(missing_reason) && isempty(stale) && isempty(disallowed_skipped) && isempty(missing_required)
    return (; ok, missing_reason, stale, disallowed_skipped, missing_required)
end

function main(args = ARGS)
    opts = parse_args(args)
    MOD = Base.require(Main, opts.pkg)
    Base.invokelatest(check_package, MOD, opts)
end

check_package(MOD, PKG::Symbol, CHECK::Bool) =
    check_package(MOD, (; pkg = PKG, check = CHECK, require_all_extensions = false,
                          allow_skip = String[], require_extensions = String[]))

function check_package(MOD, opts)
    project = TOML.parsefile(joinpath(pkgdir(MOD), "Project.toml"))
    extensions = get(project, "extensions", Dict{String,Any}())
    uuids = package_uuids(project)
    validate_extension_options(opts.pkg, extensions, opts.allow_skip, opts.require_extensions)
    # Load triggers for every extension whose triggers are all present in the active environment.
    loaded = Set{Base.PkgId}()
    for (_, triggers) in sort!(collect(extensions); by = first)
        trigs = trigger_list(triggers)
        pkgids = [trigger_pkgid(t, uuids) for t in trigs]
        any(isnothing, pkgids) && continue
        for pkgid in pkgids
            pkgid in loaded && continue
            push!(loaded, pkgid)
            Base.require(pkgid)
        end
    end
    Base.invokelatest(report_audit, MOD, opts, extensions, uuids)
end

function report_audit(MOD, opts, extensions, uuids)
    types = audit(MOD)
    skipped = String[]
    for (name, triggers) in sort!(collect(extensions); by = first)
        ext = Base.get_extension(MOD, Symbol(name))
        if ext === nothing
            missing = filter(t -> trigger_pkgid(t, uuids) === nothing, trigger_list(triggers))
            isempty(missing) && error("Extension $name did not load")
            push!(skipped, String(name))
            println("Skipping extension $name (triggers unavailable: ", join(missing, ", "), ")")
        else
            println("Auditing extension $name")
            audit(ext, types, name * ".")
        end
    end
    found = sort!(collect(keys(types)))
    if !opts.check
        println(opts.pkg, ": ", length(found), " fields with a non-concrete or abstract-element type")
        foreach(r -> println("  ", r, "::", types[r]), found)
        ext_res = evaluate_check(String[], Dict{String,Any}(), skipped;
                                 require_all_extensions = opts.require_all_extensions,
                                 allow_skip = opts.allow_skip,
                                 require_extensions = opts.require_extensions)
        for s in ext_res.disallowed_skipped
            println("extension skipped but required: ", s)
        end
        for r in ext_res.missing_required
            println("required extension was not loaded: ", r)
        end
        ext_res.ok || exit(1)
    else
        table = get(TOML.parsefile(joinpath(@__DIR__, "type_audit_exceptions.toml")), string(opts.pkg), Dict{String,Any}())
        res = evaluate_check(found, table, skipped;
                             require_all_extensions = opts.require_all_extensions,
                             allow_skip = opts.allow_skip,
                             require_extensions = opts.require_extensions)
        for r in res.missing_reason
            println("not concrete and not an exception: ", r, "::", types[r])
        end
        for r in res.stale
            println("exception for a field that is concrete now (or gone): ", r)
        end
        for s in res.disallowed_skipped
            println("extension skipped but required: ", s)
        end
        for r in res.missing_required
            println("required extension was not loaded: ", r)
        end
        println(opts.pkg, ": ", length(found), " erased fields, all listed with a reason: ", res.ok)
        res.ok || exit(1)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
