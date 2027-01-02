# ---------------------------------------------------------------------------
# Portable nodes (backlog O2): a factor, its parameters and its state in one file, as a description
# plus arrays. A safetensors file; its metadata holds a type tag, the constructor's arguments as
# plain data and the trees `ps` and `st`, whose arrays are the file's tensors. Nothing in a file is
# code, and nothing in it is evaluated: a tag is looked up in a registry. See `portable.md`.
# ---------------------------------------------------------------------------

"""
    PortableError(msg)

Thrown when a node cannot be stored, or a file cannot be read as one ([`save_node`](@ref), [`load_node`](@ref)).
"""
struct PortableError <: Exception
    msg::String
end
Base.showerror(io::IO, e::PortableError) = print(io, "PortableError: ", e.msg)
_refuse(parts...) = throw(PortableError(string(parts...)))

# --- The registry ------------------------------------------------------------

struct _PortableType
    tag::String
    type::Type
    version::Int
end
const _PORTABLE_TYPES = Dict{String,_PortableType}()
const _PORTABLE_LOCK = ReentrantLock()

"""
    register_portable!(tag::String, T::Type; version = 1)

Allow values of the type `T` in portable files, under the name `tag` (`"Package.Type"`). `T` needs methods of
[`portable_description`](@ref) and [`portable_construct`](@ref), a factor also of [`portable_shapes`](@ref). Call it in the `__init__` of the package that owns
`T`. Raise `version` when the description or the parameters change, and add a method of [`portable_migrate`](@ref).
"""
function register_portable!(tag::String, T::Type; version::Int = 1)
    version >= 1 || throw(ArgumentError("register_portable!: version must be at least 1; got $version"))
    @lock _PORTABLE_LOCK begin
        old = get(_PORTABLE_TYPES, tag, nothing)
        old === nothing || old.type === T || throw(ArgumentError("register_portable!: the tag \"$tag\" already names $(old.type)"))
        _PORTABLE_TYPES[tag] = _PortableType(tag, T, version)
    end
    return nothing
end
_portable_type(tag::String) = @lock _PORTABLE_LOCK get(_PORTABLE_TYPES, tag, nothing)
_portable_type_of(@nospecialize(x)) = @lock _PORTABLE_LOCK begin
    for e in values(_PORTABLE_TYPES)
        x isa e.type && return e
    end
    nothing
end

"""
    portable_description(x) -> NamedTuple

The arguments that rebuild `x`, as plain data: `nothing`, `Bool`, `Int`, `Float16/32/64`, `Rational{Int}`, `String`, `Symbol`, tuples and named tuples, `Array`s of
numbers, `Diagonal` and `Symmetric` of one, and values of other registered types. [`portable_construct`](@ref) is its inverse.
"""
function portable_description end

"""
    portable_construct(::Type{T}, d::NamedTuple) -> T

The `T` that [`portable_description`](@ref) describes as `d`. `d` may come from a file that is not trusted, so go through a constructor that checks its arguments.
"""
function portable_construct end

"""
    portable_shapes(f) -> (; ps, st)

The sizes that the arrays of the parameters and the state of `f` must have: trees of named tuples whose leaves are sizes (tuples of `Int`). `nothing` in the place of a tree
is not checked, which is the default for both.
"""
portable_shapes(f) = (; ps = nothing, st = nothing)

"""
    portable_migrate(::Type{T}, ::Val{v}, d, ps, st) -> (d, ps, st)

Bring the description, parameters and state of a `T` stored with version `v` to version `v + 1`. An object inside another one gets its own part of the parameters and state if
the outer type names it in [`portable_members`](@ref), and `nothing` for both otherwise. The outer object is migrated first; objects inside `d` are not built at that time, and can be
moved but not read.
"""
portable_migrate(::Type{T}, ::Val{v}, d, ps, st) where {T,v} = _refuse("there is no migration of $T from version $v to $(v + 1)")

"""
    portable_members(::Type{T}, d::NamedTuple)

Which objects in the description `d` of a `T` have a part of its parameters and state: pairs of a path in `d` and a path in the trees, both tuples of names, such as
`((:parts, :u) => (:u,),)`. Needed for their migration. None by default.
"""
portable_members(::Type, d) = ()

"""
    portable_refusal(x) -> String or nothing

Why `x` cannot be stored, for the error message of a type that is left out on purpose.
"""
portable_refusal(x) = nothing

# --- JSON: what safetensors and the codec need, read strictly -----------------
#
# Objects are vectors of pairs, in order. Numbers are integers; the codec writes floats as strings.

const _JObject = Vector{Pair{String,Any}}
const _JSON_DEPTH = 200

_write_json(io::IO, ::Nothing) = print(io, "null")
_write_json(io::IO, x::Union{Bool,Int}) = print(io, x)
function _write_json(io::IO, s::String)
    print(io, '"')
    for c in s
        c == '"' ? print(io, "\\\"") : c == '\\' ? print(io, "\\\\") :
        c < ' ' ? print(io, "\\u", string(UInt16(c); base = 16, pad = 4)) : print(io, c)
    end
    print(io, '"')
end
function _write_json(io::IO, x::_JObject)
    print(io, '{')
    for (i, (k, v)) in enumerate(x)
        i == 1 || print(io, ',')
        _write_json(io, k); print(io, ':'); _write_json(io, v)
    end
    print(io, '}')
end
function _write_json(io::IO, x::Vector{Any})
    print(io, '[')
    for (i, v) in enumerate(x)
        i == 1 || print(io, ',')
        _write_json(io, v)
    end
    print(io, ']')
end
_json(x) = sprint(_write_json, x)

mutable struct _JSONText
    const s::String
    const what::String      # for messages
    i::Int                  # the next byte
end
function _parse_json(s::String, what::String)
    isvalid(s) || _refuse(what, " is not valid UTF-8")
    p = _JSONText(s, what, 1)
    x = _json_value(p, 0)
    _json_space(p)
    p.i > ncodeunits(s) || _json_error(p, "text after the end")
    return x
end
_json_error(p, msg) = _refuse(p.what, " is not the JSON of a portable file: ", msg, " at byte ", p.i)
_json_peek(p) = p.i <= ncodeunits(p.s) ? codeunit(p.s, p.i) : _json_error(p, "it ends too early")
_json_next(p) = (c = _json_peek(p); p.i += 1; c)
function _json_space(p)
    while p.i <= ncodeunits(p.s) && codeunit(p.s, p.i) in (0x20, 0x09, 0x0a, 0x0d)
        p.i += 1
    end
end
_json_expect(p, c::Char) = _json_peek(p) == UInt8(c) ? (p.i += 1; nothing) : _json_error(p, "expected '$c'")

function _json_value(p, depth)
    depth <= _JSON_DEPTH || _json_error(p, "nested too deeply")
    _json_space(p)
    c = _json_peek(p)
    c == UInt8('{') && return _json_object(p, depth)
    c == UInt8('[') && return _json_array(p, depth)
    c == UInt8('"') && return _json_string(p)
    for (word, value) in (("null", nothing), ("true", true), ("false", false))
        if startswith(SubString(p.s, p.i), word)
            p.i += ncodeunits(word)
            return value
        end
    end
    return _json_integer(p)
end
function _json_object(p, depth)
    _json_expect(p, '{')
    out = _JObject()
    _json_space(p)
    _json_peek(p) == UInt8('}') && (p.i += 1; return out)
    seen = Set{String}()
    while true
        _json_space(p)
        k = _json_string(p)
        k in seen && _json_error(p, "the key $(repr(k)) twice")
        push!(seen, k)
        _json_space(p); _json_expect(p, ':')
        push!(out, k => _json_value(p, depth + 1))
        _json_space(p)
        _json_peek(p) == UInt8(',') || break
        p.i += 1
    end
    _json_expect(p, '}')
    return out
end
function _json_array(p, depth)
    _json_expect(p, '[')
    out = Any[]
    _json_space(p)
    _json_peek(p) == UInt8(']') && (p.i += 1; return out)
    while true
        push!(out, _json_value(p, depth + 1))
        _json_space(p)
        _json_peek(p) == UInt8(',') || break
        p.i += 1
    end
    _json_expect(p, ']')
    return out
end
function _json_string(p)
    _json_expect(p, '"')
    out = IOBuffer()
    while true
        c = _json_next(p)
        c == UInt8('"') && return String(take!(out))
        c < 0x20 && _json_error(p, "a control character in a string")
        c == UInt8('\\') || (write(out, c); continue)
        e = Char(_json_next(p))
        if e == 'u'
            u = _json_hex(p)
            if 0xd800 <= u < 0xdc00                          # the first half of a surrogate pair
                _json_expect(p, '\\'); _json_expect(p, 'u')
                v = _json_hex(p)
                0xdc00 <= v < 0xe000 || _json_error(p, "half of a surrogate pair")
                u = 0x10000 + ((u - 0xd800) << 10) + (v - 0xdc00)
            elseif 0xdc00 <= u < 0xe000
                _json_error(p, "half of a surrogate pair")
            end
            print(out, Char(u))
        else
            k = findfirst(e, "\"\\/bfnrt")
            k === nothing && _json_error(p, "an unknown escape")
            print(out, "\"\\/\b\f\n\r\t"[k])
        end
    end
end
function _json_hex(p)
    u = UInt32(0)
    for _ in 1:4
        d = findfirst(==(lowercase(Char(_json_next(p)))), "0123456789abcdef")
        d === nothing && _json_error(p, "a bad \\u escape")
        u = 16u + UInt32(d - 1)
    end
    return u
end
function _json_integer(p)
    m = match(r"\G-?(?:0|[1-9][0-9]*)(?![0-9.eE])", p.s, p.i)
    m === nothing && _json_error(p, "expected a value (numbers are integers here)")
    n = tryparse(Int, m.match)
    n === nothing && _json_error(p, "an integer beyond Int64")
    p.i += ncodeunits(m.match)
    return n
end

# --- Plain data to JSON --------------------------------------------------------

# (element type, its name in safetensors), the largest first
const _TENSOR_TYPES = ((Float64, "F64"), (Int64, "I64"), (UInt64, "U64"), (Float32, "F32"), (Int32, "I32"), (UInt32, "U32"),
                       (Float16, "F16"), (Int16, "I16"), (UInt16, "U16"), (Int8, "I8"), (UInt8, "U8"), (Bool, "BOOL"))
const _TensorElement = Union{Float64,Int64,UInt64,Float32,Int32,UInt32,Float16,Int16,UInt16,Int8,UInt8,Bool}
_tensor_name(T::Type) = only(name for (S, name) in _TENSOR_TYPES if S === T)

struct _PortableWriter
    arrays::Dict{String,Array}
    shared::IdDict{Any,String}      # the arrays of `ps` and `st` and their names: one that occurs twice is written once
    owned::Set{String}              # the names of those that belong to a registered object in `ps` or `st`
    inside::Bool                    # whether such an object is being written
end
_PortableWriter() = _PortableWriter(Dict{String,Array}(), IdDict{Any,String}(), Set{String}(), false)

_tagged(pairs::Pair...) = _JObject(collect(Pair{String,Any}, pairs))

_encode(w, x::Union{Nothing,Bool,Int,String}, at) = x
_encode(w, x::Symbol, at) = _tagged("symbol" => String(x))
_encode(w, x::Float64, at) = _tagged("float64" => string(x))
_encode(w, x::Float32, at) = _tagged("float32" => string(x))
_encode(w, x::Float16, at) = _tagged("float16" => string(x))
_encode(w, x::Rational{Int}, at) = _tagged("rational" => Any[numerator(x), denominator(x)])
# loops, not closures, and no specialisation: one compiled method for every tree
function _encode(w, @nospecialize(x::Tuple), at)
    out = Any[]
    for i in 1:length(x)
        push!(out, _encode(w, x[i], "$at/$i"))
    end
    return _tagged("tuple" => out)
end
function _encode(w, @nospecialize(x::NamedTuple), at)
    out = _JObject()
    for k in keys(x)
        push!(out, String(k) => _encode(w, getfield(x, k), "$at/$k"))
    end
    return _tagged("named" => out)
end
function _encode(w, x::Array{T}, at) where {T<:_TensorElement}
    isconcretetype(T) || _refuse(at, " is an array of the abstract element type ", T)
    tree = !startswith(at, "factor") && !w.inside           # `ps` and `st`, without the objects in them
    name = tree ? get(w.shared, x, nothing) : nothing
    if name === nothing
        name, i = at, 1
        while haskey(w.arrays, name)           # ("a/b",) and ("a", "b") have the same path
            name = "$at#$(i += 1)"
        end
        w.arrays[name] = x
        tree && (w.shared[x] = name)
        w.inside && push!(w.owned, name)
    end
    return _tagged("array" => name, "eltype" => _tensor_name(T), "size" => collect(Any, size(x)))
end
_encode(w, x::Diagonal, at) = _tagged("diagonal" => _encode(w, x.diag, at))
_encode(w, x::Symmetric, at) = _tagged("symmetric" => _encode(w, parent(x), at), "uplo" => string(x.uplo))
function _encode(w, @nospecialize(x), at)
    e = _portable_type_of(x)
    if e === nothing
        why = portable_refusal(x)
        why === nothing || _refuse(at, ": a ", nameof(typeof(x)), " cannot be stored: ", why)
        x isa Function && _refuse(at, " is a function; functions and closures are not stored")
        if x isa AbstractArray
            _device_leaf(x) === nothing || _refuse(at, " is on a device; move it to the CPU first")
            _refuse(at, " is a ", typeof(x), "; only an Array of ", join(first.(_TENSOR_TYPES), ", "), ", and a Diagonal or Symmetric of one, can be stored")
        end
        _refuse(at, " is a ", typeof(x), ", which has no registered type tag (`register_portable!`)")
    end
    return _tagged("object" => e.tag, "version" => e.version, "data" => _encode(_PortableWriter(w.arrays, w.shared, w.owned, !startswith(at, "factor")), portable_description(x), at))
end

# the object of a description, checked against it
function _portable_rebuild(e::_PortableType, @nospecialize(d), at)
    d isa NamedTuple || _refuse(at, ": the arguments of ", e.tag, " are not a named tuple")
    x = try
        portable_construct(e.type, d)
    catch err
        err isa Union{InterruptException,OutOfMemoryError,PortableError} && rethrow()
        _refuse(at, ": ", e.tag, " refuses its stored arguments: ", first(split(sprint(showerror, err), '\n')))
    end
    x isa e.type && _same_plain(portable_description(x), d) ||
        _refuse(at, ": the arguments of ", e.tag, " do not come back from its constructor unchanged (one is missing, additional or altered)")
    return x
end

_same_plain(@nospecialize(a::NamedTuple), @nospecialize(b::NamedTuple)) = keys(a) == keys(b) && _same_plain(values(a), values(b))
function _same_plain(@nospecialize(a::Tuple), @nospecialize(b::Tuple))
    length(a) == length(b) || return false
    for i in 1:length(a)
        _same_plain(a[i], b[i]) || return false
    end
    return true
end
_same_plain(a::Diagonal, b::Diagonal) = _same_plain(a.diag, b.diag)
_same_plain(a::Symmetric, b::Symmetric) = a.uplo == b.uplo && _same_plain(parent(a), parent(b))
function _same_plain(@nospecialize(a), @nospecialize(b))
    a isa Union{Array,Nothing,Real,String,Symbol} && return typeof(a) === typeof(b) && isequal(a, b)
    e = _portable_type_of(a)
    return e !== nothing && b isa e.type && _same_plain(portable_description(a), portable_description(b))
end

# --- JSON to plain data --------------------------------------------------------

struct _Tensor
    type::Type
    size::Vector{Int}       # as Julia counts it, the reverse of the file's shape
    offset::Int             # from the start of the file
end
struct _PortableReader
    source::Union{IO,Dict{String,Array}}      # the file, or when saving the arrays themselves
    tensors::Dict{String,_Tensor}
    mapped::Bool
    trees::Dict{String,Array}                 # the arrays of `ps` and `st` read so far
    constants::Set{String}                    # those of the factor
    shared::IdDict{Any,Nothing}               # the arrays that `ps` and `st` mention more than once
end
_PortableReader(source, tensors, mapped) = _PortableReader(source, tensors, mapped, Dict{String,Array}(), Set{String}(), IdDict{Any,Nothing}())

# the description of an object, read but not built: its parameters may have to be migrated first
struct _Stored
    type::_PortableType
    version::Int
    data::NamedTuple
    at::String
end

_symbol(s, at) = s isa String && !occursin('\0', s) ? Symbol(s) : _refuse(at, " is not a name")

# Plain data; with `tree` that of `ps` or `st`. Objects come as `_Stored`.
function _decode(r::_PortableReader, x, at::String; tree::Bool = false)
    x isa Union{Nothing,Bool,Int,String} && return x
    x isa _JObject && !isempty(x) || _refuse(at, ": expected plain data")
    kind, v = first(x)
    fields = Tuple(first.(x))
    inner(y, name) = _decode(r, y, "$at/$name"; tree)
    if fields == ("symbol",)
        return _symbol(v, at)
    elseif fields == ("float64",) || fields == ("float32",) || fields == ("float16",)
        T = kind == "float64" ? Float64 : kind == "float32" ? Float32 : Float16
        y = v isa String ? tryparse(T, v) : nothing
        return y === nothing ? _refuse(at, " is not a ", T) : y
    elseif fields == ("rational",)
        v isa Vector{Any} && length(v) == 2 && all(n -> n isa Int, v) && v[2] > 0 && gcd(v[1], v[2]) == 1 || _refuse(at, " is not a reduced fraction")
        return v[1] // v[2]
    elseif fields == ("tuple",)
        v isa Vector{Any} || _refuse(at, " is not a tuple")
        return Tuple(Any[inner(y, i) for (i, y) in enumerate(v)])
    elseif fields == ("named",)
        v isa _JObject || _refuse(at, " is not a named tuple")
        return NamedTuple{Tuple(Symbol[_symbol(k, at) for (k, _) in v])}(Tuple(Any[inner(y, k) for (k, y) in v]))
    elseif fields == ("array", "eltype", "size")
        return _decode_array(r, v, x[2].second, x[3].second, at, tree)
    elseif fields == ("diagonal",)
        d = _decode(r, v, at; tree)
        return d isa Vector ? Diagonal(d) : _refuse(at, " is not a diagonal")
    elseif fields == ("symmetric", "uplo")
        M, uplo = _decode(r, v, at; tree), x[2].second
        M isa Matrix && size(M, 1) == size(M, 2) && uplo in ("U", "L") || _refuse(at, " is not a symmetric matrix")
        return Symmetric(M, Symbol(uplo))
    elseif fields == ("object", "version", "data")
        return _decode_object(r, x, at)
    end
    _refuse(at, ": unknown kind of data ", repr(kind))
end

function _decode_object(r, x, at)
    x isa _JObject && Tuple(first.(x)) == ("object", "version", "data") || _refuse(at, " is not the description of a registered type")
    tag, version, data = last.(x)
    tag isa String || _refuse(at, ": the type tag is not a string")
    e = _portable_type(tag)
    e === nothing && _refuse(at, ": unknown type tag ", repr(tag), "; load the package that registers it")
    version isa Int && version >= 1 || _refuse(at, ": the version of ", tag, " is not a positive integer")
    version <= e.version || _refuse(at, ": ", tag, " was stored with version ", version, ", but this package reads versions up to ", e.version)
    d = _decode(r, data, at)
    d isa NamedTuple || _refuse(at, ": the arguments of ", tag, " are not a named tuple")
    return _Stored(e, version, d, at)
end

# --- Building the objects: migration from the outside in, construction from the inside out ---

function _build(r, s::_Stored, ps, st)
    e, d = s.type, s.data
    for v in s.version:(e.version - 1)
        before = (; d, ps, st)
        d, ps, st = _migrate(e, v, d, ps, st, s.at)
        _keeps_sharing(r, before, (; d, ps, st)) ||
            _refuse(s.at, ": parameters that are shared cannot be migrated (", e.tag, ", version ", v, "); they would come back as copies")
    end
    members = portable_members(e.type, d)
    ps0, st0 = ps, st
    for (_, place) in members                  # a tree that was left out as `(;)` gets its parts, so that one member's migration does not hide the others
        ps, st = _with_subtree(ps, place, _subtree(ps0, place)), _with_subtree(st, place, _subtree(st0, place))
    end
    trees = Ref{Any}((ps, st))
    d = _build_inside(r, d, (), members, trees)
    return _portable_rebuild(e, d, s.at), trees[]...
end
# plain data with its objects built; the members' parts of the trees are replaced by what their migrations return
function _build_inside(r, @nospecialize(x), path::Tuple, members, trees)
    if x isa _Stored
        i = findfirst(m -> first(m) == path, members)
        i === nothing && return first(_build(r, x, nothing, nothing))
        place = last(members[i])
        ps, st = map(t -> _subtree(t, place), trees[])
        y, ps, st = _build(r, x, ps, st)
        trees[] = map((t, new) -> _with_subtree(t, place, new), trees[], (ps, st))
        return y
    elseif x isa NamedTuple
        return NamedTuple{keys(x)}(Tuple(Any[_build_inside(r, x[k], (path..., k), members, trees) for k in keys(x)]))
    elseif x isa Tuple
        return Tuple(Any[_build_inside(r, x[i], (path..., i), members, trees) for i in 1:length(x)])
    end
    return x
end
# the part of a tree at a path, `nothing` where there is none; an empty tree has only empty parts
function _subtree(@nospecialize(t), place)
    for k in place
        t isa NamedTuple || return nothing
        isempty(t) && return (;)
        t = get(t, k, nothing)
    end
    return t
end
function _with_subtree(@nospecialize(t), place, @nospecialize(new))
    new === nothing && return t
    isempty(place) && return new
    t isa NamedTuple || return t
    k = first(place)
    return merge(t, NamedTuple{(k,)}((_with_subtree(get(t, k, (;)), Base.tail(place), new),)))
end

# Whether a migration left every shared array shared. It may move one, mention it more often and drop a place. It is
# refused where a copy is possible: something new stands in a shared array's place, or there are fewer places and
# something new anywhere, or a shared array went into the description, whose arrays are not shared.
function _keeps_sharing(r, before, after)
    old, new = _leaves!(Pair{Tuple,Any}[], before, ()), _leaves!(Pair{Tuple,Any}[], after, ())
    known = IdDict{Any,Nothing}(x => nothing for (_, x) in old)
    was, is = _places(old), _places(new)
    fresh = Set{Tuple}(path for (path, x) in new if !haskey(known, x))
    kept = true
    for (x, paths) in was
        haskey(r.shared, x) || continue
        now = get(is, x, Tuple[])
        kept &= isdisjoint(paths, fresh) && (length(now) >= length(paths) || isempty(fresh)) && !any(p -> first(p) === :d, now)
    end
    for (x, paths) in is                       # shared from here on, for the migrations that follow
        x isa Array && length(paths) > 1 && (r.shared[x] = nothing)
    end
    return kept
end
function _places(leaves)
    out = IdDict{Any,Vector{Tuple}}()
    for (path, x) in leaves
        push!(get!(() -> Tuple[], out, x), path)
    end
    return out
end
# everything in plain data that is or may hold an array, with its path
function _leaves!(out, @nospecialize(x), path::Tuple)
    if x isa Diagonal
        _leaves!(out, x.diag, path)
    elseif x isa Symmetric
        _leaves!(out, parent(x), path)
    elseif x isa Union{Tuple,NamedTuple}
        for k in keys(x)
            _leaves!(out, x[k], (path..., k))
        end
    elseif !(x isa Union{Nothing,Number,Symbol,String})
        push!(out, path => x)
    end
    return out
end

function _migrate(e, v, d, ps, st, at)
    try
        d, ps, st = portable_migrate(e.type, Val(v), d, ps, st)
        d isa NamedTuple || throw(ArgumentError("the new description is not a named tuple"))
        return d, ps, st
    catch err
        err isa Union{InterruptException,OutOfMemoryError,PortableError} && rethrow()
        _refuse(at, ": the migration of ", e.tag, " from version ", v, " failed: ", first(split(sprint(showerror, err), '\n')))
    end
end

function _decode_array(r, name, T, dims, at, tree)
    t = name isa String ? get(r.tensors, name, nothing) : nothing
    t === nothing && _refuse(at, ": the file has no array ", repr(name))
    dims isa Vector{Any} && dims == t.size && T == _tensor_name(t.type) ||
        _refuse(at, ": the description gives the array ", repr(name), " the element type ", T, " and the size ", dims, ", the file has ", _tensor_name(t.type), " and ", t.size)
    read_one() = r.source isa Dict ? r.source[name] : _read_tensor(r.source, t.type, Tuple(t.size), t.offset, at, tree && r.mapped)
    # one tensor is read once, however often it is named. In the trees a second mention is the same array;
    # the factor's constructor may copy its arguments, so that there a second mention is refused.
    if tree
        haskey(r.trees, name) || return r.trees[name] = read_one()
        r.shared[r.trees[name]] = nothing
        return r.trees[name]
    end
    name in r.constants || haskey(r.trees, name) ? _refuse(at, ": the array ", repr(name), " is used twice; only ps and st may share arrays") : push!(r.constants, name)
    return read_one()
end

function _read_tensor(io, ::Type{T}, dims::Dims{N}, offset, at, mapped) where {T,N}
    any(iszero, dims) && return Array{T,N}(undef, dims)
    mapped && !iszero(offset % sizeof(T)) && _refuse(at, " is not aligned in the file, so it cannot be mapped; use mmap = false")
    if T === Bool                              # any other byte would be an invalid Bool
        bytes = _read_tensor(io, UInt8, dims, offset, at, mapped)
        all(<=(0x01), bytes) || _refuse(at, " has entries that are neither true nor false")
        mapped || return Array{Bool,N}(bytes)
    end
    mapped && return Mmap.mmap(io, Array{T,N}, dims, offset; grow = false)
    seek(io, offset)
    return read!(io, Array{T,N}(undef, dims))
end

# --- The container ---------------------------------------------------------------

const _PORTABLE_FORMAT = 1

_check_host() = ENDIAN_BOM == 0x04030201 || _refuse("portable files need a little-endian machine")

# The header of a file (padded), and its arrays in order.
function _portable_header(kind::String, content::_JObject, arrays)
    order = sort!(collect(Pair{String,Array}, arrays); by = p -> (-sizeof(eltype(p.second)), p.first))       # every array aligned for its type
    header = _tagged("__metadata__" => _tagged("lenticulum_format" => string(_PORTABLE_FORMAT), "kind" => kind, "content" => _json(content)))
    stop = 0
    for (name, x) in order
        start, stop = stop, stop + sizeof(x)
        push!(header, name => _tagged("dtype" => _tensor_name(eltype(x)), "shape" => collect(Any, reverse(size(x))), "data_offsets" => Any[start, stop]))
    end
    head = _json(header)
    return head * " "^mod(-(8 + ncodeunits(head)), 64), order, stop
end

# `put` writes the bytes of one array; a test gives one that falls short, as `write` does on a full disk
function _write_portable(path::AbstractString, head::String, order, put::F = write) where {F}
    if islink(path)                            # the file it points to is replaced, not the link
        ispath(path) || _refuse(repr(path), " is a symbolic link to a file that does not exist")
        path = realpath(path)
    end
    # a new file, renamed at the end: an interrupted write leaves the old one, and a mapped old one stays valid
    dir = dirname(abspath(path))
    mode = isfile(path) ? filemode(path) & 0o777 : nothing
    if mode === nothing
        part = tempname(dir; cleanup = false)
    else                                       # `mktemp` makes a file that nobody else can read; the old one's permissions come at the end
        part, io = mktemp(dir; cleanup = false)
        close(io)
    end
    try
        open(part, "w") do io
            write(io, htol(UInt64(ncodeunits(head))), head)
            foreach(p -> put(io, p.second), order)
        end
        mode === nothing || chmod(part, mode)
        _replace_file(path, part, 8 + ncodeunits(head) + sum(p -> sizeof(p.second), order; init = 0))
    catch
        rm(part; force = true)
        rethrow()
    end
    return nothing
end

# `part` in the place of `path`, if it is complete: on a full disk `write` returns a smaller number and does not throw
function _replace_file(path, part, bytes::Int)
    size = filesize(part)
    size == bytes || _refuse("only ", size, " of ", bytes, " bytes could be written for ", repr(path), " (is the disk full?); the file was not replaced")
    Base.rename(part, path)
    return nothing
end

_field(x::_JObject, name, at) = (i = findfirst(p -> p.first == name, x); i === nothing ? _refuse(at, " has no entry ", repr(name)) : x[i].second)

function _open_portable(io::IO, kind::String)
    _check_host()
    total = filesize(io)
    total >= 8 || _refuse("the file has ", total, " bytes, too few for a portable file")
    n = ltoh(read(io, UInt64))
    n <= total - 8 || _refuse("the file is truncated, or not a portable file: its header should have ", n, " bytes, and ", total - 8, " follow")
    return _check_header(String(read(io, Int(n))), kind, total)
end

# The checked header of a file of `total` bytes: its content (JSON) and its tensors.
function _check_header(text::String, kind::String, total::Int)
    header = _parse_json(text, "the header")
    header isa _JObject || _refuse("the header is not a JSON object")
    meta = _field(header, "__metadata__", "the header")
    meta isa _JObject || _refuse("the header's __metadata__ is not a JSON object")
    format = _field(meta, "lenticulum_format", "the metadata")
    format == string(_PORTABLE_FORMAT) || _refuse("unknown format version ", repr(format), "; this package reads version ", _PORTABLE_FORMAT)
    stored = _field(meta, "kind", "the metadata")
    stored == kind || _refuse("the file holds a ", repr(stored), ", not a ", repr(kind))
    content = _field(meta, "content", "the metadata")
    content isa String || _refuse("the description is not a string")
    data = 8 + ncodeunits(text)
    spans = Tuple{Int,Int}[]
    tensors = Dict{String,_Tensor}()
    for (name, x) in header
        name == "__metadata__" && continue
        t, stop = _tensor(x, data, total - data, "the array $(repr(name))")
        push!(spans, (t.offset - data, stop))
        tensors[name] = t
    end
    at = 0
    for (start, stop) in sort!(spans)
        start == at || _refuse("the arrays of the file overlap or leave a gap at byte ", at)
        at = stop
    end
    at == total - data || _refuse("the file has ", total - data - at, " bytes that belong to no array")
    return _parse_json(content, "the description"), tensors
end

function _tensor(x, data::Int, available::Int, at)
    x isa _JObject && length(x) == 3 || _refuse(at, " is not described by dtype, shape and data_offsets")
    dtype, shape, offsets = _field(x, "dtype", at), _field(x, "shape", at), _field(x, "data_offsets", at)
    i = findfirst(p -> p[2] == dtype, _TENSOR_TYPES)
    i === nothing && _refuse(at, " has the unknown element type ", repr(dtype))
    T = _TENSOR_TYPES[i][1]
    shape isa Vector{Any} && length(shape) <= 32 && all(d -> d isa Int && d >= 0, shape) || _refuse(at, " has no valid shape")
    offsets isa Vector{Any} && length(offsets) == 2 && all(o -> o isa Int, offsets) && 0 <= offsets[1] <= offsets[2] || _refuse(at, " has no valid data_offsets")
    start, stop = offsets
    stop <= available || _refuse("the file is truncated: ", at, " ends at byte ", stop, " of the data, which has ", available)
    # the product without overflow; an empty array may not have absurd other sizes either
    elements = 1
    for d in shape
        widemul(elements, max(d, 1)) <= 2^48 || _refuse(at, " has a shape that is too large")
        elements *= max(d, 1)
    end
    any(iszero, shape) && (elements = 0)
    stop - start == elements * sizeof(T) || _refuse(at, " has ", stop - start, " bytes; its shape and element type need ", elements * sizeof(T))
    return _Tensor(T, reverse(Int[d for d in shape]), data + start), stop
end

# --- Nodes -----------------------------------------------------------------------

_no_arrays(@nospecialize(shape)) = shape isa NamedTuple && all(_no_arrays, values(shape))

# `x`, checked against the sizes. Where a tree without any array is left out (the state of a composite of stateless
# factors written as `(;)`), it is filled in, since the members look for their part by name.
function _fit(@nospecialize(x), @nospecialize(shape), at)
    shape === nothing && return x
    if shape isa NamedTuple
        x isa NamedTuple || _refuse(at, " must be a named tuple; got a ", typeof(x))
        isempty(x) && _no_arrays(shape) && return shape
        issetequal(keys(x), keys(shape)) || _refuse(at, " must have the entries ", keys(shape), "; got ", keys(x))
        return NamedTuple{keys(x)}(Tuple(Any[_fit(x[k], shape[k], "$at/$k") for k in keys(x)]))
    end
    x isa AbstractArray{<:Real} || _refuse(at, " must be an array of real numbers; got a ", typeof(x))
    size(x) == shape || _refuse(at, " must have the size ", shape, "; got ", size(x))
    return x
end
function _fit_node(f, ps, st)
    f isa AbstractLenticulumFactor || _refuse("a node needs a factor; got a ", typeof(f))
    ps isa NamedTuple && st isa NamedTuple || _refuse("ps and st must be named tuples; got ", typeof(ps), " and ", typeof(st))
    shapes = portable_shapes(f)
    return (; factor = f, ps = _fit(ps, shapes.ps, "ps"), st = _fit(st, shapes.st, "st"))
end

# The node of a checked header; `source` has the arrays.
function _read_node(source, content, tensors, mapped::Bool)
    content isa _JObject && Tuple(first.(content)) == ("factor", "ps", "st") || _refuse("the description is not that of a node")
    r = _PortableReader(source, tensors, mapped)
    ps = _decode(r, content[2].second, "ps"; tree = true)
    st = _decode(r, content[3].second, "st"; tree = true)
    stored = _decode_object(r, content[1].second, "factor")
    for name in keys(tensors)
        haskey(r.trees, name) || name in r.constants || _refuse("the description does not use the array ", repr(name), " of the file")
    end
    ps, st = map(t -> _build_inside(r, t, (), (), nothing), (ps, st))      # objects in the trees have no parameters of their own
    return _fit_node(_build(r, stored, ps, st)...)
end

# Two arrays over the same memory that are not the same array (a `reshape`) would come back independent, and so would
# an array of a registered object in the trees, which its constructor may copy.
function _check_memory(w::_PortableWriter)
    at = [(UInt(pointer(x)), sizeof(x), name) for (x, name) in w.shared if sizeof(x) > 0]
    for name in w.owned
        x = w.arrays[name]
        sizeof(x) > 0 && push!(at, (UInt(pointer(x)), sizeof(x), name))
    end
    sort!(at)
    for i in 2:length(at)
        at[i - 1][1] + at[i - 1][2] <= at[i][1] && continue
        at[i - 1][3] in w.owned || at[i][3] in w.owned ?
            _refuse(at[i - 1][3], " and ", at[i][3], " use the same memory, and one is part of a registered object; the sharing would be lost. Copy one") :
            _refuse(at[i - 1][3], " and ", at[i][3], " use the same memory without being the same array; the sharing would be lost. Copy one, or use one array for both")
    end
    return nothing
end

"""
    save_node(path, factor, ps = (;), st = (;))

Write a factor with its parameters and state to the file `path`: a type tag with a version, the constructor's arguments as plain data, and the arrays as raw bytes. The file is in
the safetensors format and holds no code. An existing file is replaced once the new one is complete, and its permissions are kept. Read it with [`load_node`](@ref).

Throws a [`PortableError`](@ref) for a factor whose type is not registered ([`register_portable!`](@ref)) or that holds a function, for arrays on a device, and for parameters whose names or
sizes do not fit the factor. A function that only draws initial parameters is left out; the loaded factor then has parameters, but `initialparameters` throws, unless it was the
constructor's default. An array that occurs more than once in `ps` and `st` is written once and comes back as one array. See `portable.md`.
"""
function save_node(path::AbstractString, factor, ps = (;), st = (;))
    w = _PortableWriter()
    content = _tagged("factor" => _encode(w, factor, "factor"), "ps" => _encode(w, ps, "ps"), "st" => _encode(w, st, "st"))
    _fit_node(factor, ps, st)
    _check_memory(w)
    _check_host()
    head, order, bytes = _portable_header("node", content, w.arrays)
    # the reader itself on what will be written, with the arrays in memory: what it would refuse is noticed
    # here, not when the original is gone
    _read_node(w.arrays, _check_header(head, "node", 8 + ncodeunits(head) + bytes)..., false)
    return _write_portable(path, head, order)
end

"""
    load_node(path; mmap = false) -> (; factor, ps, st)

Read a node that [`save_node`](@ref) wrote. With `mmap = true` the arrays of `ps` and `st` are mapped from the file instead of read. Copy them before any in-place update: they are
read-only, and writing into one can end the process. The file must not be changed in place while they are in use.

Nothing in the file is run. An unknown type tag or version, arguments that the factor's constructor refuses, arrays of the wrong size or element type and a truncated file throw a
[`PortableError`](@ref).
"""
function load_node(path::AbstractString; mmap::Bool = false)
    return open(path, "r") do io
        content, tensors = _open_portable(io, "node")
        return _read_node(io, content, tensors, mmap)
    end
end

# --- The types of this package ------------------------------------------------------

for T in (DiagonalCoupling, PathwiseCoupling, ExactCoupling)
    @eval portable_description(::$T) = (;)
    @eval portable_construct(::Type{$T}, d::NamedTuple) = $T()
end
portable_description(c::ScoreFunctionCoupling) = (; baseline = c.baseline)
portable_construct(::Type{ScoreFunctionCoupling}, d::NamedTuple) = ScoreFunctionCoupling(d.baseline)

portable_description(f::ComposedFactor) = (; first = f.first, second = f.second, coupling = f.coupling)
function portable_construct(::Type{ComposedFactor}, d::NamedTuple)
    d.first isa AbstractLenticulumFactor && d.second isa AbstractLenticulumFactor || throw(ArgumentError("the members of a ComposedFactor must be factors"))
    return ComposedFactor(d.first, d.second, d.coupling)
end
portable_members(::Type{ComposedFactor}, d) = ((:first,) => (:first,), (:second,) => (:second,))
function portable_shapes(f::ComposedFactor)
    a, b = portable_shapes(f.first), portable_shapes(f.second)
    return (; ps = (first = a.ps, second = b.ps), st = (first = a.st, second = b.st))
end

portable_description(f::TensorFactor) = (; parts = f.parts)
function portable_construct(::Type{TensorFactor}, d::NamedTuple)
    all(p -> p isa AbstractLenticulumFactor, values(d.parts)) || throw(ArgumentError("the parts of a TensorFactor must be factors"))
    return TensorFactor(d.parts)
end
portable_members(::Type{TensorFactor}, d) = (p = get(d, :parts, nothing); p isa NamedTuple ? map(k -> (:parts, k) => (k,), keys(p)) : ())
portable_shapes(f::TensorFactor) = (; ps = map(p -> portable_shapes(p).ps, f.parts), st = map(p -> portable_shapes(p).st, f.parts))

function __init__()
    for T in (DiagonalCoupling, PathwiseCoupling, ExactCoupling, ScoreFunctionCoupling, ComposedFactor, TensorFactor)
        register_portable!("LenticulumCore.$(nameof(T))", T)
    end
end
