# ---------------------------------------------------------------------------
# Portable nodes (backlog O2): a factor, its parameters and its state in one file, as a description
# plus arrays. A safetensors file; its metadata holds a type tag, the constructor's arguments as
# plain data and the trees `ps` and `st`, whose arrays are the file's tensors. Nothing in a file is
# code, and nothing in it is evaluated: a tag is looked up in a registry. Mycelium stores whole graphs
# and trainings in the same way (Q66). See `portable.md`.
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

The arguments that rebuild `x`, as plain data: `nothing`, `Bool`, `Int`, `Float16/32/64`, `Rational{Int}`, `String`, `Symbol`, tuples and named tuples, `Vector{Any}`, `Array`s of
numbers (or views of one without gaps, which come back as an `Array`), `Diagonal` and `Symmetric` of one, and values of other registered types. [`portable_construct`](@ref) is its inverse.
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
    portable_shared(::Type{T}) -> Tuple of names

The arguments in the description of a `T` whose arrays the object holds itself, not as copies, after [`portable_construct`](@ref). An array in one of them that also occurs
elsewhere in a file's parameters, state, messages, … is then one array again after loading. None by default: the arrays of the object come back as its own. That the constructor
keeps them is checked for each object. When a version renames such an argument, leave the old name in the tuple.
"""
portable_shared(::Type) = ()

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
const _LIST_DEPTH = _JSON_DEPTH ÷ 2          # a list takes two levels of JSON
const _MAX_REPEATED = 5_000_000              # elements of lists that are written again because the list, or what holds it, occurs again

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
    views::Dict{String,AbstractArray}   # of those in `arrays` that are copies of a view: the view
    shared::IdDict{Any,String}      # the arrays that may be shared, and their names: one that occurs twice is written once
    trees::Set{String}              # the names of those that occur outside the factor: in `ps`, `st`, …
    owned::Set{String}              # the names of the arrays there that an object keeps for itself
    objects::IdDict{Any,String}     # the mutable objects written so far, and where
    tree::Bool                      # whether this is outside the factor
    lists::Int                      # how many lists this is inside of
    seen::IdDict{Any,Nothing}       # the lists and objects written so far
    repeated::Vector{Int}           # one number: how many elements of lists were written again: lists of shared lists double with each level
    again::Bool                     # whether this is inside one that is written again
    share::Bool                     # whether arrays may be shared here: in the trees, and in the arguments that `portable_shared` names
end
_PortableWriter() = _PortableWriter(Dict{String,Array}(), Dict{String,AbstractArray}(), IdDict{Any,String}(), Set{String}(), Set{String}(), IdDict{Any,String}(), false, 0, IdDict{Any,Nothing}(), [0], false, false)
_writer(w::_PortableWriter, tree::Bool, share::Bool; lists = w.lists, again = w.again) = _PortableWriter(w.arrays, w.views, w.shared, w.trees, w.owned, w.objects, tree, lists, w.seen, w.repeated, again, share)
# whether `x` is written again, by itself or as a part
function _again!(w, @nospecialize(x))
    again = w.again || haskey(w.seen, x)
    again || (w.seen[x] = nothing)
    return again
end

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
# a list of unlike things; its elements are not part of any type, so it may be long
function _encode(w, x::Vector{Any}, at)
    w.lists < _LIST_DEPTH || _refuse(first(at, 40), "… is nested too deeply, or a list contains itself")
    again = _again!(w, x)
    again && (w.repeated[1] += length(x)) > _MAX_REPEATED &&
        _refuse(first(at, 40), "… : lists that occur in several places are written once for each, which would be more than ", _MAX_REPEATED, " elements here")
    inner = _writer(w, w.tree, w.share; lists = w.lists + 1, again)
    return _tagged("list" => Any[_encode(inner, y, "$at/$i") for (i, y) in enumerate(x)])
end
function _encode(w, @nospecialize(x::NamedTuple), at)
    out = _JObject()
    for k in keys(x)
        push!(out, String(k) => _encode(w, getfield(x, k), "$at/$k"))
    end
    return _tagged("named" => out)
end
_encode(w, x::Array{<:_TensorElement}, at) = _encode_array(w, x, at)
function _encode_array(w, @nospecialize(x::AbstractArray), at)
    T = eltype(x)
    isconcretetype(T) || _refuse(at, " is an array of the abstract element type ", T)
    name = w.share ? get(w.shared, x, nothing) : nothing
    if name === nothing
        name, i = at, 1
        while haskey(w.arrays, name)           # ("a/b",) and ("a", "b") have the same path
            name = "$at#$(i += 1)"
        end
        w.arrays[name] = x isa Array ? x : Array(x)
        x isa Array || (w.views[name] = x)
        w.share && (w.shared[x] = name)
    end
    w.tree && push!(w.share ? w.trees : w.owned, name)
    return _tagged("array" => name, "eltype" => _tensor_name(T), "size" => collect(Any, size(x)))
end
# A view or a reshape of an ordinary array, without gaps: `train!` returns parameters that are views of one flat vector. It comes back as an Array.
function _dense_view(@nospecialize(x))
    x isa StridedArray && eltype(x) <: _TensorElement || return false
    root = x
    while !(root isa Array)
        root === parent(root) && return false
        root = parent(root)
    end
    step = 1
    for d in 1:ndims(x)
        size(x, d) == 1 || isempty(x) || stride(x, d) == step || return false
        step *= size(x, d)
    end
    return true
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
            _dense_view(x) && return _encode_array(w, x, at)
            _device_leaf(x) === nothing || _refuse(at, " is on a device; move it to the CPU first")
            _refuse(at, " is a ", typeof(x), "; only an Array of ", join(first.(_TENSOR_TYPES), ", "), " or a view of one without gaps, and a Diagonal or Symmetric of one, can be stored")
        end
        _refuse(at, " is a ", typeof(x), ", which has no registered type tag (`register_portable!`)")
    end
    if ismutable(x)                            # a random generator: two places with one are not two generators
        haskey(w.objects, x) && _refuse(at, " is the same ", e.tag, " as ", w.objects[x], "; it would come back as two. Store it once")
        w.objects[x] = at
    end
    data, kept, again = _JObject(), portable_shared(e.type), _again!(w, x)
    for (k, y) in pairs(portable_description(x)::NamedTuple)
        push!(data, String(k) => _encode(_writer(w, w.tree, k in kept; again), y, "$at/$k"))
    end
    return _tagged("object" => e.tag, "version" => e.version, "data" => _tagged("named" => data))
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
    back = x isa e.type ? portable_description(x) : nothing
    back isa NamedTuple && _same_plain(back, d) ||
        _refuse(at, ": the arguments of ", e.tag, " do not come back from its constructor unchanged (one is missing, additional or altered)")
    for k in portable_shared(e.type)
        haskey(d, k) && !_same_arrays(back[k], d[k]) && _refuse(at, ": ", e.tag, " does not keep the arrays of its argument ", k, ", although `portable_shared` names it")
    end
    return x
end
# whether two equal trees of plain data hold the same arrays
function _same_arrays(@nospecialize(a), @nospecialize(b))
    a isa Union{Tuple,NamedTuple,Vector{Any}} && return all(map(_same_arrays, values(a), values(b)))
    a isa Diagonal && return a.diag === b.diag
    a isa Symmetric && return parent(a) === parent(b)
    return !(a isa Array) || a === b
end

_same_plain(@nospecialize(a::NamedTuple), @nospecialize(b::NamedTuple)) = keys(a) == keys(b) && _same_plain(values(a), values(b))
function _same_plain(@nospecialize(a::Tuple), @nospecialize(b::Tuple))
    length(a) == length(b) || return false
    for i in 1:length(a)
        _same_plain(a[i], b[i]) || return false
    end
    return true
end
_same_plain(a::Vector{Any}, b::Vector{Any}) = length(a) == length(b) && all(i -> _same_plain(a[i], b[i]), eachindex(a))
_same_plain(a::Diagonal, b::Diagonal) = _same_plain(a.diag, b.diag)
_same_plain(a::Symmetric, b::Symmetric) = a.uplo == b.uplo && _same_plain(parent(a), parent(b))
function _same_plain(@nospecialize(a), @nospecialize(b))
    a === b && return true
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
    trees::Dict{String,Array}                 # the arrays read so far that may be shared (those of `ps` and `st`)
    constants::Set{String}                    # those that an object keeps for itself
    shared::IdDict{Any,Nothing}               # the arrays that are mentioned more than once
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

# Plain data; `share`: its arrays may occur elsewhere, `mapped`: and are mapped if the reader maps. Objects come as `_Stored`.
function _decode(r::_PortableReader, x, at::String; share::Bool = false, mapped::Bool = false)
    x isa Union{Nothing,Bool,Int,String} && return x
    x isa _JObject && !isempty(x) || _refuse(at, ": expected plain data")
    kind, v = first(x)
    fields = Tuple(first.(x))
    inner(y, name) = _decode(r, y, "$at/$name"; share, mapped)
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
    elseif fields == ("list",)
        v isa Vector{Any} || _refuse(at, " is not a list")
        return Any[inner(y, i) for (i, y) in enumerate(v)]
    elseif fields == ("named",)
        v isa _JObject || _refuse(at, " is not a named tuple")
        return NamedTuple{Tuple(Symbol[_symbol(k, at) for (k, _) in v])}(Tuple(Any[inner(y, k) for (k, y) in v]))
    elseif fields == ("array", "eltype", "size")
        return _decode_array(r, v, x[2].second, x[3].second, at, share, mapped)
    elseif fields == ("diagonal",)
        d = _decode(r, v, at; share, mapped)
        return d isa Vector ? Diagonal(d) : _refuse(at, " is not a diagonal")
    elseif fields == ("symmetric", "uplo")
        M, uplo = _decode(r, v, at; share, mapped), x[2].second
        M isa Matrix && size(M, 1) == size(M, 2) && uplo in ("U", "L") || _refuse(at, " is not a symmetric matrix")
        return Symmetric(M, Symbol(uplo))
    elseif fields == ("object", "version", "data")
        return _decode_object(r, x, at; mapped)
    end
    _refuse(at, ": unknown kind of data ", repr(kind))
end

function _decode_object(r, x, at; mapped::Bool = false)
    x isa _JObject && Tuple(first.(x)) == ("object", "version", "data") || _refuse(at, " is not the description of a registered type")
    tag, version, data = last.(x)
    tag isa String || _refuse(at, ": the type tag is not a string")
    e = _portable_type(tag)
    e === nothing && _refuse(at, ": unknown type tag ", repr(tag), "; load the package that registers it")
    version isa Int && version >= 1 || _refuse(at, ": the version of ", tag, " is not a positive integer")
    version <= e.version || _refuse(at, ": ", tag, " was stored with version ", version, ", but this package reads versions up to ", e.version)
    data isa _JObject && length(data) == 1 && data[1].first == "named" && data[1].second isa _JObject || _refuse(at, ": the arguments of ", tag, " are not a named tuple")
    fields, kept = data[1].second, portable_shared(e.type)
    names = Symbol[_symbol(k, at) for (k, _) in fields]
    d = NamedTuple{Tuple(names)}(Tuple(Any[_decode(r, y, "$at/$k"; share = name in kept, mapped) for (name, (k, y)) in zip(names, fields)]))
    return _Stored(e, version, d, at)
end

# --- Building the objects: migration from the outside in, construction from the inside out ---

# An object and its parts of the trees, brought to the current versions.
function _build(r, s::_Stored, ps, st)
    _outdated(s) || return _build_current(s), ps, st
    e, d = s.type, s.data
    for v in s.version:(e.version - 1)
        before = (; d, ps, st)
        d, ps, st = _migrate(e, v, d, ps, st, s.at)
        _keeps_sharing(r, before, (; d, ps, st), portable_shared(e.type)) ||
            _refuse(s.at, ": parameters that are shared cannot be migrated (", e.tag, ", version ", v, "); they would come back as copies")
    end
    places = _members(e, d, s.at)
    done, order = Dict{Tuple,Any}(), Tuple[]               # each part of the trees, and what the migration of its member made of it
    d = _map_stored(d, ()) do x, path
        haskey(places, path) || return first(_build(r, x, nothing, nothing))
        made = nothing
        for place in places[path]                          # one object may have several parts: untied replicas of one factor
            y, p, q = _build(r, x, _subtree(ps, place), _subtree(st, place))
            made === nothing || _same_plain(made, y) || _refuse(x.at, ": its migration depends on which of its parameters it gets, at ", place)
            made = something(made, y)
            if haskey(done, place)                         # and several objects one part: tied factors
                _same_plain(done[place], (p, q)) || _refuse(x.at, ": its migration makes other parameters of ", place, " than that of another object that reads them")
            else
                done[place] = (p, q); push!(order, place)
            end
        end
        return made
    end
    ps = _with_subtrees(ps, Pair{Tuple,Any}[place => done[place][1] for place in order])
    st = _with_subtrees(st, Pair{Tuple,Any}[place => done[place][2] for place in order])
    return _portable_rebuild(e, d, s.at), ps, st
end
_build_current(s::_Stored) = _portable_rebuild(s.type, _map_stored((x, _) -> _build_current(x), s.data, ()), s.at)
# the objects in the trees, which have no parameters of their own
_build_inside(r, @nospecialize(x)) = _map_stored((y, _) -> first(_build(r, y, nothing, nothing)), x, ())

# whether an object, or one inside it, is of an older version
function _outdated(@nospecialize(x))
    x isa _Stored && return x.version < x.type.version || _outdated(x.data)
    return x isa Union{Tuple,NamedTuple,Vector{Any}} && any(_outdated, values(x))
end
# plain data with `f(object, path)` in the place of each stored object
function _map_stored(f, @nospecialize(x), path::Tuple)
    x isa _Stored && return f(x, path)
    x isa NamedTuple && return NamedTuple{keys(x)}(Tuple(Any[_map_stored(f, x[k], (path..., k)) for k in keys(x)]))
    x isa Tuple && return Tuple(Any[_map_stored(f, x[i], (path..., i)) for i in 1:length(x)])
    x isa Vector{Any} && return Any[_map_stored(f, y, (path..., i)) for (i, y) in enumerate(x)]
    return x
end
# path of an object in the description => the places of its parameters
function _members(e, d, at)
    places = Dict{Tuple,Vector{Tuple}}()
    try
        for (path, place) in portable_members(e.type, d)
            push!(get!(() -> Tuple[], places, path), place)
        end
    catch err
        err isa Union{InterruptException,OutOfMemoryError,PortableError} && rethrow()
        _refuse(at, ": ", e.tag, " does not find its members in its stored arguments: ", first(split(sprint(showerror, err), '\n')))
    end
    return places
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
# the tree with new parts at their places, in one pass
function _with_subtrees(@nospecialize(t), parts::Vector{Pair{Tuple,Any}})
    parts = filter(p -> last(p) !== nothing, parts)
    isempty(parts) && return t
    i = findfirst(p -> isempty(first(p)), parts)
    i === nothing || return last(parts[i])
    t isa NamedTuple || return t
    names, inside = collect(Symbol, keys(t)), Dict{Symbol,Vector{Pair{Tuple,Any}}}()
    for (place, new) in parts
        k = first(place)
        k in keys(t) || haskey(inside, k) || push!(names, k)
        push!(get!(() -> Pair{Tuple,Any}[], inside, k), Base.tail(place) => new)
    end
    return NamedTuple{Tuple(names)}(Tuple(Any[haskey(inside, k) ? _with_subtrees(get(t, k, (;)), inside[k]) : t[k] for k in names]))
end

# Whether a migration left every shared array shared. It may move one, mention it more often and drop a place. It is
# refused where a copy is possible: something new stands in a shared array's place, or there are fewer places and
# something new anywhere, or a shared array went into an argument whose arrays are not shared (`kept` are those that are).
function _keeps_sharing(r, before, after, kept)
    old, new = _leaves!(Pair{Tuple,Any}[], before, ()), _leaves!(Pair{Tuple,Any}[], after, ())
    known = IdDict{Any,Nothing}(x => nothing for (_, x) in old)
    was, is = _places(old), _places(new)
    fresh = Set{Tuple}(path for (path, x) in new if !haskey(known, x))
    kept = true
    for (x, paths) in was
        haskey(r.shared, x) || continue
        now = get(is, x, Tuple[])
        kept &= isdisjoint(paths, fresh) && (length(now) >= length(paths) || isempty(fresh)) && !any(p -> first(p) === :d && !(p[2] in kept), now)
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
    elseif x isa Union{Tuple,NamedTuple,Vector{Any}}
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

function _decode_array(r, name, T, dims, at, share, mapped)
    t = name isa String ? get(r.tensors, name, nothing) : nothing
    t === nothing && _refuse(at, ": the file has no array ", repr(name))
    dims isa Vector{Any} && dims == t.size && T == _tensor_name(t.type) ||
        _refuse(at, ": the description gives the array ", repr(name), " the element type ", T, " and the size ", dims, ", the file has ", _tensor_name(t.type), " and ", t.size)
    read_one() = r.source isa Dict ? r.source[name] : _read_tensor(r.source, t.type, Tuple(t.size), t.offset, at, mapped && r.mapped)
    # one tensor is read once, however often it is named. Where arrays may be shared a second mention is the same array;
    # elsewhere a constructor may copy its arguments, so that there a second mention is refused.
    twice() = _refuse(at, ": the array ", repr(name), " is used twice; only ps and st may share arrays, and objects that keep them")
    if share
        name in r.constants && twice()
        haskey(r.trees, name) || return r.trees[name] = read_one()
        r.shared[r.trees[name]] = nothing
        return r.trees[name]
    end
    name in r.constants || haskey(r.trees, name) ? twice() : push!(r.constants, name)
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

const _PORTABLE_FORMAT = 2              # 2 added lists to the codec and models to the kinds (Q66); 1 is read as it is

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
    format in ntuple(string, _PORTABLE_FORMAT) || _refuse("unknown format version ", repr(format), "; this package reads versions up to ", _PORTABLE_FORMAT)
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
_fit_trees(root, ps, st) = (shapes = portable_shapes(root); (_fit(ps, shapes.ps, "ps"), _fit(st, shapes.st, "st")))
function _fit_node(f, ps, st)
    f isa AbstractLenticulumFactor || _refuse("a node needs a factor; got a ", typeof(f))
    ps isa NamedTuple && st isa NamedTuple || _refuse("ps and st must be named tuples; got ", typeof(ps), " and ", typeof(st))
    ps, st = _fit_trees(f, ps, st)
    return (; factor = f, ps, st)
end

# What a checked header describes: an object, its `ps` and `st`, and further trees, under these names. `source` has the arrays.
function _read_content(source, content, tensors, mapped::Bool, names::Tuple)
    content isa _JObject && Tuple(first.(content)) == names || _refuse("the description is not that of a ", names[1] == "factor" ? "node" : names[1])
    r = _PortableReader(source, tensors, mapped)
    trees = Any[_decode(r, content[i].second, names[i]; share = true, mapped = i <= 3) for i in 2:length(names)]
    stored = _decode_object(r, content[1].second, names[1])
    for name in keys(tensors)
        haskey(r.trees, name) || name in r.constants || _refuse("the description does not use the array ", repr(name), " of the file")
    end
    trees = Any[_build_inside(r, t) for t in trees]
    root, ps, st = _build(r, stored, trees[1], trees[2])
    return root, ps, st, trees[3:end]...
end

# Two arrays over the same memory that are not the same array (a `reshape`) would come back independent, and so would
# an array that an object in the trees keeps for itself.
function _check_memory(w::_PortableWriter)
    at = Tuple{UInt,Int,String}[]
    lost(a, b) = a in w.owned || b in w.owned ?
        _refuse(a, " and ", b, " use the same memory, and one is part of a registered object; the sharing would be lost. Copy one") :
        _refuse(a, " and ", b, " use the same memory without being the same array; the sharing would be lost. Copy one, or use one array for both")
    empty_ = IdDict{Any,String}()                       # an empty array has no memory to compare, but it is an object
    for names in (w.trees, w.owned), name in names
        x, bytes = get(w.views, name, w.arrays[name]), sizeof(w.arrays[name])
        if bytes > 0
            push!(at, (UInt(pointer(x)), bytes, name))
        else
            names === w.owned && haskey(empty_, x) && lost(empty_[x], name)
            empty_[x] = name
        end
    end
    sort!(at)
    for i in 2:length(at)
        at[i - 1][1] + at[i - 1][2] <= at[i][1] || lost(at[i - 1][3], at[i][3])
    end
    return nothing
end

# Write an object and its trees under `names`. `check` takes what is stored, and refuses it or returns what the reader gives.
function _save_portable(check, path::AbstractString, kind::String, names::Tuple, root, trees::Tuple)
    w = _PortableWriter()
    content = _tagged(names[1] => _encode(w, root, names[1]))
    for (name, t) in zip(Base.tail(names), trees)
        push!(content, name => _encode(_writer(w, true, true), t, name))
    end
    check(root, trees...)
    _check_memory(w)
    _check_host()
    head, order, bytes = _portable_header(kind, content, w.arrays)
    # the reader itself on what will be written, with the arrays in memory: what it would refuse is noticed
    # here, not when the original is gone
    check(_read_content(w.arrays, _check_header(head, kind, 8 + ncodeunits(head) + bytes)..., false, names)...)
    return _write_portable(path, head, order)
end
function _load_portable(check, path::AbstractString, kind::String, names::Tuple, mmap::Bool)
    return open(path, "r") do io
        content, tensors = _open_portable(io, kind)
        return check(_read_content(io, content, tensors, mmap, names)...)
    end
end

"""
    save_node(path, factor, ps = (;), st = (;))

Write a factor with its parameters and state to the file `path`: a type tag with a version, the constructor's arguments as plain data, and the arrays as raw bytes. The file is in
the safetensors format and holds no code. An existing file is replaced once the new one is complete, and its permissions are kept. Read it with [`load_node`](@ref).

Throws a [`PortableError`](@ref) for a factor whose type is not registered ([`register_portable!`](@ref)) or that holds a function, for arrays on a device, and for parameters whose names or
sizes do not fit the factor. A function that only draws initial parameters is left out; the loaded factor then has parameters, but `initialparameters` throws, unless it was the
constructor's default. An array that occurs more than once in `ps` and `st` is written once and comes back as one array. See `portable.md`.
"""
save_node(path::AbstractString, factor, ps = (;), st = (;)) = _save_portable(_fit_node, path, "node", ("factor", "ps", "st"), factor, (ps, st))

"""
    load_node(path; mmap = false) -> (; factor, ps, st)

Read a node that [`save_node`](@ref) wrote. With `mmap = true` the arrays of `ps` and `st` are mapped from the file instead of read. Copy them before any in-place update: they are
read-only, and writing into one can end the process. The file must not be changed in place while they are in use.

Nothing in the file is run. An unknown type tag or version, arguments that the factor's constructor refuses, arrays of the wrong size or element type and a truncated file throw a
[`PortableError`](@ref).
"""
load_node(path::AbstractString; mmap::Bool = false) = _load_portable(_fit_node, path, "node", ("factor", "ps", "st"), mmap)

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

# --- Beliefs: the messages of a stored training (Q66) ---
#
# A belief holds the arrays it is given, and messages share them: replicas that start alike have one precision, which the
# batched rules recognise by identity (Mycelium's `belief_block`). So the arrays are shared in a file, too.

# labels and samples: an array of numbers, or a list of anything else, which gets its element type back
_plain_list(x, array = identity) = x
_plain_list(x::Array{<:_TensorElement}, array = identity) = array(x)
_plain_list(x::AbstractVector, array = identity) = Any[y for y in x]
_from_list(x::Vector{Any}) = identity.(x)
_from_list(x) = x

portable_description(::TrivialBelief) = (;)
portable_construct(::Type{TrivialBelief}, d::NamedTuple) = TrivialBelief()
portable_description(b::DiracBelief) = (; b.value)
portable_construct(::Type{DiracBelief}, d::NamedTuple) = DiracBelief(d.value)
portable_shared(::Type{DiracBelief}) = (:value,)
portable_description(b::GaussianBelief) = (; b.η, b.Λ, b.improper)
portable_construct(::Type{GaussianBelief}, d::NamedTuple) = GaussianBelief(d.η, d.Λ, d.improper)
portable_shared(::Type{GaussianBelief}) = (:η, :Λ)
portable_description(b::ExtendedGaussian) = (; b.μ, b.Σ, b.D)
function portable_construct(::Type{ExtendedGaussian}, d::NamedTuple)
    n = length(d.μ)
    size(d.Σ) == (n, n) && size(d.D, 1) == n || throw(DimensionMismatch("μ has length $n, but Σ is $(size(d.Σ)) and D is $(size(d.D))"))
    return ExtendedGaussian(Val(:normalised), d.μ, d.Σ, d.D)
end
portable_shared(::Type{ExtendedGaussian}) = (:μ, :Σ, :D)
portable_description(b::CategoricalBelief) = (; b.logp, labels = _plain_list(b.labels, copy))          # one message may stand in several places
function portable_construct(::Type{CategoricalBelief}, d::NamedTuple)
    d.labels === nothing || d.labels isa Vector && length(d.labels) == length(d.logp) || throw(ArgumentError("need one label per state"))
    return CategoricalBelief(Val(:log), d.logp, _from_list(d.labels))
end
portable_shared(::Type{CategoricalBelief}) = (:logp,)
portable_description(b::MixtureBelief) = (; components = Any[c for c in b.components], b.logw)
function portable_construct(::Type{MixtureBelief}, d::NamedTuple)
    isempty(d.components) && throw(ArgumentError("a mixture needs at least one component"))
    length(d.components) == length(d.logw) || throw(ArgumentError("need one weight per component"))
    return MixtureBelief(Val(:log), _from_list(d.components), d.logw)
end
portable_shared(::Type{MixtureBelief}) = (:logw,)
portable_description(b::SampleBelief) = (; samples = _plain_list(b.samples), b.weights)
portable_construct(::Type{SampleBelief}, d::NamedTuple) = SampleBelief(_from_list(d.samples), d.weights)
portable_shared(::Type{SampleBelief}) = (:samples, :weights)
portable_refusal(::LogPotentialBelief) = "it holds the function logφ, and functions are not stored"

# --- Random generators: the five words of Julia's default one ---

portable_description(r::Xoshiro) = (; state = UInt64[r.s0, r.s1, r.s2, r.s3, r.s4])
function portable_construct(::Type{Xoshiro}, d::NamedTuple)
    d.state isa Vector{UInt64} && length(d.state) == 5 || throw(ArgumentError("the state of a Xoshiro is five UInt64"))
    all(iszero, d.state[1:4]) && throw(ArgumentError("the state of a Xoshiro must not be zero"))
    return Xoshiro(d.state...)
end
portable_refusal(::TaskLocalRNG) = "it stands for the generator of the running task; store `copy(rng)`, a Xoshiro in the same state"
portable_refusal(::MersenneTwister) = "Julia does not document its state; use a Xoshiro for a training that is to be continued"
portable_refusal(::RandomDevice) = "it has no state, so nothing drawn from it can be repeated"

function __init__()
    for T in (DiagonalCoupling, PathwiseCoupling, ExactCoupling, ScoreFunctionCoupling, ComposedFactor, TensorFactor,
              TrivialBelief, DiracBelief, GaussianBelief, ExtendedGaussian, CategoricalBelief, MixtureBelief, SampleBelief)
        register_portable!("LenticulumCore.$(nameof(T))", T)
    end
    register_portable!("Random.Xoshiro", Xoshiro)
end
