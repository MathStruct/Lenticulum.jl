# Portable nodes (O2), the part of this package: the container, the plain data, versions, and the refusal of everything else.
# The factors of Lenticulum are in lib/Lenticulum.jl/test/portable_nodes.jl.
module PortableTests

using LenticulumCore, LinearAlgebra, Random, Test
using LenticulumCore: AbstractLenticulumFactor
const LC = LenticulumCore

# any plain data and any tree of arrays
struct Holder{D} <: AbstractLenticulumFactor
    data::D
end
LC.portable_description(f::Holder) = (; f.data)
LC.portable_construct(::Type{Holder}, d::NamedTuple) = Holder(d.data)

# version 2 of a type whose version 1 had `width` for `dim` and one matrix `W` for `A` and `b`
struct Versioned <: AbstractLenticulumFactor
    dim::Int
end
LC.portable_description(f::Versioned) = (; f.dim)
LC.portable_construct(::Type{Versioned}, d::NamedTuple) = Versioned(d.dim)
LC.portable_shapes(f::Versioned) = (; ps = (; A = (f.dim, f.dim), b = (f.dim,)), st = (;))
LC.portable_migrate(::Type{Versioned}, ::Val{1}, d, ps, st) =
    ((; dim = d.width), ps === nothing ? nothing : (; A = ps.W[:, 1:(end - 1)], b = ps.W[:, end]), st)

# keeps the array `kept`, and copies `own`
struct Keeping <: AbstractLenticulumFactor
    kept::Vector{Float64}
    own::Vector{Float64}
end
LC.portable_description(f::Keeping) = (; f.kept, f.own)
LC.portable_construct(::Type{Keeping}, d::NamedTuple) = Keeping(d.kept, copy(d.own))
LC.portable_shared(::Type{Keeping}) = (:kept,)
struct Copying <: AbstractLenticulumFactor                # says that it keeps its array, and does not
    x::Vector{Float64}
end
LC.portable_description(f::Copying) = (; f.x)
LC.portable_construct(::Type{Copying}, d::NamedTuple) = Copying(copy(d.x))
LC.portable_shared(::Type{Copying}) = (:x,)
# its description makes a new list each time
struct Listing <: AbstractLenticulumFactor
    data::Vector{Any}
end
LC.portable_description(f::Listing) = (; data = copy(f.data))
LC.portable_construct(::Type{Listing}, d::NamedTuple) = Listing(d.data)
register_portable!("Test.Listing", Listing)
# members with the names of their parts of the trees
struct Fan <: AbstractLenticulumFactor
    members::Vector{Any}
    places::Vector{Any}
end
LC.portable_description(f::Fan) = (; f.members, f.places)
LC.portable_construct(::Type{Fan}, d::NamedTuple) = Fan(d.members, d.places)
LC.portable_members(::Type{Fan}, d) = [(:members, i) => (name,) for (i, name) in d.places]

struct Unregistered <: AbstractLenticulumFactor end
mutable struct Rounding <: AbstractLenticulumFactor      # its constructor does not keep its argument
    x::Float64
end
LC.portable_description(f::Rounding) = (; f.x)
LC.portable_construct(::Type{Rounding}, d::NamedTuple) = Rounding(round(d.x))

# holds another factor, whose parameters are in `ps.inside.it`; version 1 had them in `ps.it`
struct Outer{F} <: AbstractLenticulumFactor
    member::F
end
LC.portable_description(f::Outer) = (; f.member)
LC.portable_construct(::Type{Outer}, d::NamedTuple) = Outer(d.member)
LC.portable_shapes(f::Outer) = (s = LC.portable_shapes(f.member); (; ps = (; inside = (; it = s.ps)), st = (; inside = (; it = s.st))))
LC.portable_members(::Type{Outer}, d) = ((:member,) => (:inside, :it),)
LC.portable_migrate(::Type{Outer}, ::Val{1}, d, ps, st) = ((; member = d.factor), ps === nothing ? nothing : (; inside = ps), st === nothing ? nothing : (; inside = st))

# its migration is the function that a test puts here
struct Migrating <: AbstractLenticulumFactor end
const MIGRATION = Ref{Any}()
LC.portable_description(::Migrating) = (;)
LC.portable_construct(::Type{Migrating}, d::NamedTuple) = isempty(d) ? Migrating() : throw(ArgumentError("no arguments"))
LC.portable_migrate(::Type{Migrating}, ::Val{1}, d, ps, st) = MIGRATION[](d, ps, st)

# version 2 has one `W` for both members
struct Tied{A,B} <: AbstractLenticulumFactor
    first::A
    second::B
end
LC.portable_description(f::Tied) = (; f.first, f.second)
LC.portable_construct(::Type{Tied}, d::NamedTuple) = Tied(d.first, d.second)
LC.portable_members(::Type{Tied}, d) = ((:first,) => (:first,), (:second,) => (:second,))
LC.portable_migrate(::Type{Tied}, ::Val{1}, d, ps, st) = (d, (first = ps, second = ps), st)

# uses its state by the members' names
struct Stateful <: AbstractLenticulumFactor end
LC.portable_description(::Stateful) = (;)
LC.portable_construct(::Type{Stateful}, d::NamedTuple) = Stateful()
LC.portable_shapes(::Stateful) = (; ps = (;), st = (; count = (1,)))

register_portable!("Test.Holder", Holder)
register_portable!("Test.Versioned", Versioned; version = 2)
register_portable!("Test.Rounding", Rounding)
register_portable!("Test.Outer", Outer; version = 2)
register_portable!("Test.Stateful", Stateful)
register_portable!("Test.Migrating", Migrating; version = 2)
register_portable!("Test.Tied", Tied; version = 2)
register_portable!("Test.Keeping", Keeping)
register_portable!("Test.Copying", Copying)
register_portable!("Test.Fan", Fan)

same(a, b) = LC._same_plain(a, b)
bits(x::Array{Bool}) = x
bits(x::Array) = reinterpret(UInt8, vec(x))
bitwise(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && all(bitwise(a[k], b[k]) for k in keys(a))
bitwise(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(bitwise, a, b))
bitwise(a::Array, b::Array) = typeof(a) === typeof(b) && size(a) == size(b) && bits(a) == bits(b)
bitwise(a, b) = a === b

message(f) = try f(); "" catch e; e isa PortableError ? sprint(showerror, e) : rethrow() end
refused(f, part) = occursin(part, message(f))

# the file as (header, data), changed and written back
function rewrite(change, path)
    bytes = read(path)
    n = Int(only(reinterpret(UInt64, bytes[1:8])))
    header, data = LC._parse_json(String(bytes[9:(8 + n)]), "the header"), bytes[(9 + n):end]
    header, data = change(header, data)
    text = header isa String ? header : LC._json(header)
    out = tempname()
    write(out, UInt64(ncodeunits(text)), text, data)
    return out
end
put(x, k, v) = Pair{String,Any}[p.first == k ? k => v : p for p in x]
at(x, k) = only(p.second for p in x if p.first == k)
content(change) = (header, data) -> begin
    meta = at(header, "__metadata__")
    (put(header, "__metadata__", put(meta, "content", LC._json(change(LC._parse_json(at(meta, "content"), ""))))), data)
end
tensor(change, name) = (header, data) -> (put(header, name, change(at(header, name))), data)

random_array(rng, T, dims) = T === Bool ? collect(rand(rng, Bool, dims...)) : rand(rng, T, dims...)

@testset "Portable nodes: container and codec (O2)" begin
    path = tempname()

    @testset "plain data" begin
        data = (; a = nothing, b = true, c = -3, d = typemin(Int), s = "\"é\\\n\u1f600 𝄞\0", sym = Symbol("odd name/#"), f = 0.1, g = 0.1f0, h = Float16(0.1),
                  inf = (Inf, -Inf32, -0.0), q = 2 // 3, empty = (;), t = (), nested = ((; x = (1, (2.5,))),), D = Diagonal([1.0f0, 2.0f0]),
                  S = Symmetric([1.0 2.0; 7.0 3.0], :L), obj = Holder((; k = [1, 2])))
        save_node(path, Holder(data))
        f = load_node(path).factor
        @test same(f, Holder(data))
        @test typeof(f.data.g) === Float32 && f.data.sym === data.sym && f.data.s == data.s
        @test f.data.S.uplo == 'L' && parent(f.data.S) == parent(data.S)       # the triangle that is not read, too
        @test f.data.inf[3] === -0.0
        save_node(path, Holder(NaN))
        @test isnan(load_node(path).factor.data)
    end

    @testset "arrays: every element type, nested trees, mapped" begin
        rng = Xoshiro(1)
        leaf(T) = (; v = random_array(rng, T, (5,)), m = random_array(rng, T, (3, 2)), t = random_array(rng, T, (2, 1, 3)), none = random_array(rng, T, (0, 4)), point = fill(first(random_array(rng, T, (1,)))))
        ps = NamedTuple(Symbol(T) => (leaf(T), (; deep = (; er = leaf(T)))) for (T, _) in LC._TENSOR_TYPES)
        ps = merge(ps, (; special = [NaN, reinterpret(Float64, 0x7ff8000000000123), -0.0, 5.0e-324], n = 3))
        # different paths of the same text
        st = NamedTuple{(Symbol("a/b"), :a)}(([1.0], (; b = [2.0])))
        save_node(path, Holder(1), ps, st)
        n = load_node(path)
        @test bitwise(n.ps, ps) && bitwise(n.st, st)
        m = load_node(path; mmap = true)
        @test bitwise(m.ps, ps) && bitwise(m.st, st)
        # that a mapped array is read-only is not tested: writing into one ends the process on Julia 1.12
        n.ps.Float64[1].v[1] = 0.0                                              # read, not mapped: writable
        save_node(path, Holder(2))                                              # replaces the file that is mapped
        @test bitwise(m.ps, ps) && load_node(path).factor.data == 2
        mktempdir() do dir                                                      # nothing is left beside the file
            save_node(joinpath(dir, "node"), Holder(2)); save_node(joinpath(dir, "node"), Holder(3))
            @test readdir(dir) == ["node"]
        end
    end

    # written by hand from the specification: what stands in files must stay readable
    @testset "a file of format 1" begin
        content = """{"factor":{"object":"Test.Holder","version":1,"data":{"named":{"data":{"tuple":[{"float32":"0.5"},{"symbol":"x"}]}}}},""" *
                  """"ps":{"named":{"A":{"array":"ps/A","eltype":"F32","size":[3,2]}}},"st":{"named":{}}}"""
        header = """{"__metadata__":{"lenticulum_format":"1","kind":"node","content":$(repr(content))},""" *
                 """"ps/A":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"""
        write(path, UInt64(ncodeunits(header)), header, Float32[1, 2, 3, 4, 5, 6])
        n = load_node(path)
        @test n.factor.data === (0.5f0, :x) && n.ps.A == Float32[1 4; 2 5; 3 6] && n.st === (;)
        if ncodeunits(header) % 4 == 0
            @test load_node(path; mmap = true).ps.A == n.ps.A
        else
            @test refused(() -> load_node(path; mmap = true), "not aligned")
        end
    end

    @testset "versions" begin
        ps = (; A = [1.0 2.0; 3.0 4.0], b = [5.0, 6.0])
        save_node(path, Versioned(2), ps)
        @test load_node(path).ps == ps
        # the same node as version 1 wrote it
        save_node(path, Holder((; width = 2)), (; W = [1.0 2.0 5.0; 3.0 4.0 6.0]))
        old(version) = rewrite(content(c -> put(c, "factor", Pair{String,Any}["object" => "Test.Versioned", "version" => version,
            "data" => at(at(at(c, "factor"), "data"), "named")[1].second])), path)
        n = load_node(old(1))
        @test n.factor === Versioned(2) && n.ps == ps
        @test refused(() -> load_node(old(3)), "reads versions up to 2")
        @test refused(() -> load_node(old(0)), "not a positive integer")
        # an object inside another one is migrated without the trees
        save_node(path, Holder(Holder((; width = 2))))
        inner = rewrite(content(function (c)
            f = at(c, "factor"); d = at(f, "data"); o = at(at(d, "named"), "data")
            v1 = Pair{String,Any}["object" => "Test.Versioned", "version" => 1, "data" => at(at(o, "data"), "named")[1].second]
            return put(c, "factor", put(f, "data", put(d, "named", put(at(d, "named"), "data", v1))))
        end), path)
        @test load_node(inner).factor.data === Versioned(2)
        # a step without a method
        register_portable!("Test.Holder", Holder; version = 2)
        @test refused(() -> load_node(path), "no migration")
        register_portable!("Test.Holder", Holder; version = 1)
        @test_throws ArgumentError register_portable!("Test.Holder", Versioned)
        @test_throws ArgumentError register_portable!("Test.New", Holder; version = 0)
    end

    @testset "what cannot be saved" begin
        rm(path; force = true)
        no(part, f, ps = (;), st = (;)) = refused(() -> save_node(path, f, ps, st), part) && !isfile(path)
        @test no("no registered type tag", Unregistered())
        @test no("function", Holder(sin))
        let k = 2
            @test no("function", Holder((; g = x -> k * x)))
        end
        @test no("ps/f is a function", Holder(1), (; f = sin))
        @test no("only an Array", Holder(1), (; A = 1:3))
        for A in (view([1.0, 2.0, 3.0], 1:2:3), view(rand(3, 3), 1:2, :), rand(2, 2)', view([1.0, 2.0], [1, 2]))     # views with gaps, or no views of memory
            @test no("without gaps", Holder(1), (; A))
        end
        @test no("only an Array", Holder(1), (; A = [1.0im]))
        @test no("only an Array", Holder(1), (; A = Real[1.0]))
        @test no("no registered type tag", Holder(1), (; A = 1.0im))
        @test no("do not come back", Rounding(1.5))
        @test no("a node needs a factor", (; a = 1))
        @test no("must be named tuples", Holder(1), ([1.0],))
        @test no("size", Versioned(2), (; A = zeros(2, 2), b = zeros(3)))
        @test no("entries", Versioned(2), (; A = zeros(2, 2)))
        @test no("real numbers", Versioned(2), (; A = zeros(2, 2), b = 1.0))
        @test no("nested too deeply", Holder(foldl((x, _) -> (x,), 1:200; init = 1)))
    end

    @testset "what cannot be loaded" begin
        ps = (; A = [1.0 2.0; 3.0 4.0], b = [5.0, 6.0])
        save_node(path, Versioned(2), ps)
        no(part, change) = refused(() -> load_node(rewrite(change, path)), part)
        @test load_node(rewrite((h, d) -> (h, d), path)).ps == ps
        factor(change) = content(c -> put(c, "factor", change(at(c, "factor"))))
        # tags: neither a type nor a function is looked up
        for tag in ("Test.Unregistered", "Main.PortableTests.Unregistered", "Base.run", "run", "")
            @test no("unknown type tag", factor(f -> put(f, "object", tag)))
        end
        @test no("version", factor(f -> put(f, "version", 3)))
        @test no("version", factor(f -> put(f, "version", "2")))
        # arguments
        arg(x) = factor(f -> put(f, "data", Pair{String,Any}["named" => x]))
        @test no("refuses its stored arguments", arg(Pair{String,Any}[]))
        @test no("refuses its stored arguments", arg(Pair{String,Any}["dim" => "2"]))
        @test no("do not come back", arg(Pair{String,Any}["dim" => 2, "more" => 1]))
        @test no("unknown kind", arg(Pair{String,Any}["dim" => Pair{String,Any}["call" => "exit"]]))
        @test no("must have the size", arg(Pair{String,Any}["dim" => 3]))
        # arrays
        @test no("unknown element type", tensor(t -> put(t, "dtype", "F31"), "ps/A"))
        @test no("bytes", tensor(t -> put(t, "dtype", "F32"), "ps/A"))
        @test no("bytes", tensor(t -> put(t, "shape", Any[2, 3]), "ps/A"))
        @test no("too large", tensor(t -> put(t, "shape", Any[2^40, 2^40, 0]), "ps/A"))
        @test no("too large", tensor(t -> put(t, "shape", Any[typemax(Int), typemax(Int)]), "ps/A"))
        @test no("shape", tensor(t -> put(t, "shape", Any[-2, -2]), "ps/A"))
        @test no("description gives", tensor(t -> put(t, "shape", Any[4, 1]), "ps/A"))
        @test no("description gives", tensor(t -> put(t, "dtype", "I64"), "ps/A"))
        @test no("overlap", tensor(t -> put(t, "data_offsets", Any[0, 16]), "ps/b"))
        @test no("truncated", tensor(t -> put(t, "data_offsets", Any[2^40, 2^40 + 16]), "ps/b"))
        @test no("data_offsets", tensor(t -> put(t, "data_offsets", Any[-16, 0]), "ps/b"))
        @test no("belong to no array", (h, d) -> (h, [d; 0x00]))
        @test no("truncated", (h, d) -> (h, d[1:(end - 1)]))
        @test no("no array", content(c -> put(c, "ps", LC._parse_json("""{"named":{"A":{"array":"x","eltype":"F64","size":[2,2]}}}""", ""))))
        @test no("does not use", content(c -> put(c, "ps", Pair{String,Any}["named" => Pair{String,Any}[]])))
        # the frame
        meta(k, v) = (h, d) -> (put(h, "__metadata__", put(at(h, "__metadata__"), k, v)), d)
        @test no("unknown format version", meta("lenticulum_format", "3"))
        @test no("holds a \"graph\"", meta("kind", "graph"))
        @test no("not the JSON", meta("content", "{"))
        @test no("no entry", (h, d) -> (filter(p -> p.first != "__metadata__", h), d))
        for bad in ("[1,2", "{\"a\":1,\"a\":2}", "{\"a\":1.5}", "{\"a\":99999999999999999999}", "{} x", "{\"a\":\"\\ud800\"}", "{\"a\":01}", "\"\\q\"", "["^10_000, "{\"\\u00zz\":1}", "", "nul")
            @test no("not the JSON", (h, d) -> (bad, d))
        end
        # a Bool that is neither
        save_node(path, Holder(1), (; b = [true, false]))
        @test no("neither true nor false", (h, d) -> (h, [0x01, 0x02]))
        for bytes in (UInt8[], zeros(UInt8, 7), fill(0xff, 100), zeros(UInt8, 100))
            write(path, bytes)
            @test_throws PortableError load_node(path)
        end
    end

    # Findings of the review of pull request 302
    @testset "one array in several places" begin
        A, b = [1.0 2.0; 3.0 4.0], [5.0, 6.0]
        ps = (; first = (; A, b), second = (; A, b = copy(b)), D = Diagonal(b))
        save_node(path, Holder(1), ps, (; A))
        for mmap in (false, true)
            n = load_node(path; mmap)
            @test n.ps.first.A == A && n.ps.first.A === n.ps.second.A === n.st.A && n.ps.D.diag === n.ps.first.b
            @test n.ps.second.b == b && n.ps.second.b !== n.ps.first.b
        end
        n = load_node(path)
        n.ps.first.A[1] = 7.0
        @test n.ps.second.A[1] == 7.0
        # shared memory that is not one array cannot be kept
        for ps in ((; A, v = vec(A)), (; A, v = reshape(A, 4, 1)))
            @test refused(() -> save_node(path, Holder(1), ps), "use the same memory")
        end
        # a tensor named many times costs its size once in the trees, and is refused in the description
        x = rand(100_000)
        save_node(path, Holder(1), (; x))
        x1 = """{"array":"ps/x","eltype":"F64","size":[100000]}"""
        many = LC._parse_json("""{"tuple":[""" * join(fill(x1, 1000), ",") * "]}", "")
        big = rewrite(content(c -> put(c, "ps", Pair{String,Any}["named" => Pair{String,Any}["x" => many]])), path)
        load_node(big)
        @test @allocated(load_node(big)) < 20_000_000                   # 800 MB for the copies
        @test allequal(objectid, load_node(big).ps.x)
        twice = rewrite(content(c -> put(c, "factor", put(at(c, "factor"), "data", Pair{String,Any}["named" => Pair{String,Any}["data" => many]]))), path)
        @test refused(() -> load_node(twice), "used twice")
        save_node(path, Holder((x, x)))                                 # the factor's constants: two copies
        @test load_node(path).factor.data == (x, x)
    end

    # `train!` returns parameters that are views of one flat vector (Q66)
    @testset "views without gaps" begin
        θ = collect(1.0:12.0)
        A, b, c = reshape(view(θ, 1:6), 2, 3), view(θ, 7:8), view(θ, 9:8)
        M, one_ = view(reshape(collect(1.0f0:12.0f0), 3, 4), :, 2:3), view(rand(3, 3), 2:2, 2:2)
        ps = (; A, b, c, M, one_, same = (; A, D = Diagonal(b)), h = Holder(view(copy(θ), 2:3)))
        save_node(path, Holder(view(copy(θ), 1:2)), ps, (; b))
        for mmap in (false, true)
            n = load_node(path; mmap)
            @test n.ps.A isa Matrix{Float64} && n.ps.A == A && n.ps.b == b && n.ps.c == c && n.ps.M == M && n.ps.one_ == one_
            @test n.ps.A === n.ps.same.A && n.ps.b === n.st.b === n.ps.same.D.diag && n.ps.h.data == [2.0, 3.0] && n.factor.data == [1.0, 2.0]
        end
        for ps in ((; A, θ), (; A, B = view(θ, 2:3)), (; b, B = reshape(b, 1, 2)), (; h = Holder(view(θ, 2:3)), A))
            @test refused(() -> save_node(path, Holder(1), ps), "use the same memory")
        end
    end

    @testset "lists" begin
        list = Any[1, Any[], (; x = [1.0]), Holder(Any[:a, nothing]), [Any[2.5], 3]...]
        x = [1.0, 2.0]
        save_node(path, Holder(list), (; l = Any[x, (; y = x)]))
        n = load_node(path)
        @test n.factor.data isa Vector{Any} && same(n.factor, Holder(list)) && n.ps.l isa Vector{Any} && n.ps.l[1] === n.ps.l[2].y
        save_node(path, Holder(Any[i for i in 1:10_000]))                    # long, and no type of its own
        @test load_node(path).factor.data == 1:10_000
        @test refused(() -> save_node(path, Holder(Any[1, sin])), "factor/data/2 is a function")
        inside = Any[]; push!(inside, 1, (; inside), inside)                 # a list in itself, and one too deep for the reader (L-025-323)
        deep = foldl((l, _) -> Any[l], 1:20_000; init = Any[])
        for l in (inside, deep)
            @test refused(() -> save_node(path, Holder(l)), "nested too deeply, or a list contains itself")
            @test refused(() -> save_node(path, Holder(1), (; l)), "nested too deeply, or a list contains itself")
        end
        twice(x) = Any[x, x]                                                 # small in memory, 2^60 elements in the file (L-027-323)
        for l in (foldl((x, _) -> twice(x), 1:60; init = Any[1]), foldl((x, _) -> Holder(twice(x)), 1:40; init = Any[1]), foldl((x, _) -> Listing(twice(x)), 1:40; init = Any[1]))
            t = @elapsed @test refused(() -> save_node(path, Holder(l)), "lists that occur in several places")
            @test t < 60
        end
        l = foldl((x, _) -> twice(x), 1:10; init = Any[1.5])                 # a few are written as often as they occur
        save_node(path, Holder(l))
        @test same(load_node(path).factor, Holder(l))
        nested = foldl((l, _) -> Any[l], 1:60; init = Any[1.5])
        save_node(path, Holder(nested))
        @test same(load_node(path).factor, Holder(nested))
    end

    @testset "objects that keep their arrays (`portable_shared`)" begin
        x, y = [1.0, 2.0], [3.0]
        k = Keeping(x, y)
        save_node(path, Keeping(x, copy(y)), (; x, k, l = Any[Keeping(x, [3.0])]), (; x))
        n = load_node(path)
        @test n.factor.kept === n.ps.x === n.ps.k.kept === n.ps.l[1].kept === n.st.x == x && n.ps.k.own == y
        @test refused(() -> save_node(path, Holder(1), (; k, y)), "part of a registered object")
        @test refused(() -> save_node(path, Holder(1), (; k, x = view(x, 1:1))), "use the same memory")
        save_node(path, Holder(x), (; x))                                     # an argument that is not kept: a constant of its own
        @test load_node(path).factor.data !== load_node(path).ps.x
        @test refused(() -> save_node(path, Holder(1), (; c = Copying(x))), "does not keep the arrays of its argument x")
    end

    # Found by the second review of pull request 302: two empty arrays came back
    @testset "an empty array in several places" begin
        e, f = Float64[], zeros(0, 3)
        save_node(path, Holder(1), (; e, f, D = Diagonal(e), other = Float64[]), (; e, f))
        n = load_node(path)
        @test n.ps.e === n.st.e === n.ps.D.diag && n.ps.f === n.st.f && size(n.ps.f) == (0, 3) && n.ps.other !== n.ps.e
        for ps in ((; h = Holder(e), e), (; e, h = Holder(e)), (; a = Holder(e), b = Holder(e)))
            @test refused(() -> save_node(path, Holder(1), ps), "part of a registered object")
        end
    end

    @testset "random generators" begin
        rng = Xoshiro(17)
        rand(rng, 5)
        save_node(path, Holder(1), (; rng))
        n = load_node(path)
        @test n.ps.rng isa Xoshiro && n.ps.rng == rng && rand(n.ps.rng, 10) == rand(copy(rng), 10) && randn(n.ps.rng) == (c = copy(rng); rand(c, 10); randn(c))
        @test refused(() -> save_node(path, Holder(1), (; a = rng, b = (rng,))), "ps/b/1 is the same Random.Xoshiro as ps/a")
        save_node(path, Holder(1), (; a = rng, b = copy(rng)))
        @test load_node(path).ps.a == load_node(path).ps.b
        for (bad, why) in ((Random.default_rng(), "copy(rng)"), (MersenneTwister(1), "does not document"), (RandomDevice(), "has no state"))
            @test refused(() -> save_node(path, Holder(1), (; bad)), why)
        end
        save_node(path, Holder(1), (; r = Holder((; state = zeros(UInt64, 5)))))
        zero_ = rewrite((h, d) -> (put(h, "__metadata__", put(at(h, "__metadata__"), "content", replace(at(at(h, "__metadata__"), "content"),
            "{\"object\":\"Test.Holder\",\"version\":1,\"data\":{\"named\":{\"data\":{\"named\":{\"state\"" => "{\"object\":\"Random.Xoshiro\",\"version\":1,\"data\":{\"named\":{\"state\"",
            "[5]}}}}}}" => "[5]}}}}"))), d), path)
        @test refused(() -> load_node(zero_), "must not be zero")
    end

    # one object at several places of the trees, and several objects at one (Mycelium's tied nodes and replicas)
    @testset "the migration of members that share a place" begin
        v1 = """{"object":"Test.Versioned","version":1,"data":{"named":{"width":2}}}"""
        fans(places, members) = """{"object":"Test.Fan","version":1,"data":{"named":{"members":{"list":[$(join(fill(v1, members), ","))]},"places":{"list":[$places]}}}}"""
        file(f, ps) = (save_node(path, Holder(1), ps); rewrite(content(c -> put(c, "factor", LC._parse_json(f, ""))), path))
        at_(i, name) = """{"tuple":[$i,{"symbol":"$name"}]}"""
        W = [1.0 2.0 5.0; 3.0 4.0 6.0]
        new(k) = (; A = k * W[:, 1:2], b = k * W[:, 3])
        n = load_node(file(fans(at_(1, "a") * "," * at_(1, "b"), 1), (a = (; W), b = (; W = 2W))))          # one object, two parts
        @test n.factor.members == [Versioned(2)] && n.ps == (a = new(1), b = new(2))
        n = load_node(file(fans(at_(1, "a") * "," * at_(2, "a"), 2), (; a = (; W))))                        # two objects, one part
        @test n.factor.members == [Versioned(2), Versioned(2)] && n.ps == (; a = new(1))
    end

    @testset "a state that was left out" begin
        v, c = Versioned(1), ComposedFactor(Versioned(1), Versioned(1))
        p = (A = [1.0;;], b = [1.0])
        save_node(path, ComposedFactor(c, TensorFactor((u = v, w = v))), (first = (first = p, second = p), second = (u = p, w = p)))
        @test load_node(path).st === (first = (first = (;), second = (;)), second = (u = (;), w = (;)))
        # not where the state has arrays
        @test refused(() -> save_node(path, TensorFactor((u = v, w = Stateful())), (u = p, w = (;))), "st must have the entries")
        @test refused(() -> save_node(path, TensorFactor((u = v, w = Stateful())), (u = p, w = (;)), (u = (;),)), "st must have the entries")
    end

    @testset "the migration of a member" begin
        W = [1.0 2.0 5.0; 3.0 4.0 6.0]
        new = (; A = W[:, 1:2], b = W[:, 3])
        v1 = """{"object":"Test.Versioned","version":1,"data":{"named":{"width":2}}}"""
        file(f, ps, st = (;)) = (save_node(path, Holder(1), ps, st); rewrite(content(c -> put(c, "factor", LC._parse_json(f, ""))), path))
        composed = """{"object":"LenticulumCore.ComposedFactor","version":1,"data":{"named":{"first":$v1,"second":$v1,"coupling":{"object":"LenticulumCore.DiagonalCoupling","version":1,"data":{"named":{}}}}}}"""
        n = load_node(file(composed, (first = (; W), second = (; W = 2W))))
        @test n.factor === ComposedFactor(Versioned(2), Versioned(2)) && n.ps == (first = new, second = (; A = 2new.A, b = 2new.b))
        tensor = """{"object":"LenticulumCore.TensorFactor","version":1,"data":{"named":{"parts":{"named":{"u":$v1,"c":$composed}}}}}"""
        n = load_node(file(tensor, (u = (; W), c = (first = (; W = 2W), second = (; W = 3W)))))
        @test n.ps.u == new && n.ps.c.second.b == 3new.b
        # the outer one first, which moves the parameters to where its members are looked for
        outer = """{"object":"Test.Outer","version":1,"data":{"named":{"factor":$v1}}}"""
        n = load_node(file(outer, (; it = (; W)), (; it = (;))))
        @test n.factor === Outer(Versioned(2)) && n.ps == (; inside = (; it = new))
        # shared parameters would come back as copies
        @test refused(() -> load_node(file(composed, (first = (; W), second = (; W)))), "shared cannot be migrated")
        # members without their parameters, and no members at all
        @test refused(() -> load_node(file(composed, (; first = (; W)))), "ps must have the entries")
        @test refused(() -> load_node(file("""{"object":"LenticulumCore.TensorFactor","version":1,"data":{"named":{}}}""", (;))), "refuses its stored arguments")
    end

    # Findings of the second review: every place of a shared array counts
    @testset "a migration and shared arrays" begin
        a = [1.0, 2.0]
        save_node(path, Migrating(), (u = a, v = a, D = Diagonal(a), w = [3.0]), (; s = a))
        old = rewrite(content(c -> put(c, "factor", put(at(c, "factor"), "version", 1))), path)
        run(f) = (MIGRATION[] = f; load_node(old))
        lost(f) = refused(() -> run(f), "shared cannot be migrated")
        for f in ((d, ps, st) -> (d, merge(ps, (; v = copy(ps.v))), st),
                  (d, ps, st) -> (d, merge(ps, (; v = 2 .* ps.v, x = ps.u)), st),           # as many places as before
                  (d, ps, st) -> (d, (; ps.u, moved = copy(ps.v), ps.D, ps.w), st),
                  (d, ps, st) -> (d, (; ps.u, moved = copy(ps.v)', ps.D, ps.w), st),
                  (d, ps, st) -> (d, merge(ps, (; D = Diagonal(copy(ps.u)))), st),
                  (d, ps, st) -> (d, ps, (; s = copy(st.s))),
                  (d, ps, st) -> ((; constant = ps.v), (; ps.u, ps.D, ps.w), st),
                  (d, ps, st) -> ((; constant = copy(ps.v)), (; ps.u, ps.D, ps.w), st))
            @test lost(f)
        end
        n = run((d, ps, st) -> (d, ps, st))
        @test n.ps.u === n.ps.v === n.ps.D.diag === n.st.s
        n = run((d, ps, st) -> (d, (; ps.u, ps.w), st))                          # a place dropped on purpose
        @test keys(n.ps) == (:u, :w) && n.ps.u === n.st.s
        n = run((d, ps, st) -> (d, (; ps.w), (;)))                               # all of them
        @test n.ps == (; w = [3.0]) && n.st === (;)
        n = run((d, ps, st) -> (d, (; x = ps.u, y = (ps.v, ps.D), w = 2 .* ps.w), st))     # moved, and another array replaced
        @test n.ps.x === n.ps.y[1] === n.ps.y[2].diag === n.st.s && n.ps.w == [6.0]
        # shared only by the outer object's migration, and copied by those of its members
        v1 = """{"object":"Test.Versioned","version":1,"data":{"named":{"width":2}}}"""
        save_node(path, Holder(1), (; W = [1.0 2.0 5.0; 3.0 4.0 6.0]))
        tied = rewrite(content(c -> put(c, "factor", LC._parse_json("""{"object":"Test.Tied","version":1,"data":{"named":{"first":$v1,"second":$v1}}}""", ""))), path)
        @test refused(() -> load_node(tied), "shared cannot be migrated")
    end

    @testset "an array shared with an object in the parameters" begin
        x = [1.0, 2.0]
        g = Holder(x)
        for ps in ((u = g, v = x), (v = x, u = g), (u = g, v = reshape(x, 1, 2)), (u = g, v = g), (u = g, v = (; D = Diagonal(x))))
            rm(path; force = true)
            @test refused(() -> save_node(path, Holder(1), ps), "part of a registered object") && !isfile(path)
        end
        @test refused(() -> save_node(path, Holder(1), (; u = g), (; v = x)), "part of a registered object")
        for ps in ((u = g, v = copy(x)), (v = copy(x), u = g))
            save_node(path, Holder(1), ps)
            n = load_node(path)
            @test n.ps.u.data == x && n.ps.v == x && keys(n.ps) == keys(ps)
        end
    end

    @testset "beliefs" begin
        Λ = [2.0 0.5; 0.5 1.0]
        g(η) = LC.GaussianBelief(η, Λ)
        beliefs = Any[LC.TrivialBelief(), LC.DiracBelief([1.0]), LC.DiracBelief(0.5f0), LC.DiracBelief(Diagonal([1.0])), g([1.0, 2.0]), g([0.0, 0.0]), LC.GaussianBelief(Float32[1], Diagonal(Float32[2])),
                      LC.GaussianBelief([1.0], [0.0;;], true), LC.CategoricalBelief([0.5, 0.5]; labels = ["a", "b"]), LC.CategoricalBelief([0.5, 0.5]; labels = [3, 4]), LC.MixtureBelief([g([1.0, 2.0]), g([0.0, 1.0])], [0.5, 0.5]),
                      LC.SampleBelief([[1.0], [2.0]], [0.5, 0.5]), pushforward(LC.ExtendedGaussian([0.0, 1.0], Λ), [1.0 0.0; 0.0 0.0])]
        save_node(path, Holder(1), (; beliefs))
        new = load_node(path).ps.beliefs
        @test all(map((a, b) -> typeof(a) === typeof(b) && same(a, b), new, beliefs))
        @test new[5].Λ === new[6].Λ === new[11].components[2].Λ               # one precision for all
        @test refused(() -> save_node(path, Holder(1), (; b = LC.LogPotentialBelief(sum))), "holds the function")
        for (bad, why) in (("\"improper\":false" => "\"improper\":3", "refuses"), ("\"labels\":{\"list\":[\"a\",\"b\"]}" => "\"labels\":{\"list\":[\"a\"]}", "one label per state"))
            damaged = rewrite((h, d) -> (put(h, "__metadata__", put(at(h, "__metadata__"), "content", replace(at(at(h, "__metadata__"), "content"), bad; count = 1))), d), path)
            @test refused(() -> load_node(damaged), why)
        end
    end

    # whatever is written can be read: the reader is asked before the file is made
    @testset "the writer refuses what the reader refuses" begin
        for (f, ps) in ((Holder(1 // 0), (;)), (Holder(-1 // 0), (;)), (Holder(1), (; A = zeros(ntuple(_ -> 1, 33)))), (Holder(1), (; A = zeros(0, 2^30, 2^30))),
                        (Holder(zeros(ntuple(_ -> 1, 40))), (;)))
            rm(path; force = true)
            @test_throws PortableError save_node(path, f, ps)
            @test !isfile(path)
        end
        save_node(path, Holder(1 // 2), (; A = zeros(ntuple(_ -> 1, 32))))
        @test size(load_node(path).ps.A) == ntuple(_ -> 1, 32)
    end

    # a full disk: `write` stops early and does not throw, so the size is compared before the old file is replaced
    @testset "a file cut short does not replace the old one" begin
        mktempdir() do dir
            old, part = joinpath(dir, "node"), joinpath(dir, "part")
            save_node(old, Holder(1), (; A = [1.0, 2.0]))
            good = read(old)
            for n in (0, 8, length(good) - 1)
                write(part, good[1:n])
                @test refused(() -> LC._replace_file(old, part, length(good)), "only $n of $(length(good)) bytes")
                @test read(old) == good
            end
            rm(part)
            # the writer itself, with arrays of which only a part fits
            w = LC._PortableWriter()
            x = LC._tagged("factor" => LC._encode(w, Holder(2), "factor"), "ps" => LC._encode(w, (; A = [3.0, 4.0]), "ps"), "st" => LC._encode(w, (;), "st"))
            head, order, _ = LC._portable_header("node", x, w.arrays)
            short(io, x) = write(io, x[1:(end - 1)])
            @test refused(() -> LC._write_portable(old, head, order, short), "only $(length(good) - 8) of $(length(good)) bytes")
            @test read(old) == good && readdir(dir) == ["node"]
            @test refused(() -> LC._write_portable(joinpath(dir, "new"), head, order, short), "bytes could be written") && readdir(dir) == ["node"]
            LC._write_portable(old, head, order)
            @test load_node(old).ps.A == [3.0, 4.0] && readdir(dir) == ["node"]
        end
    end

    Sys.iswindows() || @testset "permissions and symbolic links" begin
        mktempdir() do dir
            file, link, plain = joinpath(dir, "node"), joinpath(dir, "link"), joinpath(dir, "plain")
            mode(p) = filemode(p) & 0o777
            touch(plain)
            save_node(file, Holder(1))
            @test mode(file) == mode(plain)                         # a new file, like any other
            for m in (0o600, 0o640, 0o444)
                chmod(file, m)
                save_node(file, Holder(Int(m)))
                @test mode(file) == m && load_node(file).factor.data == m
            end
            w = LC._PortableWriter()                                # while it is written
            x = LC._tagged("factor" => LC._encode(w, Holder(1), "factor"), "ps" => LC._encode(w, (; A = [1.0]), "ps"), "st" => LC._encode(w, (;), "st"))
            head, order, _ = LC._portable_header("node", x, w.arrays)
            chmod(file, 0o644)
            seen = Int[]
            LC._write_portable(file, head, order, (io, x) -> (append!(seen, [mode(joinpath(dir, n)) for n in readdir(dir) if !(n in ("node", "plain"))]); write(io, x)))
            @test seen == [0o600] && mode(file) == 0o644
            symlink("node", link)
            save_node(link, Holder(5))
            @test islink(link) && !islink(file) && load_node(file).factor.data == 5
            rm(file)
            @test refused(() -> save_node(link, Holder(6)), "symbolic link") && islink(link) && readdir(dir) == ["link", "plain"]
        end
    end

    # Damaged at random: a PortableError or a node, and nothing else.
    @testset "damaged files" begin
        rng = Xoshiro(2)
        save_node(path, Holder((; s = :x, f = 0.5, D = Diagonal([1.0]))), (; A = rand(rng, Float32, 2, 3), b = [true]), (; n = [1, 2]))
        bytes = read(path)
        outcome(b) = (write(path, b); try load_node(path); :read catch e; e isa PortableError ? :refused : rethrow() end)
        @test outcome(bytes) === :read
        @test all(n -> outcome(bytes[1:n]) === :refused, 0:(length(bytes) - 1))
        results = map(1:3000) do _
            b = copy(bytes)
            foreach(_ -> b[rand(rng, eachindex(b))] = rand(rng, Bool) ? rand(rng, UInt8) : rand(rng, codeunits("{}[]\",:0129")), 1:rand(rng, 1:3))
            outcome(b)
        end
        @test count(==(:refused), results) > 2000
    end

    @testset "composites" begin
        a, b = Versioned(2), Versioned(1)
        ps = (first = (A = rand(2, 2), b = rand(2)), second = (A = rand(1, 1), b = rand(1)))
        for coupling in (DiagonalCoupling(), PathwiseCoupling(), ExactCoupling(), ScoreFunctionCoupling(), ScoreFunctionCoupling(0.5f0)), st in ((;), (first = (;), second = (;)))
            save_node(path, ComposedFactor(a, b; coupling), ps, st)
            n = load_node(path)
            @test n.factor === ComposedFactor(a, b; coupling) && bitwise(n.ps, ps) && n.st === (first = (;), second = (;))
        end
        save_node(path, TensorFactor((u = a, v = b)), (u = ps.first, v = ps.second))
        n = load_node(path)
        @test n.factor === TensorFactor((u = a, v = b)) && bitwise(n.ps, (u = ps.first, v = ps.second))
        @test refused(() -> save_node(path, ComposedFactor(a, b), (first = ps.second, second = ps.first)), "ps/first/A")
        @test refused(() -> save_node(path, ComposedFactor(a, Unregistered())), "Unregistered")
    end
end

end
