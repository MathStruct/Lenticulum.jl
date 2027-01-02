# Whole models in portable files (Q66), the part of this package: graphs, schedules, messages, and the refusal of damaged files.
# Trainings that are continued in another process are in lib/Lenticulum.jl/test/portable_models.jl.
module PortableGraphTests

using Mycelium, LenticulumCore, LinearAlgebra, LuxCore, Random, Test
using Mycelium: DynamicScheduler, StaticScheduler
using LenticulumCore: DiracBelief, CategoricalBelief, TrivialBelief, GaussianBelief, MixtureBelief, SampleBelief
const LC = LenticulumCore
const MY = Mycelium

# --- Equality down to the bits, and of what is shared: `seen` maps the arrays and mutable objects of `a` to those of `b` ---

function identical(@nospecialize(a), @nospecialize(b), seen = IdDict{Any,Any}())
    typeof(a) === typeof(b) || return false
    a isa Union{Number,Symbol,Nothing,Missing,String,Type,Function,Module} && return a === b
    a isa ReentrantLock && return true
    if ismutable(a)
        haskey(seen, a) && return seen[a] === b
        b in values(seen) && a isa Array && any(v -> v === b, values(seen)) && return false
        seen[a] = b
    end
    if a isa Array
        size(a) == size(b) || return false
        return all(i -> isassigned(a, i) == isassigned(b, i) && (!isassigned(a, i) || identical(a[i], b[i], seen)), eachindex(a))
    end
    a isa Dict && return keys(a) == keys(b) && all(k -> identical(a[k], b[k], seen), keys(a))
    a isa Union{Tuple,NamedTuple} && return all(i -> identical(a[i], b[i], seen), 1:length(a))
    return all(n -> isdefined(a, n) == isdefined(b, n) && (!isdefined(a, n) || identical(getfield(a, n), getfield(b, n), seen)), fieldnames(typeof(a)))
end
# without what a graph finds while it is used
parts(g::FactorGraph) = (; g.variables, g.factors, g.edges, g.edges_of_factor, g.edges_of_variable, g.variable_index, g.factor_index, g.plates, g.energy_ok)
# without the plans' caches, and the memory between sweeps
parts(s::AbstractSchedule) = s
parts(s::PlateSchedule) = (; s.groups, s.plans, s.hybrid, own = s.graph !== nothing)
parts(s::GroupedSchedule) = (; inner = parts(s.inner), s.tasks, s.levels, s.atleast, s.stacked, s.reuse)
parts(s::ResidualSchedule) = (; s.maxtasks, s.reuse)
parts(s::AndersonSchedule) = (; inner = parts(s.inner), s.m, s.ridge)
same_graph(a, b) = identical(parts(a), parts(b))

# A factor type whose version 1 had one matrix `W` for `A` and `b`, and `width` for `dim`. Its file: support/make_portable_fixture.jl
struct Affine <: LC.AbstractLenticulumFactor
    dim::Int
end
LC.channels(f::Affine) = (LC.Channel(:x, f.dim), LC.Channel(:y, f.dim))
LC.portable_description(f::Affine) = (; f.dim)
LC.portable_construct(::Type{Affine}, d::NamedTuple) = Affine(d.dim)
LC.portable_shapes(f::Affine) = (; ps = (; A = (f.dim, f.dim), b = (f.dim,)), st = (;))
LC.portable_migrate(::Type{Affine}, ::Val{1}, d, ps, st) = ((; dim = d.width), ps === nothing ? nothing : (; A = ps.W[:, 1:(end - 1)], b = ps.W[:, end]), st)
register_portable!("Test.Affine", Affine; version = 2)

message(f) = try f(); "" catch e; e isa PortableError ? sprint(showerror, e) : rethrow() end
refused(f, part) = (m = message(f); occursin(part, m) || (@info "the message was" m; false))

# --- Random graphs of tables -------------------------------------------------------

# a random graph over discrete variables; `exotic` adds every attribute a node, an edge and a plate can have
function random_graph(rng; exotic = false, n = rand(rng, 2:6), loops = rand(rng, 0:2), sized = false, plates = rand(rng, 0:2))
    b = GraphBuilder()
    ks = rand(rng, 2:3, n)
    vs = Symbol.(:v, 1:n)
    foreach((v, k) -> variable!(b, v, sized || rand(rng, Bool) ? k : nothing), vs, ks)
    direction() = exotic ? rand(rng, [Bidirectional(), Emitting(), Absorbing()]) : Bidirectional()
    coupling() = exotic ? rand(rng, [DiagonalCoupling(), PathwiseCoupling(), ExactCoupling(), ScoreFunctionCoupling()]) : DiagonalCoupling()
    rule() = exotic ? rand(rng, [BeliefPropagation(), MeanField(), ExpectationPropagationRule(), MixtureReduction(3)]) : BeliefPropagation()
    link!(f, c, v) = connect!(b, f, c, v; direction = direction(), coupling = coupling(), detach = exotic && rand(rng, Bool))
    for (i, (j, k)) in enumerate(vcat([(rand(rng, 1:(i - 1)), i) for i in 2:n], [Tuple(randperm(rng, n)[1:2]) for _ in 1:loops]))
        f = Symbol(:t, i)
        factor!(b, f, TableFactor((a = ks[j], b = ks[k]), randn(rng, ks[j], ks[k])); rule = rule(), freeze = exotic ? rand(rng, [(), :all]) : ())
        link!(f, :a, vs[j]); link!(f, :b, vs[k])
    end
    kinds = if exotic
        shared = randn(rng, 2)
        [DataFactor(:x, 1.5), DataFactor(:x, shared), DataFactor(:y, shared), DataFactor(:x, [1, 2]), InputFactor(:x), InputFactor(:x, 2), RelayFactor(:p, :q),
         OptimiserFactor(:θ, Momentum(0.1f0, 0.9f0)), OptimiserFactor(:θ, Nesterov(0.1, 0.9)), OptimiserFactor(:θ, GradientDescent(0.5)),
         OverlayFactor(:one => TableFactor((a = 2, b = 2), randn(rng, 2, 2)), :two => TableFactor((b = 2, c = 2), randn(rng, 2, 2)))]
    else
        Any[]
    end
    for (i, f) in enumerate(kinds)
        name = Symbol(:other, i)
        factor!(b, name, f; rule = rule())
        for c in LC.channels(f)
            rand(rng, Bool) && link!(name, LC.channelname(c), rand(rng, vs))
        end
    end
    for p in 1:plates
        crosses, K, tied = rand(rng, Bool), rand(rng, 2:3), rand(rng, Bool)
        table = randn(rng, K, ks[1])
        dir, cpl = direction(), coupling()
        plate!(b, Symbol(:plate, p), rand(rng, 1:4); weight = !crosses && exotic ? rand(rng, [1, 5 // 3]) : 1) do q, i
            variable!(q, Symbol(:z, p), K)
            factor!(q, Symbol(:prior, p), TableFactor((z = K,), randn(rng, K)); tie = tied)
            connect!(q, Symbol(:prior, p), :z, Symbol(:z, p); direction = dir, coupling = cpl)
            if crosses
                factor!(q, Symbol(:cross, p), TableFactor((z = K, a = ks[1]), copy(table)))
                connect!(q, Symbol(:cross, p), :z, Symbol(:z, p)); connect!(q, Symbol(:cross, p), :a, :v1)
            end
        end
    end
    return build(b)
end
# for a graph with one plate: a flooding sweep, written for replica 1
replica_tasks(g) = [t for t in all_tasks(g) if !(t.edge in only(g.plates).edges[:, 2:end])]
trees(g) = (LuxCore.initialparameters(Xoshiro(1), g), LuxCore.initialstates(Xoshiro(1), g))
reload(g, ps = trees(g)[1], st = trees(g)[2]; parts...) = (path = tempname(); save_model(path, g, ps, st; parts...); load_model(path))

# a sweep of messages on both graphs
function same_sweeps(a, b, ps, st, sa, sb; n = 3)
    for _ in 1:n
        sweep!(a.store, a.g, sa, ps, st); sweep!(b.store, b.g, sb, ps, st)
        a.store.iteration == b.store.iteration && all(e -> identical(a.store.to_variable[e], b.store.to_variable[e]) && identical(a.store.to_factor[e], b.store.to_factor[e]), 1:nedges(a.g)) || return false
    end
    return true
end

# the file as (header, data), changed and written back; `content` changes the description
function rewrite(change, path)
    bytes = read(path)
    n = Int(only(reinterpret(UInt64, bytes[1:8])))
    header, data = change(LC._parse_json(String(bytes[9:(8 + n)]), "the header"), bytes[(9 + n):end])
    text, out = LC._json(header), tempname()
    write(out, UInt64(ncodeunits(text)), text, data)
    return out
end
header_of(path) = (bytes = read(path); LC._parse_json(String(bytes[9:(8 + Int(only(reinterpret(UInt64, bytes[1:8]))))]), "the header"))
put(x, k, v) = Pair{String,Any}[p.first == k ? k => v : p for p in x]
at(x, k) = only(p.second for p in x if p.first == k)
function content(change, path)
    rewrite(path) do header, data
        meta = at(header, "__metadata__")
        put(header, "__metadata__", put(meta, "content", change(at(meta, "content")))), data
    end
end
replaced(path, pair::Pair) = content(s -> (occursin(pair.first, s) || error("the file has no $(pair.first)"); replace(s, pair; count = 1)), path)

@testset "Whole models in portable files (Q66)" begin
    @testset "random graphs, seed $seed" for seed in 1:40
        rng = Xoshiro(seed)
        g = random_graph(rng; exotic = seed > 15)
        ps, st = trees(g)
        m = reload(g, ps, st)
        @test same_graph(m.graph, g)
        @test identical((m.ps, m.st), (ps, st)) && keys(m) == (:graph, :ps, :st)
        @test same_graph(reload(m.graph, m.ps, m.st).graph, g)
        if seed <= 15
            a, b = (; g, store = MessageStore(g)), (; g = m.graph, store = MessageStore(m.graph))
            schedule(x) = SequentialSchedule(all_tasks(x))
            @test same_sweeps(a, b, ps, st, schedule(g), schedule(m.graph))
        end
    end

    @testset "replicas share their factors again, and data factors their arrays" begin
        x = [1.0, 2.0]
        b = GraphBuilder()
        plate!(b, :p, 3) do q, i
            variable!(q, :z, 2)
            factor!(q, :t, TableFactor((z = 2,), [0.0, 1.0])); connect!(q, :t, :z, :z)
            factor!(q, :d, DataFactor(:x, x)); connect!(q, :d, :x, :z)
        end
        g = build(b)
        h = reload(g).graph
        f(g, n, i) = g.factors[g.factor_index[replica_name(n, i)]].factor
        @test f(h, :t, 1) === f(h, :t, 3) && f(h, :d, 1).value === f(h, :d, 3).value
        m = reload(g; x)
        @test m.x === f(m.graph, :d, 2).value                                    # and with an array outside the graph
    end

    @testset "clusters" begin
        rng = Xoshiro(3)
        for seed in 1:10
            g = random_graph(Xoshiro(seed); n = 4, loops = 1, sized = true, plates = 0)
            gc = cluster(g, :all, [f.name for f in g.factors[1:(seed > 5 ? 4 : 3)]])
            ps = cluster_parameters(gc, trees(g)[1])
            m = reload(gc, ps, trees(gc)[2])
            @test same_graph(m.graph, gc) && identical(m.ps, ps)
            a, b = (; g = gc, store = MessageStore(gc)), (; g = m.graph, store = MessageStore(m.graph))
            # a table has no energy outside a cluster
            seed > 5 && @test scalar_free_energy(a.store, gc, ps, trees(gc)[2])[1] === scalar_free_energy(b.store, m.graph, ps, trees(gc)[2])[1]
            @test same_sweeps(a, b, ps, trees(gc)[2], SequentialSchedule(all_tasks(gc)), SequentialSchedule(all_tasks(gc)))
        end
    end

    @testset "overlays" begin
        o = OverlayFactor(:one => TableFactor((a = 2, b = 2), [0.0 1.0; 1.0 0.0]), :two => TableFactor((a = 2, c = 2), [0.0 1.0; 1.0 0.0]))
        b = GraphBuilder()
        foreach(v -> variable!(b, v, 2), (:a, :b, :c))
        factor!(b, :o, o; freeze = (:one,)); foreach(c -> connect!(b, :o, c, c), (:a, :b, :c))
        g = build(b)
        ps = (; o = (; one = (;), two = (;)))
        m = reload(g, ps, ps)
        @test same_graph(m.graph, g) && identical(m.ps, ps)
        @test refused(() -> save_model(tempname(), g, (; o = (; one = (;))), ps), "ps/o")
    end

    @testset "schedules, seed $seed" for seed in 1:12
        g = random_graph(Xoshiro(seed); loops = seed % 3)
        ps, st = trees(g)
        schedules = Any[SequentialSchedule(all_tasks(g)), SequentialSchedule(MessageTask[]), FloodingSchedule(all_tasks(g); scheduler = DynamicScheduler()), FloodingSchedule(all_tasks(g); scheduler = StaticScheduler()), flooding_schedule(g),
                        HybridSchedule(all_tasks(g)), ResidualSchedule(5), ResidualSchedule(7; reuse = false), grouped_schedule(g, flooding_schedule(g); atleast = 2), 
                        grouped_schedule(g, SequentialSchedule(all_tasks(g)); reuse = false, stacked = false), spanning_tree_schedule(g; ntrees = 2),
                        AndersonSchedule(flooding_schedule(g); m = 3, ridge = 1e-9)]
        istree(g) && push!(schedules, tree_schedule(g))
        if length(g.plates) == 1
            ts = replica_tasks(g)
            append!(schedules, [plate_schedule(g, ts), plate_schedule(g, ts; hybrid = true), AndersonSchedule(plate_schedule(g, ts)), PlateSchedule(plate_schedule(g, ts).groups)])
        end
        m = reload(g, ps, st; schedules = Tuple(schedules), nested = (; list = Any[schedules[1]]))
        @test identical(m.nested.list[1], schedules[1])
        for (new, old) in zip(m.schedules, schedules)
            @test typeof(new) === typeof(old) && identical(parts(new), parts(old))
            new isa Union{PlateSchedule} && @test new.graph === (old.graph === nothing ? nothing : m.graph)
            a, b = (; g, store = MessageStore(g)), (; g = m.graph, store = MessageStore(m.graph))
            old isa SequentialSchedule && isempty(tasks(old)) && continue
            old isa ResidualSchedule && (sweep!(a.store, g, flooding_schedule(g), ps, st); sweep!(b.store, m.graph, flooding_schedule(m.graph), ps, st))
            @test same_sweeps(a, b, ps, st, old, new)
        end
    end

    @testset "messages, seed $seed" for seed in 1:10
        g = random_graph(Xoshiro(100 + seed); loops = 2)
        ps, st = trees(g)
        inner = length(g.plates) == 1 ? plate_schedule(g, replica_tasks(g)) : SequentialSchedule(all_tasks(g))
        schedule, store = AndersonSchedule(inner; m = 3), MessageStore(g)
        isodd(seed) && pin!(store, g, :v2, 1)
        foreach(_ -> sweep!(store, g, schedule, ps, st), 1:(seed ÷ 2))
        m = reload(g, ps, st; schedule, messages = store)
        @test identical((m.messages.to_variable.beliefs, m.messages.to_factor.beliefs, m.messages.to_variable.blocks, m.messages.to_factor.blocks),
                        (store.to_variable.beliefs, store.to_factor.beliefs, store.to_variable.blocks, store.to_factor.blocks))
        @test m.messages.pins == store.pins && m.messages.to_variable.rows === m.messages.to_factor.rows
        @test same_sweeps((; g, store), (; g = m.graph, store = m.messages), ps, st, schedule, m.schedule; n = 5)      # it goes on as if nothing had been
    end

    @testset "every kind of message" begin
        rng = Xoshiro(9)
        Λ, P = [2.0 0.5; 0.5 1.0], [3.0 0.0; 0.0 1.0]
        beliefs = Any[TrivialBelief(), DiracBelief([1.0f0, 2.0f0]), DiracBelief(3), GaussianBelief([1.0, 2.0], Λ), GaussianBelief([0.0, 2.0], Λ), GaussianBelief([0.0], [-1.0;;], true),
                      CategoricalBelief([0.25, 0.75]), CategoricalBelief(Val(:log), [-Inf32, 0.0f0], [:a, :b]), MixtureBelief([GaussianBelief([1.0], [1.0;;]), GaussianBelief([2.0], [3.0;;])], [0.25, 0.75]),
                      SampleBelief([[1.0], [2.0]], [0.5, 0.5]), SampleBelief([1, 2], [0.5, 0.5])]
        blocks = Any[TrivialBlock(3), PointBlock(randn(rng, 2, 3)), GaussianBlock(randn(rng, 2, 3), Λ, [false, true, false]), GaussianBlock(randn(rng, 2, 3), [Λ, P, Λ], [false, false, true]),
                     CategoricalBlock(randn(rng, 2, 3), nothing), CategoricalBlock(randn(rng, 2, 3), ["u", "v"]), VectorBlock(Any[beliefs[1], beliefs[2], beliefs[4]]),
                     MixtureBlock(randn(rng, 2, 2, 3), Λ, randn(rng, 2, 3), false), ComponentMixtureBlock(randn(rng, 2, 2, 3), [Λ, P], randn(rng, 2, 3), [false, true])]
        m = reload(random_graph(rng); beliefs, blocks)
        for (new, old) in zip(vcat(m.beliefs, m.blocks), vcat(beliefs, blocks))
            @test identical(new, old)
        end
        @test m.beliefs[4].Λ === m.beliefs[5].Λ === m.blocks[3].Λ === m.blocks[4].Λ[3] !== m.blocks[4].Λ[2]     # shared precisions stay shared
    end

    @testset "a pinned vector, which its messages hold too" begin
        b = GraphBuilder()
        value = [1.0, 2.0]
        foreach(v -> variable!(b, v, 2), (:x, :y))
        factor!(b, :data, DataFactor(:x, value)); connect!(b, :data, :x, :x; direction = Emitting())
        factor!(b, :relay, RelayFactor(:in, :out)); connect!(b, :relay, :in, :x); connect!(b, :relay, :out, :y)
        g = build(b)
        store = MessageStore(g)
        pin!(store, g, :x, value)
        ps, st = (; data = (;), relay = (;)), (; data = (;), relay = (;))
        sweep!(store, g, SequentialSchedule(all_tasks(g)), ps, st)
        @test any(m -> m !== nothing && m.belief isa DiracBelief && m.belief.value === value, store.to_factor)
        m = reload(g, ps, st; messages = store, value)
        @test identical(m.messages.to_factor.beliefs, store.to_factor.beliefs) && identical(m.messages.pins, store.pins)
        @test m.value === m.messages.pins[1] === m.graph.factors[1].factor.value
        @test all(m_ -> m_ === nothing || !(m_.belief isa DiracBelief) || m_.belief.value === m.value, m.messages.to_factor)
    end

    @testset "what is refused, and why" begin
        g = random_graph(Xoshiro(4))
        ps, st = trees(g)
        path = tempname()
        saving(g = g, ps = ps, st = st; parts...) = () -> save_model(path, g, ps, st; parts...)
        function with(f)
            b = GraphBuilder(); variable!(b, :x); factor!(b, :f, f); connect!(b, :f, :x, :x)
            return saving(build(b), (; f = (;)), (; f = (;)))
        end
        @test refused(with(PriorFactor(:x, GaussianBelief([0.0], [1.0;;]), x -> 0.0)), "holds the function nlogp")
        @test refused(with(LossFactor((:x, :y), (x, y) -> 0.0)), "holds the loss function")
        @test refused(with(DataFactor(:x, sin)), "graph/factors/1/value is a function")
        @test refused(saving(; rule = sin), "parts/rule is a function")
        @test refused(saving(; rng = Random.default_rng()), "copy(rng)")
        @test refused(saving(; rng = MersenneTwister(1)), "does not document its state")
        @test refused(saving(; schedule = FloodingSchedule(all_tasks(g); scheduler = DynamicScheduler(; nchunks = Threads.nthreads() + 3))), "belong to a machine")
        rng = Xoshiro(1)
        @test refused(saving(; a = rng, b = rng), "come back as two")
        list = Any[1]; push!(list, (; list))
        @test refused(saving(; list), "a list contains itself")
        @test refused(with(DataFactor(:x, list)), "a list contains itself")
        twice = foldl((x, _) -> Any[x, x], 1:60; init = Any[1])              # 2^60 elements in the file (L-027-323)
        @test refused(saving(; twice), "lists that occur in several places")
        store = MessageStore(g)
        @test refused(saving(; a = store, b = store), "come back as two")
        @test refused(saving(; schedule = AndersonSchedule(flooding_schedule(g)), a = store, b = MessageStore(g)), "2 stores of messages")
        @test refused(saving(; graph = 1), "cannot be called graph")
        @test refused(saving(g, (; nothing_ = [1.0])), "ps must have the entries")
        @test refused(saving(1), "needs a FactorGraph")
        # not of this graph
        other = random_graph(Xoshiro(21); n = 9, loops = 9)
        @test refused(saving(; messages = MessageStore(other)), "not one for this graph")
        @test refused(saving(; schedule = flooding_schedule(other)), "not one for this graph")
        @test refused(saving(; schedule = grouped_schedule(other, flooding_schedule(other))), "not one for this graph")
        @test !isfile(path)
        # a file of the other kind
        save_node(path, g.factors[1].factor)
        @test refused(() -> load_model(path), "node")
        save_model(path, g, ps, st)
        @test refused(() -> load_node(path), "model")
    end

    # written by support/make_portable_fixture.jl, when `Affine` had version 1
    @testset "a file with an older factor type" begin
        m = load_model(joinpath(@__DIR__, "fixtures", "model_affine1.safetensors"))
        g = m.graph
        f(name) = g.factors[g.factor_index[name]].factor
        W(k) = [k 2k 5k; 3k 4k 6k] .* 1.0
        new(k) = (; A = W(k)[:, 1:2], b = W(k)[:, 3])
        @test f(:one) === f(:two) === Affine(2)
        @test keys(m.ps) == parameter_keys(g) == (:tied, :own, Symbol("p[1]"), Symbol("p[2]"), :c)
        @test m.ps.tied == new(1) && m.ps.own == new(2)                    # two nodes with one key: migrated once
        @test m.ps[Symbol("p[1]")] == new(3) && m.ps[Symbol("p[2]")] == new(4)      # one factor object, a key for each replica
        @test m.ps.c == (; u = new(5), v = new(6))                         # members of an overlay
        @test m.step == 12 && same_graph(reload(g, m.ps, m.st).graph, g)
        # a frozen path stands in the graph, where the migration of a factor does not reach: refused, not dropped
        frozen = replaced(joinpath(@__DIR__, "fixtures", "model_affine1.safetensors"), "{\"symbol\":\"own\"},{\"tuple\":[]}" => "{\"symbol\":\"own\"},{\"tuple\":[{\"symbol\":\"W\"}]}")
        @test refused(() -> load_model(frozen), "a frozen path of :own is not in its parameters")
    end

    @testset "damaged and hostile files" begin
        g = random_graph(Xoshiro(8); n = 3, loops = 1)
        b = GraphBuilder()
        variable!(b, :x, 2); variable!(b, :y, 3)
        factor!(b, :t, TableFactor((a = 2, b = 3), randn(Xoshiro(1), 2, 3))); connect!(b, :t, :a, :x); connect!(b, :t, :b, :y)
        plate!(b, :p, 2) do q, i
            variable!(q, :z, 2)
            factor!(q, :c, TableFactor((z = 2, a = 2), [1.0 2.0; 3.0 4.0])); connect!(q, :c, :z, :z); connect!(q, :c, :a, :x)
        end
        g = build(b)
        ps, st = trees(g)
        store, schedule = MessageStore(g), AndersonSchedule(plate_schedule(g, replica_tasks(g)))
        foreach(_ -> sweep!(store, g, schedule, ps, st), 1:2)
        path = tempname()
        save_model(path, g, ps, st; schedule, messages = store, rng = Xoshiro(3), step = 7)
        @test load_model(path).step == 7
        bad(pair, part) = refused(() -> load_model(replaced(path, pair)), part)
        @test bad("\"Mycelium.FactorGraph\"" => "\"Mycelium.Factorgraph\"", "unknown type tag")
        @test bad("\"Mycelium.TableFactor\"" => "\"Base.run\"", "unknown type tag")
        @test bad("\"Mycelium.TableFactor\",\"version\":1" => "\"Mycelium.TableFactor\",\"version\":2", "reads versions up to 1")
        @test bad("\"Mycelium.BeliefPropagation\"" => "\"Random.Xoshiro\"", "refuses its stored arguments")
        @test bad("{\"symbol\":\"bidirectional\"}" => "{\"symbol\":\"sideways\"}", "refuses its stored arguments")
        @test bad("{\"symbol\":\"y\"}" => "{\"symbol\":\"x\"}", "duplicate variable")
        @test bad("{\"rational\":[1,1]}" => "{\"rational\":[-1,1]}", "weight")
        # an id that is not there, in every table of the graph and the messages: each number of the description in turn
        text = at(at(header_of(path), "__metadata__"), "content")
        numbers = findall(r"(?<=[\[,:])\d+(?=[\],}])", text)
        @test length(numbers) > 50
        for r in numbers, n in (typemax(Int) ÷ 2, 3000, -1, 0)
            damaged = content(_ -> text[1:(first(r) - 1)] * string(n) * text[(last(r) + 1):end], path)
            bytes = @allocated ok = try
                load_model(damaged); true
            catch e
                e isa PortableError || rethrow()
                true
            end
            @test ok && bytes < 200_000_000                              # a PortableError or a valid model, and nothing huge
        end
        whole = read(path)
        out = tempname()
        for n in unique(round.(Int, range(0, length(whole) - 1; length = 40)))
            write(out, whole[1:n])
            @test message(() -> load_model(out)) != ""
        end
        rng = Xoshiro(11)
        for _ in 1:300
            bytes = copy(whole)
            foreach(_ -> bytes[rand(rng, 1:length(bytes))] = rand(rng, UInt8), 1:rand(rng, 1:3))
            write(out, bytes)
            @test (message(() -> load_model(out)); true)                   # a PortableError, if anything
        end
    end
end

end # module
