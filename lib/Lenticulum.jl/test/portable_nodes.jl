# Portable nodes (O2): every factor of this package that is plain data, written to a file and read back. The oracle is the factor itself: the same
# description, the arrays bit for bit, and the same messages and free energies, exactly. The container, damaged files and versions are tested in
# lib/LenticulumCore.jl/test/portable.jl.
module PortableNodeTests

using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Random, Test
using LenticulumCore: DiracBelief, CategoricalBelief, TrivialBelief
const LC = LenticulumCore

# equal down to the bits, through beliefs and trees
function identical(a, b)
    typeof(a) === typeof(b) || return false
    a isa Union{Number,Symbol,Nothing,String} && return a === b
    a isa Array && return size(a) == size(b) && all(map(identical, a, b))
    a isa Union{Tuple,NamedTuple} && return all(map(identical, values(a), values(b)))
    return all(n -> identical(getfield(a, n), getfield(b, n)), fieldnames(typeof(a)))
end
description(f) = LC.portable_description(f)
same_description(f, g) = LC._same_plain(f, g)

spd(rng, T, n) = (B = randn(rng, T, n, n); Matrix(Symmetric(B * B' + n * I)))
gauss(rng, T, n) = Gaussian(randn(rng, T, n), spd(rng, T, n))
at_type(T, x::AbstractArray) = T.(x)
at_type(T, x::NamedTuple) = map(v -> at_type(T, v), x)
init(rng, T, f) = at_type(T, LuxCore.initialparameters(rng, f))

ng(rng, T, d) = (randn(rng, T, d), rand(rng, T, d) .+ T(0.5), rand(rng, T, d) .+ T(2), rand(rng, T, d) .+ T(0.5))

# (name, factor, the belief on each channel). `inputs` of an entry has every channel; a message to one takes the others.
function instances(rng, T)
    n, m = rand(rng, 1:3), rand(rng, 1:3)
    K = rand(rng, 2:4)
    G(d) = gauss(rng, T, d)
    cat() = CategoricalBelief(Val(:log), log.(normalize(rand(rng, T, K) .+ T(0.1), 1)), nothing)
    noise = spd(rng, T, m)
    diagonal = rand(rng, T, m) .+ one(T)
    pair = (x = G(n), y = G(m))
    relation = (a = G(n), y = G(m))
    dims = (a = n, y = m)
    C = randn(rng, T, m, m) + 4I
    out = Pair{String,Tuple{Any,Any}}[
        "GaussianFactor" => (GaussianFactor(n => m; noise), pair),
        "GaussianFactor, defaults" => (GaussianFactor(n => m), pair),
        "GaussianFactor, full noise" => (GaussianFactor(n => m; noise, learn_noise = true, noise_prior = WishartPrecisionPrior(m + 2, spd(rng, T, m))), pair),
        "GaussianFactor, full noise with a floor" => (GaussianFactor(n => m; noise, learn_noise = :full, eigenvalue_floor = T(1e-4), channels = (:u, :v)), (u = G(n), v = G(m))),
        "GaussianFactor, diagonal noise" => (GaussianFactor(n => m; noise = diagonal, learn_noise = :diagonal, noise_prior = LogNormalVariancePrior(randn(rng, T, m), one(T))), pair),
        "GaussianFactor, isotropic noise" => (GaussianFactor(n => m; noise = T(0.3), learn_noise = :isotropic), pair),
        "GaussianPrior" => (GaussianPrior(:x, randn(rng, T, m), noise), (x = G(m),)),
        "GaussianPrior, Diagonal" => (GaussianPrior(:x, randn(rng, T, m), Diagonal(diagonal)), (x = G(m),)),
        "GaussianPrior, learned" => (GaussianPrior(:x, randn(rng, T, m), noise; learn_noise = true), (x = G(m),)),
        "LinearConstraintFactor" => (LinearConstraintFactor(dims, m; noise), relation),
        "LinearConstraintFactor, output" => (LinearConstraintFactor(dims, m; noise, output = :y), relation),
        "LinearConstraintFactor, output_coeff" => (LinearConstraintFactor(dims, m; noise, output = :y, output_coeff = C), relation),
        "HardConstraintFactor" => (HardConstraintFactor(dims, m), relation),
        "HardConstraintFactor, noise" => (HardConstraintFactor(dims, m; noise), relation),
        "SwitchingConstraintFactor" => (SwitchingConstraintFactor(dims, K, m; noise), (; relation..., k = cat())),
        "SwitchingConstraintFactor, output" => (SwitchingConstraintFactor(dims, K, m; noise, switch = :s, output = :y, output_coeff = C), (; relation..., s = cat())),
        "RegimeFactor" => (RegimeFactor(dims, K, m; noise = [spd(rng, T, m) for _ in 1:K]), (; relation..., k = cat())),
        "RegimeFactor, output and noise" => (RegimeFactor(dims, K, m; noise, learn_noise = true, output = :y), (; relation..., k = cat())),
        "SumFactor" => (SumFactor(:y, (:a, :b), n), (y = G(n), a = G(n), b = G(n))),
        "SumFactor, mean" => (SumFactor(:y, (:a, :b, :c), n; weights = :mean), (y = G(n), a = G(n), b = G(n), c = G(n))),
        "SumFactor, weights" => (SumFactor(:y, (:a, :b), n; weights = (T(0.3), -2)), (y = G(n), a = G(n), b = G(n))),
        "SplitFactor" => (SplitFactor(:z, (p = [2, 1], q = 2:4); dim = 5), (z = G(5), p = G(2), q = G(3))),
        "ScaleShiftFactor" => (ScaleShiftFactor(:x, :z, 3; groups = [1, 2, 1]), (x = G(3), z = G(3))),
        "NormalGammaPrior" => (NormalGammaPrior(:s, ng(rng, T, n)...), (s = NormalGammaBelief(ng(rng, T, n)...),)),
        "SharedNormalFactor" => (SharedNormalFactor(n; channels = (:u, :s)), (u = DiracBelief(randn(rng, T, n)), s = NormalGammaBelief(ng(rng, T, n)...))),
        "LikelihoodFactor, Poisson" => (LikelihoodFactor(PoissonLikelihood(2; maxcount = 7), 2), (x = G(2), y = DiracBelief([3, 1]))),
        "LikelihoodFactor, bivariate Poisson" => (LikelihoodFactor(BivariatePoissonLikelihood(maxcount = 5), n; A = randn(rng, T, 3, n) ./ 5, b = zeros(T, 3), x0 = zeros(T, n)), (x = G(n), y = DiracBelief([2, 1]))),
        "LikelihoodFactor, ordinal" => (LikelihoodFactor(OrdinalProbitLikelihood(T[-1, 0.5]; scale = T(1.5)), n; A = randn(rng, T, 1, n), method = ExpectationPropagation(; order = 9, tol = 1e-8)), (x = G(n), y = DiracBelief([2]))),
    ]
    return out
end

message(f, target, beliefs, ps, st) =
    first(Mycelium.factor_message(f, target, nothing, Base.structdiff(beliefs, NamedTuple{(target,)}), beliefs[target], ps, st))
# what the factor does with these inputs; a refusal of an input is part of it
answer(g) = try g() catch e; e isa Union{ArgumentError,DimensionMismatch} ? sprint(showerror, e) : rethrow() end
answers(f, beliefs, ps, st) = (; messages = map(t -> answer(() -> message(f, t, beliefs, ps, st)), keys(beliefs)),
                                 energy = answer(() -> first(Mycelium.local_free_energy(f, beliefs, ps, st))))

@testset "Portable nodes (O2)" begin
    path = tempname()

    @testset "round trip in $T" for T in (Float32, Float64)
        for seed in 1:3, (name, (f, beliefs)) in instances(Xoshiro(seed), T)
            @testset "$name, seed $seed" begin
                ps, st = init(Xoshiro(seed), T, f), LuxCore.initialstates(Xoshiro(seed), f)
                before = answers(f, beliefs, ps, st)
                @test !(before.energy isa String) && !all(m -> m isa String, before.messages)      # the comparison below is not one of two errors
                save_node(path, f, ps, st)
                for mmap in (false, true)
                    n = load_node(path; mmap)
                    @test same_description(n.factor, f)
                    @test identical(n.ps, ps) && identical(n.st, st)
                    @test identical(answers(n.factor, beliefs, n.ps, n.st), before)
                end
                # the constructor's own initialisers came back
                @test identical(LuxCore.initialparameters(Xoshiro(7), load_node(path).factor), LuxCore.initialparameters(Xoshiro(7), f))
            end
        end
    end

    @testset "composite and product in $T" for T in (Float32, Float64)
        rng = Xoshiro(5)
        a, b = GaussianFactor(2 => 3; noise = spd(rng, T, 3), channels = (:x, :y)), GaussianFactor(3 => 1; noise = spd(rng, T, 1), channels = (:y, :z))
        pa, pb = init(rng, T, a), init(rng, T, b)
        f, ps, st = ComposedFactor(a, b; coupling = ExactCoupling()), (first = pa, second = pb), (first = (;), second = (;))
        π, y = gauss(rng, T, 2), randn(rng, T, 1)
        save_node(path, f, ps, st)
        n = load_node(path; mmap = true)
        @test same_description(n.factor, f) && identical(n.ps, ps)
        @test identical(first(free_energy(n.factor, π, y, n.ps, n.st)), first(free_energy(f, π, y, ps, st)))
        t, tp, ts = TensorFactor((u = a, v = b)), (u = pa, v = pb), (u = (;), v = (;))
        πs, ys = (u = gauss(rng, T, 2), v = gauss(rng, T, 3)), (u = randn(rng, T, 3), v = randn(rng, T, 1))
        save_node(path, t, tp, ts)
        n = load_node(path)
        @test same_description(n.factor, t) && identical(n.ps, tp)
        @test identical(first(free_energy(n.factor, πs, ys, n.ps, n.st)), first(free_energy(t, πs, ys, tp, ts)))
    end

    @testset "every registered factor is in the instances" begin
        tested = [f for (_, (f, _)) in instances(Xoshiro(1), Float64)]
        for T in Lenticulum._PORTABLE
            T <: LC.AbstractLenticulumFactor && @test any(f -> f isa T, tested)
        end
    end

    @testset "initialisers of one's own" begin
        f = GaussianFactor(2 => 1; init_bias = (rng, o) -> fill(3.0, o))
        ps = LuxCore.initialparameters(Xoshiro(1), f)
        save_node(path, f, ps)
        g = load_node(path)
        @test identical(g.ps, ps) && description(g.factor).init_weight === :default && description(g.factor).init_bias === :custom
        @test_throws "had an initialiser of its own" LuxCore.initialparameters(Xoshiro(1), g.factor)
        save_node(path, g.factor, g.ps)                             # and again from the loaded one
        @test identical(load_node(path).ps, ps)
    end

    @testset "refused: functions, unknown types, parameters that do not fit" begin
        rm(path; force = true)
        no(part, f, ps = (;), st = (;)) = (@test_throws PortableError save_node(path, f, ps, st); @test_throws part save_node(path, f, ps, st); @test !isfile(path))
        no("holds the function f", NonlinearFactor(x -> x .^ 2, 1 => 1))
        no("holds the function f", NonlinearFactor(sin, 1 => 1; method = Unscented()))
        no("holds the function g", FunctionFactor(x -> 2x, 1 => 1))
        no("holds the function f", ComposedFactor(GaussianFactor(1 => 1), NonlinearFactor(sin, 1 => 1)))
        no("no registered type tag", expose(GaussianFactor(1 => 1), (:A,)))
        no("no registered type tag", PriorFactor(:x, Gaussian([0.0], [1.0;;]), sum))
        f = GaussianFactor(2 => 1; learn_noise = true)
        ps = LuxCore.initialparameters(Xoshiro(1), f)
        no("ps/A must have the size (1, 2)", f, merge(ps, (; A = permutedims(ps.A))))
        no("must have the entries", f, (; ps.A, ps.b))
        no("ps/noise must have the entries", f, merge(ps, (; noise = (; log_precision = [0.0]))))
        no("st must have the entries", f, ps, (; count = [1]))
    end

    @testset "refused: arguments that no constructor accepts" begin
        # a valid file, with one word of its description changed for another of the same length
        function edited(f, ps, old, new)
            save_node(path, f, ps)
            bytes = read(path)
            text, pattern = String(copy(bytes)), escape_string(old)
            k = findfirst(codeunits(pattern), bytes)
            @assert k !== nothing && sizeof(pattern) == sizeof(escape_string(new)) "$pattern in $text"
            bytes[k] = codeunits(escape_string(new))
            write(path, bytes)
            return path
        end
        f = GaussianFactor(2 => 1; learn_noise = true)
        ps = LuxCore.initialparameters(Xoshiro(1), f)
        for (old, new, part) in (("\"nin\":2", "\"nin\":3", "ps/A must have the size"), ("\"nout\":1", "\"nout\":2", "refuses its stored arguments"),
                                 ("\"nin\":2", "\"nim\":2", "refuses its stored arguments"), ("Lenticulum.GaussianFactor", "Lenticulum.GaussianFactoR", "unknown type tag"),
                                 ("{\"symbol\":\"full\"}", "{\"symbol\":\"fall\"}", "learn_noise must be"), ("\"version\":1", "\"version\":2", "reads versions up to 1"),
                                 ("{\"symbol\":\"default\"}", "{\"symbol\":\"defaulT\"}", "an initialiser must be"), ("{\"float64\":\"1.0e-6\"}", "{\"float64\":\"-1.e-6\"}", "eigenvalue_floor"))
            @test_throws PortableError load_node(edited(f, ps, old, new))
            @test_throws part load_node(path)
        end
        # another registered type where a prior belongs, and an indefinite covariance
        g = GaussianFactor(1 => 1; noise = 2.0)
        gp = LuxCore.initialparameters(Xoshiro(1), g)
        save_node(path, g, gp)
        bytes = read(path)
        k = findlast(reinterpret(UInt8, [2.0]), bytes)
        bytes[k] = reinterpret(UInt8, [-2.0])
        write(path, bytes)
        @test_throws "positive definite" load_node(path)
        s = SplitFactor(:z, (p = [1, 2],); dim = 2)
        @test_throws "1:1" load_node(edited(s, (;), "\"dim\":2", "\"dim\":1"))
        r = RegimeFactor((z = 1,), 2, 1)
        @test_throws "noise must be" load_node(edited(r, LuxCore.initialparameters(Xoshiro(1), r), "\"m\":1", "\"m\":9"))
    end

    # Findings of the review of pull request 302: what a small file may ask for. `save_node`'s own writer makes the files, without its checks.
    @testset "a small file does not make a large factor" begin
        function write_unchecked(e, d, ps = (;))
            w = LC._PortableWriter()
            data = LC._encode(w, d, "factor")
            content = LC._tagged("factor" => LC._tagged("object" => e.tag, "version" => e.version, "data" => data), "ps" => LC._encode(w, ps, "ps"), "st" => LC._encode(w, (;), "st"))
            head, order, _ = LC._portable_header("node", content, w.arrays)
            LC._write_portable(path, head, order)
        end
        outcome() = try load_node(path); :read catch e; e isa PortableError ? :refused : rethrow() end
        big = 3000                                                          # a big × big matrix has 72 MB
        huge(x::Int) = big
        huge(x::Union{Tuple,NamedTuple}) = map(huge, x)
        huge(x) = x
        # one integer of the description at a time, and all at once
        changes(x::Int) = Any[big]
        changes(x) = Any[]
        changes(x::NamedTuple) = Any[merge(x, NamedTuple{(k,)}((y,))) for k in keys(x) for y in changes(x[k])]
        changes(x::Tuple) = Any[Base.setindex(x, y, i) for i in 1:length(x) for y in changes(x[i])]
        # and in place of its arrays something small that a constructor might expand
        small(x::AbstractArray, y) = y
        small(x::Union{Tuple,NamedTuple}, y) = map(z -> small(z, y), x)
        small(x, y) = x
        entry(x) = LC._portable_type_of(x)
        function parts(x)                                                   # the registered types inside, too
            entry(x) === nothing || return Any[x; parts(description(x))]
            x isa Union{Tuple,NamedTuple} ? reduce(vcat, map(parts, values(x)); init = Any[]) : Any[]
        end
        # a part is tried inside a factor: only its constructor matters, the node is refused in the end
        things = [(name, x) for (name, (f, _)) in instances(Xoshiro(1), Float64) for x in parts(f)]
        @test Set(entry(x).type for (_, x) in things) == Set(Lenticulum._PORTABLE)
        worst = (0, "")
        for (name, x) in things
            d = description(x)
            for d in Any[d; huge(d); changes(d)], y in (identity, 1.0, nothing, Diagonal(ones(big)))
                write_unchecked(entry(x), y === identity ? d : small(d, y))
                outcome()
                bytes = @allocated result = outcome()
                worst = max(worst, (bytes, "$name, $(entry(x).tag), $(y isa Diagonal ? "Diagonal" : y): $result"))
            end
        end
        worst[1] < 20_000_000 || @info "a small file allocates" worst
        @test worst[1] < 20_000_000
        # the files of the review
        f = GaussianFactor(1 => 1)
        write_unchecked(entry(f), merge(description(f), (; nout = 4000, noise = 1.0)))
        @test filesize(path) < 2000
        @test_throws "must be stored as a matrix" load_node(path)
        s = ScaleShiftFactor(:x, :z, 1)
        write_unchecked(entry(s), merge(description(s), (; groups = [2^40])))
        @test_throws "the groups must be 1:G" load_node(path)
        write_unchecked(entry(s), merge(description(s), (; dim = 2^40)))
        @test_throws "groups has length 1" load_node(path)
    end

    @testset "parameters shared by the members of a product" begin
        f = GaussianFactor(2 => 2)
        p = LuxCore.initialparameters(Xoshiro(1), f)
        save_node(path, TensorFactor((u = f, v = f)), (u = p, v = p))
        n = load_node(path)
        @test n.ps.u.A === n.ps.v.A && n.ps.u.A == p.A
        @test n.st === (u = (;), v = (;))
        πs, ys = (u = gauss(Xoshiro(2), Float64, 2), v = gauss(Xoshiro(3), Float64, 2)), (u = ones(2), v = ones(2))
        @test identical(first(free_energy(n.factor, πs, ys, n.ps, n.st)), first(free_energy(TensorFactor((u = f, v = f)), πs, ys, (u = p, v = p), (u = (;), v = (;)))))
    end

    # a node is used in a graph like the one that was saved: exact marginals, from mapped parameters
    @testset "in a graph" begin
        rng = Xoshiro(3)
        prior, lin, data = GaussianPrior(:x, randn(rng, 2), spd(rng, Float64, 2)), GaussianFactor(2 => 2; noise = spd(rng, Float64, 2)), DataFactor(:y, randn(rng, 2))
        p = LuxCore.initialparameters(rng, lin)
        function marginal(prior, lin, p)
            b = GraphBuilder()
            variable!(b, :x, 2); variable!(b, :y, 2)
            factor!(b, :prior, prior); connect!(b, :prior, :x, :x; direction = Bidirectional())
            factor!(b, :lin, lin); connect!(b, :lin, :x, :x; direction = Bidirectional()); connect!(b, :lin, :y, :y; direction = Bidirectional())
            factor!(b, :data, data); connect!(b, :data, :y, :y; direction = Emitting())
            g = validate(build(b))
            ps, st = (prior = (;), lin = p, data = (;)), (prior = (;), lin = (;), data = (;))
            return first(infer!(g, tree_schedule(g), ps, st))[:x]
        end
        save_node(path, prior)
        prior2 = load_node(path).factor
        save_node(path, lin, p)
        n = load_node(path; mmap = true)
        @test identical(marginal(prior2, n.factor, n.ps), marginal(prior, lin, p))
    end
end

end
