# L33: the envelope gradient does not differentiate a parameter key without active coordinates.
using Test, Mycelium, LenticulumCore, LinearAlgebra, ADTypes, Random
using DifferentiationInterface, ForwardDiff, Zygote

@isdefined(AdjointUnary) || include("support/adjoint_gaussian.jl")

# exp(-q x²/2 + h x) as `AdjointUnary`, counting the evaluations of its energy at dual parameters
struct CountedUnary <: AbstractLenticulumFactor
    duals::Base.RefValue{Int}
end
CountedUnary() = CountedUnary(Ref(0))
LenticulumCore.channels(::CountedUnary) = (LenticulumCore.Channel(:x, nothing),)
LenticulumCore.supported_polarities(::CountedUnary) = (Polarity(x = Unobserved()),)
LenticulumCore.supports_polarity(f::CountedUnary, p::Polarity) = p in supported_polarities(f)
LenticulumCore.islearnable(::CountedUnary) = true
Mycelium.uses_cavity(::CountedUnary) = true
Mycelium.factor_message(::CountedUnary, target::Symbol, pol, inputs, prior, ps, st) =
    Mycelium.factor_message(AdjointUnary(), target, pol, inputs, prior, ps, st)
function Mycelium.local_free_energy(f::CountedUnary, beliefs, ps, st)
    ps.h isa ForwardDiff.Dual && (f.duals[] += 1)
    return Mycelium.local_free_energy(AdjointUnary(), beliefs, ps, st)
end

# A chain x1 - x2 - x3 with a unary at every variable; `freeze` per factor name
function frozen_chain(rng, freeze)
    b = GraphBuilder(); counted = [CountedUnary() for _ in 1:3]
    for i in 1:3
        variable!(b, Symbol(:x, i))
        name = Symbol(:u, i)
        factor!(b, name, counted[i]; freeze = get(freeze, name, ()))
        connect!(b, name, :x, Symbol(:x, i))
    end
    for i in 1:2
        name = Symbol(:p, i)
        factor!(b, name, AdjointPair(); freeze = get(freeze, name, ()))
        connect!(b, name, :x, Symbol(:x, i)); connect!(b, name, :y, Symbol(:x, i + 1))
    end
    g = build(b)
    unary() = (q = 0.5 + rand(rng), h = randn(rng)); pair() = (k = 0.5 + rand(rng),)
    p = (u1 = unary(), u2 = unary(), u3 = unary(), p1 = pair(), p2 = pair())
    return g, p, map(_ -> (;), p), counted
end

@testset "L33 frozen factors in the envelope gradient" begin
    everything = Dict(k => :all for k in (:u1, :u2, :u3, :p1, :p2))
    cases = (Dict{Symbol,Any}(), Dict{Symbol,Any}(:u1 => :all, :p1 => :all), Dict{Symbol,Any}(:u2 => (:q,), :u3 => :all),
        delete!(copy(everything), :u3), everything)
    for seed in 1:5, freeze in cases
        g, p, st, counted = frozen_chain(Xoshiro(seed), freeze)
        open_, _, _, _ = frozen_chain(Xoshiro(seed), Dict())
        _, _, _, s = infer!(g, tree_schedule(g), p, st)
        for ad in (nothing, AutoForwardDiff(), AutoZygote())
            full = free_energy_gradient(s, open_, p, st; ad)
            foreach(f -> f.duals[] = 0, counted)
            grad = free_energy_gradient(s, g, p, st; ad)
            @test typeof(grad) === typeof(full)
            for key in keys(p), name in keys(p[key])
                spec = get(freeze, key, ())
                frozen = spec === :all || name in spec
                # the same numbers as without freezing, bit for bit, or zero
                @test grad[key][name] === (frozen ? 0.0 : full[key][name])
            end
            ad isa AutoForwardDiff || continue
            for i in 1:3
                @test (counted[i].duals[] == 0) == (get(freeze, Symbol(:u, i), ()) === :all)
            end
        end
    end
end

# A backend that a factor refuses is refused for a frozen one too, as before.
struct RefusingUnary <: AbstractLenticulumFactor end
LenticulumCore.channels(::RefusingUnary) = (LenticulumCore.Channel(:x, nothing),)
LenticulumCore.supported_polarities(::RefusingUnary) = (Polarity(x = Unobserved()),)
LenticulumCore.supports_polarity(f::RefusingUnary, p::Polarity) = p in supported_polarities(f)
LenticulumCore.islearnable(::RefusingUnary) = true
Mycelium.uses_cavity(::RefusingUnary) = true
Mycelium.factor_message(::RefusingUnary, target::Symbol, pol, inputs, prior, ps, st) =
    Mycelium.factor_message(AdjointUnary(), target, pol, inputs, prior, ps, st)
Mycelium.local_free_energy(::RefusingUnary, beliefs, ps, st) = Mycelium.local_free_energy(AdjointUnary(), beliefs, ps, st)
LenticulumCore._check_factor_ad(::AutoZygote, ::RefusingUnary) = throw(ArgumentError("refused"))

@testset "L33 a refused backend is refused when frozen" begin
    b = GraphBuilder(); variable!(b, :x); factor!(b, :u, RefusingUnary(); freeze = :all); connect!(b, :u, :x, :x)
    g = build(b); p = (u = (q = 1.0, h = 0.5),); st = (u = (;),)
    _, _, _, s = infer!(g, tree_schedule(g), p, st)
    @test_throws ArgumentError("refused") free_energy_gradient(s, g, p, st; ad = AutoZygote())
    @test free_energy_gradient(s, g, p, st; ad = AutoForwardDiff()) == (u = (q = 0.0, h = 0.0),)
end
