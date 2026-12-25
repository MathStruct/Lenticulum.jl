# I48: `sweep_spectrum` of a store in device arrays. Oracle: the host spectrum of the same graph (`sweep_spectrum.jl` checks that one).
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, Adapt, JLArrays
@isdefined(DeviceArray) || const DeviceArray = JLArray

# a ring of vector variables, alone or as three replicas of a plate whose messages are blocks
function ds_ring(rng, T, n)
    b = GraphBuilder(); A(r) = T.(randn(r, 2, 2)); ps = Pair{Symbol,Any}[]; Ws = [(u = A(rng), w = A(rng)) for _ in 1:3]
    ring(b, i) = for v in 1:3
        foreach(k -> k == v && variable!(b, Symbol(:x, k), 2), 1:3)
        factor!(b, Symbol(:p, v), GaussianPrior(:x, T.(randn(rng, 2)), Matrix{T}(I, 2, 2))); connect!(b, Symbol(:p, v), :x, Symbol(:x, v))
    end
    edges(b) = for v in 1:3
        k = Symbol(:e, v); factor!(b, k, LinearConstraintFactor((u = 2, w = 2), 2; noise = Matrix{T}(0.3I, 2, 2)))
        connect!(b, k, :u, Symbol(:x, v)); connect!(b, k, :w, Symbol(:x, mod1(v + 1, 3)))
    end
    n == 1 ? (ring(b, 1); edges(b)) : plate!((p, i) -> (ring(p, i); edges(p)), b, :r, n)
    g = build(b)
    ps = map(Mycelium.parameter_keys(g)) do k
        m = match(r"^e(\d)", String(k))
        k => m === nothing ? NamedTuple() : (A = Ws[parse(Int, m[1])], c = T.(randn(rng, 2)))
    end
    return g, (; ps...)
end
ds_order(g) = isempty(plates(g)) ? flooding_schedule(g) :
    (es = Set(only(plates(g)).edges[:, 1]); plate_schedule(g, [t for t in all_tasks(g) if t.edge in es]))

@testset "sweep_spectrum on a device ($T, $n replicas)" for T in (Float64, Float32), n in (1, 3)
    for seed in 1:2
        g, ps = ds_ring(Xoshiro(seed), T, n); sched = ds_order(g); tol = T === Float64 ? 1e-13 : 1e-6
        gd, pd = adapt(DeviceArray, g), adapt(DeviceArray, ps)
        s, sd = MessageStore(g), MessageStore(gd)
        for _ in 1:400; sweep!(s, g, sched, ps, (;)); end
        for _ in 1:400; first(sweep!(sd, gd, sched, pd, (;))) <= tol && break; end
        @test sd.to_variable[only(findall(e -> g.factors[e.factor].name in (:e1, Symbol("e1[1]")) && e.channel === :u, g.edges))].belief.η isa DeviceArray
        ref, spec = sweep_spectrum(s, g, sched, ps, (;)), sweep_spectrum(sd, gd, sched, pd, (;))
        @test spec.dimension == ref.dimension && spec.complete
        @test spec.radius ≈ ref.radius rtol = (T === Float64 ? 1e-7 : 0.03)
        T === Float64 && @test abs.(spec.values[1:4]) ≈ abs.(ref.values[1:4]) rtol = 1e-6
        # in Float32 20 steps have not settled for three replicas, and rounding alone moves the value by 10 %
        T === Float64 && @test sweep_spectrum(sd, gd, sched, pd, (;); krylov = 20).radius ≈ sweep_spectrum(s, g, sched, ps, (;); krylov = 20).radius rtol = 1e-6
        # reading and writing the coordinates change nothing
        layout = Mycelium._spectrum_layout(sd); x = Mycelium._spectrum_state(sd, layout); t = deepcopy(sd)
        @test x isa Vector{T} && layout == Mycelium._spectrum_layout(s) && isapprox(x, Mycelium._spectrum_state(s, layout); rtol = T === Float64 ? 1e-10 : 1e-4)
        Mycelium._spectrum_write!(t, 2 .* x, layout, Mycelium._spectrum_leaf(sd, layout))
        @test Mycelium._spectrum_state(t, layout) == 2 .* x && all(((k, e, _),) -> getfield(t, k)[e].belief.Λ isa DeviceArray, layout)
    end
end
