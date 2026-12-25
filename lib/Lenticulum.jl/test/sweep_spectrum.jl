# The spectrum of the linearised sweep (I14). Oracle: Gaussian belief propagation on scalar variables written out in closed
# form, differentiated by ForwardDiff; and the measured decay of a perturbation.
using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Random, ForwardDiff
using LenticulumCore: GaussianBelief

# x_v ~ N(0, 1/p_v) and a_e x_i + b_e x_j ~ N(c_e, q_e) for every edge e = (i, j) of a graph with loops
function sp_model(rng, nv, extra)
    es = [(i, mod1(i + 1, nv)) for i in 1:nv]
    chords = [(i, j) for i in 1:nv for j in i+2:nv if (j, i) ∉ es && (i, j) ∉ es]
    append!(es, shuffle(rng, chords)[1:min(extra, length(chords))])
    return (; es, p = 0.5 .+ rand(rng, nv), a = randn(rng, length(es)), b = randn(rng, length(es)), c = randn(rng, length(es)), q = 0.5 .+ rand(rng, length(es)))
end
function sp_graph(m, T = Float64)
    b = GraphBuilder(); v(i) = Symbol(:x, i); ps = Dict{Symbol,Any}()
    for i in eachindex(m.p)
        variable!(b, v(i), 1); factor!(b, Symbol(:prior, i), GaussianPrior(:x, T[0], fill(T(1 / m.p[i]), 1, 1))); connect!(b, Symbol(:prior, i), :x, v(i))
        ps[Symbol(:prior, i)] = NamedTuple()
    end
    for (e, (i, j)) in enumerate(m.es)
        k = Symbol(:e, e); factor!(b, k, LinearConstraintFactor((u = 1, w = 1), 1; noise = fill(T(m.q[e]), 1, 1)))
        connect!(b, k, :u, v(i)); connect!(b, k, :w, v(j))
        ps[k] = (A = (u = T[m.a[e];;], w = T[m.b[e];;]), c = T[m.c[e]])
    end
    g = build(b); k = parameter_keys(g)
    return g, NamedTuple{k}(Tuple(ps[x] for x in k))
end
# One flooding round of factor-to-variable messages (η, Λ), two per edge, the variable's sums taken from the same messages.
# The library's store holds the variable-to-factor messages as well, so its map squared is this one.
function sp_round(m, x)
    nm = 2length(m.es); η, Λ = x[1:nm], x[nm+1:2nm]; T = eltype(x)
    ends = [(e, s, s == 1 ? i : j) for (e, (i, j)) in enumerate(m.es) for s in 1:2]
    out = zeros(T, 2nm)
    for (k, (e, s, _)) in enumerate(ends)                 # the message of edge e to its end s, from the other end's cavity
        other = findfirst(t -> t[1] == e && t[2] == 3 - s, ends); v = ends[other][3]
        into = [l for l in 1:nm if ends[l][3] == v && l != other]
        η0, Λ0 = sum(η[into]; init = zero(T)), m.p[v] + sum(Λ[into]; init = zero(T))
        near, far = s == 1 ? (m.a[e], m.b[e]) : (m.b[e], m.a[e])
        # near x + far y ~ N(c, q) with y ~ N(η0/Λ0, 1/Λ0): the precision of near x − c is 1/(q + far²/Λ0)
        t = 1 / (m.q[e] + far^2 / Λ0)
        out[k] = near * t * (m.c[e] - far * η0 / Λ0); out[nm+k] = near^2 * t
    end
    return out
end
# the nearest value of `there` for each of `here` (multisets, matched greedily from the largest)
function sp_match(here, there)
    rest = copy(there); worst = 0.0
    for λ in here
        i = argmin(abs.(rest .- λ)); worst = max(worst, abs(rest[i] - λ)); deleteat!(rest, i)
    end
    return worst
end
sp_infer(g, ps, sched; kw...) = (r = infer!(g, sched, ps, NamedTuple(); maxsweeps = 5000, tol = 1e-13, kw...); r[4])

@testset "the spectrum of a flooding sweep (random loopy graphs)" begin
    for seed in 1:8
        rng = Xoshiro(seed); m = sp_model(rng, rand(rng, 3:5), rand(rng, 0:2)); g, ps = sp_graph(m)
        s = sp_infer(g, ps, flooding_schedule(g))
        nm = 2length(m.es); x = [zeros(nm); fill(0.1, nm)]
        for _ in 1:3000; x = sp_round(m, x); end
        ref = eigvals(ForwardDiff.jacobian(x -> sp_round(m, x), x))
        spec = sweep_spectrum(s, g, flooding_schedule(g), ps, NamedTuple())
        @test spec.complete && spec.dimension == length(spec.values) && spec.residual < 1e-9
        # the squares, each twice (λ and −λ), of the eigenvalues that are not small
        big = sort(filter(λ -> abs(λ) > 0.05, ref); by = abs, rev = true)
        twice = ComplexF64[λ for λ in big for _ in 1:2]
        @test count(λ -> abs2(λ) > 0.05, spec.values) == length(twice)
        @test sp_match(twice, spec.values .^ 2) < 1e-6
        @test spec.radius ≈ sqrt(maximum(abs, ref)) rtol = 1e-7
        # Arnoldi with enough steps finds the outer ones, and knows which
        n = spec.dimension; ar = sweep_spectrum(s, g, flooding_schedule(g), ps, NamedTuple(); krylov = n - 2)
        @test !ar.complete && length(ar.values) <= n - 2
        @test ar.radius ≈ spec.radius rtol = 1e-5
    end
end

@testset "the spectral radius is the measured rate, also with damping, other orders and vector messages" begin
    function vector_graph(rng)
        b = GraphBuilder(); foreach(i -> variable!(b, Symbol(:x, i), 2), 1:3)
        ps = Dict{Symbol,Any}()
        for i in 1:3
            factor!(b, Symbol(:prior, i), GaussianPrior(:x, randn(rng, 2), Matrix(1.0I, 2, 2))); connect!(b, Symbol(:prior, i), :x, Symbol(:x, i)); ps[Symbol(:prior, i)] = NamedTuple()
            k = Symbol(:e, i); factor!(b, k, LinearConstraintFactor((u = 2, w = 2), 2; noise = 0.3))
            connect!(b, k, :u, Symbol(:x, i)); connect!(b, k, :w, Symbol(:x, mod1(i + 1, 3)))
            ps[k] = (A = (u = randn(rng, 2, 2), w = randn(rng, 2, 2)), c = randn(rng, 2))
        end
        g = build(b); return g, NamedTuple{parameter_keys(g)}(Tuple(ps[x] for x in parameter_keys(g)))
    end
    for seed in 1:3, (order, damping) in ((flooding_schedule, 0.0), (flooding_schedule, 0.4), (g -> SequentialSchedule(all_tasks(g)), 0.0), (spanning_tree_schedule, 0.0))
        rng = Xoshiro(seed); g, ps = vector_graph(rng); sched = order(g)
        s = sp_infer(g, ps, sched)
        before = deepcopy(s)
        spec = sweep_spectrum(s, g, sched, ps, NamedTuple(); damping)
        @test all(e -> all(k -> belief_distance(getfield(s, k)[e].belief, getfield(before, k)[e].belief) == 0, (:to_factor, :to_variable)), 1:nedges(g))
        # push the messages off the fixed point and measure the decay over many sweeps
        layout = Mycelium._spectrum_layout(s); x = Mycelium._spectrum_state(s, layout); t = deepcopy(s)
        Mycelium._anderson_write!(t, x .* (1 .+ 1e-3 .* randn(rng, length(x))), layout)
        err() = norm(Mycelium._spectrum_state(t, layout) - x)
        errs = Float64[]
        for _ in 1:400; sweep!(t, g, sched, ps, NamedTuple(); damping); push!(errs, err()); errs[end] < 1e-10 && break; end
        hi = findfirst(<(1e-6), errs); lo = findlast(>(1e-10), errs)
        if lo - hi >= 12                                   # slow enough for a rate to be read off
            # the largest error over a window of six sweeps: a complex pair makes it swing
            w = 6; rate = (maximum(errs[lo-w+1:lo]) / maximum(errs[hi:hi+w-1]))^(1 / (lo - hi - w + 1))
            @test rate ≈ spec.radius atol = 0.05
        end
    end
end

@testset "the spectrum of a Float32 sweep" begin
    for seed in 1:6
        rng = Xoshiro(seed); m = sp_model(rng, rand(rng, 3:5), rand(rng, 0:2)); g, ps = sp_graph(m); sched = flooding_schedule(g)
        ref = sweep_spectrum(sp_infer(g, ps, sched), g, sched, ps, NamedTuple())
        g32, ps32 = sp_graph(m, Float32)
        s = last(infer!(g32, sched, ps32, NamedTuple(); maxsweeps = 500, tol = 1e-6))
        @test eltype(s.to_variable[1].belief.η) === Float32
        spec = sweep_spectrum(s, g32, sched, ps32, NamedTuple())       # no tol given
        @test spec.dimension == ref.dimension
        @test spec.radius ≈ ref.radius rtol = 0.02
        @test sweep_spectrum(s, g32, sched, ps32, NamedTuple(); krylov = spec.dimension - 2).radius ≈ ref.radius rtol = 0.03
    end
end

@testset "sweep_spectrum: trees, data, and refusals" begin
    rng = Xoshiro(1)
    # on a tree the sweep is nilpotent: every eigenvalue is zero (up to the spread of a defective one)
    b = GraphBuilder(); variable!(b, :x, 1); variable!(b, :y, 1)
    factor!(b, :prior, GaussianPrior(:x, 0.0, 1.0)); connect!(b, :prior, :x, :x)
    factor!(b, :lik, GaussianFactor(1 => 1; noise = 0.5)); connect!(b, :lik, :x, :x); connect!(b, :lik, :y, :y)
    factor!(b, :data, DataFactor(:y, [0.7])); connect!(b, :data, :y, :y; direction = Emitting())
    g = build(b); ps = LuxCore.initialparameters(rng, g); st = LuxCore.initialstates(rng, g)
    s = last(infer!(g, tree_schedule(g), ps, st))
    @test sweep_spectrum(s, g, tree_schedule(g), ps, st).radius < 0.01
    @test occursin("slowest mode", sprint(show, MIME"text/plain"(), sweep_spectrum(s, g, tree_schedule(g), ps, st)))
    @test_throws ArgumentError sweep_spectrum(s, g, AndersonSchedule(flooding_schedule(g)), ps, st)
    @test_throws ArgumentError sweep_spectrum(s, g, ResidualSchedule(), ps, st)
    @test_throws ArgumentError sweep_spectrum(s, g, tree_schedule(g), ps, st; krylov = 0)
    @test sweep_spectrum(MessageStore(g), g, SequentialSchedule(MessageTask[]), ps, st).dimension == 0
    m = sp_model(rng, 5, 2); g, ps = sp_graph(m); t = MessageStore(g)
    @test_throws ArgumentError sweep_spectrum(t, g, flooding_schedule(g), ps, NamedTuple())      # nothing stored yet
    for _ in 1:8; sweep!(t, g, flooding_schedule(g), ps, NamedTuple()); end
    @test_throws "run inference to convergence" sweep_spectrum(t, g, flooding_schedule(g), ps, NamedTuple())
    @test sweep_spectrum(t, g, flooding_schedule(g), ps, NamedTuple(); tol = Inf).residual > 1e-6
end
