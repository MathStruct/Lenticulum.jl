# Q60: branches of `anderson.jl` that no other test of this package reaches. Uses
# `AndersonAffineSweep` of `anderson.jl`.
using LinearAlgebra, Random
using ForwardDiff: ForwardDiff

# The pairwise potential exp(-(x - y)² / 2q): the message to one end is the other end's
# incoming Gaussian with its variance raised by q.
struct AndersonCoupling <: AbstractLenticulumFactor
    q::Float64
end
LenticulumCore.channels(::AndersonCoupling) = (LenticulumCore.Channel(:x, nothing), LenticulumCore.Channel(:y, nothing))
LenticulumCore.supported_polarities(::AndersonCoupling) =
    (Polarity(x = Observed(), y = Unobserved()), Polarity(x = Unobserved(), y = Observed()))
LenticulumCore.supports_polarity(f::AndersonCoupling, p::Polarity) = p in LenticulumCore.supported_polarities(f)
LenticulumCore.islearnable(::AndersonCoupling) = false
function Mycelium.factor_message(f::AndersonCoupling, target::Symbol, _, inputs, _, ps, st)
    src = target === :x ? :y : :x
    haskey(inputs, src) || return (TrivialBelief(), st)
    b = getfield(inputs, src)
    s = 1 + only(b.Λ) * f.q
    return (LenticulumCore.GaussianBelief([only(b.η) / s], fill(only(b.Λ) / s, 1, 1), false), st)
end

# A ring of n variables with one chord, each with its own Gaussian prior (η[i], λ[i]).
function anderson_loop_graph(η, λ, pairs, q)
    b = GraphBuilder()
    for i in eachindex(η)
        x, p = Symbol(:x, i), Symbol(:p, i)
        variable!(b, x)
        factor!(b, p, PriorFactor(:x, LenticulumCore.GaussianBelief([η[i]], fill(λ[i], 1, 1), false), _ -> 0))
        connect!(b, p, :x, x; direction = Emitting())
    end
    for (k, (i, j)) in enumerate(pairs)
        f = Symbol(:c, k)
        factor!(b, f, AndersonCoupling(q))
        connect!(b, f, :x, Symbol(:x, i)); connect!(b, f, :y, Symbol(:x, j))
    end
    return build(b)
end

# A fixed number of sweeps: the derivatives settle a few sweeps after the values, so a stop on the
# residual's value would be too early for them. Returns the last residual's value.
function sweep_many!(s, g, sched; sweeps = 60)
    r = Inf
    for _ in 1:sweeps
        r, _ = sweep!(s, g, sched, (;), (;))
    end
    return ForwardDiff.value(r)
end

@testset "Anderson on a loopy Gaussian graph, and its derivative (Q60)" begin
    for seed in 1:4
        rng = MersenneTwister(6000 + seed)
        n, q = 5, 0.5 + rand(rng)
        pairs = [[(i, mod1(i + 1, n)) for i in 1:n]; (1, 3)]
        η, λ = randn(rng, n), 0.2 .+ rand(rng, n)
        δ, ρ = randn(rng, n), rand(rng, n)

        # The dense joint: Gaussian belief propagation has its means exactly on a loopy graph.
        J = Matrix(Diagonal(λ))
        for (i, j) in pairs
            u = zeros(n); u[i] = 1; u[j] = -1
            J .+= u * u' ./ q
        end
        μ = J \ η
        dμ = J \ (δ - ρ .* μ)          # d/dt of (J + tρ)⁻¹(η + tδ)

        g = anderson_loop_graph(η, λ, pairs, q)
        an, plain = AndersonSchedule(spanning_tree_schedule(g); m = 3), spanning_tree_schedule(g)
        s, ref = MessageStore(g), MessageStore(g)
        # a few Float64 sweeps first: the memory then holds Float64 images when the duals arrive
        for _ in 1:5
            sweep!(s, g, an, (;), (;))
        end
        @test sweep_many!(ref, g, plain) < 1e-12

        Tag = ForwardDiff.Tag{AndersonCoupling,Float64}
        dual(v, d) = ForwardDiff.Dual{Tag}(v, d)
        gd = anderson_loop_graph(dual.(η, δ), dual.(λ, ρ), pairs, q)
        refd = MessageStore(gd)
        # the change of type keeps the memory: the first dual sweep adds to it
        held, restarts = length(an.memory[s].X), anderson_restarts(an, s)
        @test held >= 2
        sweep!(s, gd, an, (;), (;))
        @test length(an.memory[s].X) == min(held + 1, an.m + 1)
        @test anderson_restarts(an, s) == restarts
        @test sweep_many!(s, gd, an) < 1e-12
        @test sweep_many!(refd, gd, plain) < 1e-12
        @test an.memory[s] isa Mycelium._AndersonMemory{<:ForwardDiff.Dual}
        for i in 1:n
            v = gd.variable_index[Symbol(:x, i)]
            m = marginal(s, gd, v)
            mean_ = only(m.η) / only(m.Λ)
            @test ForwardDiff.value(mean_) ≈ μ[i] atol = 1e-9
            @test only(ForwardDiff.partials(mean_)) ≈ dμ[i] atol = 1e-9
            # precisions are not exact on a loop: compare with the unaccelerated fixed point
            for other in (marginal(ref, g, v), marginal(refd, gd, v))
                @test ForwardDiff.value(only(m.Λ)) ≈ ForwardDiff.value(only(other.Λ)) atol = 1e-9
            end
            @test only(ForwardDiff.partials(only(m.Λ))) ≈ only(ForwardDiff.partials(only(marginal(refd, gd, v).Λ))) atol = 1e-9
        end
    end
end

@testset "Anderson admits and rejects steps beside a semidefinite image (Q60)" begin
    nt = (;)
    g = chain_graph()
    canonical(η, Λ) = LenticulumCore.GaussianBelief(η, Λ, true)
    seed_store(b) = (s = MessageStore(g); s.to_factor[1] = s.to_variable[1] = Message(b, 0); s)
    for seed in 1:4
        rng = MersenneTwister(6100 + seed)
        # precisions with an exact null direction, so no image is positive definite
        flat(A) = [A zeros(2); zeros(1, 3)]
        spd() = (B = randn(rng, 2, 2); B * B' + 0.5I)
        Λ₀, Λ★ = flat(spd()), flat(spd())
        η₀, η★ = randn(rng, 3), randn(rng, 3)
        half = AndersonAffineSweep(b -> canonical((b.η + η★) / 2, (b.Λ + Λ★) / 2))
        an = AndersonSchedule(half; m = 1)
        s = seed_store(canonical(η₀, Λ₀))
        sweep!(s, g, an, nt, nt); sweep!(s, g, an, nt, nt)
        # one residual direction: the second step is the fixed point, and it is accepted
        @test anderson_restarts(an, s) == 0
        @test s.to_variable[1].belief.η ≈ η★
        @test s.to_variable[1].belief.Λ ≈ Λ★

        # p ↦ (p − 1)/2 beside a zero: the extrapolation lands on −1 and is refused
        p₀ = 12 + 8rand(rng)
        down = AndersonAffineSweep(b -> canonical(b.η, [(b.Λ[1, 1]-1)/2 0; 0 0]))
        an = AndersonSchedule(down)
        s = seed_store(canonical(zeros(2), [p₀ 0; 0 0]))
        sweep!(s, g, an, nt, nt)
        sweep!(s, g, an, nt, nt)
        @test anderson_restarts(an, s) == 1
        @test s.to_variable[1].belief.Λ ≈ [((p₀ - 1) / 2 - 1)/2 0; 0 0]   # the plain sweep's image
    end
end
