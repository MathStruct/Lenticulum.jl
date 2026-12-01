using Test, Random, LuxCore, LenticulumCore, Mycelium, VariationalDiffusion

include(joinpath(@__DIR__, "..", "..", "LenticulumCore.jl", "test", "support", "thread_safety.jl"))

# Yield while holding a draw open, and fail on overlapping access to this RNG.
struct Q9CheckedRNG <: AbstractRNG
    rng::Xoshiro
    drawing::ReentrantLock
end
function Random.rand(rng::Q9CheckedRNG)
    trylock(rng.drawing) || error("concurrent access to REDDiff's configured RNG")
    try
        yield()
        return rand(rng.rng)
    finally
        unlock(rng.drawing)
    end
end
Random.randn!(rng::Q9CheckedRNG, x::AbstractArray{Float64}) = randn!(rng.rng, x)

# A non-energy predictor takes the Newton path, whose residual writes the query-local Ref.
struct Q9StatefulEps <: LuxCore.AbstractLuxLayer end
function (::Q9StatefulEps)(input, ps, st)
    x, _ = input
    return (ps.scale .* x .- st.bias, merge(st, (calls = st.calls + 1,)))
end

@testset "Q9 shared diffusion factors" begin
    @info "Q9 VariationalDiffusion" threads = Threads.nthreads()
    s = VPSDE()
    pred = NoisePredictor(GaussianMixtureEps(s, reshape([-1.0, 0.5], 2, 1); s = 1.0), s)
    ps, st = LuxCore.setup(Xoshiro(9), pred)
    inputs = (x = DiracBelief([0.4]),)
    query(f; rng = nothing) = first(factor_message(f, :y, nothing, inputs, TrivialBelief(), ps, st; rng)).value
    f = DiffusionFactor((x = 1, y = 1), pred; prox = ImplicitProx(noisefree_nodes(2, 0.03); maxiters = 8))
    expected = query(f)
    @test all(isequal(expected), q9_concurrent(_ -> [query(f) for _ in 1:3]) |> Iterators.flatten)

    stateful = DiffusionFactor((x = 1, y = 1), NoisePredictor(Q9StatefulEps(), s);
        prox = ImplicitProx(noisefree_nodes(2, 0.03); λ = 1.0, maxiters = 8))
    stateful_ps, stateful_st = (scale = [0.5, 0.25],), (bias = [0.2, 0.1], calls = 0)
    function stateful_query()
        bel, state = factor_message(stateful, :y, nothing, inputs, TrivialBelief(), stateful_ps, stateful_st)
        return (bel.value, state)
    end
    expected_state = stateful_query()
    @test last(expected_state).calls > 0
    @test all(isequal(expected_state), Iterators.flatten(q9_concurrent(_ -> [stateful_query() for _ in 1:3])))
    @test isequal(stateful_st, (bias = [0.2, 0.1], calls = 0))

    # The shared stream has one serial sequence. One draw of time and noise per query
    # makes the result multiset independent of the order in which tasks get that stream.
    make_reddiff() = DiffusionFactor((x = 1, y = 1), pred;
        prox = REDDiff(steps = 1, rng = Q9CheckedRNG(Xoshiro(9), ReentrantLock())))
    count = max(4, 2 * Threads.nthreads())
    ref = make_reddiff()
    expected = sort([only(query(ref)) for _ in 1:count * 3])
    shared = make_reddiff()
    actual = q9_concurrent(_ -> [only(query(shared)) for _ in 1:3]; count)
    @test isequal(sort!(reduce(vcat, actual)), expected)

    # The same factor and parameter array support deterministic independent streams,
    # including the random score term used by its free energy.
    p = Polarity(; x = Observed(), y = Unobserved())
    function seeded_query(f, i)
        rng = Xoshiro(i)
        return [begin
            msg = query(f; rng)
            E, _ = LenticulumCore.energy(f, [0.4, only(msg)], p, [0.4, 0.0], ps, st; rng)
            (msg, E[:score])
        end for _ in 1:3]
    end
    expected = [seeded_query(ref, i) for i in 1:count]
    @test isequal(q9_concurrent(i -> seeded_query(shared, i); count), expected)
    @test ps.μ == reshape([-1.0, 0.5], 2, 1)
end

# The lock added for the configured stream is not part of a configuration's value: two equal
# configurations compare and hash equal, as they did before it (LP-111).
@testset "Q9 REDDiff equality ignores its lock" begin
    @test REDDiff() == REDDiff()
    @test isequal(REDDiff(λ = 0.5), REDDiff(λ = 0.5))
    @test hash(REDDiff(steps = 3)) == hash(REDDiff(steps = 3))
    r = Xoshiro(1)
    @test REDDiff(rng = r) == REDDiff(rng = r)
    @test REDDiff(rng = r) != REDDiff(rng = Xoshiro(1))   # a stream is compared by identity, as before
    @test REDDiff(λ = 0.5) != REDDiff(λ = 0.25)
    @test REDDiff(steps = 3) != REDDiff(steps = 4)
end
