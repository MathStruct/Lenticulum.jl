# LP-114 (Q44): the AdversarialFactors findings of the Gemini Neon review (ADV-*). One
# testset per finding; every reference is a closed form, the evidence's analytic value, or
# an independent arithmetic — never the code's own output. Probes: scratch/q44-evidence/adv.jl.
using Random: Xoshiro
using JLArrays: JLArrays, JLArray
using Zygote: Zygote

# The evidence's concrete vector layer x -> ps.a * x (vector-only, as the probe's layer),
# and two small fixtures.
struct LP114VectorLayer <: LuxCore.AbstractLuxLayer end
(::LP114VectorLayer)(x::AbstractVector, ps, st) = (ps.a .* x, st)

struct LP114CountingLayer <: LuxCore.AbstractLuxLayer end
(::LP114CountingLayer)(x::AbstractVector, ps, st) = (ps.a .* x, (k = st.k + 1,))

struct LP114NaNLayer <: LuxCore.AbstractLuxLayer end
(::LP114NaNLayer)(x::AbstractVector, ps, st) = (fill(NaN, length(x)), st)

@testset "LP-114 (Q44): the AdversarialFactors findings" begin

@testset "ADV-M1 a stored RNG is serialised, and the lock is not part of the value" begin
    draw(f) = only.(first(Mycelium.factor_message(f, :z, nothing, NamedTuple(),
        TrivialBelief(), NamedTuple(), NamedTuple())).samples)
    # The serial reference: 128 batches of 256 draws from the same seeded stream.
    serial = NoiseSource(:z, 1; nsamples = 256, rng = Xoshiro(42))
    ref = reduce(vcat, (draw(serial) for _ in 1:128))
    shared = NoiseSource(:z, 1; nsamples = 256, rng = Xoshiro(42))
    tasks = map(1:4) do _
        Threads.@spawn reduce(vcat, [draw(shared) for _ in 1:32])  # 4 tasks × 32 batches
    end
    got = reduce(vcat, fetch.(tasks))
    @test length(got) == length(ref) == 32768
    @test length(unique(got)) == length(unique(ref))  # no duplicated draws under contention
    @test sort(got) == sort(ref)                      # every serial draw happened exactly once
    # Equal configurations compare and hash equal: the lock is not part of the value.
    rng = Xoshiro(7)
    a = NoiseSource(:z, 1; nsamples = 4, rng = rng)
    b = NoiseSource(:z, 1; nsamples = 4, rng = rng)
    @test a == b && isequal(a, b)
    @test hash(a) == hash(b)
    @test a != NoiseSource(:w, 1; nsamples = 4, rng = rng)
    @test a != NoiseSource(:z, 2; nsamples = 4, rng = rng)
    @test a != NoiseSource(:z, 1; nsamples = 5, rng = rng)
end

@testset "ADV-M2 a NoiseSource message checks its target before drawing" begin
    # A dist that fails loudly: reaching it for a wrong target would raise the wrong error.
    f = NoiseSource(:z, 1; nsamples = 2, dist = (rng, d, n) -> error("must not draw"))
    @test_throws ArgumentError Mycelium.factor_message(f, :w, nothing, NamedTuple(),
        TrivialBelief(), NamedTuple(), NamedTuple())
    ok = NoiseSource(:z, 1; nsamples = 2, rng = Xoshiro(0))
    b, _ = Mycelium.factor_message(ok, :z, nothing, NamedTuple(), TrivialBelief(),
        NamedTuple(), NamedTuple())
    @test b isa SampleBelief && length(b.samples) == 2
end

@testset "ADV-M3 the built-in sampler's entropy law is the documented default" begin
    nt = NamedTuple()
    f = NoiseSource(:z, 2; nsamples = 4)
    @test first(LenticulumCore.entropy(f, TrivialBelief(), nothing, nt, nt)) ≈ 1 + log(2π)
    @test first(LenticulumCore.free_energy(f, TrivialBelief(), nothing, nt, nt)) ≈ -(1 + log(2π))
    custom = NoiseSource(:z, 2; nsamples = 4, dist = Random.randn)
    @test_throws ArgumentError LenticulumCore.entropy(custom, TrivialBelief(), nothing, nt, nt)
    @test_throws ArgumentError LenticulumCore.free_energy(custom, TrivialBelief(), nothing, nt, nt)
end

@testset "ADV-M4 particle routes normalise, infer and differentiate" begin
    e = NamedTuple()
    g = GeneratorFactor(LP114VectorLayer(), (z = 1, x = 1))
    r = RatioFactor(LP114VectorLayer(), 1)
    # Scalar samples through a vector-only layer: each sample becomes a one-coordinate vector,
    # as the Dirac route already does. With a = 2: [2] and [4], logits [2, 4].
    scalars = SampleBelief([1.0, 2.0])
    @test first(LenticulumCore.pushforward(g, scalars, (a = 2.0,), e)).samples == [[2.0], [4.0]]
    logits, _ = AdversarialFactors._particle_logits(r, scalars, (a = 2.0,), e)
    @test logits == [2.0, 4.0]
    w, _ = reweight(r, scalars, (a = 2.0,), e)
    @test w.weights ≈ [exp(-2.0), 1.0] ./ (1 + exp(-2.0))
    # Inference: the particle pushforward keeps a concrete particle type.
    b = SampleBelief([[1.0], [2.0]])
    @inferred LenticulumCore.pushforward(g, b, (a = 2.0,), e)
    @test Core.Compiler.return_type(LenticulumCore.pushforward,
        Tuple{typeof(g), typeof(b), @NamedTuple{a::Float64}, typeof(e)}) ===
        Tuple{SampleBelief{Vector{Vector{Float64}}, Nothing}, @NamedTuple{}}
    # Zygote: d/da of sum(a*[1] + a*[2]) = 3, with no mutated buffer on the path.
    @test only(Zygote.gradient(
        a -> sum(sum, first(LenticulumCore.pushforward(g, b, (; a), e)).samples), 2.0)) ≈ 3
    # The Lux state still threads through the particles, in order.
    counting = GeneratorFactor(LP114CountingLayer(), (z = 1, x = 1))
    _, st = LenticulumCore.pushforward(counting, SampleBelief([[1.0], [2.0], [3.0]]),
        (a = 1.0,), (k = 0,))
    @test st == (k = 3,)
end

@testset "ADV-M5 source entropy keeps the precision's type, near-symmetry and device" begin
    η = zeros(Float32, 2)
    P = Matrix{Float32}(I, 2, 2)
    h = AdversarialFactors._source_gaussian_entropy(GaussianBelief(η, P), 2)
    @test h isa Float32
    @test h ≈ 1 + log(2π)                       # the standard-normal entropy, dimension 2
    # A one-ulp asymmetry is the core's nearly-symmetric precision case: accepted.
    h2 = AdversarialFactors._source_gaussian_entropy(
        GaussianBelief(η, Float32[1 eps(Float32); 0 1]), 2)
    @test h2 isa Float32
    @test h2 ≈ 1 + log(2π)
    # A clearly asymmetric matrix is still refused.
    @test_throws ArgumentError AdversarialFactors._source_gaussian_entropy(
        GaussianBelief(η, Float32[1 1; 0 1]), 2)
    # The same identity precision on a device array, without scalar indexing.
    JLArrays.allowscalar(false)
    hd = AdversarialFactors._source_gaussian_entropy(
        GaussianBelief(JLArray(η), JLArray(P)), 2)
    @test hd isa Float32
    @test hd ≈ 1 + log(2π)
end

@testset "ADV-M6 a one-element device logit is read without scalar indexing" begin
    JLArrays.allowscalar(false)
    r = RatioFactor(LP114VectorLayer(), 1)
    ℓ, _ = logratio(r, JLArray(Float32[2]), (a = 1f0,), NamedTuple())
    @test ℓ === 2f0
end

@testset "ADV-L1-randn entropy estimates draw in the source's arithmetic" begin
    seen = DataType[]
    law = (z, ps, st) -> (push!(seen, eltype(z)); zero(eltype(z)))
    f = GeneratorFactor(InvertibleGenerator(LP114VectorLayer(), law), (z = 2, x = 2))
    η = zeros(Float32, 2)
    P = Matrix{Float32}(I, 2, 2)
    est, _ = estimate_pushforward_entropy(f, GaussianBelief(η, P), NamedTuple(), NamedTuple();
        nsamples = 2, rng = Xoshiro(1))
    @test seen == [Float32, Float32]             # the callback receives Float32 samples
    @test est isa EntropyEstimate
    @test est.value ≈ 1 + log(2π)                # zero Jacobian law: the source entropy alone
    @test est.standard_error == 0
end

@testset "ADV-L1-logweights NaN and +Inf are invalid log weights, not underflow" begin
    for bad in ([0.0, NaN], [0.0, Inf], [NaN, NaN], [Inf, Inf])
        err = try AdversarialFactors._normalise_logweights(bad); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("invalid", err.msg)
        @test !occursin('\\', err.msg) && !occursin('\n', err.msg)   # one line, no stray backslash
    end
    # All -Inf keeps its meaning: disjoint support, not invalid input.
    err = try AdversarialFactors._normalise_logweights([-Inf, -Inf]); nothing catch e; e end
    @test err isa ArgumentError
    @test occursin("underflow", err.msg)
    # Finite and -Inf together remain supported: zero posterior mass.
    @test AdversarialFactors._normalise_logweights([0.0, -Inf]) == [1.0, 0.0]
    # The public path reports it too (a net emitting a NaN logit).
    @test_throws ArgumentError reweight(RatioFactor(LP114NaNLayer(), 1),
        SampleBelief([[0.0], [1.0]]), NamedTuple(), NamedTuple())
end

@testset "ADV-L1-ess-fallback the degenerate ESS zero has the weights' type" begin
    w = Float32[1, 2]
    b = SampleBelief([[1f0], [2f0]], w)
    fill!(w, 0)                                  # a caller-owned vector mutated afterwards
    ess = effective_sample_size(b)
    @test ess == 0
    @test ess isa Float32
end

@testset "ADV-L1-point-y a RatioFactor is unary: y must be absent" begin
    r = RatioFactor(LP114VectorLayer(), 1)
    ps, st = (a = 1.0,), NamedTuple()
    π = DiracBelief([2.0])
    @test first(free_energy(r, π, nothing, ps, st)) == -2.0
    @test first(free_energy(r, π, TrivialBelief(), ps, st)) == -2.0
    @test_throws ArgumentError free_energy(r, π, DiracBelief([1.0]), ps, st)
    @test_throws ArgumentError free_energy(r, π, SampleBelief([[1.0]]), ps, st)
    err = try free_energy(r, π, DiracBelief([1.0]), ps, st); nothing catch e; e end
    @test !occursin('\\', err.msg) && !occursin('\n', err.msg)       # one line, no stray backslash
    @test first(LenticulumCore.entropy(r, π, nothing, ps, st)) == 0.0
    @test_throws ArgumentError LenticulumCore.entropy(r, π, DiracBelief([1.0]), ps, st)
end

@testset "ADV-L1-unused-fields GeneratorFactor's nsamples and rng are deprecated no-ops" begin
    net = LP114VectorLayer()
    @test_nowarn GeneratorFactor(net, (z = 1, x = 1))
    @test_deprecated GeneratorFactor(net, (z = 1, x = 1); nsamples = 8)
    @test_deprecated GeneratorFactor(net, (z = 1, x = 1); rng = Xoshiro(3))
    f = GeneratorFactor(net, (z = 1, x = 1); nsamples = 8, rng = Xoshiro(3))
    @test propertynames(f) == (:dims, :net, :input)      # the unused fields are gone
    out, _ = LenticulumCore.pushforward(f, SampleBelief([[1.0], [2.0], [3.0]]),
        (a = 2.0,), NamedTuple())
    @test out.samples == [[2.0], [4.0], [6.0]]           # the particle count is the belief's
    @test_throws ArgumentError GeneratorFactor(net, (z = 1, x = 1); nsamples = 0)
end

end

@testset "Q48(a) wrapped device source entropy" begin
    JLArrays.allowscalar(false)
    entropy = AdversarialFactors._source_gaussian_entropy
    for T in (Float32, Float64)
        μ = T[0, 0]
        ps = (A=T[2 0; 0 3], b=μ)
        f = GeneratorFactor(AffineGenerator(ps.A, ps.b), (z=2, x=2))
        M = T[4 0 2; 0 1 0; 2 0 5]
        d = T[4, 5]
        @test entropy(Gaussian(JLArray(μ), Diagonal(JLArray(d))), 2) ≈
              entropy(Gaussian(μ, Diagonal(d)), 2)
        for (A, ref) in ((Diagonal(JLArray(d)), Diagonal(d)),
                         (view(JLArray(M), 1:2:3, 1:2:3), M[1:2:3, 1:2:3]))
            device = GaussianBelief(JLArray(μ), A)
            host = GaussianBelief(μ, ref)
            @test entropy(device, 2) ≈ entropy(host, 2)
            @test first(pushforward_entropy(f, device, ps, (;))) ≈
                  first(pushforward_entropy(f, host, ps, (;)))
        end
    end
end
