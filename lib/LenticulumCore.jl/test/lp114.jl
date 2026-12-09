# LP-114: the Gemini Neon review's medium and low findings in LenticulumCore
# (LC-M1, LC-M2, LC-M5, LC-L1 to LC-L4), each reproduced from the probing pass of 2026-12-06
# (`Lenticulum.jl-Review-2026-12-06/q35/A/core.jl`).

using ForwardDiff: ForwardDiff
using JLArrays: JLArrays, JLArray
using Random: MersenneTwister
using Zygote: Zygote   # loads ChainRulesCore, so the LC-L3 erased-cotangent rrule is defined

# A member factor whose AD compatibility check throws (LC-L4 composed gradient).
struct LP114RefusesAD <: AbstractLenticulumFactor end
function LenticulumCore._check_factor_ad(ad, ::LP114RefusesAD, st)
    st === (;) || throw(ArgumentError("LP-114: expected the member's own state, got $st"))
    return throw(ArgumentError("LP-114 composed AD check refused"))
end
# A member factor with no AD restrictions (LC-L4 composed gradient, the passing case).
struct LP114PlainFactor <: AbstractLenticulumFactor end

@testset "LP-114 LC-M1 rank-changing tangent under a large spectrum" begin
    # diag(s, t) at t = 0 changes rank to first order; no derivative exists there.
    f(t, s) = LenticulumCore.support_entropy(ExtendedGaussian(Float32[0, 0], [s 0f0; 0f0 t]))
    @test_throws ArgumentError ForwardDiff.derivative(t -> f(t, 5000f0), 0f0)
    g(t, s) = LenticulumCore.support_entropy(ExtendedGaussian(Float64[0, 0], [s 0.0; 0.0 t]))
    @test_throws ArgumentError ForwardDiff.derivative(t -> g(t, 5000.0), 0.0)
    # A constant-rank tangent at the same scale is accepted, in both float types.
    @test ForwardDiff.derivative(s -> f(zero(Float32), s), 5000f0) ≈ 1 / (2 * 5000f0)
    @test ForwardDiff.derivative(s -> g(zero(Float64), s), 5000.0) ≈ 1 / 10000
end

@testset "LP-114 LC-M2 SquaredNorm metric validation" begin
    # -I is rejected in every supported element type.
    for M in (ComplexF64[-1 0; 0 -1], Rational{Int}[-1 0; 0 -1],
              Float32[-1 0; 0 -1], Float64[-1 0; 0 -1])
        @test_throws ArgumentError SquaredNorm(M)
    end
    # A complex metric must be Hermitian and PSD; a Hermitian PSD one is accepted unchanged.
    @test_throws ArgumentError SquaredNorm(ComplexF64[1 2; 3 1])
    hermitian = ComplexF64[1 im; -im 1]
    @test SquaredNorm(hermitian).M === hermitian
    # A Float32 Gram matrix is PSD within its own element type's precision.
    for seed in (11, 114, 150, 2026)
        rng = MersenneTwister(seed)
        for _ in 1:25
            v = randn(rng, Float32, 3)
            M = v * v'
            @test SquaredNorm(M).M === M
        end
    end
    # An unsupported element type is refused rather than passed.
    @test_throws ArgumentError SquaredNorm(["a" "b"; "c" "d"])
    # Device metrics of duals are validated on their primal values, without scalar indexing.
    JLArrays.allowscalar(false)
    D = ForwardDiff.Dual{:metric}
    psd = JLArray([D(2.0, 1.0) D(0.0, 0.0); D(0.0, 0.0) D(1.0, 0.0)])
    singular = JLArray([D(1.0, 1.0) D(1.0, 1.0); D(1.0, 1.0) D(1.0, 1.0)])
    indefinite = JLArray([D(1.0, 1.0) D(2.0, 0.0); D(2.0, 0.0) D(1.0, 1.0)])
    @test SquaredNorm(psd).M === psd
    @test SquaredNorm(singular).M === singular
    @test_throws ArgumentError SquaredNorm(indefinite)
end

@testset "LP-114 LC-M5 device dense inverse is general" begin
    JLArrays.allowscalar(false)
    A = [2.0 0.0; 10.0 2.0]                       # nonsymmetric: Cholesky would drop a triangle
    @test Array(LenticulumCore._dense_inv(JLArray(A))) ≈ inv(A)
    S = [4.0 1.0; 1.0 3.0]                        # the SPD helper keeps its contract
    @test Array(LenticulumCore._symmetric_inv(JLArray(S))) ≈ inv(S)
    @test LenticulumCore._dense_inv(A) ≈ inv(A)   # the host path is unchanged
end

@testset "LP-114 LC-L1 straight-through with a scalar input" begin
    # Scalar input, vector output: the surrogate derivative is 2 + 3.
    d = ForwardDiff.derivative(t -> sum(LenticulumCore.straight_through(x -> [x^2, x^3],
                                                                       x -> [2x, 3x], t)), 2.0)
    @test d == 5.0
    # Scalar input, scalar output, and array input, array output, unchanged.
    @test ForwardDiff.derivative(t -> LenticulumCore.straight_through(x -> x^2, x -> 2x, t), 2.0) == 2.0
    @test ForwardDiff.derivative(t -> sum(LenticulumCore.straight_through(x -> x .^ 2,
                                                                          x -> 2 .* x, [t, t])), 2.0) == 4.0
end

@testset "LP-114 LC-L2 mixed-device trees flatten onto the device" begin
    JLArrays.allowscalar(false)
    ps1 = (host = [1.0], device = JLArray([2.0]))
    ps2 = (device = JLArray([2.0]), host = [1.0])
    for f in (LenticulumCore._flatten, LenticulumCore._flatten_active)
        x1 = f(ps1)
        @test x1 isa JLArrays.JLArray            # the first device leaf's device, host leaves copied
        @test Array(x1) == [1.0, 2.0]            # leaf order preserved
        x2 = f(ps2)
        @test x2 isa JLArrays.JLArray
        @test Array(x2) == [2.0, 1.0]
    end
    # An all-host tree still gives a host Vector.
    @test LenticulumCore._flatten((a = [1.0], b = [2.0])) isa Vector
    @test LenticulumCore._flatten_active((a = [1.0], b = [2.0])) isa Vector
    # A lone device leaf keeps working.
    @test LenticulumCore._flatten((a = JLArray([1.0]),)) isa JLArrays.JLArray
    @test LenticulumCore._flatten_active((a = JLArray([1.0]),)) isa JLArrays.JLArray
end

@testset "LP-114 LC-L3 erased cotangent unwraps by the primal" begin
    ext = Base.get_extension(LenticulumCore, :LenticulumCoreChainRulesCoreExt)
    crc = ext.ChainRulesCore
    θ = [1.0, 2.0]
    # A primal tree that is itself a one-field NamedTuple named `tree` (ambiguous with the box),
    # and an ordinary tree.
    for like in ((tree = [1.0, 2.0],), (a = [1.0], b = [2.0]))
        offs = LenticulumCore.offset_tree(like)
        y, back = crc.rrule(LenticulumCore._unflatten_erased, θ,
                            LenticulumCore._Erased(offs), LenticulumCore._Erased(like))
        @test y isa LenticulumCore._Erased && y.tree == like
        cot = haskey(like, :tree) && length(like) == 1 ? (tree = [1.0, 1.0],) : (a = [1.0], b = [1.0])
        @test back((tree = cot,))[2] == [1.0, 1.0]   # the boxed cotangent
        @test back(cot)[2] == [1.0, 1.0]             # the raw tree cotangent
    end
end

@testset "LP-114 LC-L4 scalar central-difference Jacobian" begin
    J = LenticulumCore._jacobian(nothing, t -> [t^2], 2.0)
    @test size(J) == (1, 1)
    @test J ≈ reshape([4.0], 1, 1) atol = 1e-5
    g = LenticulumCore._gradient(nothing, t -> t^2, 2.0)
    @test size(g) == (1,)
    @test g ≈ [4.0] atol = 1e-5
end

@testset "LP-114 LC-L4 composed gradient checks its members" begin
    st = (first = (;), second = (;))
    f = ComposedFactor(LP114RefusesAD(), LP114RefusesAD())
    err = ArgumentError("LP-114 composed AD check refused")
    @test_throws err free_energy_gradient(f, TrivialBelief(), nothing, (;), st)
    # An empty parameter tree of a composed factor returns without evaluating any game,
    # and its members' checks pass silently.
    g = ComposedFactor(LP114PlainFactor(), LP114PlainFactor())
    @test free_energy_gradient(g, TrivialBelief(), nothing, (;), st) == (;)
end

@testset "LP-114 LC-L4 polarity value validation" begin
    @test_throws ArgumentError Polarity((x = 1.0, y = "no"), (x = 1.0, y = 2.0))
    @test_throws ArgumentError Polarity((x = Observed(),), (x = "one",))
    @test_throws ArgumentError Polarity(x = 1.0)          # the one-argument form validates too
    # Existing constructions keep working.
    p = Polarity(; x = Observed(), y = Unobserved(), h = Latent())
    @test p == Polarity((x = Observed(), y = Unobserved(), h = Latent()))
    @test channel_precision(p, :x) == Inf
    @test channel_precision(p, :y) == 1.0
    @test Polarity((x = Observed(),), (x = 1,)) == Polarity((x = Observed(),), (x = 1.0,))
end

# Review of Q40 (Gemini), findings 2, 4 and 5 (5 not reproduced: the test passed before; kept as coverage).
@testset "LP-114 LC-L2 a scalar leaf in a device tree" begin
    JLArrays.allowscalar(false)
    x = LenticulumCore._flatten_active((s = 1.0, d = JLArray([2.0])))
    @test x isa JLArrays.JLArray
    @test Array(x) == [1.0, 2.0]
end

@testset "LP-114 LC-L3 a thunked boxed cotangent" begin
    crc = Base.get_extension(LenticulumCore, :LenticulumCoreChainRulesCoreExt).ChainRulesCore
    like = (tree = [1.0, 2.0],)
    _, back = crc.rrule(LenticulumCore._unflatten_erased, [1.0, 2.0],
                        LenticulumCore._Erased(LenticulumCore.offset_tree(like)), LenticulumCore._Erased(like))
    @test back((tree = crc.Thunk(() -> (tree = [1.0, 1.0],)),))[2] == [1.0, 1.0]
end

@testset "LP-114 LC-M2 a wrapped device metric of duals" begin
    JLArrays.allowscalar(false)
    D = ForwardDiff.Dual{:metric}
    psd = Symmetric(JLArray([D(2.0, 1.0) D(0.0, 0.0); D(0.0, 0.0) D(1.0, 0.0)]))
    @test SquaredNorm(psd).M === psd
    @test_throws ArgumentError SquaredNorm(Symmetric(JLArray([D(1.0, 1.0) D(2.0, 0.0); D(2.0, 0.0) D(1.0, 1.0)])))
end
