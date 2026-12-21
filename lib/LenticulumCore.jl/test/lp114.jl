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

@testset "Q48(a) wrapped device symmetric operations" begin
    JLArrays.allowscalar(false)
    LC = LenticulumCore
    rng = MersenneTwister(4801)
    for T in (Float32, Float64, Int)
        M = T[4 0 2; 0 1 0; 2 0 5]
        for (A, ref) in ((Diagonal(JLArray(T[4, 5])), Diagonal(T[4, 5])),
                         (view(JLArray(M), 1:2:3, 1:2:3), M[1:2:3, 1:2:3]),
                         (Symmetric(view(JLArray(M), 1:2:3, 1:2:3)), Symmetric(M[1:2:3, 1:2:3])))
            b = T[1, 2]
            part = LC._symmetric_part(A)
            @test part isa JLArray{float(T)}
            @test Array(part) ≈ Matrix(ref)
            @test LC._nearly_symmetric(A)
            @test Array(LC._symmetric_cholesky(A).L) ≈ Matrix(cholesky(Symmetric(float.(ref))).L)
            @test Array(LC._symmetric_solve(A, JLArray(b))) ≈ ref \ b
            # L9: host right-hand side moves onto the device cleanly.
            @test Array(LC._symmetric_solve(A, b)) ≈ ref \ b
            @test Array(LC._symmetric_inv(A)) ≈ inv(Matrix(ref))
            @test LC._symmetric_logdet(A) ≈ logdet(ref)
            @test Array(LC._dense_inv(A)) ≈ inv(Matrix(ref))
        end
    end
    # Asymmetric view (a no-op copy would fail) and non-symmetric / nonfinite checks.
    Masym = Float64[4 0 2; 0 1 0; 2.5 0 5]
    V = view(JLArray(Masym), 1:2:3, 1:2:3)
    @test Array(LC._symmetric_part(V)) ≈ (Masym[1:2:3, 1:2:3] + Masym[1:2:3, 1:2:3]') / 2
    # 1D device vector adjoint/transpose and 1D strided view stay on the device.
    v1 = JLArray([1.0, 2.0, 3.0])
    for (x, want) in ((v1', [1.0 2.0 3.0]), (transpose(v1), [1.0 2.0 3.0]),
                      (view(v1, 1:2:3)', [1.0 3.0]), (transpose(view(v1, 1:2:3)), [1.0 3.0]))
        m = LC._matrix(x)
        @test LC._device_leaf(m) isa JLArray
        @test hcat(m, JLArray([9.0;;])) isa JLArray
        @test Array(hcat(m, JLArray([9.0;;]))) == hcat(want, [9.0;;])
    end
    @test !LC._nearly_symmetric(V)
    @test !LC._nearly_symmetric(Diagonal(JLArray([1.0, NaN])))
    @test !LC._nearly_symmetric(Diagonal(JLArray([1.0, Inf])))
    # M3: non-SPD / singular / Inf / NaN diagonals match host contracts without off-diagonal NaNs.
    @test_throws SingularException LC._dense_inv(Diagonal(JLArray([0.0, 2.0])))
    @test_throws SingularException LC._symmetric_solve(Diagonal(JLArray([0.0, 2.0])), JLArray([1.0, 1.0]))
    @test Array(LC._dense_inv(Diagonal(JLArray([-1.0, 2.0])))) == [-1.0 0.0; 0.0 0.5]
    inv_inf = Array(LC._dense_inv(Diagonal(JLArray([Inf, 1.0]))))
    @test inv_inf == [0.0 0.0; 0.0 1.0]
    inv_nan = Array(LC._dense_inv(Diagonal(JLArray([NaN, 1.0]))))
    @test isnan(inv_nan[1, 1]) && inv_nan[1, 2] == 0.0 && inv_nan[2, 1] == 0.0 && inv_nan[2, 2] == 1.0
    @test_throws ArgumentError LC._symmetric_logdet(Diagonal(JLArray([-1.0, 2.0])))
    @test_throws ArgumentError LC._symmetric_logdet(Diagonal(JLArray([0.0, 2.0])))
    # Random SPD oracle instances for Diagonal and strided views.
    for T in (Float32, Float64), _ in 1:4
        n = 3
        R = randn(rng, T, n, n)
        S = R' * R + T(n) * I
        big = zeros(T, 2n - 1, 2n - 1)
        big[1:2:end, 1:2:end] .= S
        d = exp.(randn(rng, T, n)) .+ one(T)
        b = randn(rng, T, n)
        for (A, ref) in ((Diagonal(JLArray(d)), Diagonal(d)),
                         (view(JLArray(big), 1:2:(2n - 1), 1:2:(2n - 1)), S))
            rtol = T === Float32 ? 1f-4 : 1e-11
            @test Array(LC._symmetric_part(A)) ≈ Matrix(ref) rtol = rtol
            @test LC._symmetric_logdet(A) ≈ logdet(ref) rtol = rtol
            @test Array(LC._symmetric_solve(A, JLArray(b))) ≈ ref \ b rtol = rtol
        end
    end
end

@testset "Q48(b) device flattening pullbacks" begin
    JLArrays.allowscalar(false)
    for T in (Float32, Float64)
        h, d = T[1, 2], JLArray(T[3, 4])
        flatten = LenticulumCore._flatten_active
        objective(p) = sum(abs2, flatten(p))
        @test only(Zygote.gradient(x -> objective(((), x, (;), ((), (;)), ())), d)) ≈ 2 .* d
        for tree in ((h=h, d=d), (d=d, h=h))
            grad = only(Zygote.gradient(objective, tree))
            @test grad.h isa Vector{T}
            @test grad.d isa JLArray{T}
            @test grad.h ≈ 2 .* h
            @test Array(grad.d) ≈ 2 .* Array(d)
        end
        transfer(x) = sum(abs2, LenticulumCore._on_device(d, x))
        @test only(Zygote.gradient(transfer, h)) ≈ 2 .* h
        # L2: Diagonal transfer under Zygote (both .diag and dense matrix reads).
        @test only(Zygote.gradient(v -> sum(abs2, LenticulumCore._on_device(d, Diagonal(v)).diag), h)) ≈ 2 .* h
        @test only(Zygote.gradient(v -> sum(abs2, LenticulumCore._matrix(LenticulumCore._on_device(d, Diagonal(v)))), h)) ≈ 2 .* h
        @test ForwardDiff.gradient(x -> objective(((), x, (;), d, ())), h) ≈ 2 .* h
        @test ForwardDiff.gradient(x -> objective(((), JLArray(x), (;), ((), (;)), ())), h) ≈ 2 .* h
    end
    # L1: host projection preserves Float32 eltype, Symmetric structure, and handles wrapped device cotangent.
    CRC = Zygote.ChainRulesCore
    d32 = JLArray(Float32[1, 2])
    _, back_f32 = CRC.rrule(LenticulumCore._on_device, d32, Float32[1, 2])
    g_f32 = back_f32(JLArray(Float64[3, 4]))[3]
    @test g_f32 isa Vector{Float32} && g_f32 == Float32[3, 4]
    _, back_mat = CRC.rrule(LenticulumCore._on_device, d32, Float32[1 2; 3 4])
    g_adj = back_mat(adjoint(JLArray(Float32[1 2; 3 4])))[3]
    @test g_adj isa Matrix{Float32} && g_adj == Float32[1 3; 2 4]
    _, back_sym = CRC.rrule(LenticulumCore._on_device, JLArray([1.0, 2.0]), Symmetric([1.0 2.0; 2.0 3.0]))
    g_sym = back_sym(JLArray([1.0 2.0; 4.0 3.0]))[3]
    @test g_sym isa Symmetric{Float64}
    _, back_diag = CRC.rrule(LenticulumCore._on_device, d32, Diagonal(Float32[2, 3]))
    g_diag = back_diag(JLArray(Float32[5 9; 8 7]))[3]
    @test g_diag.diag isa Vector{Float32} && g_diag.diag == Float32[5, 7]
end

@testset "Q48(d) wrapped storage discovery" begin
    for wrap in (x -> view(x, 1:2:3, 1:2:3), adjoint, transpose, Symmetric, Hermitian,
                 UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular,
                 x -> PermutedDimsArray(x, (2, 1)), x -> reshape(view(x, 1:2:3, 1:2:3), 4))
        h = [2.0 0 0; 0 3 0; 0 0 4]
        d = JLArray(h)
        @test LenticulumCore._device_leaf(wrap(d)) === d
        @test (@inferred LenticulumCore._device_leaf(wrap(h))) === nothing
    end
    h = [2.0, 3.0, 4.0]
    he = [1.0, 1.0]
    d, de = JLArray(h), JLArray(he)
    @test LenticulumCore._device_leaf(Diagonal(d)) === d
    @test (@inferred LenticulumCore._device_leaf(Diagonal(h))) === nothing
    @test LenticulumCore._device_leaf(Bidiagonal(d, de, :U)) === d
    @test (@inferred LenticulumCore._device_leaf(Bidiagonal(h, he, :U))) === nothing
    @test LenticulumCore._device_leaf(SymTridiagonal(d, de)) === d
    @test (@inferred LenticulumCore._device_leaf(SymTridiagonal(h, he))) === nothing
    @test LenticulumCore._device_leaf(Tridiagonal(de, d, de)) === de
    @test (@inferred LenticulumCore._device_leaf(Tridiagonal(he, h, he))) === nothing
    @test LenticulumCore._device_leaf(reinterpret(Float32, JLArray(Float32[1, 2]))) !== nothing
    @test (@inferred LenticulumCore._device_leaf(reinterpret(Float32, Float32[1, 2]))) === nothing
end

using Enzyme: Enzyme
using ADTypes: AutoEnzyme
using DifferentiationInterface: DifferentiationInterface as DI

function lp114_mixed_rev(v, s)
    p = LenticulumCore.stop_gradient((a = v, b = s))
    return sum(p.a .* v) + p.b * s
end

@testset "Q48(e) Enzyme stop_gradient" begin
    sg = LenticulumCore.stop_gradient
    for T in (Float32, Float64)
        x = T(3)
        f(x) = sg(x) * x
        for mode in (Enzyme.Reverse, Enzyme.set_runtime_activity(Enzyme.Reverse))
            @test Enzyme.autodiff(mode, sg, Enzyme.Active, Enzyme.Active(x))[1][1] == zero(T)
            @test Enzyme.autodiff(mode, f, Enzyme.Active, Enzyme.Active(x))[1][1] == x
        end
        for mode in (Enzyme.Forward, Enzyme.set_runtime_activity(Enzyme.Forward))
            @test Enzyme.autodiff(mode, f, Enzyme.Duplicated(x, one(T)))[1] == x
            @test Tuple(Enzyme.autodiff(mode, f, Enzyme.BatchDuplicated(x, (one(T), T(2))))[1]) == (x, 2x)
        end
        v = T[2, 3]
        detachment(v) = sg(v)
        loss(v) = sum(sg(v) .* v)
        @test DI.gradient(loss, AutoEnzyme(), v) == v
        fwd = AutoEnzyme(; mode = Enzyme.Forward)
        @test only(DI.pushforward(loss, fwd, v, (ones(T, 2),))) == sum(v)
        @test iszero(DI.jacobian(detachment, fwd, v))
        # A batched reverse call carries independent shadows and active cotangents.
        dx1, dx2 = zero(v), zero(v)
        batched(s, v) = sg(s) * s + sum(sg(v) .* v)
        derivatives = Enzyme.autodiff(Enzyme.Reverse, batched, Enzyme.Active,
            Enzyme.Active(x), Enzyme.BatchDuplicated(v, (dx1, dx2)))[1]
        @test Tuple(derivatives[1]) == (x, x)
        @test dx1 == dx2 == v
        # M1: end-to-end mixed mutable+active struct through stop_gradient (Reverse & Forward).
        dv_mix = zero(v)
        res_mix = Enzyme.autodiff(Enzyme.Reverse, lp114_mixed_rev, Enzyme.Active,
            Enzyme.Duplicated(v, dv_mix), Enzyme.Active(T(5)))[1]
        @test res_mix[2] == T(5)
        @test dv_mix == v
        @test Enzyme.autodiff(Enzyme.Forward, lp114_mixed_rev,
            Enzyme.Duplicated(v, ones(T, 2)), Enzyme.Duplicated(T(5), one(T)))[1] == sum(v) + T(5)
        # Test detachment of the canonical belief without differentiating LAPACK's
        # covariance inverse or solve. With identity precision, η equals the mean.
        gaussian(v::AbstractVector{S}) where {S} =
            sg(GaussianBelief(v, Matrix{S}(I, length(v), length(v)))).η
        dirac(v) = sg(DiracBelief(v)).value
        extended(v::AbstractVector{S}) where {S} = belief_mean(sg(ExtendedGaussian(
            Val(:normalised), v, Matrix{S}(I, length(v), length(v)), zeros(S, length(v), 0))))
        for detached_mean in (gaussian, dirac, extended)
            for (objective, expected) in ((v -> sum(detached_mean(v)), zero(v)),
                                          (v -> sum(detached_mean(v) .* v), v))
                dv = zero(v)
                Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse),
                    Enzyme.Const(objective), Enzyme.Active, Enzyme.Duplicated(v, dv))
                @test dv ≈ expected
                tangent = Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(objective),
                    Enzyme.Duplicated(v, ones(T, length(v))))[1]
                @test tangent ≈ sum(expected)
            end
        end
        for (loss, expected) in ((v -> sum(sg(v)), zero(v)),
                                 (v -> sum(sg(v) .* v), v),
                                 (v -> sum(sg((a=v,)).a), zero(v)),
                                 (v -> sum(sg((v,))[1] .* v), v),
                                 (v -> sum(sg(DiracBelief(v)).value), zero(v)))
            dv = zero(v)
            Enzyme.autodiff(Enzyme.Reverse, loss, Enzyme.Active, Enzyme.Duplicated(v, dv))
            @test dv == expected
            tangent = Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(loss),
                Enzyme.BatchDuplicated(v, (ones(T, length(v)), T[1, 0])))[1]
            @test Tuple(tangent) == (sum(expected), first(expected))
        end
    end
end
