using ADTypes
include("support/parameter_residual.jl")

@testset "LP-002 unloaded AD extension hint" begin
    @test Base.get_extension(LenticulumCore, :LenticulumCoreDifferentiationInterfaceExt) === nothing
    err = try
        energy_jacobian(ParameterResidual(), [1.0], nothing, [2.0],
            (block=(A=ones(1,1),), b=[0.0], c=(0.0,)), (calls=0,);
            wrt=:ps, ad=AutoForwardDiff())
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("using DifferentiationInterface", sprint(showerror, err))
end
using DifferentiationInterface, ForwardDiff, Zygote, Enzyme
using Random: Xoshiro
@testset "LP-002 parameter trees and scalar gradients" begin
    f = ParameterResidual()
    ps = (block = (A = [0.3 0.2; 0.1 -0.4], empty = (;)), b = [0.2, -0.1], c = (0.4,))
    x, y, st = [1.2, -0.7], [0.4, 0.9], (calls = 0,)
    Id = Matrix{Float64}(I, 2, 2)
    J = -hcat(kron(x', Id), Id, ones(2))
    r = y - ps.block.A * x - ps.b .- ps.c[1]
    for ad in (nothing, AutoForwardDiff(), AutoZygote(), AutoEnzyme())
        # Jacobians use reverse-mode Enzyme: DI's default AutoEnzyme() Jacobian runs forward
        # mode, which returns NaN in about 5% of calls on `u .- A*x` with constant A, x
        # (Enzyme 0.13.216; examples/lp002_enzyme_endpoint_limit.jl). Gradients keep AutoEnzyme().
        jad = ad isa AutoEnzyme ? AutoEnzyme(; mode = Enzyme.Reverse) : ad
        got = energy_jacobian(f, x, nothing, y, ps, st; wrt = :ps, ad = jad)
        @test got ≈ J atol = 2e-9
        @test gauss_newton_metric(f, x, nothing, y, ps, st; wrt = :ps, ad = jad) ≈ J'J atol = 1e-8
        g = energy_gradient(f, x, nothing, y, ps, st; ad)
        @test g.block.A ≈ -r * x' atol = 2e-9
        @test g.b ≈ -r atol = 2e-9
        @test g.c[1] ≈ -sum(r) atol = 2e-9
        @test g.block.empty === (;)
        @test LenticulumCore._flatten(free_energy_gradient(f, x, y, ps, st; ad)) ≈ J'r atol = 2e-9
        @test energy_jacobian(f, x, nothing, y, ps, st; wrt = :x, ad = jad) ≈ -ps.block.A atol = 2e-9
        @test energy_jacobian(f, x, nothing, y, ps, st; wrt = :y, ad = jad) ≈ Id atol = 2e-9
        @test parameter_gradient(_ -> 1.0, (;); ad) === (;)
    end
    @test st.calls == 0
    @test_throws ArgumentError energy_jacobian(f, x, nothing, y, ps, st; wrt = :bad)
    @test_throws ArgumentError energy_gradient(f, x, nothing, y, ps, st; ad = :unknown)
end

@testset "LP-002 empty subtrees do not widen Float32 parameters" begin
    ps = (empty=(;), block=(w=Float32[1,2],))
    @test eltype(LenticulumCore._flatten(ps)) === Float32
    for ad in (AutoForwardDiff(), AutoZygote(), AutoEnzyme())
        g = parameter_gradient(p -> sum(abs2, p.block.w), ps; ad)
        @test eltype(g.block.w) === Float32
        @test g.block.w ≈ Float32[2,4]
        @test g.empty === (;)
    end
end

@testset "LP-002 graded scalarisation and inactive parameters" begin
    σ = GradedScalarisation((a=IdentityScalarisation(), b=IdentityScalarisation()))
    for ad in (nothing, AutoForwardDiff(), AutoZygote(), AutoEnzyme())
        ps = (w=0.7, v=[0.2, -0.3])
        g = parameter_gradient(ps; ad) do p
            scalarise(σ, GradedEnergy((a=p.w^2, b=4sum(p.v))))
        end
        @test g.w ≈ 2ps.w atol=1e-8
        @test g.v ≈ [4,4] atol=1e-8
        zero_grad = parameter_gradient(_ -> 0.0, ps; ad)
        @test zero_grad.w == 0
        @test iszero(zero_grad.v)
        empty = parameter_gradient(_ -> scalarise(GradedScalarisation((;)), GradedEnergy((;))), ps; ad)
        @test empty.w == 0
        @test iszero(empty.v)
    end
end

@testset "P33 active flatten: empty branches are neutral" begin
    for T in (Float32, Float64)
        for tree in ((a=(;), b=T[1,2]), (a=T[1], b=(), c=T[2]),
                     (a=T[1,2], b=(;)), (a=(b=(c=(),),), d=(e=T[1,2], f=(;))))
            @test LenticulumCore._flatten_active(tree) isa Vector{T}
            @test LenticulumCore._flatten_active(tree) == T[1,2]
            @test LenticulumCore._flatten(tree) == T[1,2]
            @test ForwardDiff.gradient(v -> sum(abs2, LenticulumCore._flatten_active((a=(), b=v))), T[1,2]) == T[2,4]
            @test only(Zygote.gradient(v -> sum(abs2, LenticulumCore._flatten_active((a=(), b=v))), T[1,2])) == T[2,4]
        end
    end
    @test LenticulumCore._flatten_active((a=(), b=(c=(;),))) == Float64[]
    @test LenticulumCore._flatten_active((a=(), b=(c=(;),))) isa Vector{Float64}
end

@testset "Q57 the reverse rule of the active flatten, on random trees" begin
    weights(n) = randn(Xoshiro(n), n)
    # The same loss leaf by leaf, without flattening.
    leaves(x) = x isa Union{Tuple,NamedTuple} ? reduce(vcat, map(leaves, values(x)); init = Any[]) : Any[x]
    for T in (Float32, Float64)
        A, v, s, W = randn(Xoshiro(1), T, 2, 3), randn(Xoshiro(2), T, 4), randn(Xoshiro(3), T), randn(Xoshiro(4), T, 3, 3)
        tree(A, v, s, W) = (a = A, b = (), c = (v, (d = s, e = zeros(T, 0))), f = view(W, 2:3, 1:2), g = W', h = Diagonal(v))
        n = length(LenticulumCore._flatten_active(tree(A, v, s, W))); w = T.(weights(n))
        flat(args...) = sum(w .* LenticulumCore._flatten_active(tree(args...)) .^ 3)
        function direct(A, v, s, W)
            t = tree(A, v, s, W); parts = (vec(A), v, [s], vec(W[2:3, 1:2]), vec(permutedims(W)), vec(Matrix(Diagonal(v))))
            return sum(w .* vcat(parts...) .^ 3)
        end
        g, r = Zygote.gradient(flat, A, v, s, W), Zygote.gradient(direct, A, v, s, W)
        @test all(isapprox(a, b; rtol = 20eps(T)) for (a, b) in zip(g, r))
        @test eltype(g[1]) === T && eltype(g[2]) === T && g[3] isa T && eltype(g[4]) === T
        # Mixed precision: each leaf keeps its own.
        gm = only(Zygote.gradient(p -> sum(abs2, LenticulumCore._flatten_active(p)), (a = v, b = Float64.(v), c = 1)))
        @test eltype(gm.a) === T && eltype(gm.b) === Float64 && gm.a == 2v
        # Forward over reverse: the second derivative of Σ wᵢ θᵢ³ is diagonal.
        first_order(v) = Zygote.gradient(p -> sum(abs2, LenticulumCore._flatten_active(p) .^ 2) , (a = v, b = (;)))[1].a
        @test ForwardDiff.jacobian(first_order, v) ≈ Diagonal(12 .* v .^ 2)
    end
    wide = NamedTuple(Symbol(:k, i) => [Float64(i), 1.0] for i in 1:40)       # wider than `_WIDE`
    @test only(Zygote.gradient(p -> sum(abs2, LenticulumCore._flatten_active(p)), wide)) == map(x -> 2x, wide)
end

@testset "the reverse rule refuses a cotangent of the wrong length (LP-124, 21)" begin
    x = (a = [1.0, 2.0], b = (c = 3.0,)); y, back = Zygote.pullback(LenticulumCore._flatten_active, x)
    @test y == [1, 2, 3] && only(back([1.0, 2, 3])) == (a = [1.0, 2.0], b = (c = 3.0,))
    for n in (2, 4)
        @test_throws DimensionMismatch back(ones(n))
    end
    # a tree that begins with a view or a Diagonal takes the generic adjoints, with the same gradients
    for a in (view([1.0, 2.0, 5.0], 1:2), Diagonal([1.0, 2.0]))
        g = only(Zygote.gradient(t -> sum(abs2, LenticulumCore._flatten_active(t)), (; a, b = 3.0)))
        @test g.a == 2a && g.b == 6
    end
end
