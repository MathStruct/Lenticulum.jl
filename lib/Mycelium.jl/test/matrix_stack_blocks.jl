# I33: Gaussian blocks with a precision for each replica on a device (one stacked array) do what the same blocks do on the
# host (a vector of matrices, replica by replica). On JLArrays; `gpu/runtests.jl` runs the same on CuArrays.
module MatrixStackBlockTests
using Test, Mycelium, LenticulumCore, LinearAlgebra, Random, JLArrays
using Mycelium.Adapt: adapt
using Mycelium: GaussianBlock, PointBlock, TrivialBlock, MatrixStack, belief_block, combine_blocks, block_distance, block_relative_residual, replica, nreplicas
const DeviceArray = isdefined(Main, :LENTICULUM_DEVICE_ARRAY) ? Main.LENTICULUM_DEVICE_ARRAY : JLArray
to(x) = adapt(DeviceArray, x)
back(b::GaussianBlock) = (Array(b.η), b.Λ isa AbstractMatrix ? fill(Array(b.Λ), nreplicas(b)) : [Array(b.Λ[i]) for i in 1:nreplicas(b)], collect(b.improper))
same(a, b; tol = 0) = all(((x, y),) -> all(isapprox.(x, y; atol = tol, rtol = tol)), zip(back(a), back(b)))

spd(rng, T, d) = (M = randn(rng, T, d, d); M * M' + I)
# flat: some replicas say nothing in some directions (improper), one may say nothing at all
function block(rng, T, d, n; shared = false, flat = false)
    Λ(i) = !flat || iseven(i) ? spd(rng, T, d) : i == 1 ? zeros(T, d, d) : (v = randn(rng, T, d); v * v')
    Λs = shared ? spd(rng, T, d) : [Λ(i) for i in 1:n]
    η = randn(rng, T, d, n)
    flat && (η[:, 1] .= 0)
    return GaussianBlock(η, Λs, [flat && isodd(i) && (d > 1 || i == 1) for i in 1:n])
end

@testset "stacked precisions ($T)" for T in (Float32, Float64)
    rng = Xoshiro(333)
    for d in (1, 2, 4), n in (1, 2, 7), flat in (false, true), other in (:own, :shared, :flat)
        a = block(rng, T, d, n; flat); b = block(rng, T, d, n; shared = other === :shared, flat = other === :flat)
        A, B = to(a), to(b)
        @test A.Λ isa MatrixStack && length(A.Λ) == n && same(a, A)
        @test adapt(Array, A).Λ isa Vector && same(a, adapt(Array, A))
        @test all(i -> Array(replica(A, i).Λ) == a.Λ[i] && replica(A, i).improper == replica(a, i).improper, 1:n)
        @test belief_block([replica(A, i) for i in 1:n]).Λ isa Union{MatrixStack,DeviceArray}      # gathered again (n = 1: shared)
        for (x, y, X, Y) in ((a, b, A, B), (b, a, B, A))
            C, c = combine_blocks(X, Y), combine_blocks(x, y)
            @test C.Λ isa MatrixStack && same(c, C; tol = 4eps(T))
            @test block_distance(X, Y) ≈ block_distance(x, y) rtol = 8eps(T)
            @test block_relative_residual(X, Y, 1e-3, 1e-2) ≈ block_relative_residual(x, y, 1e-3, 1e-2) rtol = 1e-4
        end
        @test block_distance(A, to(a)) == 0 && block_relative_residual(A, to(a), 0.0, 1e-3) == 0
        @test Mycelium._uninformative(A) === Mycelium._uninformative(a)
        # an entry that is not a number, in any replica
        k = rand(rng, 1:n); bad = GaussianBlock(copy(a.η), deepcopy(a.Λ), a.improper); bad.Λ[k][1, 1] = NaN
        @test isequal(block_distance(to(bad), B), block_distance(bad, b)) || (isnan(block_distance(to(bad), B)) && isnan(block_distance(bad, b)))
    end
    Z = GaussianBlock(zeros(T, 2, 3), [zeros(T, 2, 2) for _ in 1:3], trues(3))
    @test Mycelium._uninformative(to(Z)) === true
    # matrices of different sizes or a host array among them stay a vector
    @test Mycelium._stacked([to(zeros(T, 2, 2)), to(zeros(T, 3, 3))]) isa Vector
    @test Mycelium._stacked([zeros(T, 2, 2), zeros(T, 2, 2)]) isa Vector
end

@testset "a plate without replicas" begin
    b = Mycelium.Adapt.adapt(Array, GaussianBlock(zeros(2, 0), Matrix{Float64}[], Bool[]))
    @test size(b.η) == (2, 0) && isempty(b.Λ)
end
end
