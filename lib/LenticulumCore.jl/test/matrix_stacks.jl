# I33: the linear algebra on stacks of small matrices against LAPACK, matrix by matrix. On the host and on JLArrays (the
# generic broadcasts); `gpu/runtests.jl` runs the same on CuArrays, where cuSOLVER and cuBLAS do it.
module MatrixStackTests
using Test, LenticulumCore, LinearAlgebra, Random, JLArrays
const LC = LenticulumCore
const DeviceArray = isdefined(Main, :LENTICULUM_DEVICE_ARRAY) ? Main.LENTICULUM_DEVICE_ARRAY : JLArray

slices(S) = eachslice(Array(S); dims = 3)
spd(rng, T, d) = (M = randn(rng, T, d, d + 2); M * M' + T(0.1) * I)

@testset "stacks of matrices ($to, $T)" for to in (Array, DeviceArray), T in (Float32, Float64)
    rng, tol = Xoshiro(33), T === Float32 ? 2e-4 : 1e-10
    near(a, b) = isapprox(a, b; rtol = tol, atol = tol)
    for d in (1, 2, 3, 5, 9, 20), n in (1, 2, 7), m in (1, 4)
        H = stack([spd(rng, T, d) for _ in 1:n]); S = to(H)
        B, C, D = randn(rng, T, d, m, n), randn(rng, T, d, 3, n), randn(rng, T, m, d, n)
        L = LC._stack_cholesky(S)
        @test L isa to{T} && Array(S) == H                                          # the input is not changed
        @test all(near(tril(l), cholesky(Symmetric(h)).L) for (l, h) in zip(slices(L), slices(H)))
        X = LC._stack_solve(L, to(B))
        @test all(near(x, cholesky(Symmetric(h)).L \ b) for (x, h, b) in zip(slices(X), slices(H), slices(B)))
        @test all(near(p, b' * c) for (p, b, c) in zip(slices(LC._stack_tmul(to(B), to(C))), slices(B), slices(C)))
        @test all(near(p, e * b) for (p, e, b) in zip(slices(LC._stack_mul(to(D), to(B))), slices(D), slices(B)))
        @test LC._stack_nearly_symmetric(S)
        # one bad matrix anywhere in the stack is noticed
        k, i, j = rand(rng, 1:n), rand(rng, 1:d), rand(rng, 1:d)
        for bad in (T(NaN), T(Inf))
            M = copy(H); M[i, j, k] = M[j, i, k] = bad
            @test LC._stack_cholesky(to(M)) === nothing
            @test !LC._stack_nearly_symmetric(to(M))
            M = copy(H); M[i, j, k] = bad                                            # in one triangle only
            @test !LC._stack_nearly_symmetric(to(M)) && LC._stack_symmetrised(to(M)) === nothing
        end
        d > 1 && (M = copy(H); M[1, d, k] *= 1 + 100eps(T); @test Array(LC._stack_symmetrised(to(M))) ≈ (M .+ permutedims(M, (2, 1, 3))) ./ 2)
        M = copy(H); M[:, :, k] .-= (eigmax(Symmetric(H[:, :, k])) / 2 + 1) * Matrix{T}(I, d, d)
        @test isposdef(Symmetric(M[:, :, k])) || LC._stack_cholesky(to(M)) === nothing
        M = copy(H); M[i, :, k] .= 0; M[:, i, k] .= 0
        @test LC._stack_cholesky(to(M)) === nothing                                 # singular
        d > 1 && (M = copy(H); M[1, d, k] += 1; @test !LC._stack_nearly_symmetric(to(M)))
    end
    for sz in ((0, 0, 3), (2, 2, 0))
        E = to(zeros(T, sz))
        @test size(LC._stack_cholesky(E)) == sz && size(LC._stack_solve(E, to(zeros(T, sz[1], 2, sz[3])))) == (sz[1], 2, sz[3])
    end
    @testset "gathering" for sz in ((3,), (2, 4)), n in (1, 2, 50)
        xs = [to(randn(rng, T, sz...)) for _ in 1:n]
        G = LC._stack_gather(xs)
        @test G isa to{T} && size(G) == (sz..., n) && all(k -> Array(selectdim(G, length(sz) + 1, k)) == Array(xs[k]), 1:n)
        length(sz) == 1 && @test Array(LC._gather_vectors(xs)) == reduce(hcat, map(Array, xs))
    end
    big_ = fill(floatmax(T) / T(1.5), 1, 1, 2)                                     # S + Sᵀ would be infinite
    @test Array(LC._stack_symmetrised(to(big_))) == big_
    @test_throws DimensionMismatch LC._stack_cholesky(to(ones(T, 2, 1, 3)))        # cuSOLVER would read beyond it
    @test_throws DimensionMismatch LC._gather_vectors([to(zeros(T, 2)), to(zeros(T, 3))])
end
end
