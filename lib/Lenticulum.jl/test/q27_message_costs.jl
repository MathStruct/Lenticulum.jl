# Q27: the per-message costs of the linear and switching constraint factors (constraint.md, "The input
# parts and the rank check per message"). The cheaper forms must decide and collect exactly as the old
# ones did.
#
# Oracles: `_column_deficient(A)` against the old test `_projected_rank(A, A) < size(A, 2)` on random
# coefficients (tall, square, wide, empty, exact rank deficiency, a singular value placed at the
# threshold), Float64, Float32 and ForwardDiff duals, on a first call, a memo hit and after a change in
# place; `_projected_rank` with `LiAt === Ta` against a copy; `_input_parts` against the comprehension
# it replaced, for every target (the target's entry `nothing`).
module Q27MessageCosts

using Lenticulum, LenticulumCore, LinearAlgebra, Random, Test
using ForwardDiff
using Lenticulum: _column_deficient, _projected_rank, _input_parts, _split_moments, _mf_split, _get

old_deficient(A) = _projected_rank(A, A) < size(A, 2)

function random_coefficient(rng, T, m, n)
    r = rand(rng, 0:min(m, n))
    A = r == min(m, n) ? randn(rng, m, n) : randn(rng, m, r) * randn(rng, r, n)
    if rand(rng) < 0.3 && min(m, n) > 0
        # a smallest singular value at the rank threshold, scaled by a factor near one
        F = svd(A)
        s = copy(F.S); s[1] = max(s[1], 1.0)
        s[end] = maximum(size(A)) * eps(T) * s[1] * (1 + 0.5 * randn(rng))
        A = F.U * Diagonal(s) * F.Vt
    end
    return Matrix{T}(A)
end

@testset "Q27: the rank check of a coefficient decides as before" begin
    rng = Xoshiro(27)
    for T in (Float64, Float32), _ in 1:400
        m, n = rand(rng, 0:4), rand(rng, 0:4)
        A = random_coefficient(rng, T, m, n)
        expected = old_deficient(A)
        @test _column_deficient(A) == expected
        @test _column_deficient(A) == expected                  # the memo's answer
        if !isempty(A)
            A[:, 1] .= 0                                        # a change in place: recomputed
            @test _column_deficient(A) == old_deficient(A) == true
        end
    end
    # duals take the old test (their threshold is at the promoted type's eps)
    for T in (Float64, Float32), _ in 1:100
        m, n = rand(rng, 1:4), rand(rng, 1:4)
        A = random_coefficient(rng, T, m, n)
        D = ForwardDiff.Dual{Nothing}.(A, randn(rng, T, m, n))
        @test _column_deficient(D) == old_deficient(D)
    end
end

@testset "Q27: one SVD when the projection is the coefficient itself" begin
    rng = Xoshiro(28)
    for T in (Float64, Float32), _ in 1:200
        X = random_coefficient(rng, T, rand(rng, 0:4), rand(rng, 0:4))
        @test _projected_rank(X, X) == _projected_rank(X, copy(X))
    end
end

@testset "Q27: the input parts as a tuple over the other channels" begin
    rng = Xoshiro(29)
    inputs = (a = LenticulumCore.DiracBelief(randn(rng, 2)), b = GaussianBelief(randn(rng, 2), Matrix(2.0I, 2, 2)),
              c = nothing)
    dims = (a = 2, b = 2, c = 2)
    for names in ((:a,), (:a, :b), (:a, :b, :c)), target in names, split in (_split_moments, _mf_split)
        old = [(n, split(_get(inputs, n), dims[n], Float64)) for n in names if n !== target]
        new = _input_parts(split, Val(names), target, inputs, dims, Float64)
        @test new isa Tuple && length(new) == length(names)
        @test isequal(new[findfirst(==(target), names)], (target, nothing))
        @test isequal([p for p in new if p[2] !== nothing], old)
    end
end

end
