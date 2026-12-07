@testset "LP-113 IS-H1" begin
    for T in (Float32, Float64)
        A(t) = [complex(zero(t), t) 1; 1 complex(zero(t), t)]
        b = Complex{T}[1, 0]
        parts(x) = vcat(real.(x), imag.(x))
        actual = ForwardDiff.derivative(t -> parts(first(linsolve(A(t), b, GMRES()))), zero(T))
        expected = ForwardDiff.derivative(t -> parts(A(t) \ b), zero(T))
        @test eltype(actual) === T
        @test all(isfinite, actual)
        @test actual ≈ expected
    end
end

@testset "LP-113 IS-H2" begin
    step(g, H, Δ) = ImplicitSolvers._tr_step(TrustRegion(), g, Symmetric(H), Δ)
    model(g, H, p) = dot(g, p) + dot(p, H * p) / 2
    g, H, Δ = Float32[1f30, 0], Float32[1 0; 0 1], 1f-10
    p = step(g, H, Δ)
    @test eltype(p) === Float32
    @test norm(p) ≈ Δ
    @test model(g, H, p) < 0

    @test step(Float32[], zeros(Float32, 0, 0), 1f0) == Float32[]
    @test step(zeros(2), [0.0 0; 0 2], 1.0) == zeros(2)
    @test model(zeros(2), [-1.0 0; 0 2], step(zeros(2), [-1.0 0; 0 2], 1.0)) ≈ -0.5
end

@testset "LP-113 IS-H3" begin
    for T in (Float32, Float64), S in (T, Complex{T})
        A = S[4 1; 1 3]
        if S <: Complex
            A[1, 2] += im
            A[2, 1] -= im
        end
        b = S[1, 1]
        x, report = linsolve(A, b, DenseSolve(spd = true))
        @test eltype(x) === S
        @test report.reason === :converged
        @test x ≈ A \ b
    end
    # A complex symmetric matrix that is not Hermitian is refused, as before the fix: a failed
    # factor (x = 0), not a solve of the Hermitian matrix read from its upper triangle.
    for T in (Float32, Float64)
        A = Complex{T}[2 im; im 2]
        x, report = linsolve(A, Complex{T}[1, 1], DenseSolve(spd = true))
        @test report.reason !== :converged
        @test all(iszero, x)
    end
end
