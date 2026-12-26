# Q11d: the dense IFT system factorises once and reuses the factorisation for every solve
# (`vault/Design/Solver Caches.md`, Q11d). Each solve equals a fresh `adjoint_solve` bitwise.
using Base.Threads: @spawn
using ImplicitLayers: ImplicitSolvers

# z = tanh(W z + U x + b)
struct TanhTestCell{M,V} <: LuxCore.AbstractLuxLayer
    W::M
    U::M
    b::V
end
LuxCore.initialparameters(::AbstractRNG, c::TanhTestCell) = (W = c.W, U = c.U, b = c.b)
LuxCore.initialstates(::AbstractRNG, ::TanhTestCell) = NamedTuple()
(c::TanhTestCell)(inp, ps, st) = (tanh.(ps.W * inp[1] .+ ps.U * inp[2] .+ ps.b), st)

@testset "Q11d DenseIFTSystem: one factorisation, bitwise as fresh solves" begin
    rng = Xoshiro(11)
    n = 40
    J = Matrix{Float64}(I, n, n) .+ randn(rng, n, n) ./ (2sqrt(n))
    fresh(A, b) = first(ImplicitSolvers.adjoint_solve(A, b, ImplicitSolvers.DenseSolve()))
    for transposed in (false, true)
        s = ImplicitLayers._dense_ift_system(J, transposed)
        A = transposed ? J' : J
        bs = [randn(rng, n) for _ in 1:5]
        xs = [ImplicitLayers._ift_solve(s, b) for b in bs]
        @test all(x == fresh(A, b) for (x, b) in zip(xs, bs))
        # each solve returns its own vector: a later solve does not overwrite an earlier one
        @test xs[1] == fresh(A, bs[1]) && xs[1] !== xs[2]
        @test norm(A * xs[3] - bs[3]) <= 1e-12 * norm(bs[3])
        # a warm solve does not factorise again: it allocates far less than the matrix
        ImplicitLayers._ift_solve(s, bs[1])
        @test (@allocated ImplicitLayers._ift_solve(s, bs[2])) < sizeof(J) ÷ 4
    end
    s = ImplicitLayers._dense_ift_system(J, false)
    b = randn(rng, n)
    # another element type gets its own cache, and the result is the fresh one
    b32 = Float32.(b)
    @test ImplicitLayers._ift_solve(s, b32) == fresh(J, b32)
    @test ImplicitLayers._ift_solve(s, b) == fresh(J, b)
    c = complex.(b, reverse(b))
    @test ImplicitLayers._ift_solve(s, c) == fresh(J, c)
    # an empty system
    e = ImplicitLayers._dense_ift_system(zeros(0, 0), false)
    @test ImplicitLayers._ift_solve(e, Float64[]) == Float64[]
    # a singular system throws on every solve, not only the first
    sing = ImplicitLayers._dense_ift_system([1.0 2.0; 2.0 4.0], true)
    @test_throws SingularException ImplicitLayers._ift_solve(sing, [1.0, 0.0])
    @test_throws SingularException ImplicitLayers._ift_solve(sing, [0.0, 1.0])
    # a nonfinite system throws an ArgumentError (as the uncached solve)
    bad = ImplicitLayers._dense_ift_system([1.0 NaN; 0.0 1.0], false)
    @test_throws ArgumentError ImplicitLayers._ift_solve(bad, [1.0, 1.0])
    @test_throws ArgumentError ImplicitLayers._ift_solve(bad, [1.0, 1.0])
    # several tasks on one saved system: each gets its own right answer
    bs = [randn(Xoshiro(k), n) for k in 1:32]
    tasks = [@spawn ImplicitLayers._ift_solve(s, b) for b in bs]
    @test all(fetch(t) == fresh(J, b) for (t, b) in zip(tasks, bs))
end

@testset "Q11d: AD through a DEQ with the shared dense system" begin
    # A nonlinear cell, so the Jacobians are not the linear oracle's; compared with the
    # closed form (I - D W)⁻¹ D U, D = diag(1 - z²), and between backends.
    n = 6
    rng = Xoshiro(4)
    W = randn(rng, n, n) .* (0.4 / sqrt(n))
    U = randn(rng, n, n) ./ sqrt(n)
    bias = randn(rng, n) ./ 4
    cell = TanhTestCell(W, U, bias)
    f = DEQFactor(cell, (x = n, z = n); solver = BroydenSolver(tol = 1e-13, maxiters = 500))
    ps, st = LuxCore.setup(Xoshiro(1), f)
    x = randn(Xoshiro(2), n)
    z = first(solve_state(f, x, ps, st))
    D = Diagonal(1 .- z .^ 2)
    exact = (I - D * W) \ (D * U)
    solved(x, f, ps, st, ad) = first(solve_state(f, x, ps, st; ad))
    for ad in (AutoForwardDiff(), AutoZygote())
        Jx = DI.jacobian(solved, ad, x, map(DI.Constant, (f, ps, st, ad))...)
        @test Jx ≈ exact atol = 1e-10
    end
    # deq_hvp against ForwardDiff over ForwardDiff of the closed-form gradient
    direction = randn(Xoshiro(3), n)
    loss(z) = sum(abs2, z) / 2
    grad(x) = (zz = first(solve_state(f, x, ps, st; ad = AutoForwardDiff()));
               DD = Diagonal(1 .- zz .^ 2); ((I - DD * W) \ (DD * U))' * zz)
    hv = deq_hvp(loss, f, x, ps, st, direction; wrt = :x, ad = AutoForwardDiff())
    @test hv ≈ ForwardDiff.jacobian(grad, x) * direction atol = 1e-8
end

@testset "Q57 the state Jacobian by a backend of its own" begin
    rng = Xoshiro(3)
    for n in (2, 5), T in (Float32, Float64)
        cell = TanhTestCell(T.(randn(rng, n, n) .* (0.5 / sqrt(n))), randn(rng, T, n, n), randn(rng, T, n))
        x, c = randn(rng, T, n), randn(rng, T, n)
        solver = BroydenSolver(tol = T === Float32 ? 1f-6 : 1e-12, maxiters = 500)
        gradients = map((DenseIFT(), DenseIFT(state_ad = AutoForwardDiff()))) do ift
            f = DEQFactor(cell, (x = n, z = n); solver, ift); ps, st = LuxCore.setup(Xoshiro(1), f)
            Zygote.gradient((x, ps) -> sum(c .* first(solve_state(f, x, ps, st; ad = AutoZygote()))), x, ps)
        end
        # Closed form: z = tanh(a), dz = (I - D W)⁻¹ D (U dx + db + dW z + dU x), D = diag(1 - z²).
        f = DEQFactor(cell, (x = n, z = n); solver); ps, st = LuxCore.setup(Xoshiro(1), f); z = first(solve_state(f, x, ps, st))
        D = Diagonal(1 .- z .^ 2); λ = D * ((I - D * cell.W)' \ c)
        for (gx, gp) in gradients
            @test gx ≈ cell.U' * λ rtol = 2000eps(T)
            @test gp.b ≈ λ rtol = 2000eps(T)
            @test gp.W ≈ λ * z' rtol = 2000eps(T)
            @test gp.U ≈ λ * x' rtol = 2000eps(T)
        end
    end
end
