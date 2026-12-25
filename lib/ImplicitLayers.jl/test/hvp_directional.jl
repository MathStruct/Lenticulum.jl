# L19: the second-order adjoints differentiate along the direction and in the selected coordinates only. The oracle
# is the formula they replace: the full Hessian of λ'R over (z, u) for the state z and u = (observed, parameters).
struct L19Cell <: LuxCore.AbstractLuxLayer
    n::Int
    m::Int
end
LuxCore.initialparameters(rng::AbstractRNG, c::L19Cell) =
    (W = 0.3 .* randn(rng, c.n, c.n) ./ sqrt(c.n), U = [randn(rng) + 2 * (i == j) for i in 1:c.n, j in 1:c.m], inner = (b = randn(rng, c.n) ./ 4, a = randn(rng, c.n) ./ 10))
LuxCore.initialstates(::AbstractRNG, ::L19Cell) = NamedTuple()
(::L19Cell)((z, x), ps, st) = (tanh.(ps.W * z .+ ps.U * x .+ ps.inner.b) .+ ps.inner.a .* z .^ 2 ./ 4, st)

function full_hessian_hvp(loss, R, z, u, v)
    n = length(z); w = [z; u]; S(w) = R(w[1:n], w[n+1:end])
    D = ForwardDiff.jacobian(S, w); J, B = D[:, 1:n], D[:, n+1:end]
    t = -(J \ (B * v)); λ = J' \ ForwardDiff.gradient(loss, z)
    c = ForwardDiff.hessian(w -> dot(λ, S(w)), w) * [t; v]
    return -B' * (J' \ (ForwardDiff.hessian(loss, z) * t - c[1:n])) - c[n+1:end]
end

@testset "L19 directional second-order adjoint" begin
    loss(z) = sum(sin, z) + prod(z) + sum(abs2, z) / 3
    for seed in 1:12
        # few sizes, as ForwardDiff compiles for each chunk length
        rng = Xoshiro(seed); n, k_in = ((2, 3), (3, 2), (1, 1))[mod1(seed, 3)]; T = seed == 4 ? Float32 : Float64; tol = T == Float32 ? 1.0f-3 : 1e-8
        solver = BroydenSolver(tol = T == Float32 ? 1e-6 : 1e-13, maxiters = 500)
        # forward: input dimension m; reverse needs a square residual
        for (reverse, m) in ((false, k_in), (true, n))
            cell = L19Cell(n, m); f = DEQFactor(cell, (x = m, z = n); solver)
            ps, st = LuxCore.setup(rng, cell); θ, offs = LC._flatten(ps), LC.offset_tree(ps); ps = LC._unflatten(T.(θ), offs, ps); θ = T.(θ)
            known = T.(randn(rng, reverse ? n : m) ./ 4); guess = known; residual_at(z, x, θ) = z - first(cell((z, x), LC._unflatten(θ, offs, ps), st))
            if reverse
                # observe the state of a known input, and start there
                guess = T.(randn(rng, n) ./ 4); known = T.(first(solve_state(f, guess, ps, st))); root = first(solve_input(f, known, ps, st; x₀ = guess))
                R = (x, u) -> residual_at(u[1:n], x, u[n+1:end])
            else
                root = first(solve_state(f, known, ps, st)); R = (z, u) -> residual_at(z, u[1:m], u[m+1:end])
            end
            u = [known; θ]; k = length(known)
            for (wrt, inds) in ((reverse ? :z : :x, 1:k), (:ps, k+1:length(u)), (:joint, 1:length(u)))
                d = T.(randn(rng, length(inds))); v = zero(u); v[inds] = d
                hv = reverse ? solve_input_hvp(loss, f, known, ps, st, d; wrt, x₀ = guess, ad = AutoForwardDiff()) :
                    deq_hvp(loss, f, known, ps, st, d; wrt, ad = AutoForwardDiff())
                @test eltype(hv) == T
                @test isapprox(hv, full_hessian_hvp(loss, R, root, u, v)[inds]; rtol = tol, atol = tol)
            end
        end
    end
    # the parameters are not differentiated for an input direction: the bytes stay near those of one pass over them
    rng = Xoshiro(3); cell = L19Cell(24, 24); f = DEQFactor(cell, (x = 24, z = 24); solver = BroydenSolver(tol = 1e-12, maxiters = 500))
    ps, st = LuxCore.setup(rng, cell); x, d = randn(rng, 24) ./ 4, randn(rng, 24)
    run() = deq_hvp(loss, f, x, ps, st, d; wrt = :x, ad = AutoForwardDiff())
    run(); @test @allocated(run()) < 100 * 2^20          # the full Hessian took gigabytes
end
