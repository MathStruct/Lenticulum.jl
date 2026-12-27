# The findings of the reviews of 2026-12-26 on orbits and on evidence (LP-124). Every testset fails on the code before.
struct FunctionEnergy{T,F} <: LuxCore.AbstractLuxLayer
    α::T
    f::F
end
LuxCore.initialparameters(::AbstractRNG, ::FunctionEnergy) = NamedTuple()
LuxCore.initialstates(::AbstractRNG, ::FunctionEnergy) = NamedTuple()
(l::FunctionEnergy)((x, _), ps, st) = (l.f(vec(x) ./ l.α), st)

@testset "LP-124, $T" for T in (Float64, Float32)
    VD = VariationalDiffusion
    O, U = Observed(), Unobserved()
    s, t = VPSDE(βmin = T(0.1), βmax = T(20)), T(0.05)
    a, b = alpha(s, t), sigma(s, t)
    predictor(f) = NoisePredictor(EnergyNetwork(FunctionEnergy(a, f)), s; ad = AutoForwardDiff())
    nodes(n) = FieldNodes(T[t], zeros(T, n, 1), T[1])
    relation(f, n) = ImplicitDiffusion(predictor(f), nodes(n); λ = (a / b)^2)
    states(m) = LuxCore.initialstates(Xoshiro(0), m.predictor)
    turn(n, i, j) = (A = zeros(T, n, n); A[i, j] = -1; A[j, i] = 1; A)
    gaussian(m, w) = GaussianBelief(T[w * m], T[w;;])
    variance(b, i = 1) = (w = mixture_weights(b); m = [belief_mean(c)[i] for c in b.components]; v = [belief_cov(c)[i, i] for c in b.components];
                          μ = sum(w .* m); sum(w .* (v .+ (m .- μ) .^ 2)))

    @testset "strong evidence near the centre of a circle" begin
        ring(k) = z -> T(k) * (sum(abs2, z) - 1)^2
        function posterior(k, w, m)
            f = DiffusionFactor((x = 1, y = 1), predictor(ring(k)); prox = ImplicitProx(nodes(2); message = :mixture, evidence = :belief, λ = (a / b)^2,
                                                                                          generators = [turn(2, 1, 2)]))
            ps, st = LuxCore.setup(Xoshiro(0), f)
            return first(LenticulumCore.invert(first(LenticulumCore.assemble(f, Polarity((x = O, y = U)), ps, st)), gaussian(0, w), (x = gaussian(m, w),), ps, st))
        end
        grid = -2:0.01:2
        function exact(k, w, m)
            q = [exp(-k * (x^2 + y^2 - 1)^2 - w / 2 * ((x - m)^2 + y^2) + 10) for x in grid, y in grid]
            return sum(q .* (grid') .^ 2) / sum(q)
        end
        refused = 0
        for w in (0.1, 1, 3, 10, 20, 30, 40, 60, 100, 300, 1000), m in (0.01, 0.1, 0.3, 0.6, 1.0, 1.3)
            v = try
                variance(posterior(10, w, m))
            catch e
                e isa ArgumentError && occursin(r"nor a single Gaussian|no stable answer found", e.msg) || rethrow()
                # in Float32 the solver cannot reduce the residual of precise evidence to its tolerance
                occursin("no stable answer found", e.msg) && @test T === Float32 && w >= 300
                refused += 1
                continue
            end
            @test v ≈ exact(10, w, m) rtol = 0.25
        end
        @test 0 < refused < 14
        # a stiff circle moves little under evidence of the same relative strength
        @test variance(posterior(1000, 200, 0.01)) ≈ exact(1000, 200, 0.01) rtol = 0.1
        # just above the strength that holds the answer at the centre, the answer there is flat and no Gaussian
        for w in (42, 45), m in (0.0002, 0.0005)
            @test_throws "nor a single Gaussian" posterior(10, w, m)
        end
        @test variance(posterior(10, 100, 0.01)) ≈ exact(10, 100, 0.01) rtol = 0.06
    end

    @testset "two circles, one held by its evidence" begin
        rings(z) = 10 * (z[1]^2 + z[2]^2 - 1)^2 + 10 * (z[3]^2 + z[4]^2 - 1)^2
        f = DiffusionFactor((x = 2, y = 2), predictor(rings); prox = ImplicitProx(nodes(4); message = :mixture, evidence = :belief, λ = (a / b)^2,
                                                                                generators = [turn(4, 1, 2), turn(4, 3, 4)]))
        ps, st = LuxCore.setup(Xoshiro(0), f)
        inverter = first(LenticulumCore.assemble(f, Polarity((x = U, y = O)), ps, st))
        belief(m, w) = GaussianBelief(T.(w .* m), T.(w * I(2)))
        # also with evidence outside the circle, which holds one point
        post, = LenticulumCore.invert(inverter, belief([1.2, 0], 100), (y = belief([1, 0], 0),), ps, st)
        both, = LenticulumCore.invert(inverter, belief([1.2, 0], 100), (y = belief([1, 0], 1),), ps, st)
        @test variance(post, 2) ≈ variance(both, 2) rtol = 1e-3
        @test variance(post, 2) ≈ 0.0091 rtol = 0.1
        for w in (0, 1)
            post, = LenticulumCore.invert(inverter, belief([0.01, 0], 100), (y = belief([1, 0], w),), ps, st)
            @test variance(post, 1) ≈ 0.01599 rtol = 0.06
            @test variance(post, 2) ≈ 0.01599 rtol = 0.06
        end
        @test length.(VD._independent_groups([turn(5, 1, 2), turn(5, 3, 4), turn(5, 2, 5)])) |> sort == [1, 2]
    end
    @testset "several orbits, and rotations that share coordinates" begin
        # the posterior over all coordinates but the last, which stands apart, for the evidence N(m, 1/w)
        function posterior(E, generators, m, w)
            n = length(m)
            grow(A) = (B = zeros(T, n + 1, n + 1); B[1:n, 1:n] .= A; B)
            f = DiffusionFactor((x = n, y = 1), predictor(z -> E(z) + z[n+1]^2 / 2); prox = ImplicitProx(nodes(n + 1); message = :mixture, evidence = :belief, λ = (a / b)^2, generators = grow.(generators)))
            ps, st = LuxCore.setup(Xoshiro(0), f)
            return first(LenticulumCore.invert(first(LenticulumCore.assemble(f, Polarity((x = U, y = O)), ps, st)), GaussianBelief(T.(w .* m), T.(Matrix(Diagonal(w)))), (y = gaussian(0, 1),), ps, st))
        end
        two(r, k = 10) = z -> T(k) * (z[1]^2 + z[2]^2 - T(r)^2)^2 + 10 * (z[3]^2 + z[4]^2 - 1)^2
        circles = [turn(4, 1, 2), turn(4, 3, 4)]
        # a large circle beside a small one that its evidence holds at a point
        held = posterior(two(10, 0.1), circles, [10, 0, 0.01, 0], [0.1, 0.1, 100, 100])
        @test variance(held, 4) ≈ 0.01599 rtol = 0.06
        # two circles with a small pull each
        soft(z) = (z[1]^2 + z[2]^2 - 1)^2 + (z[3]^2 + z[4]^2 - 1)^2
        @test variance(posterior(soft, circles, [0.01, 0, 0.01, 0], [3.2, 3.2, 3.2, 3.2]), 2) ≈
              variance(posterior(soft, circles, [0.01, 0, 1, 0], [3.2, 3.2, 0, 0]), 2) rtol = 1e-2
        # two circles of different radius with one generator: the heavy one counts
        nested(z) = (q = sum(abs2, z[1:2]); min(10 * (q - 1)^2, 10 * (q - 100)^2))
        @test variance(posterior(nested, [turn(2, 1, 2)], [0.01, 0], [100, 100]), 2) ≈ 0.01599 rtol = 0.06
        # the generator that the evidence keeps has another scale, or the basis is not orthogonal
        for c in (T === Float32 ? 0.003 : 1e-7, 1), first_ in (circles[1], circles[1] + circles[2])
            held = posterior(two(1), [first_, T(c) .* circles[2]], [0.01, 0, 0, 0], [100, 100, 0, 0])
            @test variance(held, 2) ≈ 0.01599 rtol = 0.06
        end
        # a sphere whose evidence leaves one rotation: the answer is a circle around the first axis
        L = [T[0 0 0; 0 0 -1; 0 1 0], T[0 0 1; 0 0 0; -1 0 0], T[0 -1 0; 1 0 0; 0 0 0]]
        sphere(z) = 50 * (z[1]^2 + z[2]^2 + z[3]^2 - 1)^2
        held = posterior(sphere, L, [0.01, 0, 0], [1000, 150, 150])
        @test variance(held, 1) ≈ 1 / 850 rtol = 0.1
        @test variance(held, 2) ≈ 0.13 rtol = 0.1
        # one minimum and no orbit: the evidence keeps its own answer, not a Gaussian at the minimum
        well(z) = (z[1]^2 + z[2]^2) / 2 + 100 * (z[1]^2 + z[2]^2)^2
        @test variance(posterior(well, [turn(2, 1, 2)], [1, 0], [1, 1]), 2) < 0.2
    end
    @testset "a direction whose curvature vanishes" begin
        quartic(c) = z -> 10 * (z[1]^2 + z[2]^2 - 1)^2 + z[3]^4 + T(c) * z[3]^2 / 2
        ask(solve, c, start; kw...) = (m = relation(quartic(c), 3); first(solve(m, T[1, 0, start], zeros(T, 3), NamedTuple(), states(m); generators = (turn(3, 1, 2),), nstarts = 0, kw...)))
        for start in (0.0005, 0.01, 0.1)
            @test_throws r"that no generator gives|curvature of an answer vanishes" ask(implicit_mixture, 0, start)
            @test_throws r"that no generator gives|curvature of an answer vanishes" ask(implicit_roots, 0, start; linsolve = KrylovSolve())
        end
        # also where the circle itself is nearly flat, so that the curvature is not small beside it
        soft = relation(z -> T(1e-5) * (z[1]^2 + z[2]^2 - 1)^2 + z[3]^4, 3)
        for (solve, linsolve) in ((implicit_mixture, DenseSolve()), (implicit_roots, KrylovSolve()))
            T === Float64 && @test_throws ArgumentError solve(soft, T[1, 0, 0.0005], zeros(T, 3), NamedTuple(), states(soft); generators = (turn(3, 1, 2),), nstarts = 0, linsolve)
        end
        # a curvature that is only small has a weight
        for c in (1.0, 0.05)
            @test variance(ask(implicit_mixture, c, 0.0), 3) ≈ 1 / c rtol = 1e-2
            @test length(ask(implicit_roots, c, 0.0; linsolve = KrylovSolve())) == 1
        end
    end

    @testset "the scale of a generator does not matter" begin
        circles(z) = 5 * ((z[1]^2 + z[2]^2 - 1)^2 + 100 * (z[3]^2 + z[4]^2 - T(0.01))^2 + 4 * (z[5] - 1)^2)
        m = relation(circles, 5)
        ask(c) = first(implicit_mixture(m, T[1, 0, 0.1, 0, 1], zeros(T, 5), NamedTuple(), states(m); generators = (turn(5, 1, 2), T(c) .* turn(5, 3, 4)), nstarts = 0))
        for c in (T === Float32 ? (0.003, 0.01, 100) : (1e-7, 0.01, 100))
            @test length(ask(c).components) == length(ask(1).components)
        end
        # the average over the rotations about the first axis
        L = [T[0 0 0; 0 0 -1; 0 1 0], T[0 0 1; 0 0 0; -1 0 0], T[0 -1 0; 1 0 0; 0 0 0]]
        for c in (1, 1e-2, 1e-4)
            @test diag(VD._average_over_kept([T(c) .* L[1], L[2], L[3]], T[1, 0, 0], T[1 0 0; 0 2 0; 0 0 5], VD._orbit_tol(T[1, 0, 0]))) ≈ [1, 3.5, 3.5]
        end
    end

    @testset "a small circle beside a large one" begin
        m = relation(z -> 1000 * (z[1]^2 + z[2]^2 - T(1e-4))^2 + 10 * (z[3]^2 + z[4]^2 - 4)^2, 4)
        roots, = implicit_roots(m, T[0.01, 0, 2, 0], zeros(T, 4), NamedTuple(), states(m); generators = (turn(4, 1, 2), turn(4, 3, 4)), nstarts = 0)
        @test length(roots) == 1
        # matrix-free, where the curvature across the circle is above the lift of its tangent
        ring = relation(z -> 10 * (sum(abs2, z) - 1)^2, 2)
        p = randn(Xoshiro(1), T, 2)
        for angle in (0, 1e-6, 1e-3)
            q = reverse(p) .* T[-1, 1] ./ norm(p)
            start = T(cos(angle)) .* q .+ T(sin(angle)) .* p ./ norm(p)
            @test length(first(implicit_roots(ring, start, zeros(T, 2), NamedTuple(), states(ring); generators = (turn(2, 1, 2),), nstarts = 0, linsolve = KrylovSolve()))) == 1
        end
    end
    @testset "covariance of coordinates that vanish at the answer" begin
        # rotations with the frequencies 1 and 6; the second pair is 0 at the answer
        A = turn(4, 1, 2) .+ 6 .* turn(4, 3, 4)
        z = T[1, 0, 0, 0]
        orbit = VD._orbit_of(z, trues(4), [A], VD._orbit_tol(z))
        comps, = VD._orbit_components(Matrix{T}(Diagonal([1, 0, 1, 4])), orbit, z, 1:4)
        mean_cov = sum(belief_cov(c) .+ belief_mean(c) * belief_mean(c)' for c in comps) ./ length(comps)
        @test mean_cov[3, 3] ≈ 0.625 rtol = 1e-4
        @test mean_cov[4, 4] ≈ 0.625 rtol = 1e-4
    end

    @testset "a mixture message keeps weights below the type's range" begin
        # x and y with correlation 0.8, x at ±c with equal weights, y with evidence at -0.8c
        P = T.(inv([1 0.8; 0.8 1]))
        f = DiffusionFactor((x = 1, y = 1), predictor(z -> dot(z, P * z) / 2); prox = ImplicitProx(nodes(2); message = :mixture, evidence = :belief, λ = (a / b)^2, spread = 1.0))
        ps, st = LuxCore.setup(Xoshiro(0), f)
        for c in (5, 10, 25)
            x = MixtureBelief([DiracBelief(T[-c]), DiracBelief(T[c])])
            msg, = Mycelium.factor_message(f, :y, Polarity((x = O, y = U)), (; x), gaussian(-0.8c, 1 / 0.36), ps, st)
            @test mixture_weights(msg) ≈ [0.5, 0.5] atol = 1e-2
            @test eltype(msg.logw) == T
        end
        @test_throws "not finite" VD._weighted([Gaussian(zeros(T, 1), ones(T, 1, 1))], T[-Inf])
    end

    @testset "evidence is not ignored when no polarity is given" begin
        P = T.(inv([1 0.8; 0.8 1]))
        factor(message, evidence) = DiffusionFactor((x = 1, y = 1), predictor(z -> dot(z, P * z) / 2); prox = ImplicitProx(nodes(2); message, evidence, λ = (a / b)^2))
        x = MixtureBelief([gaussian(0, 1), gaussian(2, 1)])
        ask(f, p) = (q = LuxCore.setup(Xoshiro(0), f); first(Mycelium.factor_message(f, :y, p, (; x), gaussian(0, 1), q...)))
        @test_throws ArgumentError ask(factor(:gaussian, :belief), nothing)
        @test_throws ArgumentError ask(factor(:gaussian, :polarity), nothing)
        with, without = ask(factor(:mixture, :belief), Polarity((x = O, y = U))), ask(factor(:mixture, :belief), nothing)
        @test belief_mean.(with.components) ≈ belief_mean.(without.components)
        q = LuxCore.setup(Xoshiro(0), factor(:mixture, :belief))
        @test_throws "no single point" Mycelium.local_free_energy(factor(:mixture, :belief), (x = x, y = DiracBelief(T[0])), q...)
        # flat in one direction only
        g = DiffusionFactor((x = 2, y = 1), predictor(z -> sum(abs2, z) / 2 + (z[1] + z[2] - z[3])^2 / 2); prox = ImplicitProx(nodes(3); message = :gaussian, evidence = :belief, λ = (a / b)^2))
        q = LuxCore.setup(Xoshiro(0), g)
        half = GaussianBelief(T[4, 0], T[4 0; 0 0])
        messages = [first(Mycelium.factor_message(g, :y, p, (x = half,), gaussian(0, 1), q...)) for p in (nothing, Polarity((x = O, y = U)))]
        @test messages[1].η ≈ messages[2].η && !iszero(messages[1].η)
    end

    @testset "a precision too large for the type is refused" begin
        f = DiffusionFactor((x = 1, y = 1), predictor(z -> sum(abs2, z) / 2); prox = ImplicitProx(nodes(2); λ = (a / b)^2))
        for w in (1e19, 1e25, 1e40)
            p = Polarity((x = O, y = U), (x = Inf, y = w))
            ask() = VD._polarity_problem(f, p, (x = DiracBelief(T[1]),), DiracBelief(T[0]))
            T === Float32 && w > 1e19 ? (@test_throws "too large" ask()) : (@test isfinite(ask()[2][2]))
        end
    end
end

@testset "LP-124: an invariant coordinate beside a body" begin
    VD = VariationalDiffusion
    E = [[1 0 0; 0 -1 0; 0 0 0] ./ √2, [1 0 0; 0 1 0; 0 0 -2] ./ √6, [0 1 0; 1 0 0; 0 0 0] ./ √2, [0 0 1; 0 0 0; 1 0 0] ./ √2, [0 0 0; 0 0 1; 0 1 0] ./ √2]
    L = [[0 0 0; 0 0 -1; 0 1 0], [0 0 1; 0 0 0; -1 0 0], [0 -1 0; 1 0 0; 0 0 0]]
    for T in (Float64, Float32), h in (0, 1, 50)
        # the tensor diag(1, 0.97, -1.97), which four rotations keep, and a coordinate h that none moves
        A = [(M = zeros(T, 6, 6); M[1:5, 1:5] .= [tr(e * (l * f - f * l)) for e in E, f in E]; M) for l in L]
        z = T[[tr(e * Diagonal([1, 0.97, -1.97])) for e in E]; h]
        orbit = VD._orbit_of(z, trues(6), A, VD._orbit_tol(z))
        U = Matrix(qr(reduce(hcat, [l * z for l in A])).Q)[:, 1:3]
        @test VD._symmetry_order(orbit, z, T(1e4) .* (I - U * U')) == 4
    end
    # the images under half turns are two lengths away, whatever the invariant coordinate
    for T in (Float64, Float32), h in (0, 5, 200, 3000), copies in (1, 2)
        A = [(M = zeros(T, 3copies + 1, 3copies + 1); foreach(c -> M[3c-2:3c, 3c-2:3c] .= l, 1:copies); M) for l in L]
        z = copies == 1 ? T[1, 0, 0, h] : T[1, 0, 0, 0, 1, 0, h]
        U = (F = svd(reduce(hcat, [l * z for l in A])); F.U[:, F.S .> 1e-3])
        volume(z) = VD._orbit_measure(VD._orbit_of(z, trues(length(z)), A, VD._orbit_tol(z)), z, T(2) .* (I - U * U'))[2]
        @test volume(z) ≈ volume([z[1:end-1]; zero(T)]) rtol = 1e-4
    end
end

@testset "LP-124: Float32 parameters do not loosen a Float64 MixtureProx" begin
    mixture = GaussianMixtureEps(VPSDE(βmin = 0.1f0, βmax = 20f0), zeros(Float32, 2, 1); s = 1f0)
    f = DiffusionFactor((x = 1, y = 1), NoisePredictor(mixture, VPSDE(βmin = 0.1f0, βmax = 20f0)); prox = ProxDM(MixtureProx(mixture)))
    ps, st = LuxCore.setup(Xoshiro(0), f)
    sol, = implicit_solution(f, Polarity((x = Observed(), y = Unobserved())), (x = DiracBelief([0.0]),), DiracBelief([1e-5]), ps, st)
    @test sol.converged
    @test sol.iters > 0
    @test sol.residual <= 1e-7
end

# The second reading of these corrections: a result may depend neither on the basis in which the symmetries are given nor on how large another circle is.
@testset "LP-124: the basis of the generators, and circles of different size, $T" for T in (Float64, Float32)
    VD = VariationalDiffusion
    s, t = VPSDE(βmin = T(0.1), βmax = T(20)), T(0.05)
    a, b = alpha(s, t), sigma(s, t)
    predictor(f) = NoisePredictor(EnergyNetwork(FunctionEnergy(a, f)), s; ad = AutoForwardDiff())
    nodes(n) = FieldNodes(T[t], zeros(T, n, 1), T[1])
    turn(n, i, j) = T[(p, q) == (j, i) ? 1 : (p, q) == (i, j) ? -1 : 0 for p in 1:n, q in 1:n]
    A, B = turn(4, 1, 2), turn(4, 3, 4)
    function variance(mix, i)
        w, m = mixture_weights(mix), [belief_mean(c)[i] for c in mix.components]
        return sum(w .* ([belief_cov(c)[i, i] for c in mix.components] .+ (m .- sum(w .* m)) .^ 2))
    end
    # the posterior over all coordinates but a last one, which stands apart, for the evidence N(m, 1/w)
    function posterior(E, generators, m, w)
        n = length(m)
        f = DiffusionFactor((x = n, y = 1), predictor(z -> E(z) + z[n+1]^2 / 2);
                            prox = ImplicitProx(nodes(n + 1); message = :mixture, evidence = :belief, λ = (a / b)^2, generators = [[M zeros(T, n); zeros(T, 1, n + 1)] for M in generators]))
        ps, st = LuxCore.setup(Xoshiro(0), f)
        inverter = first(LenticulumCore.assemble(f, Polarity((x = Unobserved(), y = Observed())), ps, st))
        return first(LenticulumCore.invert(inverter, GaussianBelief(T.(w .* m), T.(Matrix(Diagonal(w)))), (y = GaussianBelief(T[0], T[1;;]),), ps, st))
    end
    two(z) = 10 * (z[1]^2 + z[2]^2 - 1)^2 + T(0.1) * (z[3]^2 + z[4]^2 - 100)^2

    @testset "every basis of the same symmetries" begin
        for generators in ([A, B], [A + B, B], [A + B, A - B], [B, A + T(0.01) .* B])
            post = posterior(two, generators, [0.01, 0, 10, 0], [100, 100, 0.1, 0.1])
            @test variance(post, 2) ≈ 0.01599 rtol = 0.06      # by quadrature
        end
        # what the evidence keeps can be a combination of the generators
        L = [T[0 0 0; 0 0 -1; 0 1 0], T[0 0 1; 0 0 0; -1 0 0], T[0 -1 0; 1 0 0; 0 0 0]]
        kept, broken = VD._split_generators(L, T[1, 1, 0], T[2, 2, 2])
        @test length(kept) == 1 && abs(dot(kept[1], L[1] + L[2])) ≈ norm(kept[1]) * norm(L[1] + L[2])
        @test length(broken) >= 2
        kept, broken = VD._split_generators([A + B, B], T[0, 0, 1, 0], T[0, 0, Inf, Inf])
        @test length(kept) == 1 && isempty(broken) && iszero(kept[1][3:4, :])
        # and the answer then lies on that axis, where nothing but rounding is left to compare
        sphere(z) = 10 * (z[1]^2 + z[2]^2 + z[3]^2 - 1)^2
        for (m, exact) in ((0.7, (0.1684, 0.1684, 0.2236)), (0.01, (0.3176, 0.3176, 0.3176))), i in 1:3
            @test variance(posterior(sphere, L, [m, m, 0], [3, 3, 3]), i) ≈ exact[i] rtol = 0.03
        end
        # weak evidence that breaks a rotation is seen beside strong evidence that keeps another
        kept, broken = VD._split_generators([A, B], T[1, 0, 0, 0], sqrt.(T[1000, 1000, 0.3, 0]))
        @test isempty(kept) && length(broken) == 2
        kept, broken = VD._split_generators([A, B], zeros(T, 4), sqrt.(T[1000, 1000, 0.3, 0]))
        @test length(kept) == 1 && length(broken) == 1
    end

    @testset "a small circle beside a large one, as one answer" begin
        small(z) = 125 * (z[1]^2 + z[2]^2 - T(0.01))^2 + (z[3]^2 + z[4]^2 - 2500)^2 / 20000
        relation = ImplicitDiffusion(predictor(small), nodes(4); λ = (a / b)^2)
        st = LuxCore.initialstates(Xoshiro(0), relation.predictor)
        for generators in ((A, B), (B, A), (A + B, B))
            mix, = implicit_mixture(relation, T[0.1, 0, 50, 0], zeros(T, 4), NamedTuple(), st; generators, nstarts = 0)
            @test variance(mix, 1) ≈ 0.055 rtol = 1e-3
            @test variance(mix, 2) ≈ 0.055 rtol = 1e-3
        end
        x, S = T[0.1, 0, 200, 0], Matrix{T}(Diagonal([1, 0, 1, 0]))
        @test VD._average_over_kept([A, B], x, S, VD._orbit_tol(x)) ≈ S
        # both circles seen in turned coordinates, and one rotation of both with the frequencies 1 and 2: the curve closes after a full turn of the small one
        Q = T.([I(2) I(2); I(2) -I(2)] ./ sqrt(2))
        G, z = Q * (A + 2B) * Q', Q * T[0.1, 0, 50, 0]
        v = G * z
        orbit = VD._orbit_of(z, trues(4), [G], VD._orbit_tol(z))
        comps, logmass, = VD._orbit_components(Matrix{T}(I, 4, 4) .- v * v' ./ dot(v, v), orbit, z, 1:4)
        @test orbit.top == [2]
        @test logmass ≈ 5.52411 rtol = 1e-4
        @test norm(sum(belief_mean, comps) ./ length(comps)) < 1e-4
        @test length(VD._orbit_of(z, trues(4), [Q * A * Q', Q * B * Q'], VD._orbit_tol(z)).A) == 2
    end

    @testset "small entries and small evidence" begin
        L = [T[0 0 0; 0 0 -1; 0 1 0], T[0 0 1; 0 0 0; -1 0 0], T[0 -1 0; 1 0 0; 0 0 0]]
        sphere(z) = 10 * (z[1]^2 + z[2]^2 + z[3]^2 - 1)^2
        reference = [variance(posterior(sphere, L, [0.7, 0, 0], [3, 3, 3]), i) for i in 1:3]
        # a mean off the axis by rounding, or by little
        for e in (T === Float32 ? (1e-20, 1e-7, 2e-4) : (1e-100, 1e-16, 1e-8))
            post = posterior(sphere, L, [0.7, 0, e], [3, 3, 3])
            @test [variance(post, i) for i in 1:3] ≈ reference rtol = 1e-4
        end
        # generators that are almost parallel, up to the highest frequency
        @test length(VD._separated([A + 16B, A + 15B])) == 2
        @test length(VD._separated([B, T(0.004) .* A + B])) == 2
        @test length(VD._orbit_of(T[0.1, 0, 50, 0], trues(4), [15A + 16B, 16A + 15B], VD._orbit_tol(T[1])).A) == 2
        # a sphere and a circle in coordinates that are turned a little
        d = T(T === Float32 ? 2e-4 : 1e-8)
        Q = Matrix{T}(I, 5, 5)
        Q[3:4, 3:4] .= [sqrt(1 - d^2) -d; d sqrt(1 - d^2)]
        G = [Q * M * Q' for M in [[[l zeros(T, 3, 2); zeros(T, 2, 5)] for l in L]; [turn(5, 4, 5)]]]
        @test VD._orbit_of(Q * T[0, 0, 0, 100, 0], trues(5), G, VD._orbit_tol(T[1])) isa VD._Torus
        @test VD._orbit_of(Q * T[0, 0, 100, 0, 0], trues(5), G, VD._orbit_tol(T[1])) isa VD._Sphere
    end

    @testset "one rotation of a small and a large circle" begin
        # the evidence holds the small circle near its centre, which is little beside the size of the whole orbit
        locked(c) = z -> two(z) - T(c) * (z[1] * z[3] + z[2] * z[4])
        for (c, w) in ((0.01, 0.1), (1, 0.1), (1, 0))
            @test_throws r"nor a single Gaussian|no stable answer found" posterior(locked(c), [A + B], [0.01, 0, 10, 0], [100, 100, w, w])
        end
        # a well beside the circle, which the evidence leaves for a region where the well is steeper
        well(z) = 10 * (z[1]^2 + z[2]^2) + 100 * (z[1]^2 + z[2]^2)^2 + T(0.1) * (z[3]^2 + z[4]^2 - 100)^2
        @test_throws r"nor a single Gaussian|no stable answer found" posterior(well, [A + B], [1, 0, 10, 0], [100, 100, 0, 0])
        # A known limit: with a coupling this weak the energy almost has a second symmetry. The angle between the circles is then no Gaussian.
        # Float32 refuses it.
        if T === Float64
            @test_broken isapprox(variance(posterior(locked(1e-4), [A + B], [0.01, 0, 10, 0], [100, 100, 0, 0]), 2), 0.01599; rtol = 0.1)
        end
    end
end
