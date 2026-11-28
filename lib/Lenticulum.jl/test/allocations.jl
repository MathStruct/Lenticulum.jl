# Q12: allocation budgets of the inner kernels, after warm-up (`vault/Design/Engineering Standard.md`, C5).
#
# Each budget is a bound in bytes with its reason. The bytes were measured on Julia 1.13.1 and
# 1.12.7 (equal to within 32 B), host Float64 arrays; a budget is the measurement plus about 10 %,
# so a rise beyond that fails here, and any rise is flagged by the benchmark gate (`benchmark/`).
# A budget that is zero says the kernel must not allocate; the others say how much a functional
# kernel of today may, and why (Q2 types the message store; a kernel made allocation-free moves to
# zero). The solver caches' zero budgets are in ImplicitSolvers' suite (`linear_caches.jl`,
# `root_caches.jl`). AllocCheck's static `check_allocs` does not apply: it reports 22, 26 and 4
# possible sites (broadcast unaliasing copies, among others) on the GMRES, MINRES and dense caches,
# which allocate 0 bytes at run time.
module Q12Allocations

using Test, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random
using Lenticulum: GaussianFactor, HardConstraintFactor, LinearConstraintFactor
using LenticulumCore: Gaussian, Observed, Polarity, TrivialBelief, Unobserved
using Mycelium: factor_message

# bytes of one call after two warm-up calls; a function barrier, so nothing is boxed
function warm_bytes(f::F, args::Vararg{Any,N}) where {F,N}
    f(args...)
    f(args...)
    return @allocated f(args...)
end
# bytes of the k-th sweep on one store: the first sweeps take other paths while messages
# become informative (on the 5 × 5 grid the third allocates 92 MB); from the fifth on, each
# sweep allocates the same
function steady_sweep_bytes(g, sched, ps, st; warm = 6)
    s = MessageStore(g)
    for _ in 1:warm
        sweep!(s, g, sched, ps, st)
    end
    return @allocated sweep!(s, g, sched, ps, st)
end

spd(rng, d) = (M = randn(rng, d, d); M * M' / d + I)

function message_fixture(d)
    rng = Xoshiro(d)
    inputs = (x = Gaussian(randn(rng, d), spd(rng, d)),)
    gauss = GaussianFactor(d => d; noise = 0.25)
    pol = Polarity(; x = Observed(), y = Unobserved())
    gps = (A = randn(rng, d, d), b = randn(rng, d))
    hard = HardConstraintFactor((x = d, y = d), d)
    hps = (A = (x = randn(rng, d, d), y = -Matrix(1.0I, d, d)), c = randn(rng, d))
    return (; inputs, gauss, pol, gps, hard, hps)
end
gaussian_message(f) = factor_message(f.gauss, :y, f.pol, f.inputs, TrivialBelief(), f.gps, (;))
hard_message(f) = factor_message(f.hard, :y, nothing, f.inputs, nothing, f.hps, (;))

# the benchmark gate's grid (`lib/Mycelium.jl/benchmark/benchmarks.jl`): unit priors, unit
# linear-Gaussian constraints between neighbours, a flooding schedule
function budget_grid(n)
    builder = GraphBuilder()
    parameters = Dict{Symbol,Any}()
    rng = Xoshiro(23)
    node(i, j) = Symbol(:x, i, :_, j)
    for j in 1:n, i in 1:n
        variable!(builder, node(i, j), 1)
        prior = Symbol(:prior, i, :_, j)
        factor!(builder, prior, GaussianPrior(:x, [randn(rng)], ones(1, 1)))
        connect!(builder, prior, :x, node(i, j))
        parameters[prior] = (;)
    end
    for j in 1:n, i in 1:n, (di, dj) in ((1, 0), (0, 1))
        (i + di <= n && j + dj <= n) || continue
        edge = Symbol(:edge, i, :_, j, :_, di)
        factor!(builder, edge, LinearConstraintFactor((a = 1, b = 1), 1; noise = 1.0))
        connect!(builder, edge, :a, node(i, j))
        connect!(builder, edge, :b, node(i + di, j + dj))
        parameters[edge] = (A = (a = ones(1, 1), b = -ones(1, 1)), c = zeros(1))
    end
    g = build(builder)
    return g, flooding_schedule(g), (; parameters...), (;)
end

# the benchmark gate's factor-analysis plate, with N replicas: its sweep runs the block kernels
# (`lib/Mycelium.jl/src/blocks.md`) for the prior, likelihood and data groups
function budget_plate(N)
    rng = Xoshiro(24)
    X = randn(rng, 3, N)
    builder = GraphBuilder()
    plate!(builder, :observations, N) do p, i
        variable!(p, :z, 2)
        variable!(p, :x, 3)
        factor!(p, :prior, GaussianPrior(:z, zeros(2), Matrix(1.0I, 2, 2)))
        factor!(p, :lik, LinearConstraintFactor((x = 3, z = 2), 3; noise = 0.7))
        factor!(p, :data, DataFactor(:x, X[:, i]))
        connect!(p, :prior, :z, :z)
        connect!(p, :lik, :z, :z)
        connect!(p, :lik, :x, :x; direction = Absorbing())
        connect!(p, :data, :x, :x; direction = Emitting())
    end
    g = build(builder)
    ps = (lik = (A = (x = Matrix(1.0I, 3, 3), z = -randn(rng, 3, 2)), c = randn(rng, 3)),)
    return g, plate_schedule(g), ps, (;)
end

@testset "Q12 allocation budgets" begin
    @testset "Gaussian message (GaussianFactor, forward)" begin
        # Measured 2,016 B at d = 2, 8,928 B at d = 8, 30,800 B at d = 16. Reason: an out-of-place
        # small kernel (Engineering Standard, "How a kernel is written", item 1): the message's mean
        # and covariance, the symmetrised covariance (`_symmetric_part`), one Cholesky factor and the
        # solves against it; it grows as d².
        for (d, budget) in ((2, 2_250), (8, 9_850), (16, 34_000))
            @test warm_bytes(gaussian_message, message_fixture(d)) <= budget
        end
    end
    @testset "hard-constraint message (HardConstraintFactor)" begin
        # Measured 37,936 B at d = 2, 143,080 B at d = 8. Reason: the message is an extended Gaussian
        # (`ExtendedGaussian`), split into its proper and flat parts by a symmetric eigendecomposition on
        # the host (`_host_value_eigen`, `_psd_split` in LenticulumCore's `extended_gaussian.jl`): at d = 2
        # the eigendecomposition is 14 kB of the 38 kB. An in-place split with a workspace is the way to
        # lower it (not a row yet; Q2 first).
        for (d, budget) in ((2, 41_750), (8, 157_500))
            @test warm_bytes(hard_message, message_fixture(d)) <= budget
        end
    end
    @testset "plate block kernel (factor-analysis plate sweep)" begin
        # Measured 18,224 B at N = 24, 26,776 B at N = 96, 60,024 B at N = 384: about 15.6 kB per
        # sweep plus 115 B per replica. Reason: the blocks are values (one mean column and the shared
        # precision per group), rebuilt by each sweep; the per-group plan and the residuals are the
        # constant. Budget: 16 kB plus 128 B per replica, so a kernel that went back to one message per
        # replica edge fails at once (a flooding schedule on the same plate: 258,960 B at N = 24, 1,030,792 B at N = 96).
        for N in (24, 96, 384)
            g, sched, ps, st = budget_plate(N)
            @test steady_sweep_bytes(g, sched, ps, st) <= 16_384 + 128N
        end
    end
    @testset "one flooding sweep on a fixed graph (10 × 10 Gaussian grid)" begin
        # Measured 2,779,368 B for the 460 edges of the 10 × 10 grid (6.0 kB per edge) and 11,847,752 B
        # for the 1,920 of 20 × 20 (6.2 kB per edge); before Q22 3,224,808 and 13,761,352 B, when the
        # store held each belief in a `Message` and every read boxed it again (`blocks.md`).
        # Reason: beliefs are immutable values in the store's `Vector{Any}` (`EdgeMessages`,
        # `blocks.jl`), so each edge's update allocates its belief; the largest sites
        # are the constraint factor's spectral split (`_spectral`, 20 % before Q22), the cavities
        # (`excluded_marginal`), `combine`, and the convergence distance (`belief_distance`).
        g, sched, ps, st = budget_grid(10)
        bytes = steady_sweep_bytes(g, sched, ps, st)
        @test bytes <= 3_060_000
        # linear in the edges: the per-edge cost of a 20 × 20 grid stays within 10 % of the 10 × 10's
        g20, sched20, ps20, st20 = budget_grid(20)
        per_edge(b, g) = b / length(g.edges)
        @test per_edge(steady_sweep_bytes(g20, sched20, ps20, st20), g20) <= 1.1 * per_edge(bytes, g)
    end
end

end # module Q12Allocations
