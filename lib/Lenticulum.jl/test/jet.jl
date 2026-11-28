# T3: JET's optimisation analysis (`report_opt`: runtime dispatch, captured variables) on the inner
# kernels, called with concrete host Float64 types. The sweep around them is dynamic by design (the
# message store is a `Vector{Any}`, `blocks.md`), so only the kernels are checked; Q3 extends this to
# every package's entry points.
#
# Only dispatch in a frame of our own modules is counted (`target_modules`): the error messages'
# printing (`string` of a matrix in `_check_symmetric`, and Base's `show` below it) dispatches
# dynamically and runs only on the way to a `throw`.
#
# A kernel with no report is checked by `@test_opt`. The others have a budget, the number of reports
# measured on Julia 1.13.1 and 1.12.7 with JET 0.13.5 and 0.12.3 (all equal; Mooncake 0.5
# admits JET up to 0.12, so the test environment resolves 0.12), with its reason, as the allocation budgets of Q12 do;
# a kernel made stable moves to `@test_opt`. The dispatches left are cheap beside the kernels' linear
# algebra: removing those of the flat Gaussian message, and the barrier before the plate block kernel
# (T3), made them 6 and 8 % faster at d = 2, 1 and 2 % at d = 8 (`bench/t3_dispatch.jl`;
# `lib/Lenticulum.jl/src/gaussian.md`, "Type stability").
module T3JET

using Test, JET, Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random
using Lenticulum: GaussianFactor, HardConstraintFactor, LinearConstraintFactor, residual_statistics
using LenticulumCore: DiracBelief, GaussianBelief
using Mycelium: GaussianBlock, PointBlock, block_distance, combine_blocks, factor_message, factor_messages

const OWN = (Lenticulum, LenticulumCore, Mycelium)

opt_reports(f, args...) = JET.get_reports(report_opt(f, Base.typesof(args...); target_modules = OWN))

spd(rng, d) = (M = randn(rng, d, d); M * M' / d + I)

const d, N = 3, 5
const rng = Xoshiro(31)
const gauss = GaussianFactor(d => d; noise = 0.25)
const gps = (A = randn(rng, d, d), b = randn(rng, d))
const bx = GaussianBelief(randn(rng, d), spd(rng, d))
# flat along the third coordinate: the flat path of the Gaussian message (`_flat_message`)
const flat = LenticulumCore.extended(GaussianBelief([1.0, 2.0, 0.0], Matrix(Diagonal([1.0, 1.0, 0.0])), true))
const lin = LinearConstraintFactor((x = d, y = d), d; noise = 0.5)
const lps = (A = (x = randn(rng, d, d), y = -Matrix(1.0I, d, d)), c = randn(rng, d))
const hard = HardConstraintFactor((x = d, y = d), d)
const fs = fill(lin, N)
const gblock = GaussianBlock(randn(rng, d, N), spd(rng, d), fill(false, N))
const pblock = PointBlock(randn(rng, d, N))
const priors = fill(nothing, N)
const gprior = GaussianPrior(:x, zeros(d), Matrix(1.0I, d, d))

@testset "T3 JET: type stability of the inner kernels" begin
    @testset "Gaussian message: forward, backward, flat input" begin
        @test_opt target_modules = OWN factor_message(gauss, :y, nothing, (x = bx,), nothing, gps, (;))
        @test_opt target_modules = OWN factor_message(gauss, :x, nothing, (y = bx,), nothing, gps, (;))
        @test_opt target_modules = OWN factor_message(gauss, :y, nothing, (x = flat,), nothing, gps, (;))
        @test_opt target_modules = OWN factor_message(gauss, :x, nothing, (y = flat,), nothing, gps, (;))
    end
    @testset "the relation kernel of the constraint factors" begin
        # `_linear_message`, which the linear-constraint and the flat Gaussian messages call
        parts = ((:y, (bx.η, Matrix(1.0I, d, d), nothing)),)
        @test_opt target_modules = OWN Lenticulum._linear_message(lps.A, lps.c, Matrix(0.25I, d, d), :x, parts, (;))
    end
    @testset "linear-constraint message" begin
        # 2: the channel of a fixed output coefficient is a value, not a type parameter
        # (`output::Union{Symbol,Nothing}`), so `_merge_output` builds its NamedTuple at run time and
        # `_linear_message` is reached through one dynamic call, a barrier: the kernel itself is stable
        # (the testset above). Inference sees the field's type, not its value, so a factor without
        # `output` has the same two reports as one with it (LP-103 finding 1)
        @test length(opt_reports(factor_message, lin, :y, nothing, (x = bx,), nothing, lps, (;))) <= 2
        lout = LinearConstraintFactor((x = d, y = d), d; noise = 0.5, output = :y)
        lops = (A = (x = randn(rng, d, d),), c = randn(rng, d))
        @test length(opt_reports(factor_message, lout, :x, nothing, (y = bx,), nothing, lops, (;))) <= 2
        @test length(opt_reports(factor_message, lout, :y, nothing, (x = bx,), nothing, lops, (;))) <= 2
    end
    @testset "hard-constraint message" begin
        # 8: the other channels are collected from a runtime `target` (`hard_constraint.jl` 126–130):
        # generators over a `Tuple{Vararg{Symbol}}`, then `_independent_join`, `pushforward` and
        # `preimage` called on what they collect
        @test length(opt_reports(factor_message, hard, :y, nothing, (x = bx,), nothing, lps, (;))) <= 8
    end
    @testset "plate block kernels" begin
        # 50 on both input forms: the barrier into `_block_messages` (the other channels from a runtime
        # `target`, the coefficients from `_merge_output`), then, inside it, the input parts' union
        # (`_block_parts` may return `nothing`, which the check before does not narrow), the per-replica
        # kernel's `Any[]` accumulators (`_linear_block_each`) and the fallback through the replica method
        @test length(opt_reports(factor_messages, fs, :x, nothing, (y = gblock,), priors, lps, (;))) <= 50
        @test length(opt_reports(factor_messages, fs, :x, nothing, (y = pblock,), priors, lps, (;))) <= 50
        # 48: the replica method, inputs as a vector of NamedTuples: the same runtime channels and
        # coefficients, and a `Vector{Any}` of beliefs (the store's element type)
        @test length(opt_reports(factor_messages, fs, :x, nothing, fill((y = bx,), N), priors, lps, (;))) <= 48
        # the prior's and the data's blocks: 16 each, all in `belief_block`, the fallback for replicas
        # that are not tied, which builds a block from a `Vector{Any}` of messages
        @test_opt target_modules = OWN factor_messages(fill(gprior, N), :x, nothing, priors, priors, (;), (;))
        @test length(opt_reports(factor_messages, fill(gprior, N), :x, nothing, (;), priors, (;), (;))) <= 16
        @test length(opt_reports(factor_messages, fill(DataFactor(:x, randn(rng, d)), N), :x, nothing, (;), priors, (;), (;))) <= 16
    end
    @testset "combine_blocks and block_distance" begin
        g2 = GaussianBlock(randn(rng, d, N), spd(rng, d), fill(false, N))
        @test_opt target_modules = OWN combine_blocks(gblock, g2)
        @test_opt target_modules = OWN combine_blocks(pblock, g2)
        @test_opt target_modules = OWN block_distance(gblock, g2)
    end
    @testset "EM statistics" begin
        @test_opt target_modules = OWN residual_statistics(gauss, (x = bx, y = bx), gps)
        @test_opt target_modules = OWN residual_statistics(gauss, (x = bx, y = DiracBelief(randn(rng, d))), gps)
        # 3: `_merge_output` as above, then `_reduced_relation` and `_reduced_residual_statistics`
        # called on its result
        @test length(opt_reports(residual_statistics, lin, (x = bx, y = bx), lps)) <= 3
    end
end

end # module T3JET
