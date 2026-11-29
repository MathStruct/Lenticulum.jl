# T3: JET's optimisation analysis (`report_opt`: runtime dispatch, captured variables) on the inner
# kernels, called with concrete host Float64 types. The sweep around them is dynamic by design (the
# message store is a `Vector{Any}`, `blocks.md`), so only the kernels are checked; Q3 extends this to
# every package's entry points.
#
# Only dispatch in a frame of our own modules is counted (`target_modules`): the error messages'
# printing (`string` of a matrix in `_check_symmetric`, and Base's `show` below it) dispatches
# dynamically and runs only on the way to a `throw`.
#
# A kernel with no report is checked by `@test_opt`. Budgets use the larger count across
# Julia 1.13.1 and 1.12.7, including the Julia 1.13.1 suite configuration with JET 0.12.3
# and the AD extensions loaded by the suite. T3's Float64 kernels and Q3's entry points
# run together in the fast tier. A kernel made stable moves to `@test_opt`. The dispatches left
# are cheap beside the kernels' linear algebra: removing those of the flat Gaussian message, and the
# barrier before the plate block kernel (T3), made them 6 and 8 % faster at d = 2, 1 and 2 % at
# d = 8 (`bench/t3_dispatch.jl`; `lib/Lenticulum.jl/src/gaussian.md`, "Type stability").
module LenticulumJET

using Test, JET, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, Random
using Lenticulum: Gaussian, reduce_mixture
using MyceliumLearning: ImplicitSolvers
using Lenticulum: GaussianFactor, HardConstraintFactor, LinearConstraintFactor, residual_statistics
using LenticulumCore: DiracBelief, GaussianBelief
using Mycelium: GaussianBlock, PointBlock, block_distance, combine_blocks, factor_message, factor_messages

const OWN = (Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, ImplicitSolvers)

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
        # The output key is determined at runtime. _reduced_relation and
        # _reduced_residual_statistics dispatch on the erased coefficients
        # (constraint.jl:139,723–724).
        # Standalone Julia 1.13.1 and 1.12.7 see 3. Julia 1.13.1 with the suite imports and JET
        # 0.12.3 also sees the properness predicate dispatch on an abstract precision
        # (LenticulumCore/gaussian_belief.jl:144), for 4.
        @test length(opt_reports(residual_statistics, lin, (x = bx, y = bx), lps)) <= 4
    end
end

@testset "Q3 JET: factor entry points" begin
    for T in (Float64, Float32)
        x, y = T[0.8, -0.2], T[1.8, 0.3]
        unit = Matrix{T}(I, 2, 2)
        p, q = Gaussian(x, T(0.7) * unit), Gaussian(y, T(1.3) * unit)
        beliefs = (x=p, y=q)
        points = (x=DiracBelief(x), y=DiracBelief(y))
        nt = (;)
        xy = Polarity(x=Observed(), y=Unobserved())
        all_observed = Polarity(x=Observed(), y=Observed(), k=Unobserved())

        gf = GaussianFactor(2 => 2; noise=T(0.7))
        gp = (A=T[0.8 0.1; -0.3 0.6], b=T[0.2, 0.4])
        @test_opt target_modules = OWN energy(gf, x, nothing, y, gp, nt)
        @test_opt target_modules = OWN residual(gf, x, y, gp)
        @test_opt target_modules = OWN noise_covariance(gf, gp)
        @test_opt target_modules = OWN local_free_energy(gf, beliefs, gp, nt)
        @test_opt target_modules = OWN factor_message(gf, :y, xy, (x=p,), nothing, gp, nt)
        @test_opt target_modules = OWN residual_statistics(gf, beliefs, gp)
        yx = Polarity(x=Unobserved(), y=Observed())
        lens, _ = assemble(gf, yx, gp, nt)
        @test_opt target_modules = OWN assemble(gf, yx, gp, nt)
        @test_opt target_modules = OWN invert(lens, p, (y=q,), gp, nt)
        @test_opt target_modules = OWN likelihood_message(lens, p, (y=q,), gp, nt)
        @test_opt target_modules = OWN ispure(lens.model)
        @test_opt target_modules = OWN latentspace(lens.model)
        @test_call target_modules = OWN free_energy(gf, p, y, gp, nt)
        @test_call target_modules = OWN entropy(gf, p, y, gp, nt)
        @test_opt target_modules = OWN belief_mean(p)
        @test_opt target_modules = OWN belief_cov(p)
        @test_opt target_modules = OWN logpartition(p)
        @test_opt target_modules = OWN isproper(p)
        @test_opt target_modules = OWN uninformative(T, 2)
        # Stacked precision receives coefficients with value-dependent channel names
        # (coupling.jl:32).
        @test length(JET.get_reports((@report_opt target_modules = OWN coupling_precision(gf, gp)))) <= 1
        @test_opt target_modules = OWN kl_divergence(p, q)
        mix = MixtureBelief([p, q], T[1, 2])
        @test_opt target_modules = OWN moment_match(mix)
        @test_opt target_modules = OWN reduce_mixture(mix; max_components=1)

        prior = GaussianPrior(:x, x, T(0.7) * unit; learn_noise=:diagonal)
        pp = (noise=(log_precision=T[0.2, 0.4],),)
        @test_opt target_modules = OWN energy(prior, nothing, nothing, y, pp, nt)
        @test_opt target_modules = OWN factor_message(prior, :x, nothing, nt, nothing, pp, nt)
        @test_opt target_modules = OWN local_free_energy(prior, (x=q,), pp, nt)

        nl = NonlinearFactor(v -> v .+ v.^2 / 4, 2 => 2; noise=T(0.7))
        @test_opt target_modules = OWN linearize(nl, x, unit)
        @test_opt target_modules = OWN energy(nl, x, nothing, y, nt, nt)
        @test_opt target_modules = OWN factor_message(nl, :y, xy, (x=points.x,), nothing, nt, nt)
        # The input-channel branch builds a vector of canonical parts with union-valued tuples and
        # calls the relation kernel with value-dependent channel names (nonlinear.jl:350).
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_message(nl, :x, nothing, (y=q,), p, nt, nt)))) <= 2
        # The Gaussian helper constructs GradedEnergy with the union-valued zero fit or entropy
        # (gaussian.jl:654).
        @test length(JET.get_reports((@report_opt target_modules = OWN local_free_energy(nl, points, nt, nt)))) <= 1

        lc = LinearConstraintFactor((x=2, y=2), 2; noise=T(0.7), output=:y)
        cp = (A=(x=-T(0.8)*unit,), c=T[0.2, 0.4])
        # The output field determines the NamedTuple keys in _merge_output, then the residual
        # multiplies and accumulates coefficients of unknown type (constraint.jl:139,240).
        @test length(JET.get_reports((@report_opt target_modules = OWN energy(lc, (x=x, y=y), nothing, nothing, cp, nt)))) <= 4
        # The runtime output key in _merge_output erases coefficient types for _reduced_relation
        # and the residual moments, then for the quadratic fit and entropy
        # (constraint.jl:139,723–724,814–816). The suite also reports the precision properness
        # check (LenticulumCore/gaussian_belief.jl:144). Julia 1.13.1: 12, Julia 1.12.7: 12, 1.13.1
        # suite: 13.
        @test length(JET.get_reports((@report_opt target_modules = OWN local_free_energy(lc, beliefs, cp, nt)))) <= 13
        # The output key is read at runtime and _linear_message is called across the barrier with
        # the resulting coefficients (constraint.jl:139,348).
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_message(lc, :y, xy, (x=p,), nothing, cp, nt)))) <= 2
        # The runtime output key in _merge_output erases types at the calls to _reduced_relation
        # and _reduced_residual_statistics (constraint.jl:139,723–724). The suite also reports the
        # precision properness check (LenticulumCore/gaussian_belief.jl:144). Julia 1.13.1: 3,
        # Julia 1.12.7: 3, 1.13.1 suite: 4.
        @test length(JET.get_reports((@report_opt target_modules = OWN residual_statistics(lc, beliefs, cp)))) <= 4
        # The runtime fixed-output channel key erases coefficient tuple types at _merge_output and
        # the relation-kernel barrier (constraint.jl:139,691).
        @test length(JET.get_reports((@report_opt target_modules = OWN mean_field_message(lc, :y, xy, (x=p,), cp, nt)))) <= 2
        # The fixed-output key erases coefficients and the frozen marginal helper assembles an
        # abstract mean/covariance. Its energy and entropy subtraction dispatch
        # (constraint.jl:139,787,899,919–920).
        @test length(JET.get_reports((@report_opt target_modules = OWN mean_field_energy(lc, beliefs, cp, nt)))) <= 5
        parts = ((:x, (p.η, p.Λ, nothing)),)
        @test_opt target_modules = OWN Lenticulum._linear_message((x=unit, y=-unit), x, unit, :y, parts, nt)
        block = GaussianBlock(hcat(p.η, p.η), p.Λ, falses(2))
        # Runtime target and output keys feed the block barrier. Its fallback contains erased
        # parts, per-replica Any accumulators and beliefs for belief_block
        # (constraint.jl:139,383–449, blocks.jl:155–184).
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_messages([lc, lc], :y, xy, (x=block,), [nothing, nothing], cp, nt)))) <= 50

        hc = HardConstraintFactor((x=2, y=2), 2; noise=zero(T))
        hp = (A=(x=-Diagonal(T[0.2, 0.4]), y=unit), c=T[0.2, 0.4])
        # The tuples of surviving coefficients and canonical parts grow at runtime
        # (constraint.jl:738–754). Their erased types reach the reduced residual moments and the
        # constrained precision/entropy and soft-noise algebra (constraint.jl:767–779,
        # hard_constraint.jl:173–231). The suite adds dispatch in the eigenvalue and properness
        # checks (constraint.jl:773, hard_constraint.jl:206,
        # LenticulumCore/gaussian_belief.jl:144). Julia 1.13.1: 82, Julia 1.12.7: 105, 1.13.1
        # suite: 85.
        @test length(JET.get_reports((@report_opt target_modules = OWN local_free_energy(hc, beliefs, hp, nt)))) <= 105
        # Filtering the remaining channels by the runtime target erases the tuple length and
        # coefficient types for the join, pushforward and preimage (hard_constraint.jl:126–130).
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_message(hc, :y, xy, (x=p,), nothing, hp, nt)))) <= 8

        sp = SplitFactor(:whole, (left=1:1, right=2:2))
        # The runtime selection of pieces gives an abstract tuple, then the independent join or
        # overlap product and the final projection dispatch (split.jl:120–140,182). The suite also
        # reports the abstract block join (split.jl:131). Julia 1.13.1: 17, Julia 1.12.7: 17,
        # 1.13.1 suite: 18.
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_message(sp, :left, nothing, (whole=p,), nothing, nt, nt)))) <= 18
        # The selected pieces and extended beliefs have runtime types (_split_on_whole), which
        # propagate to the measure and entropy calculation (split.jl:120–140,219–223). The suite
        # also reports the abstract block join (split.jl:131). Julia 1.13.1: 24, Julia 1.12.7: 25,
        # 1.13.1 suite: 25.
        @test length(JET.get_reports((@report_opt target_modules = OWN local_free_energy(sp, (whole=p,), nt, nt)))) <= 25

        ss = ScaleShiftFactor(:x, :z, 2)
        ssp = (b=T[0.1, -0.2], logs=T[0.2, 0.4])
        @test_opt target_modules = OWN scale_shift_parameters(ss, hcat(x, y))
        @test_opt target_modules = OWN factor_message(ss, :z, nothing, (x=p,), nothing, ssp, nt)
        # The named pair of messages/beliefs is constructed from the factor's runtime channel
        # symbols before the energy kernel (scale_shift.jl:150). The suite also reports the
        # precision properness check (LenticulumCore/gaussian_belief.jl:144). Float64, Julia
        # 1.13.1: 1, Julia 1.12.7: 1, 1.13.1 suite: 2. Float32, Julia 1.13.1: 2, Julia 1.12.7: 2,
        # 1.13.1 suite: 3.
        @test length(JET.get_reports((@report_opt target_modules = OWN local_free_energy(ss, (x=p, z=q), ssp, nt)))) <= (T === Float64 ? 2 : 3)

        sw = SwitchingConstraintFactor((x=2, y=2), 2, 2; noise=T(0.7), output=:y)
        swp = (A=(x=-T(0.8)*unit,), b=T[0.1 0.4; -0.2 0.6], logw=T[0.2, 0.4])
        # Nested parameter eltype recursion and the runtime output key erase the coefficient and
        # residual types used in the quadratic energy (gaussian_belief.jl:300,310,
        # constraint.jl:124,133, switching.jl:173–189).
        @test length(JET.get_reports((@report_opt target_modules = OWN energy(sw, (x=x, y=y, k=1), nothing, nothing, swp, nt)))) <= 27
        # Parameter eltype recursion and the runtime output key erase types for the covariance and
        # branch contributions. The switch loop captures a reassigned log-weight vector l and
        # dispatches on output-channel and reduced-relation values (gaussian_belief.jl:300,310,
        # gaussian.jl:91–96, constraint.jl:124,133, switching.jl:144–145,258–291). The suite
        # reports further work-type and per-component arithmetic in the same path
        # (gaussian.jl:91,95, switching.jl:262–289,354–369). Julia 1.13.1: 56, Julia 1.12.7: 56,
        # 1.13.1 suite: 63.
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_message(sw, :k, all_observed, points, nothing, swp, nt)))) <= 63
        # Parameter eltype recursion and the output key erase coefficient types for switch
        # statistics. Erased residual moments and component scores propagate into the energy
        # (gaussian_belief.jl:300,310, constraint.jl:124,133, switching.jl:144–145,348–370,404).
        # The suite reports further work-type and per-component arithmetic in the same path
        # (gaussian.jl:91,95, switching.jl:262–289,354–369). Julia 1.13.1: 64, Julia 1.12.7: 63,
        # 1.13.1 suite: 71.
        @test length(JET.get_reports((@report_opt target_modules = OWN local_free_energy(sw, points, swp, nt)))) <= 71
        # Nested parameter eltype recursion, the runtime output key and dynamically chosen reduced
        # relation produce abstract moment arrays and switch scores (gaussian_belief.jl:300,310,
        # constraint.jl:124,133, switching.jl:144–145,348–370). The suite reports further work-type
        # and per-component arithmetic in the same path (gaussian.jl:91,95,
        # switching.jl:262–289,354–369). Julia 1.13.1: 63, Julia 1.12.7: 62, 1.13.1 suite: 70.
        @test length(JET.get_reports((@report_opt target_modules = OWN switch_statistics(sw, points, swp)))) <= 70

        rf = RegimeFactor((x=2, y=2), 2, 2; noise=T(0.7), output=:y)
        rp = (A=(x=cat(-T(0.8)*unit, T(0.4)*unit; dims=3),), b=swp.b, logw=swp.logw)
        # as_cluster builds wiring from runtime channels and switch labels. The cluster assembler
        # captures the reassigned discrete size n and its erased offsets/forms propagate to
        # covariance assembly and the final message (Mycelium/cluster.jl:244–248,605–686,841). The
        # suite reports additional dimension, covariance and normalization dispatch inside that
        # same assembly (Mycelium/cluster.jl:612,641,667–681). Julia 1.13.1: 115, Julia 1.12.7:
        # 116, 1.13.1 suite: 122.
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_message(rf, :k, all_observed, points, nothing, rp, nt)))) <= 122
        # as_cluster constructs runtime wiring, then the assembler captures the reassigned discrete
        # size n and uses erased offsets and forms. The resulting abstract belief reaches the
        # scalar terms (Mycelium/cluster.jl:244–248,605–686,963,1015). The suite reports additional
        # dimension, covariance and normalization dispatch inside that same assembly
        # (Mycelium/cluster.jl:612,641,667–681). Julia 1.13.1: 116, Julia 1.12.7: 117, 1.13.1
        # suite: 123.
        @test length(JET.get_reports((@report_opt target_modules = OWN local_free_energy(rf, points, rp, nt)))) <= 123
        # JET reaches its recursion limit on the nested parameter eltype and reports dispatch in
        # covariance type conversion (gaussian_belief.jl:300,310, gaussian.jl:91–96). Julia 1.13.1:
        # 5, Julia 1.12.7: 5, 1.13.1 suite: 7.
        @test length(JET.get_reports((@report_opt target_modules = OWN regime_covariances(rf, rp)))) <= 7

        pois = PoissonLikelihood(2)
        lik = LikelihoodFactor(pois, 2; x0=x)
        counts = T[2, 3]
        observed = DiracBelief(counts)
        @test_opt target_modules = OWN energy(lik, x, nothing, counts, nt, nt)
        # The runtime target leaves the predictive branch visible, including runtime-arity Poisson
        # outcomes and quadrature grid construction (likelihood.jl:169–173,399–401,738–742).
        @test length(JET.get_reports((@report_opt target_modules = OWN factor_message(lik, :x, nothing, (y=observed,), p, nt, nt)))) <= 61
        # The channel lookup can infer an absent observation, so JET sees the predictive path with
        # runtime-arity outcomes and quadrature. Its quadrature closure captures X, W and t and the
        # abstract conditional entropy reaches the graded result
        # (likelihood.jl:169–173,399–401,738–742,901–917).
        @test length(JET.get_reports((@report_opt target_modules = OWN local_free_energy(lik, (x=points.x, y=observed), nt, nt)))) <= 78
        # Poisson outcomes and quadrature grids use runtime arities, erasing node and probability
        # types (likelihood.jl:169–173,399–401,738–742).
        @test length(JET.get_reports((@report_opt target_modules = OWN predictive(lik, p)))) <= 46
        @test_opt target_modules = OWN log_evidence(lik, p, counts)
        @test_opt target_modules = OWN npredictors(pois)
        @test_opt target_modules = OWN obsdim(pois)
        @test_opt target_modules = OWN loglikelihood(pois, counts, x)
        @test_opt target_modules = OWN loglikelihood_derivatives(pois, counts, x)
        ordinal = OrdinalProbitLikelihood(T[-1, 1])
        @test_opt target_modules = OWN outcomes(ordinal)
        @test_opt target_modules = OWN outcome_logprobs(ordinal, T[0.3])

        # Full-rank Gram matrices with independent channels and nonzero masses.
        xy_stats = MomentStats{T}([:x, :y], [2, 2], T[2], zeros(T, 4, 1),
                                  reshape(Matrix{T}(I, 4, 4), 4, 4, 1))
        regime_stats = MomentStats{T}([:x, :y], [2, 2], T[2, 3], zeros(T, 4, 2),
                                      repeat(xy_stats.S; outer=(1, 1, 2)))
        prior_stats = MomentStats{T}([:x], [2], T[2], zeros(T, 2, 1), reshape(unit, 2, 2, 1))
        @test_opt target_modules = OWN m_step(gf, xy_stats, gp, ())
        @test_opt target_modules = OWN m_step(prior, prior_stats, pp, ())
        # The runtime output key erases the coefficient tuple and matrix assembled by channel name
        # for the Gram solve and result (constraint.jl:139, m_steps.jl:76–82).
        @test length(JET.get_reports((@report_opt target_modules = OWN m_step(lc, xy_stats, cp, ())))) <= 10
        # Nested parameter eltype and the runtime output key erase coefficient types for Gram
        # assembly, the solve and its NamedTuple result (gaussian_belief.jl:300,310,
        # constraint.jl:124,133, m_steps.jl:76–83).
        @test length(JET.get_reports((@report_opt target_modules = OWN m_step(sw, regime_stats, swp, ())))) <= 13
        # The nested parameter eltype and runtime output key erase per-regime coefficient types.
        # This propagates through matrix assembly, block solve, and the optional noise covariance
        # path (gaussian_belief.jl:300,310, constraint.jl:124,133, regime.jl:104,
        # m_steps.jl:94–121). Julia 1.13.1: 30, Julia 1.12.7: 28, 1.13.1 suite: 30.
        @test length(JET.get_reports((@report_opt target_modules = OWN m_step(rf, regime_stats, rp, ())))) <= 30
    end
end

# Two switches attached to an additive observation, as in test/cluster.jl.
function additive_graph()
    b = GraphBuilder()
    variable!(b, :z, 1)
    sum_factor = LinearConstraintFactor((z=1, u1=1, u2=1), 1; noise=0.5)
    factor!(b, :sum, sum_factor)
    connect!(b, :sum, :z, :z)
    for (u, k, sw) in ((:u1, :k1, :sw1), (:u2, :k2, :sw2))
        variable!(b, u, 1)
        variable!(b, k, 2)
        factor!(b, sw, SwitchingConstraintFactor((u=1,), 2, 1; noise=0.2))
        connect!(b, :sum, u, u)
        connect!(b, sw, :u, u)
        connect!(b, sw, :k, k)
    end
    unit = ones(1, 1)
    params(w) = (A=(u=unit,), b=[0.0 w], logw=zeros(2))
    return build(b), (sum=(A=(z=unit, u1=-unit, u2=-unit), c=[0.0]), sw1=params(1.0), sw2=params(0.7))
end

@testset "Q3 JET: graph entry points" begin
    g, p = additive_graph()
    sws = [:sw1, :sw2]
    # JET treats the accumulated weights as an abstract Vector and sees Missing in the isfinite
    # guard. Entries added to the weight vector are real on the validated graph and the guard
    # returns Bool (coupling.jl:81–135).
    @test length(JET.get_reports((@report_call target_modules = OWN coupling_weights(g, p)))) <= 1
    @test_call target_modules = OWN switch_overlaps(g, p, :sum, sws)
    # JET sees Missing in membership of the runtime output key in the abstract channel list. This
    # list contains only Symbols from the graph wiring (switching.jl:947).
    @test length(JET.get_reports((@report_call target_modules = OWN partial_sums(g, p, :sum, sws, [[1, 2]])))) <= 1
    @test_call target_modules = OWN infer!(g, tree_schedule(g), p, (;))
    @test coupling_weights(g, p) isa AbstractDict
    @test size(switch_overlaps(g, p, :sum, sws)) == (2, 2)
    @test first(partial_sums(g, p, :sum, sws, [[1, 2]])) isa FactorGraph
end

end # module LenticulumJET
