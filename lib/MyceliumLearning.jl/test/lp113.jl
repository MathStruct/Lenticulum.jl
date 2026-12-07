using Test
using MyceliumLearning
using Mycelium
using LenticulumCore
using LinearAlgebra
using ForwardDiff
using JLArrays

# ---------------------------------------------------------------------------
# Fixtures for LP-113 ML-H3
# ---------------------------------------------------------------------------
struct LP113FrozenNormal <: LenticulumCore.AbstractLenticulumFactor end
LenticulumCore.channels(::LP113FrozenNormal) = (LenticulumCore.Channel(:x, 1),)
LenticulumCore.supported_polarities(::LP113FrozenNormal) = (LenticulumCore.Polarity(x = LenticulumCore.Unobserved()),)
LenticulumCore.supports_polarity(::LP113FrozenNormal, p::LenticulumCore.Polarity) = p[:x] isa LenticulumCore.Unobserved
LenticulumCore.islearnable(::LP113FrozenNormal) = true
LenticulumCore.isfrozen(::LP113FrozenNormal) = true
LenticulumCore.energyspace(f::LP113FrozenNormal) = LenticulumCore.energyspace(as_cluster(f))
LenticulumCore.scalarisation(f::LP113FrozenNormal) = LenticulumCore.scalarisation(as_cluster(f))
function Mycelium.cluster_form(::LP113FrozenNormal, ps)
    T = eltype(ps.μ)
    Mycelium.ClusterForm((x = ones(T, 1, 1),), reshape(ps.μ, 1, 1), ones(T, 1, 1), T[0], nothing)
end
MyceliumLearning.m_step(::LP113FrozenNormal, stats::MomentStats, ps, frozen) =
    (μ = eltype(ps.μ).(stats.m[:, 1] ./ stats.n[1]),)
Mycelium.factor_message(f::LP113FrozenNormal, target::Symbol, polarity, inputs, prior, ps, st) =
    Mycelium.factor_message(as_cluster(f), target, polarity, inputs, prior, (factor = ps,), st)
Mycelium.factor_belief(f::LP113FrozenNormal, msgs, ps, st) =
    Mycelium.factor_belief(as_cluster(f), msgs, (factor = ps,), st)
Mycelium.belief_free_energy(f::LP113FrozenNormal, b, ps, st) =
    Mycelium.belief_free_energy(as_cluster(f), b, (factor = ps,), st)
Mycelium.local_free_energy(f::LP113FrozenNormal, msgs, ps, st) =
    Mycelium._cluster_local_energy(as_cluster(f), msgs, (factor = ps,), st)
Mycelium.factor_messages(fs::AbstractVector{<:LP113FrozenNormal}, target::Symbol, polarity, inputs::AbstractVector, priors::AbstractVector, ps, st) =
    Mycelium.factor_messages(Mycelium._as_clusters(fs), target, polarity, inputs, priors, (factor = ps,), st)
Mycelium.factor_messages(fs::AbstractVector{<:LP113FrozenNormal}, target::Symbol, polarity, inputs::NamedTuple, priors::AbstractVector, ps, st) =
    Mycelium.factor_messages(Mycelium._as_clusters(fs), target, polarity, inputs, priors, (factor = ps,), st)
Mycelium.factor_beliefs(fs::AbstractVector{<:LP113FrozenNormal}, msgs::NamedTuple, ps, st) =
    Mycelium.factor_beliefs(Mycelium._as_clusters(fs), msgs, (factor = ps,), st)
Mycelium.belief_free_energies(fs::AbstractVector{<:LP113FrozenNormal}, B::Mycelium.FrozenClusterBeliefs, ps, st) =
    Mycelium.belief_free_energies(Mycelium._as_clusters(fs), B, (factor = ps,), st)
Mycelium.local_free_energies(fs::AbstractVector{<:LP113FrozenNormal}, msgs::NamedTuple, ps, st) =
    Mycelium.local_free_energies(Mycelium._as_clusters(fs), msgs, (factor = ps,), st)

struct LP113FreeNormal <: LenticulumCore.AbstractLenticulumFactor end
LenticulumCore.channels(::LP113FreeNormal) = (LenticulumCore.Channel(:x, 1),)
LenticulumCore.supported_polarities(::LP113FreeNormal) = (LenticulumCore.Polarity(x = LenticulumCore.Unobserved()),)
LenticulumCore.supports_polarity(::LP113FreeNormal, p::LenticulumCore.Polarity) = p[:x] isa LenticulumCore.Unobserved
LenticulumCore.islearnable(::LP113FreeNormal) = true
LenticulumCore.energyspace(f::LP113FreeNormal) = LenticulumCore.energyspace(as_cluster(f))
LenticulumCore.scalarisation(f::LP113FreeNormal) = LenticulumCore.scalarisation(as_cluster(f))
function Mycelium.cluster_form(::LP113FreeNormal, ps)
    T = eltype(ps.μ)
    Mycelium.ClusterForm((x = ones(T, 1, 1),), reshape(ps.μ, 1, 1), ones(T, 1, 1), T[0], nothing)
end
MyceliumLearning.m_step(::LP113FreeNormal, stats::MomentStats, ps, frozen) =
    (μ = eltype(ps.μ).(stats.m[:, 1] ./ stats.n[1]),)
Mycelium.factor_message(f::LP113FreeNormal, target::Symbol, polarity, inputs, prior, ps, st) =
    Mycelium.factor_message(as_cluster(f), target, polarity, inputs, prior, (factor = ps,), st)
Mycelium.factor_belief(f::LP113FreeNormal, msgs, ps, st) =
    Mycelium.factor_belief(as_cluster(f), msgs, (factor = ps,), st)
Mycelium.belief_free_energy(f::LP113FreeNormal, b, ps, st) =
    Mycelium.belief_free_energy(as_cluster(f), b, (factor = ps,), st)
Mycelium.local_free_energy(f::LP113FreeNormal, msgs, ps, st) =
    Mycelium._cluster_local_energy(as_cluster(f), msgs, (factor = ps,), st)

# ---------------------------------------------------------------------------
# Fixtures for LP-113 ML-H4(a) (E-step throws on extrapolated point)
# ---------------------------------------------------------------------------
struct LP113DomainUnary <: LenticulumCore.AbstractLenticulumFactor
    err::Any
end
LenticulumCore.channels(::LP113DomainUnary) = (LenticulumCore.Channel(:x, 1),)
LenticulumCore.supported_polarities(::LP113DomainUnary) = (LenticulumCore.Polarity(x = LenticulumCore.Unobserved()),)
LenticulumCore.supports_polarity(::LP113DomainUnary, p::LenticulumCore.Polarity) = p[:x] isa LenticulumCore.Unobserved
LenticulumCore.islearnable(::LP113DomainUnary) = true
Mycelium.uses_cavity(::LP113DomainUnary) = true
function Mycelium.factor_message(f::LP113DomainUnary, ::Symbol, pol, inputs, prior, ps, st)
    only(ps.μ) > 0.35 && throw(f.err)
    return (GaussianBelief(ps.μ, ones(eltype(ps.μ), 1, 1)), st)
end
function Mycelium.local_free_energy(f::LP113DomainUnary, bs, ps, st)
    only(ps.μ) > 0.35 && throw(f.err)
    m = LenticulumCore.belief_mean(bs.x)
    v = LenticulumCore.belief_cov(bs.x)
    return (only(m) - only(ps.μ))^2 / 2 + only(v) / 2, st
end

# ---------------------------------------------------------------------------
# Fixtures for LP-113 ML-H4(b) (JLArray end-to-end EM)
# ---------------------------------------------------------------------------
struct LP113DevLatentNormal <: LenticulumCore.AbstractLenticulumFactor end
LenticulumCore.channels(::LP113DevLatentNormal) = (LenticulumCore.Channel(:x, 1),)
LenticulumCore.islearnable(::LP113DevLatentNormal) = true
function Mycelium.cluster_form(::LP113DevLatentNormal, ps)
    T = eltype(ps.μ)
    like = ps.μ
    A = fill!(similar(like, T, 1, 1), one(T))
    Q = fill!(similar(like, T, 1, 1), one(T))
    logw = fill!(similar(like, T, 1), zero(T))
    Mycelium.ClusterForm((x = A,), reshape(ps.μ, 1, 1), Q, logw, nothing)
end
function MyceliumLearning.m_step(::LP113DevLatentNormal, stats::MomentStats, ps, frozen)
    μ = copyto!(similar(ps.μ), eltype(ps.μ).(stats.m[:, 1] ./ stats.n[1]))
    return (μ = μ,)
end

@testset "LP-113 ML-H3" begin
    # Standalone factor with isfrozen(f) == true and freeze = () alongside an unfrozen factor
    b = GraphBuilder()
    variable!(b, :x, 1)
    variable!(b, :y, 1)
    factor!(b, :frozen, LP113FrozenNormal())
    connect!(b, :frozen, :x, :x)
    factor!(b, :dx, DataFactor(:x, [0.8]))
    connect!(b, :dx, :x, :x; direction = Emitting())
    factor!(b, :free, LP113FreeNormal())
    connect!(b, :free, :x, :y)
    factor!(b, :obs, PriorFactor(:y, Gaussian([0.6], fill(1.0, 1, 1)), _ -> false))
    connect!(b, :obs, :y, :y)
    g = build(b)
    ps0 = (frozen = (μ = [-0.5],), dx = (;), free = (μ = [-0.2],), obs = (;))
    sched = SequentialSchedule(all_tasks(g))
    for accelerate in (false, true)
        ps_out, _, _ = fit_em(g, ps0, (;); schedule = sched, iters = 3, tol = -Inf, accelerate)
        @test ps_out.frozen.μ == ps0.frozen.μ
        @test ps_out.free.μ != ps0.free.μ
    end

    # Batched plate of standalone factors with isfrozen(f) == true and freeze = ()
    bp = GraphBuilder()
    plate!(bp, :rep, 3) do p, i
        variable!(p, :x, 1)
        factor!(p, :frozen, LP113FrozenNormal())
        connect!(p, :frozen, :x, :x)
        factor!(p, :dx, DataFactor(:x, [0.4 * i]); tie = false)
        connect!(p, :dx, :x, :x; direction = Emitting())
    end
    gp = build(bp)
    psp = merge((frozen = (μ = [-0.5],),), NamedTuple(replica_name(:dx, i) => (;) for i in 1:3))
    for accelerate in (false, true)
        ps_out, _, _ = fit_em(gp, psp, (;); schedule = plate_schedule(gp), iters = 3, tol = -Inf, accelerate)
        @test ps_out.frozen.μ == psp.frozen.μ
    end

    # ClusterFactor built via as_cluster with freeze = ()
    bc = GraphBuilder()
    variable!(bc, :x, 1)
    factor!(bc, :c, as_cluster(LP113FrozenNormal()); params = :c)
    connect!(bc, :c, :x, :x)
    factor!(bc, :dx, DataFactor(:x, [0.8]))
    connect!(bc, :dx, :x, :x; direction = Emitting())
    gc = build(bc)
    psc = (c = (factor = (μ = [-0.5],),), dx = (;))
    for accelerate in (false, true)
        ps_out, _, _ = fit_em(gc, psc, (;); schedule = SequentialSchedule(all_tasks(gc)), iters = 3, tol = -Inf, accelerate)
        @test ps_out.c.factor.μ == psc.c.factor.μ
    end

    # Control: freeze = :all on an unfrozen factor still leaves it unchanged
    bf = GraphBuilder()
    variable!(bf, :y, 1)
    factor!(bf, :free, LP113FreeNormal(); freeze = :all)
    connect!(bf, :free, :x, :y)
    factor!(bf, :obs, DataFactor(:y, [0.6]))
    connect!(bf, :obs, :y, :y; direction = Emitting())
    gf = build(bf)
    psf = (free = (μ = [-0.2],), obs = (;))
    for accelerate in (false, true)
        ps_out, _, _ = fit_em(gf, psf, (;); schedule = SequentialSchedule(all_tasks(gf)), iters = 3, tol = -Inf, accelerate)
        @test ps_out.free.μ == psf.free.μ
    end
end

# A frozen and a learnable factor sharing one parameter key (review of Q30b, Codex)
struct TiedNormal <: LenticulumCore.AbstractLenticulumFactor
    frozen::Bool
end
normal(f::TiedNormal) = f.frozen ? LP113FrozenNormal() : LP113FreeNormal()
LenticulumCore.channels(f::TiedNormal) = LenticulumCore.channels(normal(f))
LenticulumCore.islearnable(::TiedNormal) = true
LenticulumCore.isfrozen(f::TiedNormal) = f.frozen
LenticulumCore.supported_polarities(f::TiedNormal) = LenticulumCore.supported_polarities(normal(f))
LenticulumCore.supports_polarity(f::TiedNormal, p::LenticulumCore.Polarity) = LenticulumCore.supports_polarity(normal(f), p)
LenticulumCore.energyspace(f::TiedNormal) = LenticulumCore.energyspace(normal(f))
LenticulumCore.scalarisation(f::TiedNormal) = LenticulumCore.scalarisation(normal(f))
Mycelium.cluster_form(f::TiedNormal, ps) = Mycelium.cluster_form(normal(f), ps)
Mycelium.factor_message(f::TiedNormal, target::Symbol, pol, inputs, prior, ps, st) = Mycelium.factor_message(normal(f), target, pol, inputs, prior, ps, st)
Mycelium.factor_belief(f::TiedNormal, msgs, ps, st) = Mycelium.factor_belief(normal(f), msgs, ps, st)
Mycelium.local_free_energy(f::TiedNormal, msgs, ps, st) = Mycelium.local_free_energy(normal(f), msgs, ps, st)
MyceliumLearning.m_step(f::TiedNormal, stats::MomentStats, ps, fr) = MyceliumLearning.m_step(normal(f), stats, ps, fr)
@testset "LP-113 ML-H3: a key shared with a frozen factor is pinned" begin
    b = GraphBuilder()
    for (name, x, obs, frozen) in ((:held, :x, :dx, true), (:free, :y, :dy, false))
        variable!(b, x, 1)
        factor!(b, name, TiedNormal(frozen); params = :shared)
        connect!(b, name, :x, x)
        factor!(b, obs, DataFactor(x, [0.8]))
        connect!(b, obs, x, x; direction = Emitting())
    end
    g = build(b)
    ps = (shared = (μ = [-0.5],), dx = (;), dy = (;))
    for accelerate in (false, true)
        p = first(fit_em(g, ps, (;); schedule = SequentialSchedule(all_tasks(g)), iters = 3, accelerate))
        @test p.shared.μ == [-0.5]
    end
end

@testset "LP-113 ML-H4" begin
    @testset "ML-H4(a): SQUAREM extrapolated exceptions" begin
    # (a) Exceptions in M-step and E-step at the SQUAREM extrapolated point
    b = GraphBuilder()
    variable!(b, :x, 1)
    factor!(b, :p, LP113FreeNormal())
    connect!(b, :p, :x, :x)
    factor!(b, :obs, PriorFactor(:x, Gaussian([1.0], fill(1.0, 1, 1)), _ -> false))
    connect!(b, :obs, :x, :x)
    gc = cluster(build(b), :c, [:p, :obs])
    ps0 = cluster_parameters(gc, (p = (μ = [-2.0],), obs = (;)))
    sched = SequentialSchedule(all_tasks(gc))

    # Reference plain EM parameters after 1 cycle (2 EM steps)
    p_plain, _, _ = fit_em(gc, ps0, (;); schedule = sched, iters = 2, tol = -Inf, accelerate = false)

    for err in (DomainError(-1.0, "extrapolated M-step"),
                LinearAlgebra.PosDefException(1),
                LinearAlgebra.SingularException(1))
        calls = Ref(0)
        mstep_ext(s, g, p, st) = (calls[] += 1; calls[] == 3 ? throw(err) : em_step(s, g, p, st))
        p_rec, F_rec, _ = fit_em(gc, ps0, (;); schedule = sched, iters = 1, tol = -Inf, accelerate = true, mstep = mstep_ext)
        @test calls[] == 3
        @test p_rec.c.p.μ ≈ p_plain.c.p.μ
        @test F_rec[end] <= F_rec[1]
        # Continues on subsequent cycles
        calls[] = 0
        p_cont, F_cont, _ = fit_em(gc, ps0, (;); schedule = sched, iters = 3, tol = -Inf, accelerate = true, mstep = mstep_ext)
        @test F_cont[end] < F_rec[end]
        @test p_cont.c.p.μ ≈ [1.0] atol = 1e-4
    end

    # Other exceptions at extrapolated M-step still propagate
    for err in (ErrorException("unexpected"), ArgumentError("bad mstep"))
        calls = Ref(0)
        mstep_bad(s, g, p, st) = (calls[] += 1; calls[] == 3 ? throw(err) : em_step(s, g, p, st))
        @test_throws typeof(err) fit_em(gc, ps0, (;); schedule = sched, iters = 1, tol = -Inf, accelerate = true, mstep = mstep_bad)
    end

    # DomainError on a plain EM step still propagates (both accelerate=true and accelerate=false)
    for call_idx in (1, 2)
        calls = Ref(0)
        mstep_plain_err(s, g, p, st) = (calls[] += 1; calls[] == call_idx ? throw(DomainError(-1.0, "plain")) : em_step(s, g, p, st))
        @test_throws DomainError fit_em(gc, ps0, (;); schedule = sched, iters = 1, tol = -Inf, accelerate = true, mstep = mstep_plain_err)
    end
    @test_throws DomainError fit_em(gc, ps0, (;); schedule = sched, iters = 1, tol = -Inf, accelerate = false,
        mstep = (s, g, p, st) -> throw(DomainError(-1.0, "plain")))

    # E-step domain exceptions at extrapolated point discard extrapolation; others propagate
    function dom_estep_graph(err)
        be = GraphBuilder()
        variable!(be, :x, 1)
        factor!(be, :p, LP113DomainUnary(err))
        connect!(be, :p, :x, :x)
        factor!(be, :obs, PriorFactor(:x, Gaussian([0.4], fill(1.0, 1, 1)), _ -> false))
        connect!(be, :obs, :x, :x)
        return build(be)
    end
    # Slow M-step moving halfway toward 0.4 from -1.0:
    # p0 = -1.0, p1 = -0.3, p2 = 0.05 -> r = 0.7, v = -0.35 -> α = -2.0 -> pext = -1.0 + 2.8 - 1.4 = 0.4?
    # Wait: with step 0.35*(0.4 - μ): p0=-1.0, p1=-0.51, p2=-0.1915, r=0.49, v=-0.1715 -> α=-2.857 -> pext > 0.45!
    slow_mstep(s, g, p, st) = (p = (μ = p.p.μ .+ 0.35 .* (0.4 .- p.p.μ),), obs = (;))
    ps_e0 = (p = (μ = [-1.0],), obs = (;))
    for err in (DomainError(-1.0, "estep"),
                LinearAlgebra.PosDefException(1),
                LinearAlgebra.SingularException(1))
        ge = dom_estep_graph(err)
        pe_out, Fe_out, _ = fit_em(ge, ps_e0, (;); schedule = SequentialSchedule(all_tasks(ge)),
            iters = 1, tol = -Inf, accelerate = true, mstep = slow_mstep)
        @test pe_out.p.μ ≈ [-0.1915]
        @test isfinite(Fe_out[end]) && Fe_out[end] < Fe_out[1]
    end
    ge_err = dom_estep_graph(ErrorException("unexpected estep"))
    @test_throws ErrorException fit_em(ge_err, ps_e0, (;); schedule = SequentialSchedule(all_tasks(ge_err)),
        iters = 1, tol = -Inf, accelerate = true, mstep = slow_mstep)
    end

    @testset "ML-H4(b): JLArray EM" begin
    # (b) device-preserving fit_em on JLArrays with allowscalar(false); `_dense`, which materialised
    # views of the flat vector, went with the flat vector (Q37)
    JLArrays.allowscalar(false)

    # End-to-end accelerated EM on JLArray cluster plate
    function dev_em_graph(on_device::Bool)
        bg = GraphBuilder()
        plate!(bg, :rep, 4) do p, i
            variable!(p, :x, 1)
            factor!(p, :p, LP113DevLatentNormal())
            connect!(p, :p, :x, :x)
            m = Float32[0.4f0 * i]
            v = fill(1.0f0, 1, 1)
            obs = PriorFactor(:x, Gaussian(on_device ? JLArray(m) : m, on_device ? JLArray(v) : v), _ -> false)
            factor!(p, :obs, obs; tie = false)
            connect!(p, :obs, :x, :x)
        end
        gc = cluster(build(bg), :rep, :c, [:p]; params = :shared)
        μ0 = Float32[-2.0f0]
        ps = merge((shared = (p = (μ = on_device ? JLArray(μ0) : μ0,),),),
            NamedTuple(replica_name(:obs, i) => (;) for i in 1:4))
        return gc, ps
    end
    gc_h, ps_h = dev_em_graph(false)
    gc_d, ps_d = dev_em_graph(true)
    out_h, Fs_h, _ = fit_em(gc_h, ps_h, (;); schedule = plate_schedule(gc_h), iters = 3, tol = -Inf, accelerate = true)
    out_d, Fs_d, _ = fit_em(gc_d, ps_d, (;); schedule = plate_schedule(gc_d), iters = 3, tol = -Inf, accelerate = true)
    @test out_d.shared.p.μ isa JLArray{Float32, 1}
    @test eltype(Fs_d) === Float32
    @test Array(out_d.shared.p.μ) ≈ out_h.shared.p.μ rtol = 1e-5
    @test Fs_d ≈ Fs_h rtol = 1e-5
    # Verify SQUAREM extrapolation actually succeeded (plain EM reaches only 0.953125 after 3*2=6 steps)
    @test Array(out_d.shared.p.μ) ≈ Float32[1.0] atol = 1e-4
    end
end

@testset "LP-113 ML-H5" begin
    for (b, T) in (
        (GaussianBelief([1.0], fill(0.0, 1, 1), true), Float64),
        (GaussianBelief(Float32[1.0, -2.0], Float32[2.0 0.0; 0.0 0.0], true), Float32),
        (GaussianBelief(Float32[1.0, -2.0], Diagonal(Float32[2.0, 0.0]), true), Float32),
        (GaussianBelief([1.0], fill(2.0, 1, 1), false), Float64),
    )
        r = MyceliumLearning._restore_message(MyceliumLearning._pack_message(b), b)
        @test r isa GaussianBelief
        @test r.improper === b.improper
        @test eltype(r.η) === T
        @test eltype(r.Λ) === T
        @test (r.Λ isa Diagonal) === (b.Λ isa Diagonal)
        @test r.η == b.η
        @test r.Λ == b.Λ
    end

    # ForwardDiff Dual coordinates preserve improper flag and Dual element type
    b_imp = GaussianBelief(Float32[1.0, -2.0], Float32[2.0 0.0; 0.0 0.0], true)
    x_dual = ForwardDiff.Dual.(MyceliumLearning._pack_message(b_imp), 1.0f0)
    r_dual = MyceliumLearning._restore_message(x_dual, b_imp)
    @test r_dual.improper === true
    @test eltype(r_dual.η) === eltype(x_dual)
    @test eltype(r_dual.Λ) === eltype(x_dual)
end

# ---------------------------------------------------------------------------
# Q37: the limits the review of Q30b left in SQUAREM (LP-113)
# ---------------------------------------------------------------------------
struct LP113Quadratic <: LenticulumCore.AbstractLenticulumFactor end
LenticulumCore.channels(::LP113Quadratic) = ()
LenticulumCore.islearnable(::LP113Quadratic) = true
Mycelium.local_free_energy(::LP113Quadratic, b, ps, st) = (sum(abs2, Array(ps.x)), st)

@testset "LP-113 Q37" begin
    # (1) each leaf keeps its type: a frozen Float32 leaf (and its -0.0) and a learnable Float32 leaf
    # next to a Float64 one, in one cluster
    function mixed_cluster(held)
        b = GraphBuilder()
        variable!(b, :x, 1)
        variable!(b, :y, 1)
        factor!(b, :held, held)
        connect!(b, :held, :x, :x)
        factor!(b, :free, LP113FreeNormal())
        connect!(b, :free, :x, :y)
        factor!(b, :obs, PriorFactor(:y, Gaussian([1.0], fill(1.0, 1, 1)), _ -> false))
        connect!(b, :obs, :y, :y)
        # an observation of :x too, so a learnable `held` moves (review of Q37, Codex 6)
        factor!(b, :obsx, PriorFactor(:x, Gaussian([0.5], fill(1.0, 1, 1)), _ -> false))
        connect!(b, :obsx, :x, :x)
        return cluster(build(b), :c, [:held, :free])
    end
    g = mixed_cluster(LP113FrozenNormal())
    p0 = cluster_parameters(g, (held = (μ = Float32[-0.0],), free = (μ = [-2.0],), obs = (;), obsx = (;)))
    for accelerate in (false, true)
        p, _ = fit_em(g, p0, (;); schedule = SequentialSchedule(all_tasks(g)), iters = 2, tol = -Inf, accelerate)
        @test p.c.held.μ isa Vector{Float32}
        @test isequal(p.c.held.μ, Float32[-0.0])
        @test p.c.free.μ isa Vector{Float64}
    end
    g = mixed_cluster(LP113FreeNormal())
    p0 = cluster_parameters(g, (held = (μ = Float32[-1.0],), free = (μ = [-2.0],), obs = (;), obsx = (;)))
    for accelerate in (false, true)
        p, _ = fit_em(g, p0, (;); schedule = SequentialSchedule(all_tasks(g)), iters = 2, tol = -Inf, accelerate)
        @test p.c.held.μ isa Vector{Float32}
        @test p.c.held.μ != p0.c.held.μ
        @test p.c.free.μ isa Vector{Float64}
    end

    # the norms do not underflow or overflow where ‖r‖/‖v‖ is representable, and an unchanged leaf at
    # floatmax stays finite (review of Q37, Codex 1 and 2)
    b = GraphBuilder()
    factor!(b, :f, LP113Quadratic())
    g1 = build(b)
    for x in (Float32[1f-30], Float32[1f20])
        halve1(s, g, p, st) = (f = (x = p.f.x .* 0.5f0, held = p.f.held),)
        p, _ = fit_em(g1, (f = (x = x, held = Float32[floatmax(Float32)]),), (;);
            schedule = SequentialSchedule(all_tasks(g1)), iters = 1, accelerate = true, mstep = halve1)
        @test p.f.x == Float32[0]                     # α = −2 lands on the minimum
        @test p.f.held == Float32[floatmax(Float32)]
    end

    # (2) a host leaf and a device leaf in one graph: SQUAREM does not scalar-index
    JLArrays.allowscalar(false)
    b = GraphBuilder()
    factor!(b, :host, LP113Quadratic())
    factor!(b, :dev, LP113Quadratic())
    g = build(b)
    halve(s, g, p, st) = (host = (x = p.host.x .* 0.5f0,), dev = (x = p.dev.x .* 0.5f0,))
    ps = (host = (x = Float32[-2],), dev = (x = JLArray(Float32[-3]),))
    p, F = fit_em(g, ps, (;); schedule = SequentialSchedule(all_tasks(g)), iters = 1, accelerate = true, mstep = halve)
    @test p.host.x isa Vector{Float32}
    @test p.dev.x isa JLArray{Float32,1}
    # θ₀ = (-2, -3), θ₁ = θ₀/2, θ₂ = θ₀/4: α = -2 and the extrapolation lands on the minimum
    @test p.host.x == Float32[0] && Array(p.dev.x) == Float32[0]
    @test eltype(F) === Float32 && F[end] == 0

    # (3) after a rejected extrapolation the next E-step starts from the plain step's messages:
    # one sweep per E-step, the extrapolated M-step throws
    b = GraphBuilder()
    variable!(b, :x, 1)
    factor!(b, :obs, PriorFactor(:x, Gaussian([1.0], fill(1.0, 1, 1)), _ -> false))
    connect!(b, :obs, :x, :x)
    factor!(b, :p, LP113FreeNormal())
    connect!(b, :p, :x, :x)
    g = build(b)
    sched = SequentialSchedule(all_tasks(g))
    p0 = (obs = (;), p = (μ = [-2.0],))
    function cavity_at_next_plain_step(accelerate)
        calls, seen = Ref(0), Ref{Any}(nothing)
        store = MessageStore(g)
        for _ in 1:3
            sweep!(store, g, sched, p0, (;))
        end
        function mstep(s, g, p, st)
            calls[] += 1
            accelerate && calls[] == 3 && throw(DomainError(only(p.p.μ)))
            calls[] == (accelerate ? 4 : 3) && (seen[] = belief_mean(Mycelium.messages_into(s, g, 1).x))
            return merge(p, (p = (μ = (p.p.μ .+ 1.0) ./ 2,),))
        end
        fit_em(g, p0, (;); schedule = sched, store, sweeps = 1, iters = accelerate ? 2 : 3, tol = -Inf,
            accelerate, mstep)
        return seen[]
    end
    @test cavity_at_next_plain_step(true) == cavity_at_next_plain_step(false)

    # ... and an AndersonSchedule's memory is put back with the messages, so the next sweep after a
    # rejection equals plain EM's (review of Q37, Codex 5)
    function after_rejection(accelerate)
        store = MessageStore(g)
        asched = AndersonSchedule(sched)
        for _ in 1:3
            sweep!(store, g, asched, p0, (;))
        end
        calls = Ref(0)
        function mstep(s, g, p, st)
            calls[] += 1
            accelerate && calls[] == 3 && throw(DomainError(only(p.p.μ)))
            return merge(p, (p = (μ = (p.p.μ .+ 1.0) ./ 2,),))
        end
        cache = MyceliumLearning.init(EMProblem(g, p0, (;)), EM(asched; sweeps = 1, accelerate, mstep);
            store, iters = 5, tol = -Inf)
        MyceliumLearning.step!(cache)
        accelerate || MyceliumLearning.step!(cache)
        hist = length(asched.memory[store].X)
        sweep!(store, g, asched, cache.ps, (;))
        return hist, belief_mean(Mycelium.messages_into(store, g, 1).x), cache.ps.p.μ
    end
    @test after_rejection(true) == after_rejection(false)
end
