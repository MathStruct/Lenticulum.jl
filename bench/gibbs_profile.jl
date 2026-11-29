# Where a Gibbs sweep spends its time, on a switching chain: x_{t+1} = x_t + u_t + noise, u_t a
# binary switch with offsets {0, δ} (`SwitchingConstraintFactor`), observed through o_t = x_t + noise.
# The switches k_t are sampled, the states integrated out (Rao-Blackwellised `GibbsSampler`).
# Prints, per chain length: one `gibbs_sweep!` (best of 3), its allocations, and the split of one
# update into `reset!`, `propagate!`, `marginal` and `sample_belief`; the number of message tasks a
# full rerun computes per update against the number on the path between two successive switches
# (what an incremental rerun would need; counted from the structure, not run). Then profiles sweeps
# at the largest T and writes a flat profile with C frames to `~/.cache/lenticulum/gibbs_profile/`
# (or `$OUT`), and the share of samples in dynamic dispatch (`ijl_apply_generic`).
# Recorded in `lib/Mycelium.jl/src/sampling.md`, "Where a Gibbs sweep spends its time".
# Run:  julia --project=bench bench/gibbs_profile.jl        (TS="25,50,100,200" to choose lengths)
# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs it with T = 2 and 3, one timed run and one profiled sweep.

@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()

@isdefined(SMOKE) || const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, Printf, Profile
import LuxCore

const d = 2
const Id = Matrix(1.0I, d, d)

function switching_chain(T::Int; rng = Xoshiro(1))
    b = GraphBuilder()
    for t in 1:T
        variable!(b, Symbol(:x, t), d); variable!(b, Symbol(:o, t), d)
    end
    for t in 1:(T-1)
        variable!(b, Symbol(:u, t), d); variable!(b, Symbol(:k, t), 2)
    end
    factor!(b, :prior, GaussianPrior(:x1, zeros(d), Id))
    connect!(b, :prior, :x1, :x1; direction = Bidirectional())
    δ = [1.0, -0.5]
    xs = [zeros(d)]
    for t in 1:(T-1)
        push!(xs, xs[end] .+ (rand(rng) < 0.3 ? δ : zeros(d)) .+ 0.1 .* randn(rng, d))
    end
    for t in 1:T
        ob, dat = Symbol(:obs, t), Symbol(:data, t)
        factor!(b, dat, DataFactor(Symbol(:o, t), xs[t] .+ 0.2 .* randn(rng, d)))
        factor!(b, ob, LinearConstraintFactor((o = d, x = d), d; noise = 0.04))
        connect!(b, dat, Symbol(:o, t), Symbol(:o, t); direction = Emitting())
        connect!(b, ob, :o, Symbol(:o, t); direction = Absorbing())
        connect!(b, ob, :x, Symbol(:x, t))
    end
    for t in 1:(T-1)
        dyn, sw = Symbol(:dyn, t), Symbol(:sw, t)
        factor!(b, dyn, LinearConstraintFactor((y = d, x = d, u = d), d; noise = 0.01))
        connect!(b, dyn, :y, Symbol(:x, t + 1)); connect!(b, dyn, :x, Symbol(:x, t)); connect!(b, dyn, :u, Symbol(:u, t))
        factor!(b, sw, SwitchingConstraintFactor((u = d,), 2, d; noise = 1e-3))
        connect!(b, sw, :u, Symbol(:u, t)); connect!(b, sw, :k, Symbol(:k, t))
    end
    g = build(b)
    ps = LuxCore.initialparameters(Xoshiro(0), g)
    upd = Dict{Symbol,Any}()
    for t in 1:T
        upd[Symbol(:obs, t)] = (A = (o = Id, x = -Id), c = zeros(d))
    end
    for t in 1:(T-1)
        upd[Symbol(:dyn, t)] = (A = (y = Id, x = -Id, u = -Id), c = zeros(d))
        upd[Symbol(:sw, t)] = (A = (u = Id,), b = [zeros(d) δ], logw = log.([0.7, 0.3]))
    end
    ps = merge(ps, NamedTuple(upd))
    return g, ps, Tuple(Symbol(:k, t) for t in 1:(T-1))
end

# One update of `gibbs_sweep!`, split into its steps (the body of `Mycelium._conditional!` and the draw).
function split_update!(state, sampler, vid, ps, st, rng, acc)
    s = state.store
    t0 = time_ns(); delete!(s.pins, vid); reset!(s)
    t1 = time_ns(); r = propagate!(s, sampler.graph, sampler.schedule, ps, st)
    t2 = time_ns(); b = marginal(s, sampler.graph, vid)
    t3 = time_ns(); s.pins[vid] = sample_belief(rng, b)
    t4 = time_ns()
    acc .+= (t1 - t0, t2 - t1, t3 - t2, t4 - t3) ./ 1e9
    return r[2]
end

Ts = SMOKE ? [2, 3] : parse.(Int, split(get(ENV, "TS", "25,50,100,200"), ","))
reps = SMOKE ? 1 : 3
println("switching chain, d = $d: one gibbs_sweep! (best of $reps)\n")
@printf("%6s %8s %8s %12s %14s %10s %10s %10s %10s %14s\n", "T", "factors", "tasks", "sweep (ms)", "alloc (MiB)",
        "reset %", "propag %", "marg %", "draw %", "tasks/update")
local g, ps, sampler, state, st
for T in Ts
    global g, ps, ks = switching_chain(T)
    global sampler = GibbsSampler(g, ks)
    rng = Xoshiro(2)
    global state, st = gibbs_init(sampler, ps, NamedTuple(); rng)
    st = gibbs_sweep!(state, sampler, ps, st; rng)                 # compile
    ts = minimum(_ -> (GC.gc(); @elapsed(gibbs_sweep!(state, sampler, ps, st; rng))), 1:reps)
    a = @allocated gibbs_sweep!(state, sampler, ps, st; rng)
    acc = zeros(4)
    for vid in sampler.sampled; st = split_update!(state, sampler, vid, ps, st, rng, acc); end
    sh = 100 .* acc ./ sum(acc)
    nt = length(tasks(sampler.schedule))
    @printf("%6d %8d %8d %12.2f %14.2f %10.1f %10.1f %10.1f %10.1f %14d\n", T, length(g.factors), nt, ts * 1e3,
            a / 2^20, sh..., nt)
end
# k_{t-1} → sw → u → dyn → x_t → dyn → u → sw → k_t: the messages toward k_t that change when
# k_{t-1} is redrawn, in the scan order t = 1, 2, ….
println("\nmessages on the path between successive switches: 8 (from the structure; an incremental rerun's need)")

out = get(ENV, "OUT", SMOKE ? mktempdir() : joinpath(homedir(), ".cache", "lenticulum", "gibbs_profile")); mkpath(out)
Profile.clear(); Profile.init(n = (SMOKE ? 10^4 : 10^7), delay = 0.0001)
rng = Xoshiro(3)
@profile for _ in 1:(SMOKE ? 1 : 5); global st = gibbs_sweep!(state, sampler, ps, st; rng); end
open(io -> Profile.print(IOContext(io, :displaysize => (10000, 250)); format = :flat, C = true, sortedby = :count,
                         mincount = 10), joinpath(out, "flat.txt"), "w")
open(io -> Profile.print(IOContext(io, :displaysize => (10000, 250)); C = true, mincount = 30, noisefloor = 2),
     joinpath(out, "tree.txt"), "w")
# Shares of the samples taken inside `gibbs_sweep!` (the idle interactive thread is left out). Without
# metadata, each sample is its frames followed by one 0.
data = Profile.fetch(include_meta = false)
ldict = Profile.getdict(data)
frames(name) = Set(k for (k, fs) in ldict if any(f -> f.func === name, fs))
samples = let out = Vector{Vector{UInt64}}(), cur = UInt64[]
    for ip in data
        if ip == 0; push!(out, cur); cur = UInt64[]; else; push!(cur, ip); end
    end
    out
end
work = filter(smp -> any(in(frames(:gibbs_sweep!)), smp), samples)
share(name) = (fs = frames(name); 100 * count(smp -> any(in(fs), smp), work) / max(length(work), 1))
@printf("\nprofile of %d sweeps at T = %d: %d samples in gibbs_sweep!; with a frame in\n", SMOKE ? 1 : 5, last(Ts), length(work))
for (name, what) in ((:ijl_apply_generic, "dynamic dispatch"), (:jl_f__compute_sparams, "static parameters computed at run time"),
                     (:ijl_gc_collect, "garbage collection"), (:svdvals, "svdvals (the rank checks)"),
                     (:_split_moments, "_split_moments (input moments)"), (:grow_to!, "grow_to! (collecting the input parts)"),
                     (:cholesky, "cholesky"), (:reset!, "reset!"))
    @printf("  %-40s %5.1f %%\n", what, share(name))
end
println("profiles in $out")
