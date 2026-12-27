# Where the time and the allocations of the three paths go (Q14), one warm workload each:
#   A  one sequential sweep of belief propagation over a Kalman chain of 800 steps (`kalman_chain.jl`)
#   B  a query of an implicit relation and its gradient: a DEQ z = tanh(Wz + Ux + b) with 32 states, solved for z, and ∂‖z‖²/2 in x and the parameters by Zygote
#   C  `fit_em` on a plate of 1000 regime factors (a mixture of two regressions), 5 iterations
# Prints for each: time and allocation of one run; the shares of the samples by what the innermost frame does; the functions of `lib/` with the most samples below them, and with the most in
# them or in what they call outside `lib/`; and the allocated bytes by type and by the innermost frame in `lib/`. Flat and tree profiles go to `~/.cache/lenticulum/path_profiles/` (or `$OUT`).
# One thread. Recorded in `bench/path_profiles.md`.
#
# Run:  julia --project=bench bench/path_profiles.jl [A B C]
# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs all three at the smallest sizes.
@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
include(joinpath(@__DIR__, "kalman_chain.jl"))
using ImplicitLayers, DifferentiationInterface, Zygote, Profile, Printf
using ADTypes: AutoZygote

function path_a()
    g, ps, st = chain(SMOKE ? 2 : 800); schedule = SequentialSchedule(tasks(tree_schedule(g))); store = MessageStore(g)
    return () -> sweep!(store, g, schedule, ps, st)
end

struct TanhCell <: LuxCore.AbstractLuxLayer; n::Int; end
LuxCore.initialparameters(rng::AbstractRNG, c::TanhCell) = (W = randn(rng, c.n, c.n) .* (0.5 / sqrt(c.n)), U = randn(rng, c.n, c.n) ./ sqrt(c.n), b = randn(rng, c.n) ./ 4)
LuxCore.initialstates(::AbstractRNG, ::TanhCell) = NamedTuple()
(c::TanhCell)(inp, ps, st) = (tanh.(ps.W * inp[1] .+ ps.U * inp[2] .+ ps.b), st)
function path_b()
    n = SMOKE ? 4 : 32; f = DEQFactor(TanhCell(n), (x = n, z = n); solver = BroydenSolver(tol = 1e-10, maxiters = 500))
    ps, st = LuxCore.setup(Xoshiro(1), f); x = randn(Xoshiro(2), n)
    loss(x, ps) = sum(abs2, first(solve_state(f, x, ps, st; ad = AutoZygote()))) / 2
    return () -> Zygote.gradient(loss, x, ps)
end

function path_c()
    N = SMOKE ? 4 : 1000; rng = Xoshiro(11); k = rand(rng, 1:2, N); x = 6 .* rand(rng, N) .- 3
    y = [1.0, -1.0][k] .* x .+ [0.0, 0.5][k] .+ [0.2, 0.5][k] .* randn(rng, N); b = GraphBuilder()
    plate!(b, :points, N) do p, i
        variable!(p, :x, 1); variable!(p, :y, 1); variable!(p, :k, 2)
        factor!(p, :dx, DataFactor(:x, [x[i]])); factor!(p, :dy, DataFactor(:y, [y[i]])); factor!(p, :reg, RegimeFactor((y = 1, x = 1), 2, 1; learn_noise = true, output = :y))
        connect!(p, :dx, :x, :x; direction = Emitting()); connect!(p, :dy, :y, :y; direction = Emitting())
        connect!(p, :reg, :y, :y); connect!(p, :reg, :x, :x); connect!(p, :reg, :k, :k)
    end
    g = build(b); schedule = plate_schedule(g); start, st = LuxCore.setup(rng, g)
    ps = merge(start, (reg = (A = (x = reshape([-0.5, 0.5], 1, 1, 2),), b = zeros(1, 2), logw = log.([0.5, 0.5]), L = zeros(1, 1, 2)),))
    return () -> fit_em(g, ps, st; schedule, iters = SMOKE ? 1 : 5, tol = 0.0)
end

const LIB = joinpath(dirname(@__DIR__), "lib")
inlib(f) = occursin(LIB, string(f.file)) || occursin(r"(^|/)lib/[A-Za-z]+\.jl/", string(f.file))
label(f) = string(f.func, "  ", replace(string(f.file), r".*/lib/" => ""), ":", f.line)
place(f) = string(f.func, "  ", basename(string(f.file)))
# what the innermost frames do; the first rule that matches from the leaf outwards among the frames that are not Julia code decides
function kind(frames)
    # a collection, not an allocation: `jl_gc_small_alloc` and its like begin with `gc_` too (LP-124, 59)
    any(f -> occursin(r"gc_collect|gc_mark|gc_sweep|gc_drain|sweep_|mark_queue|mark_loop|run_finalizers", string(f.func)) && f.from_c, frames) && return "garbage collection"
    for f in frames
        name = string(f.func)
        f.from_c || return "Julia code"
        occursin(r"openblas|blas|lapack|_kernel|d(gemm|potr|trs|syrk)"i, name * string(f.file)) && return "BLAS and LAPACK"
        occursin(r"apply_generic|jl_typemap|jl_mt_|lookup_generic|jl_gf_|jl_f_invokelatest", name) && return "dynamic dispatch"
        occursin(r"infer|typeinf|jl_compile|llvm"i, name) && return "compilation"
        occursin(r"alloc|gc_|malloc|free|genericmemory", name) && return "allocation"
        occursin(r"sparams|jl_apply_type|inst_datatype|jl_new_struct|jl_type|subtype|jl_isa|jl_egal|jl_f_", name) && return "types and tuples at run time"
    end
    return "other C code"
end
function table(title, counts, total; n = 10)
    println("\n$title\n")
    for (k, v) in first(sort(collect(counts); by = p -> -p.second), n); @printf("%6.1f %%  %s\n", 100v / total, k); end
end
bump!(d, k, v = 1) = (d[k] = get(d, k, 0) + v)

function profile(name, run, out)
    run(); GC.gc(); t = minimum(@elapsed(run()) for _ in 1:(SMOKE ? 1 : 5)); bytes = @allocated run()
    @printf("\n## Path %s: %.2f ms, %.2f MiB\n", name, 1e3t, bytes / 2^20)
    reps = SMOKE ? 1 : max(1, ceil(Int, 6 / t))                                 # 6 s of samples
    Profile.clear(); Profile.init(n = SMOKE ? 10^4 : 10^7, delay = 0.001); @profile for _ in 1:reps; run(); end
    data = Profile.fetch(include_meta = false); dict = Profile.getdict(data)
    kinds, below, own, runtime = Dict{String,Int}(), Dict{String,Int}(), Dict{String,Int}(), Dict{String,Int}(); total = 0; stack = Base.StackTraces.StackFrame[]
    for ip in data
        if ip != 0
            append!(stack, dict[ip]); continue
        end
        lib = filter(inlib, stack)
        if !isempty(lib)
            total += 1; what = kind(stack); bump!(kinds, what); bump!(own, place(first(lib)))
            what in ("dynamic dispatch", "types and tuples at run time") && bump!(runtime, label(first(lib)))
            foreach(k -> bump!(below, k), unique(place.(lib)))
        end
        empty!(stack)
    end
    table("What the innermost frame does ($total samples)", kinds, max(total, 1)); table("Functions of lib/, with everything below them", below, max(total, 1); n = 16)
    table("Innermost function of lib/, with what it calls outside", own, max(total, 1); n = 12)
    table("Lines of lib/ below which dispatch or run-time types take the time", runtime, max(total, 1); n = 10)
    Profile.Allocs.clear(); Profile.Allocs.@profile sample_rate = (SMOKE ? 1.0 : min(1.0, 2e8 / max(bytes, 1) / 100)) run()
    allocs = Profile.Allocs.fetch().allocs; types, places = Dict{String,Int}(), Dict{String,Int}(); size_ = 0
    for a in allocs
        i = findfirst(inlib, a.stacktrace); size_ += a.size; bump!(types, first(string(a.type), 90), a.size); i === nothing || bump!(places, label(a.stacktrace[i]), a.size)
    end
    table("Allocated bytes by type ($(length(allocs)) sampled)", types, max(size_, 1); n = 8); table("Allocated bytes by the innermost line of lib/", places, max(size_, 1); n = 10)
    for (format, kw) in ((:flat, (; sortedby = :count, mincount = 5)), (:tree, (; mincount = 20, noisefloor = 2)))
        open(io -> Profile.print(IOContext(io, :displaysize => (10000, 250)); format, C = true, kw...), joinpath(out, "$name-$format.txt"), "w")
    end
end

function main()
    BLAS.set_num_threads(1)
    out = get(ENV, "OUT", SMOKE ? mktempdir() : joinpath(homedir(), ".cache", "lenticulum", "path_profiles")); mkpath(out)
    for (name, make) in (("A", path_a), ("B", path_b), ("C", path_c)); (isempty(ARGS) || name in ARGS) && profile(name, make(), out); end
    println("\nprofiles in $out")
end
main()
