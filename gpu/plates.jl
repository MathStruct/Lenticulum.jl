# Plates on a CUDA GPU (I32): does the time of a block message grow with the number of replicas?
#
#     julia --project=gpu gpu/plates.jl                        # full sizes, about 20 min on an RTX 3080
#     LENTICULUM_SMOKE=true julia --project=gpu gpu/plates.jl
#
# Models, each a plate of n replicas swept once by `plate_schedule`:
#   fa      factor analysis, x = W z + c + ε with z of dimension d ÷ 2 (at least 1) and x of dimension d;
#   chains  n independent Kalman chains of STEPS steps, state and observation of dimension d.
# Variants of `fa`, for what a replica may have of its own:
#   shared    the data in one matrix (`InputFactor`), one prior;
#   data      a `DataFactor` with an array of its own per replica;
#   arrays    equal priors, but separate arrays per replica;
#   precision a different prior covariance per replica, so that the messages have a precision each. Also for
#             `chains`, where, unlike in `fa`, later messages are computed from such a block.
# Parts (Markdown on stdout and in ~/.cache/lenticulum/gpu/plates-<date>.md):
#   1. one sweep, CPU and CUDA; 2. the message lik → z alone; 3. the variants; 4. kernels and copies per message
#   (`CUDA.@profile`); 5. where the reads to the host come from, those that grow with n.
# A time is the median of up to 200 samples in about 1 s (at least 5), with the quartiles; each sample
# ends in `CUDA.synchronize()`. Building the graph and moving it to the device are not timed in it.
# The device's messages are compared with the CPU's in every case. Results: `gpu/device_benchmarks.md`.

using CUDA, LinearAlgebra, Printf, Random, Dates, Statistics, Adapt
using LenticulumCore, Mycelium, Lenticulum

CUDA.functional() || error("gpu/plates.jl needs a working CUDA device")
CUDA.allowscalar(false)
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const STEPS = 4
const SECONDS, SAMPLES, LEAST = SMOKE ? (0.02, 3, 1) : (1.0, 200, 5)
const OUT = IOBuffer()
emit(s) = (println(s); flush(stdout); println(OUT, s))

# Models ------------------------------------------------------------------------------------------
function parameters(g, known)
    ks = Mycelium.parameter_keys(g)
    return NamedTuple{ks}(map(k -> get(known, k, (;)), ks))
end

function fa(d, n, ::Type{T}; variant = :shared) where {T}
    k, rng, b = max(1, d ÷ 2), Xoshiro(d), GraphBuilder()
    X, W, c = randn(rng, T, d, n), randn(rng, T, d, k), randn(rng, T, d)
    μ, Σ = zeros(T, k), Matrix{T}(I, k, k)
    plate!(b, :obs, n) do p, i
        variable!(p, :z, k); variable!(p, :x, d)
        prior = variant === :arrays ? GaussianPrior(:z, copy(μ), copy(Σ)) :
                variant === :precision ? GaussianPrior(:z, μ, T(1 + i / n) * Σ) : GaussianPrior(:z, μ, Σ)
        factor!(p, :prior, prior)
        factor!(p, :lik, LinearConstraintFactor((x = d, z = k), d; noise = T(0.7)))
        factor!(p, :data, variant === :data ? DataFactor(:x, X[:, i]) : InputFactor(:x, i))
        connect!(p, :prior, :z, :z); connect!(p, :lik, :z, :z)
        connect!(p, :lik, :x, :x; direction = Absorbing()); connect!(p, :data, :x, :x; direction = Emitting())
    end
    g = build(b)
    ps = parameters(g, Dict(:lik => (A = (x = Matrix{T}(I, d, d), z = -W), c = c)))
    return g, ps, variant === :data ? (;) : (data = X,)
end

function chains(d, n, ::Type{T}; variant = :shared) where {T}
    rng, b, Id = Xoshiro(d), GraphBuilder(), Matrix{T}(I, d, d)
    A = T.(Matrix(qr(randn(rng, d, d)).Q) * 0.95)
    μ = zeros(T, d)
    plate!(b, :chains, n) do p, i
        for t in 1:STEPS
            x, y = Symbol(:x, t), Symbol(:y, t)
            variable!(p, x, d); variable!(p, y, d)
            if t == 1
                factor!(p, :prior, GaussianPrior(:x, μ, variant === :precision ? T(1 + i / n) * Id : Id)); connect!(p, :prior, :x, x)
            else
                dyn = Symbol(:dyn, t)
                factor!(p, dyn, LinearConstraintFactor((x = d, z = d), d; noise = T(0.1)); params = :dyn)
                connect!(p, dyn, :x, Symbol(:x, t - 1)); connect!(p, dyn, :z, x)
            end
            lik, data = Symbol(:lik, t), Symbol(:data, t)
            factor!(p, lik, LinearConstraintFactor((x = d, y = d), d; noise = T(0.5)); params = :lik)
            connect!(p, lik, :x, x); connect!(p, lik, :y, y; direction = Absorbing())
            factor!(p, data, InputFactor(:y, i)); connect!(p, data, :y, y; direction = Emitting())
        end
    end
    g = build(b)
    ps = parameters(g, Dict(:dyn => (A = (x = A, z = -Id), c = zeros(T, d)), :lik => (A = (x = Id, y = -Id), c = zeros(T, d))))
    return g, ps, NamedTuple(Symbol(:data, t) => randn(rng, T, d, n) for t in 1:STEPS)
end

# Running -----------------------------------------------------------------------------------------
struct Case
    g::Any; ps::Any; st::Any; sched::Any; store::Any
end
function Case(g, ps, data)
    c = Case(g, ps, isempty(data) ? (;) : with_data(g, (;); data...), plate_schedule(g), MessageStore(g))
    foreach(_ -> sweep(c), 1:2)          # compiled, and every residual has an old message to compare with
    return c
end
device(g, ps, data) = Case(adapt(CuArray, (g, ps))..., map(CuArray, data))
sweep(c, sched = c.sched) = sweep!(c.store, c.g, sched, c.ps, c.st)

name(c, grp) = (e = c.g.edges[first(grp).edge]; f = String(c.g.factors[e.factor].params);
                first(grp).kind === :to_variable ? "$f → $(e.channel)" : "$(e.channel) → $f")
only_group(c, i) = PlateSchedule(c.sched.groups[i:i], c.sched.plans[i:i], c.sched.hybrid, c.sched.graph)
group(c, label) = only_group(c, findfirst(g -> name(c, g) == label, c.sched.groups))

function samples(f, sync)
    f(); sync(); ts = Float64[]; t0 = time()
    while length(ts) < LEAST || (length(ts) < SAMPLES && time() - t0 < SECONDS)
        push!(ts, @elapsed (f(); sync()))
    end
    return 1e3 .* ts
end
show_time(ts) = @sprintf("%.3g (%.3g–%.3g)", quantile(ts, (0.5, 0.25, 0.75))...)
cpu_time(f) = samples(f, () -> nothing)
gpu_time(f) = samples(f, CUDA.synchronize)

# The largest relative difference (max norm, one number per array) over all message blocks; NaN counts as Inf.
arrays(b::GaussianBlock) = b.Λ isa AbstractMatrix ? (Array(b.η), Array(b.Λ)) : (Array(b.η), reduce(hcat, map(Array, b.Λ)))
arrays(b::PointBlock) = (Array(b.X),)
function difference(a, b)
    worst, compared = 0.0, 0
    for dir in (:to_variable, :to_factor), r in eachindex(getfield(a.store, dir).rows)
        x, y = Mycelium._row_block(getfield(a.store, dir), r), Mycelium._row_block(getfield(b.store, dir), r)
        x isa Union{GaussianBlock,PointBlock} || continue
        typeof(x).name === typeof(y).name || error("row $r: $(typeof(x)) on the CPU, $(typeof(y)) on the device")
        for (u, v) in zip(arrays(x), arrays(y))
            δ = maximum(abs, u .- v) / max(maximum(abs, u), floatmin(eltype(u)))
            worst = max(worst, isnan(δ) ? Inf : Float64(δ)); compared += 1
        end
    end
    compared > 0 || error("no block was compared")
    return worst
end
tidy() = (GC.gc(); CUDA.reclaim())

emit("# Plates on a GPU, $(Dates.format(now(), "yyyy-mm-dd HH:MM"))\n")
emit("GPU: $(CUDA.name(CUDA.device())); CUDA runtime $(CUDA.runtime_version()); CPU: $(Sys.cpu_info()[1].model), " *
     "$(Threads.nthreads()) Julia threads, BLAS threads $(BLAS.get_num_threads()); Julia $(VERSION); smoke = $SMOKE\n")
emit("Times in ms: median (lower–upper quartile).\n")

# 1 and 2 -----------------------------------------------------------------------------------------
const DS = SMOKE ? (2,) : (2, 8, 32, 64)
const RUNS = ((fa, "lik → z", SMOKE ? (3,) : (10, 100, 1000, 10_000, 100_000)),
              (chains, "lik → x", SMOKE ? (3,) : (10, 100, 1000, 10_000)))   # 10⁵ chains: about 20 GB, and not done after 9 minutes
for (model, message, ns) in RUNS
    emit("\n## $model: one sweep, and the message `$message` alone\n")
    emit("| T | d | n | build, s | sweep CPU | sweep CUDA | CUDA/CPU | message CPU | message CUDA | CUDA/CPU | rel. difference |")
    emit("|---|---|---|---|---|---|---|---|---|---|---|")
    for T in (Float32, Float64), d in DS, n in ns
        tb = @elapsed (built = model(d, n, T))
        h, c = Case(built...), device(built...)
        δ = difference(h, c)
        a, b = cpu_time(() -> sweep(h)), gpu_time(() -> sweep(c))
        gh, gc = group(h, message), group(c, message)
        ma, mb = cpu_time(() -> sweep(h, gh)), gpu_time(() -> sweep(c, gc))
        emit("| $T | $d | $n | $(@sprintf("%.2g", tb)) | $(show_time(a)) | $(show_time(b)) | $(@sprintf("%.2g", median(b) / median(a))) | " *
             "$(show_time(ma)) | $(show_time(mb)) | $(@sprintf("%.2g", median(mb) / median(ma))) | $(@sprintf("%.1e", δ)) |")
        tidy()
    end
end

# 3 -----------------------------------------------------------------------------------------------
const VARIANTS = (:shared, :arrays, :data, :precision)
const CASES = (((fa, v) for v in VARIANTS)..., (chains, :precision))
emit("\n## What a replica has of its own: one sweep\n")
emit("| model, variant | T | d | n | CPU | CUDA | CUDA/CPU | rel. difference |")
emit("|---|---|---|---|---|---|---|---|")
for (model, variant) in CASES, T in (Float32, Float64), d in (SMOKE ? (2,) : (8, 64)), n in (SMOKE ? (3,) : (10, 100, 1000, 10_000))
    model === chains && n > 1000 && continue         # minutes per sweep on the device
    built = model(d, n, T; variant)
    h, c = Case(built...), device(built...)
    δ = difference(h, c)
    a, b = cpu_time(() -> sweep(h)), gpu_time(() -> sweep(c))
    emit("| $model, $variant | $T | $d | $n | $(show_time(a)) | $(show_time(b)) | $(@sprintf("%.2g", median(b) / median(a))) | $(@sprintf("%.1e", δ)) |")
    tidy()
end

# 4 -----------------------------------------------------------------------------------------------
# Kernels, copies to the host and copies to the device that one message starts, from the device's own trace.
const MAKERS = (("chains, shared", n -> chains(8, n, Float32)), (("$m, $v", n -> m(8, n, Float32; variant = v)) for (m, v) in CASES)...)
function counts(c, sched)
    CUDA.synchronize()
    names = String.((CUDA.@profile trace = true (sweep(c, sched); CUDA.synchronize())).device.name)
    copies = filter(startswith("["), names)
    host(side) = count(x -> contains(x, side * "pageable") || contains(x, side * "pinned"), copies)
    return length(names) - length(copies), host("to "), host("[copy "), unique(copies)
end
emit("\n## Kernels, copies to the host and copies to the device per message (Float32, d = 8)\n")
const NS4 = SMOKE ? (3, 6) : (10, 100, 1000)
emit("| model | message | " * join(("n = $n" for n in NS4), " | ") * " |")
emit("|---|---|" * "---|"^length(NS4))
seen = Set{String}()
for (label, make) in MAKERS
    cs = [device(make(n)...) for n in NS4]
    rows = Set{String}()                        # a chain repeats its messages: each kind of row once
    for i in eachindex(cs[1].sched.groups)
        r = [counts(c, only_group(c, i)) for c in cs]
        foreach(x -> union!(seen, x[4]), r)
        row = "| $label | $(replace(name(cs[1], cs[1].sched.groups[i]), r"data\d" => "data")) | " * join((join(x[1:3], " / ") for x in r), " | ") * " |"
        row in rows || emit(row)
        push!(rows, row)
    end
    r = [counts(c, c.sched) for c in cs]
    emit("| $label | **whole sweep** | " * join((join(x[1:3], " / ") for x in r), " | ") * " |")
    tidy()
end
emit("\nKinds of copies in the trace: $(join(sort(collect(seen)), ", ")).")

# 5 -----------------------------------------------------------------------------------------------
# Every read to the host ends in this `copyto!`, as in `lib/Lenticulum.jl/test/device_transfers.jl`. Defined last,
# so that the timings above run without it. A read is put down to the innermost frame in this repository's `lib/`.
const READS = Dict{String,Int}()
const WATCH = Ref(false)
for T in (Float32, Float64, Bool, Int32, Int64)
    @eval function Base.copyto!(dest::Array{$T}, i::Integer, src::CUDA.DenseCuArray{$T}, j::Integer, n::Integer)
        if WATCH[]
            for f in stacktrace()
                file = String(f.file)
                at = findfirst("/lib/", file)
                (at === nothing || !contains(file, dirname(@__DIR__))) && continue
                key = "`$(f.func)`, `$(file[first(at)+1:end]):$(f.line)`"
                READS[key] = get(READS, key, 0) + 1
                break
            end
        end
        return invoke(copyto!, Tuple{Array{S},Integer,CUDA.DenseCuArray{S},Integer,Integer} where {S}, dest, i, src, j, n)
    end
end
function reads(c)
    empty!(READS); WATCH[] = true
    try sweep(c); CUDA.synchronize() finally WATCH[] = false end
    return copy(READS)
end
emit("\n## Reads to the host, by line of code (one sweep, Float32, d = 8)\n")
small, large = SMOKE ? (3, 6) : (10, 100)
emit("| model | line | n = $small | n = $large | grows with n |")
emit("|---|---|---|---|---|")
for (label, make) in MAKERS
    a, b = Base.invokelatest(reads, device(make(small)...)), Base.invokelatest(reads, device(make(large)...))
    for k in sort(collect(union(keys(a), keys(b))); by = k -> -get(b, k, 0))
        x, y = get(a, k, 0), get(b, k, 0)
        emit("| $label | $k | $x | $y | $(x == y ? "no" : "**yes**") |")
    end
    isempty(a) && isempty(b) && emit("| $label | none seen | 0 | 0 | no |")
end

dir = joinpath(get(ENV, "XDG_CACHE_HOME", joinpath(homedir(), ".cache")), "lenticulum", "gpu")
mkpath(dir)
file = joinpath(dir, "plates-$(Dates.format(now(), "yyyy-mm-dd-HHMM"))$(SMOKE ? "-smoke" : "").md")
write(file, take!(OUT))
println("\nwritten to $(replace(file, homedir() => "~"))")
