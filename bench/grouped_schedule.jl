# Flooding sweeps of a square grid of untied linear-Gaussian relations (I35): the plain schedule against `grouped_schedule`.
# On a device (`DEVICE=cuda`, needs CUDA) that is the case the groups are for; on the host the plain messages, the grouped schedule as it is
# by default, and the stacked kernels (`stacked = true`). Checks that the messages agree.
#
# Recorded in `lib/Mycelium.jl/src/grouped.md`.
# Run:  julia -t 1 --project=bench bench/grouped_schedule.jl
#       DEVICE=cuda julia -t 1 --project=gpu bench/grouped_schedule.jl
# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs one small grid.

@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()
const SMOKE_GS = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const CUDA_GS = get(ENV, "DEVICE", "") == "cuda"
using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, Printf
CUDA_GS && @eval using CUDA, Adapt

function untied_grid(rng, k, d, T)
    b, ps = GraphBuilder(), Pair{Symbol,Any}[]
    spd() = (M = randn(rng, T, d, d); Matrix(Symmetric(M * M' / d + I)))
    name(i, j) = Symbol(:x, i, :_, j)
    for i in 1:k, j in 1:k
        variable!(b, name(i, j), d); p = Symbol(:p, i, :_, j)
        factor!(b, p, GaussianPrior(:x, randn(rng, T, d), spd())); connect!(b, p, :x, name(i, j)); push!(ps, p => NamedTuple())
    end
    for i in 1:k, j in 1:k, (di, dj) in ((1, 0), (0, 1))
        i + di <= k && j + dj <= k || continue
        f = Symbol(:f, i, :_, j, :_, di)
        factor!(b, f, GaussianFactor(d => d; noise = spd(), channels = (:a, :b)))
        connect!(b, f, :a, name(i, j)); connect!(b, f, :b, name(i + di, j + dj))
        push!(ps, f => (A = T(0.5) .* randn(rng, T, d, d) ./ T(sqrt(d)), b = randn(rng, T, d)))
    end
    g = build(b)
    return g, NamedTuple{parameter_keys(g)}(NamedTuple(ps))
end

# the shortest of some sweeps after three to warm up
function sweep_time(g, sched, ps)
    s = MessageStore(g)
    one() = CUDA_GS ? (@eval CUDA.@sync $(sweep!)($s, $g, $sched, $ps, NamedTuple())) : sweep!(s, g, sched, ps, NamedTuple())
    foreach(_ -> one(), 1:3)
    return minimum(@elapsed(one()) for _ in 1:(SMOKE_GS ? 1 : 7)), s
end
apart(a, b) = maximum(e -> maximum(abs, Array(a.to_variable[e].belief.η) .- Array(b.to_variable[e].belief.η)), eachindex(a.to_variable))

function run_grid(k, d, T)
    g, ps = untied_grid(Xoshiro(1), k, d, T)
    CUDA_GS && ((g, ps) = Base.invokelatest(() -> (adapt(CuArray, g), adapt(CuArray, ps))))
    flood = flooding_schedule(g)
    build_s = @elapsed grouped = grouped_schedule(g, flood)
    plain, a = sweep_time(g, flood, ps)
    t1, b = sweep_time(g, grouped, ps)
    t2, c = sweep_time(g, grouped_schedule(g, flood; stacked = true), ps)
    err = max(apart(a, b), apart(a, c))
    err < sqrt(eps(T)) * 10 || error("the messages differ by $err")
    @printf("| %s | %d | %d | %d | %.2f | %.2f | %.2f | %.1f |\n", T, k, d, length(tasks(flood)), 1e3plain, 1e3t1, 1e3t2, 1e3build_s)
end

if abspath(PROGRAM_FILE) == (@__FILE__) || SMOKE_GS
    println("| T | grid | d | messages | plain sweep, ms | grouped, ms | stacked, ms | grouping, ms |\n|---|---|---|---|---|---|---|---|")
    for T in (CUDA_GS ? (Float32, Float64) : (Float64,)), (k, d) in (SMOKE_GS ? ((3, 2),) : ((4, 2), (12, 2), (12, 4), (12, 16), (30, 4)))
        run_grid(k, d, T)
    end
end
