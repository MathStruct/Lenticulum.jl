# Q10a: serial and dynamic flooding throughput on Gaussian grids.
# Run a fresh process for each default pool size:
#   for n in 1 2 4 8; do julia -t "$n" --project=bench bench/parallel_flooding.jl; done
# LENTICULUM_SMOKE=true selects two 2 × 2 grids and two timed sweeps.
using Lenticulum: GaussianPrior, LinearConstraintFactor
using Mycelium: GraphBuilder, MessageStore, build, connect!, factor!, flooding_schedule,
    propagate!, tasks, variable!, Emitting
using LinearAlgebra: BLAS, I
using OhMyThreads: DynamicScheduler, SerialScheduler
using Printf: @printf
using Random: Xoshiro, randn
using Statistics: median

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

function gaussian_grid(n, d)
    rng = Xoshiro(1)
    b = GraphBuilder()
    eye = Matrix{Float64}(I, d, d)
    name(i, j) = Symbol(:x, i, :_, j)
    for j in 1:n, i in 1:n
        v, f = name(i, j), Symbol(:p, i, :_, j)
        variable!(b, v, d)
        factor!(b, f, GaussianPrior(:x, randn(rng, d), eye); params = :prior)
        connect!(b, f, :x, v; direction = Emitting())
    end
    link = LinearConstraintFactor((a = d, b = d), d; noise = 2eye)
    for j in 1:n, i in 1:n, (di, dj) in ((1, 0), (0, 1))
        (i + di <= n && j + dj <= n) || continue
        f = Symbol(:link, i, :_, j, :_, di)
        factor!(b, f, link; params = :link)
        connect!(b, f, :a, name(i, j))
        connect!(b, f, :b, name(i + di, j + dj))
    end
    return build(b), (prior = (;), link = (A = (a = eye, b = -eye), c = zeros(d))), (prior = (;), link = (;))
end

function timed_run(warm, g, sched, ps, st, sweeps)
    store = deepcopy(warm)
    elapsed = @elapsed report, _ = propagate!(store, g, sched, ps, st; maxsweeps = sweeps, tol = -1.0)
    @assert report.sweeps == sweeps
    return elapsed
end

function measure(n, d)
    graph, ps, st = gaussian_grid(n, d)
    serial = flooding_schedule(graph; scheduler = SerialScheduler())
    threaded = flooding_schedule(graph; scheduler = DynamicScheduler())
    warm = MessageStore(graph)
    _, st = propagate!(warm, graph, serial, ps, st; maxsweeps = 5, tol = -1.0)
    nsweeps = SMOKE ? 2 : clamp(div(25_000, n^2), 8, 320)
    timed_run(warm, graph, serial, ps, st, 1)
    timed_run(warm, graph, threaded, ps, st, 1)
    samples = SMOKE ? 1 : 3
    timings = [map(s -> timed_run(warm, graph, s, ps, st, nsweeps), (serial, threaded)) for _ in 1:samples]
    a, b = nsweeps / median(first.(timings)), nsweeps / median(last.(timings))
    @printf("%4d %3d %8d %7d %11.2f %11.2f %8.3f\n", n, d, length(tasks(serial)), nsweeps, a, b, b / a)
    flush(stdout)
end

BLAS.set_num_threads(1)
println("Julia ", VERSION, ", Threads=", Threads.nthreads(), ", BLAS threads=", BLAS.get_num_threads(),
        ", CPU=", first(Sys.cpu_info()).model)
println("side dim    tasks  sweeps    serial/s   dynamic/s  speedup")
cases = SMOKE ? [(2, 1), (2, 8)] : [(n, d) for d in (1, 8) for n in (2, 4, 8, 16, 30, 100) if d == 1 || n <= 30]
for (n, d) in cases
    measure(n, d)
end
