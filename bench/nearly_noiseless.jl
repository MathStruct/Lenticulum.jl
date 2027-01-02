# What `tree_schedule` reports as exact on nearly noiseless Gaussian trees, against a 512-bit joint solve, and what
# the rounding estimate costs (LP-130, `lib/Mycelium.jl/src/rounding.md`).
#
#     julia --project=bench bench/nearly_noiseless.jl [trees per setting = 750] [first seed = 1]
#
# About 15 minutes for 250 trees; the seeds can be split over processes. Smoke (LENTICULUM_SMOKE=true): 2 trees per setting, one timed run.
include(joinpath(@__DIR__, "..", "lib", "Lenticulum.jl", "test", "support", "noiseless_trees.jl"))
using Logging
global_logger(NullLogger())
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const TREES = SMOKE ? 2 : isempty(ARGS) ? 750 : parse(Int, ARGS[1])
const RUNS = SMOKE ? 1 : 30
const FIRST = length(ARGS) < 2 ? 1 : parse(Int, ARGS[2])

function table(name, make)
    ran = exact = wrong = cautious = refused = 0; worst = 0.0
    for seed in FIRST:FIRST+TREES-1
        o = outcome(make(Xoshiro(seed)))
        o === nothing && (refused += 1; continue)
        ran += 1
        o[1] ? (exact += 1; worst = max(worst, o[2]); wrong += o[2] > 1e-2) : (cautious += o[2] < 1e-3)
    end
    println(rpad(name, 34), " exact ", exact, "/", ran, ", of these off by more than 0.01: ", wrong, ", worst ", round(worst; sigdigits = 2),
            ", accurate but not called exact ", cautious, ", refused ", refused)
end
for (T, vs) in ((Float64, (3e-12, 1e-12, 5e-13, 2e-13, 1e-13, 5e-14, 2e-14)), (Float32, (1e-3, 1e-4, 3e-5, 1e-5))), v in vs
    table("$T few sensors, noise $v", rng -> random_tree(T, rng, 8, v; sensors = 0.3))
end
for (T, los) in ((Float64, (-4, -8, -12, -15)), (Float32, (-2, -4, -7))), lo in los
    table("$T mixed scales, noise from 1e$lo", rng -> mixed_tree(T, rng, 8, lo))
end
# Found missing by the review of pull request 312: relations nearly blind to one direction, without a prior, and exact relations.
for (T, ds) in ((Float64, (2, 6, 9, 12, 16)), (Float32, (1, 3, 5, 8))), d in ds
    table("$T nearly blind, $d decades", rng -> blind_tree(T, rng, 5; decades = d))
end
for (T, vs) in ((Float64, (1.0, 1e-4, 1e-8, 1e-12)), (Float32, (1.0, 1e-3, 1e-5))), v in vs
    table("$T exact relations, noise $v", rng -> hard_tree(T, rng, 6, v))
end

println("\nThe log evidence of trees without exact relations")
function evidence_table(name, make)
    o = [evidence_outcome(make(Xoshiro(seed))) for seed in FIRST:FIRST+TREES-1]
    ran = filter(!isnothing, o); claimed = filter(first, ran)
    println(rpad(name, 34), " exact ", length(claimed), "/", length(ran), ", of these off by more than 0.01: ", count(((_, e, s),) -> e > 0.01s, claimed),
            ", worst ", round(maximum(((_, e, s),) -> e / s, claimed; init = 0.0); sigdigits = 2), ", refused ", count(isnothing, o))
end
for (T, los) in ((Float64, (-6, -12, -14)), (Float32, (-1, -3, -5, -6, -7))), lo in los
    evidence_table("$T few sensors, noise 1e$lo", rng -> random_tree(T, rng, 6, 10.0^lo; sensors = 0.5))
    evidence_table("$T mixed scales, noise from 1e$lo", rng -> mixed_tree(T, rng, 6, lo))
end
for (T, small) in ((Float64, 1e-12), (Float32, 1e-6)), (q, r) in ((1, 1), (small, 1), (1, small), (small, small))
    evidence_table("$T chain, motion $q, sensor $r", rng -> sensor_chain(T, rng, 10, q, r))
end

println("\nTime of a sweep, and of the estimate in it (minimum of $RUNS)")
function star(N)                                          # 40 relations and sensors around one variable
    t = noiseless_tree(Float64, [3; fill(2, N)]); rng = Xoshiro(1)
    for i in 2:N+1; move!(t, 1, i, randn(rng, 2, 3), randn(rng, 2), 0.1); sense!(t, i, randn(rng, 1, 2), [0.3], 0.1); end
    return t
end
function scalar_chain(N)
    t = noiseless_tree(Float64, fill(1, N))
    for i in 2:N; move!(t, i - 1, i, [1.0;;], [0.0], 0.1); sense!(t, i, [1.0;;], [0.2], 0.1); end
    return t
end
for (name, t, schedule) in (("chain, 400 variables", motion_chain(Float64, Xoshiro(1), 400, 1e-2), tree_schedule),
                            ("the same, chain_schedule", motion_chain(Float64, Xoshiro(1), 400, 1e-2), chain_schedule),
                            ("random tree, 40 variables", random_tree(Float64, Xoshiro(1), 40, 1e-2; sensors = 0.5), tree_schedule),
                            ("star, 41 variables", star(40), tree_schedule), ("scalar chain, 100 variables", scalar_chain(100), tree_schedule))
    g, ps = finish(t); st = map(_ -> (;), ps); s = Mycelium.MessageStore(g); sched = schedule(g); chain = Mycelium._chain_edges(sched)
    run() = Mycelium.propagate!(s, g, sched, ps, st); audit() = Mycelium._rounding(s, g, chain)
    run(); audit()
    println(rpad(name, 30), round(minimum(@elapsed(run()) for _ in 1:RUNS) * 1e6), " µs, estimate ", round(minimum(@elapsed(audit()) for _ in 1:RUNS) * 1e6; digits = 1), " µs")
end
