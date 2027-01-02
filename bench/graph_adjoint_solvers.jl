# The implicit graph adjoint's linear solvers (Q59): time and allocations of one gradient with `:dense` and `:gmres`,
# under ForwardDiff and Zygote, on the position-velocity Kalman chain of `benchmark/kalman.jl` with exact couplings.
# Recorded in `lib/MyceliumLearning.jl/src/graph_adjoint.md`, "Which linear solver (Q59)".
# Run:  julia --project=bench bench/graph_adjoint_solvers.jl          (TS="16 32" to choose the steps; 32 take minutes with Zygote)
# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs it with 1 chain step and 1 timed run.
@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()

@isdefined(SMOKE) || const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
using ADTypes, DifferentiationInterface, ForwardDiff, Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, Printf, Zygote

include(joinpath(@__DIR__, "..", "benchmark", "kalman.jl"))

function adjoint_solver_study(steps)
    @printf("%6s %8s %16s %8s %10s %15s\n", "steps", "factors", "backend", "solver", "time (ms)", "allocated (MB)")
    for T in steps
        g, ps, st = kalman_chain(T; coupling = ExactCoupling())
        schedule = tree_schedule(g)
        for ad in (AutoForwardDiff(), AutoZygote()), linear_solver in (:dense, :gmres)
            gradient() = free_energy_gradient(MessageStore(g), g, ps, st; ad, schedule, adjoint = :implicit, linear_solver)
            gradient()
            time = minimum(_ -> (GC.gc(); @elapsed gradient()), 1:(SMOKE ? 1 : 5))
            bytes = @allocated gradient()
            @printf("%6d %8d %16s %8s %10.1f %15.1f\n", T, length(g.factors), nameof(typeof(ad)), linear_solver, 1e3time, bytes / 1e6)
            flush(stdout)
        end
    end
end
adjoint_solver_study(SMOKE ? (1,) : Tuple(parse.(Int, split(get(ENV, "TS", "1 3 8 16")))))
