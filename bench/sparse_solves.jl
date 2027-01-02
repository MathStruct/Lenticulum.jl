# Which linear solver for the library's systems (I54, for the default of P40): block QR, sparse Cholesky, Schur
# elimination and preconditioned Krylov, fresh and with a reused plan, on chains, grids, plates and rank loss; and
# GMRES with its restarts, in-house and Krylov.jl, on the message adjoint. Plan, criteria and results:
# `bench/sparse_solves.md`.
# Run:  julia -t 1 --project=bench bench/sparse_solves.jl            (PART=rows, adjoint, restart, loops, pairs or load for one part; SEEDS="2 3")
#       julia --project=bench bench/sparse_solves.jl summary DIR     the tables again from the raw rows in DIR
# Raw rows go to `$OUT` (default `~/.cache/lenticulum/sparse_solves/`) as `rows_<seeds>.tsv`,
# `<part>.tsv`. Seed 1 is timed: run it alone on the machine, the others in parallel if you like.
# Smoke: LENTICULUM_SMOKE=true (bench/smoke.jl) runs every method once on the smallest member of each family.
@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()

using ADTypes, DifferentiationInterface, ImplicitSolvers, Krylov, Lenticulum, LenticulumCore, LinearAlgebra, Mycelium, MyceliumLearning
using Printf, Random, SparseArrays, Statistics, Zygote
using ImplicitSolvers: init, DenseSolve, GMRES, MINRES, KrylovJL, LinearSystem, InPlace, FixedPointOperator, Tolerance

include(joinpath(@__DIR__, "divider.jl"))              # grid_graph; defines SMOKE
include(joinpath(@__DIR__, "..", "benchmark", "kalman.jl"))
include("sparse_solves/problems.jl")
include("sparse_solves/direct.jl")
include("sparse_solves/krylov.jl")
include("sparse_solves/message_adjoint.jl")
include("sparse_solves/summary.jl")

# Minimum and median time and the bytes of one warm call.
function timed(f, smoke; budget = 0.12)
    f()
    GC.gc()
    bytes = @allocated f()
    times = Float64[]
    start = time()
    while isempty(times) || (!smoke && length(times) < 200 && time() - start < budget)
        push!(times, @elapsed f())
    end
    return (min = minimum(times), median = median(times), bytes = bytes)
end

struct Answer
    x::Vector{Float64}
    w::Vector{Float64}
    d̄::Vector{Float64}
    R̄::Vector{Float64}          # on the entries of R
    e::Vector{Float64}
    r::Vector{Float64}
    z::Vector{Float64}
end
Answer(s::Rows) = ((m, n) = size(s.R); Answer(zeros(n), zeros(n), zeros(m), zeros(nnz(s.R)), zeros(m), zeros(n), zeros(n)))

function gradients!(a::Answer, s::Rows)
    mul!(a.d̄, s.R, a.w)
    mul!(a.e, s.R, a.x)
    a.e .-= s.d
    @inbounds for j in axes(s.R, 2), q in nzrange(s.R, j)
        i = rowvals(s.R)[q]
        a.R̄[q] = -a.e[i] * a.w[j] - a.d̄[i] * a.x[j]
    end
    return a
end

# The whole operation; true if the method claims success.
function answer!(a::Answer, plan, s::Rows, g, correct)
    ok = refill!(plan, s)
    solution!(a.x, plan)
    solution!(a.w, plan, g)
    if correct
        mul!(a.e, s.R, a.x); a.e .= s.d .- a.e; mul!(a.r, s.R', a.e)
        solution!(a.z, plan, a.r); a.x .+= a.z
        mul!(a.e, s.R, a.w); mul!(a.r, s.R', a.e); a.r .= g .- a.r
        solution!(a.z, plan, a.r); a.w .+= a.z
    end
    gradients!(a, s)
    return plan isa KrylovPlan ? plan.converged : ok
end

# The reference: x (or the readout), d̄ and R̄ on the entries of R.
function reference(s::Rows)
    m, n = size(s.R)
    I, J, _ = findnz(s.R)
    g = cotangent(s)
    if s.C !== nothing
        S = LenticulumCore.RowQR(Matrix(s.R), s.d)
        ad = LenticulumCore.readout_adjoint(S, Matrix(s.C), s.ȳ)
        return (kind = "dense RowQR, rank $(LinearAlgebra.rank(S)) of $n", y = LenticulumCore.readout(S, Matrix(s.C)),
                d̄ = ad.offsets, R̄ = [ad.rows[i, j] for (i, j) in zip(I, J)], N = LenticulumCore.free_directions(S))
    elseif n <= 130
        R, d = BigFloat.(Matrix(s.R)), BigFloat.(s.d)
        T = UpperTriangular(qr(R).R)
        x = T \ (T' \ (R' * d))
        w = T \ (T' \ BigFloat.(g))
        kind = "dense BigFloat"
    elseif n <= 2100
        S = LenticulumCore.RowQR(Matrix(s.R), s.d)
        x, w = LenticulumCore.solution(S), nothing
        ad = LenticulumCore.solution_adjoint(S, g)
        return (kind = "dense RowQR", y = x, d̄ = ad.offsets, R̄ = [ad.rows[i, j] for (i, j) in zip(I, J)], N = nothing)
    else
        x, w = refined(s, g)
        kind = "refined in BigFloat (not dense)"
    end
    R = s.R
    e, d̄ = R * x - s.d, R * w
    return (kind = kind, y = Float64.(x), d̄ = Float64.(d̄), R̄ = Float64.([-e[i] * w[j] - d̄[i] * x[j] for (i, j) in zip(I, J)]), N = nothing)
end

# Solutions of `R'R x = R'd` and `R'R w = g` from the block QR in Float64, corrected with residuals in 128-bit
# BigFloat until the correction is below 1e-25. `check_refined` compares it with the dense BigFloat solve.
function refined(s::Rows, g)
    P = BlockQR(s)
    refill!(P, s) || error("the refined reference needs full rank")
    return setprecision(BigFloat, 128) do
        R = SparseMatrixCSC(size(s.R)..., SparseArrays.getcolptr(s.R), rowvals(s.R), BigFloat.(nonzeros(s.R)))
        map((R' * BigFloat.(s.d), BigFloat.(g))) do b
            x, z = zeros(BigFloat, length(b)), zeros(length(b))
            for _ in 1:20
                x .+= solution!(z, P, Float64.(b .- R' * (R * x)))
                norm(z) <= 1e-25 * Float64(norm(x)) && return x
            end
            error("the refined reference did not converge")
        end
    end
end
function check_refined()
    e = maximum((chain_rows(20, Xoshiro(1)), grid_rows(6, 10, 1e4, Xoshiro(1)), plate_rows(20, Xoshiro(1)))) do s
        J = Symmetric(BigFloat.(Matrix(s.R))' * BigFloat.(Matrix(s.R)))
        x, w = refined(s, s.ȳ)
        max(norm(J * x - s.R' * BigFloat.(s.d)) / norm(s.R' * s.d), norm(J * w - s.ȳ) / norm(s.ȳ),
            norm(J \ (Matrix(BigFloat.(s.R))' * s.d) - x) / norm(x), norm(J \ s.ȳ - w) / norm(w))
    end
    @printf("the refined reference against a dense BigFloat solve: %.1e\n", e)
    e < 1e-20 || error("the refined reference is wrong")
end

relative(a, b) = all(isfinite, a) ? norm(a - b) / norm(b) : Inf
function errors(a::Answer, s::Rows, ref)
    ref.N === nothing && return relative(a.x, ref.y), max(relative(a.d̄, ref.d̄), relative(a.R̄, ref.R̄))
    # below full rank: the readout, and the gradient that every gauge projects to (`row_qr.md` §6)
    all(isfinite, a.x) && all(isfinite, a.w) || return Inf, Inf
    b = deepcopy(a)
    b.x .-= ref.N * (ref.N' * b.x); b.w .-= ref.N * (ref.N' * b.w)
    gradients!(b, s)
    return relative(s.C * a.x, ref.y), max(relative(a.d̄, ref.d̄), relative(b.R̄, ref.R̄))
end
function residuals(a::Answer, s::Rows, g)
    all(isfinite, a.x) && all(isfinite, a.w) || return Inf, Inf
    return norm(s.R' * (s.R * a.x - s.d)) / norm(s.R' * s.d), norm(s.R' * (s.R * a.w) - g) / norm(g)
end

const DIRECT = ["dense Cholesky" => DenseCholesky, "block QR" => BlockQR, "SPQR" => SPQR,
                "Cholesky" => SparseCholesky, "Schur" => Schur]

# Other values on the same structure: what a reused plan has seen before.
other(s::Rows) = (r = Xoshiro(99); Rows(s.family, s.param, SparseMatrixCSC(size(s.R)..., SparseArrays.getcolptr(s.R), rowvals(s.R),
                  nonzeros(s.R) .* (1 .+ rand(r, nnz(s.R)) ./ 4)), reverse(s.d), s.blocks, s.C, s.ȳ))

const COLUMNS = ("family", "param", "m", "n", "nnzR", "seed", "method", "claims", "iterations", "stored", "fresh_ms", "fresh_median_ms",
                 "fresh_bytes", "reused_ms", "reused_median_ms", "reused_bytes", "res_x", "res_w", "err_x", "err_grad", "reuse_diff", "reference")

function rows_study(io, smoke, seeds)
    println(io, join(COLUMNS, '\t'))
    for make in problems(smoke), seed in seeds
        s = make(Xoshiro(seed))
        n, g, ref, before = size(s.R, 2), cotangent(s), reference(s), other(s)
        methods = Any[(c ? "$name +1" : name, plan, c) for (name, plan) in DIRECT if name != "dense Cholesky" || n <= 600 for c in (false, true)]
        append!(methods, [(name, plan, false) for (name, plan) in KRYLOV])
        for (name, make_plan, correct) in methods
            a, b = Answer(s), Answer(s)
            plan = prepare!(make_plan(before), before)
            answer!(b, plan, before, g, correct)
            claims = answer!(b, plan, s, g, correct)
            entries, iterations = stored(plan), plan isa KrylovPlan ? plan.iterations : 0
            fresh_claims = answer!(a, make_plan(s), s, g, correct)
            difference = all(isfinite, a.x) ? relative([b.x; b.w], [a.x; a.w]) : NaN
            # the pattern does not depend on the seed, so only the first is timed
            untimed = (min = NaN, median = NaN, bytes = -1)
            fresh = seed == 1 ? timed(() -> answer!(a, make_plan(s), s, g, correct), smoke) : untimed
            again = seed == 1 ? timed(() -> answer!(b, plan, s, g, correct), smoke) : untimed
            println(io, join((s.family, s.param, size(s.R)..., nnz(s.R), seed, name, claims && fresh_claims, iterations, entries,
                              1e3fresh.min, 1e3fresh.median, fresh.bytes, 1e3again.min, 1e3again.median, again.bytes,
                              residuals(b, s, g)..., errors(b, s, ref)..., difference, ref.kind), '\t'))
            flush(io)
        end
        println(stderr, s.family, " ", s.param, " seed ", seed, ", reference ", ref.kind)
    end
end

# Added after the first full run, for criterion A: both backends in turn on the same reused systems, so that a slow
# phase of the machine meets both.
function pairs_study(io, smoke)
    println("\nIn-house against KrylovJL in turn, reused (minimum and median of the rounds)\n")
    println("| problem | method | iterations | KrylovJL | ms | KrylovJL ms | ratio of minima | ratio of medians |\n|---|---|---:|---:|---:|---:|---:|---:|")
    plans = Dict(KRYLOV)
    minima, medians = Float64[], Float64[]
    for make in problems(smoke), method in ("MINRES", "GMRES + BJ")
        s = make(Xoshiro(1))
        s.family == "weak anchor" && continue
        g, a = cotangent(s), Answer(s)
        pair = map(name -> plans[name](s), (method, "KrylovJL " * method))
        foreach(p -> answer!(a, p, s, g, false), pair)
        t, start = (Float64[], Float64[]), time()
        while length(t[1]) < (smoke ? 1 : 7) || (!smoke && length(t[1]) < 300 && time() - start < 0.4)
            foreach((v, p) -> push!(v, 1e3 * @elapsed answer!(a, p, s, g, false)), t, pair)
        end
        lo, mid = map(minimum, t), map(median, t)
        push!(minima, lo[2] / lo[1]); push!(medians, mid[2] / mid[1])
        @printf("| %s %s | %s | %d | %d | %.3f | %.3f | %.2f | %.2f |\n", s.family, s.param, method, pair[1].iterations, pair[2].iterations,
                lo..., minima[end], medians[end])
        println(io, join((s.family, s.param, method, pair[1].iterations, pair[2].iterations, pair[1].converged, pair[2].converged, lo..., mid...), '\t'))
        flush(io)
    end
    for (k, method) in enumerate(("MINRES", "GMRES + BJ"))
        @printf("\n%s: geometric mean of the ratios %.2f (minima), %.2f (medians); range %.2f to %.2f (minima)\n", method,
                geomean(minima[k:2:end]), geomean(medians[k:2:end]), extrema(minima[k:2:end])...)
    end
end

# `using` in fresh processes, with everything precompiled.
function load_study(io)
    println("\nLoad time in a fresh process, median of 5 (s)\n")
    for code in ("using ImplicitSolvers", "using ImplicitSolvers, Krylov", "using MyceliumLearning", "using MyceliumLearning, Krylov")
        run1() = parse(Float64, readchomp(`$(Base.julia_cmd()) --project=$(Base.active_project()) -e "print(@elapsed(@eval $code))"`))
        run1()
        t = median(run1() for _ in 1:(SMOKE ? 1 : 5))
        @printf("- `%s`: %.2f\n", code, t)
        println(io, code, '\t', t)
    end
end

function main()
    if !isempty(ARGS) && ARGS[1] == "summary"
        return summary_tables(ARGS[2])
    end
    BLAS.set_num_threads(1)
    out = mkpath(get(ENV, "OUT", joinpath(homedir(), ".cache", "lenticulum", "sparse_solves")))
    part = get(ENV, "PART", "all")
    println("BLAS threads: 1; Krylov ", pkgversion(Krylov), "; rows in ", out)
    if part in ("all", "rows")
        checks()
        check_refined()
        seeds = parse.(Int, split(get(ENV, "SEEDS", SMOKE ? "1" : "1 2 3")))
        open(io -> rows_study(io, SMOKE, seeds), joinpath(out, "rows_$(join(seeds)).tsv"), "w")
        1 in seeds && summary_tables(out)
    end
    study(f, name, header) = part in ("all", name) &&
        open(io -> (println(io, replace(header, ' ' => '\t')); f(io)), joinpath(out, "$name.tsv"), "w")
    study("adjoint", "graph n solver restart iterations converged linear_ms linear_median_ms linear_bytes residual err_lambda gradient_ms gradient_median_ms gradient_bytes err_gradient") do io
        message_adjoint(io, SMOKE)
    end
    for (name, graphs) in ("restart" => RESTART_CHAINS, "loops" => RESTART_LOOPS)
        study(io -> restart_study(io, SMOKE, graphs), name, "graph n restart iterations gradient_ms gradient_median_ms gradient_bytes random_iterations random_iterations_KrylovJL random_ms random_ms_KrylovJL")
    end
    study(io -> pairs_study(io, SMOKE), "pairs", "family param method iterations iterations_KrylovJL converged converged_KrylovJL ms ms_KrylovJL median_ms median_ms_KrylovJL")
    study(load_study, "load", "code seconds")
    return nothing
end
main()
