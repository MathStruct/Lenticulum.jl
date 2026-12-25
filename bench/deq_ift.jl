# julia --project=bench bench/deq_ift.jl
#
# The implicit-function solves of a DEQ under AD (Q11d): a ForwardDiff Jacobian solves one IFT
# system per partial with one state Jacobian, a Zygote Jacobian one adjoint system per output
# row with one saved factorisation, and `deq_hvp` two adjoint systems. Times and bytes of each,
# for `DenseIFT()` and `KrylovIFT()`. Recorded in `bench/deq_ift.md`.
@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))
abspath(PROGRAM_FILE) == (@__FILE__) && provenance()

using ImplicitLayers, LuxCore, Random, LinearAlgebra, Printf
using ADTypes: AutoForwardDiff, AutoZygote
using DifferentiationInterface, ForwardDiff, Zygote
const DI = DifferentiationInterface
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

# z = tanh(W z + U x + b), a contraction for ‖W‖ < 1
struct TanhCell{M,V} <: LuxCore.AbstractLuxLayer
    W::M
    U::M
    b::V
end
LuxCore.initialparameters(::AbstractRNG, c::TanhCell) = (W = c.W, U = c.U, b = c.b)
LuxCore.initialstates(::AbstractRNG, ::TanhCell) = NamedTuple()
(c::TanhCell)(inp, ps, st) = (tanh.(ps.W * inp[1] .+ ps.U * inp[2] .+ ps.b), st)

function setup(n, ift; seed = 0)
    rng = Xoshiro(seed)
    W = randn(rng, n, n) .* (0.5 / sqrt(n))
    cell = TanhCell(W, randn(rng, n, n) ./ sqrt(n), randn(rng, n) ./ 4)
    f = DEQFactor(cell, (x = n, z = n); solver = BroydenSolver(tol = 1e-12, maxiters = 500), ift)
    ps, st = LuxCore.setup(Xoshiro(seed + 1), f)
    return (; f, ps, st, x = randn(Xoshiro(seed + 2), n))
end

solved(x, f, ps, st, ad) = first(solve_state(f, x, ps, st; ad))
loss(z) = sum(abs2, z) / 2

function measure(op)
    op()                                      # compile and warm
    GC.gc()
    bytes = @allocated op()
    t = minimum(@elapsed(op()) for _ in 1:(SMOKE ? 1 : 10))
    return t, bytes
end

function main()
    BLAS.set_num_threads(1)
    sizes = SMOKE ? (8,) : (12, 32, 64, 128)
    iftnames = (("DenseIFT", DenseIFT()), ("KrylovIFT", KrylovIFT()))
    println("| n | IFT | operation | solves | seconds | MiB |")
    println("|---:|---|---|---:|---:|---:|")
    for n in sizes, (name, ift) in iftnames
        (; f, ps, st, x) = setup(n, ift)
        for (label, ad) in (("ForwardDiff Jacobian", AutoForwardDiff()), ("Zygote Jacobian", AutoZygote()))
            ctx = map(DI.Constant, (f, ps, st, ad))
            t, bytes = measure(() -> DI.jacobian(solved, ad, x, ctx...))
            @printf("| %d | %s | %s | %d | %.4f | %.2f |\n", n, name, label, n, t, bytes / 2^20)
        end
        # In the direction and the selected coordinates only (L19); over the parameters, about 2n², up to n = 64.
        ift isa DenseIFT && for wrt in (:x, :ps)
            wrt === :ps && n > 64 && continue
            direction = randn(Xoshiro(5), wrt === :x ? n : 2n^2 + n)
            t, bytes = measure(() -> deq_hvp(loss, f, x, ps, st, direction; wrt, ad = AutoForwardDiff()))
            @printf("| %d | %s | %s | %d | %.4f | %.2f |\n", n, name, "deq_hvp $wrt", 3, t, bytes / 2^20)
        end
        flush(stdout)
    end
end

main()
