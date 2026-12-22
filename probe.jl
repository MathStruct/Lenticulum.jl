src = read("lib/Lenticulum.jl/test/residual_queue.jl", String)
include_string(Main, src[1:prevind(src, findfirst("@testset", src)[1])], "header")
println("VERSION ", VERSION, "  rand stream ", (r = Xoshiro(7); (rand(r, 3:6), randn(r), randperm(r, 5))))
for seed in 1:20
    g, ps, st = rq_graph(Xoshiro(seed); ep = false)
    out = map((true, false)) do reuse
        s = MessageStore(g); sched = ResidualSchedule(3; reuse)
        rep, _ = propagate!(s, g, sched, ps, st; criterion = :marginals, tol = 1e-8, maxsweeps = 500)
        rep
    end
    println("seed ", seed, " nv ", length(g.variables), " nf ", length(g.factors), " same ", rq_same(out...), " converged ", out[1].converged)
    seed == 7 && println(out[1], "\n", out[2])
end
let (g, ps, st) = rq_graph(Xoshiro(7); ep = false), s = MessageStore(rq_graph(Xoshiro(7); ep = false)[1])
    for m in (500, 5000, 50000), damping in (0.0, 0.3)
        s = MessageStore(g)
        rep, _ = propagate!(s, g, ResidualSchedule(3), ps, st; criterion = :marginals, tol = 1e-8, maxsweeps = m, damping)
        println("seed 7 maxsweeps ", m, " damping ", damping, ": ", rep)
    end
end
