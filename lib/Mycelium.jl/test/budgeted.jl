# I55: inference under a budget (`src/budgeted.jl`). Every certified answer is compared with the joint law
# in BigFloat, on random graphs with and without loops; the predicted cost with the counted one; and a
# refusal with what it says would do.
module BudgetedTests
using Mycelium, LenticulumCore, Test, LinearAlgebra
using LenticulumCore: GaussianBelief, CategoricalBelief, DiracBelief, belief_mean, belief_cov, probabilities
using Random: Xoshiro, randperm

# y = A x + b + N(0, Q) as a cluster reads it, without parameters. `k` makes b (and Q) depend on a switch.
struct Linear{T} <: AbstractLenticulumFactor
    A::Matrix{T}
    C::Matrix{T}
    Q::Array{T}
    switched::Bool
end
LenticulumCore.channels(f::Linear) = (LenticulumCore.Channel(:x, size(f.A, 2)), LenticulumCore.Channel(:y, size(f.A, 1)),
    (f.switched ? (LenticulumCore.Channel(:k, size(f.C, 2)),) : ())...)
LenticulumCore.supports_polarity(::Linear, ::Polarity) = true
Mycelium.cluster_switch(f::Linear) = f.switched ? :k : nothing
Mycelium.cluster_form(f::Linear{T}, ps) where {T} = ClusterForm((x = -f.A, y = Matrix{T}(I, size(f.A, 1), size(f.A, 1))), f.C, f.Q,
    zeros(T, size(f.C, 2)), f.switched ? :k : nothing)

struct Law
    card::Vector{Int}
    scopes::Vector{Vector{Int}}
    logs::Vector{Array{Float64}}
    observed::Dict{Int,Int}
end
name(v) = Symbol(:v, v)
ch(j) = Symbol(:c, j)
function graph(l::Law)
    b = GraphBuilder()
    for (v, K) in enumerate(l.card)
        variable!(b, name(v), K)
    end
    for (f, (s, t)) in enumerate(zip(l.scopes, l.logs))
        factor!(b, Symbol(:f, f), TableFactor(NamedTuple{Tuple(ch.(eachindex(s)))}(size(t)), t))
        for (j, v) in enumerate(s)
            connect!(b, Symbol(:f, f), ch(j), name(v))
        end
    end
    for (v, k) in l.observed
        factor!(b, Symbol(:d, v), DataFactor(:x, k)); connect!(b, Symbol(:d, v), :x, name(v); direction = Emitting())
    end
    return build(b)
end
function enumerated(l::Law)
    p = [big(0.0) for _ in CartesianIndices(Tuple(l.card))]
    for I in CartesianIndices(p)
        all(((v, k),) -> I[v] == k, l.observed) || continue
        p[I] = exp(sum(big(t[(I[v] for v in s)...]) for (s, t) in zip(l.scopes, l.logs)))
    end
    Z = sum(p)
    return [vec(sum(p; dims = Tuple(k for k in eachindex(l.card) if k != v))) ./ Z for v in eachindex(l.card)]
end
tv(b::CategoricalBelief, p) = (q = exp.(big.(b.logp)); Float64(sum(abs, q ./ sum(q) .- p) / 2))
tv(b::DiracBelief, p) = Float64(1 - p[b.value])

# A random law: a tree, or a tree with `extra` more factors; β scales the entries. With `zeros` the factors of the
# tree get impossible entries (the diagonal stays possible, so that the law has mass).
function random_law(rng, n; extra = 0, β = 1.0, observe = false, zeros = false, maxcard = 3, triple = false)
    card = zeros ? fill(rand(rng, 2:maxcard), n) : rand(rng, 2:maxcard, n)
    scopes = [[v, rand(rng, 1:v-1)] for v in 2:n]
    for _ in 1:extra
        push!(scopes, randperm(rng, n)[1:(triple && n > 2 ? 3 : 2)])
    end
    append!(scopes, [[v] for v in 1:n])
    logs = Array{Float64}[β .* randn(rng, card[s]...) for s in scopes]
    if zeros
        for f in 1:n-1, I in CartesianIndices(logs[f])
            I[1] != I[2] && rand(rng) < 0.3 && (logs[f][I] = -Inf)
        end
    end
    return Law(card, scopes, logs, observe ? Dict(rand(rng, 1:n) => 1) : Dict{Int,Int}())
end

@testset "I55: budgeted inference" begin
    nt = (;)
    certified(err; kw...) = InferenceBudget(; error = err, certified = true, kw...)
    method(ms, m) = only(x for x in ms if x.method === m)

    @testset "certified answers equal enumeration within their stated error" begin
        rng = Xoshiro(55)
        ran = Dict(m => 0 for m in (:elimination, :tree_messages, :cluster, :cut_messages))
        slack = Float64[]
        for i in 1:60
            loopy = isodd(i)
            l = random_law(rng, rand(rng, 2:6); extra = loopy ? rand(rng, 1:3) : 0, β = rand(rng, (0.1, 1.0, 5.0)),
                           observe = i % 3 == 0, zeros = i % 5 == 0, triple = i % 7 == 0)
            g, p = graph(l), enumerated(l)
            q = [name(v) for v in eachindex(l.card)]
            for m in keys(ran)
                err = m === :cut_messages ? 0.9 : 1e-8
                a = budgeted_infer(g, q, nt, nt, certified(err); methods = m)
                applies = property_status(method(inference_methods(g, q, nt, nt), m), :applicable) === :verified
                m in (:elimination, :cluster) && @test applies
                m === :tree_messages && @test applies == istree(g)
                isrefused(a) && (@test !applies || m === :cut_messages; continue)
                @test applies && all_verified(a) && a.method === m && a.error <= err
                worst = maximum(tv(a.marginals[name(v)], p[v]) for v in eachindex(p))
                @test worst <= a.error
                ran[m] += 1
                m === :cut_messages && push!(slack, a.error / max(worst, 1e-16))
            end
        end
        @test all(>=(15), values(ran))
        @test minimum(slack) >= 1
    end

    @testset "the rounding bound in Float32, and its size" begin
        rng = Xoshiro(3)
        for i in 1:20
            l = random_law(rng, 5; extra = i % 2, β = 2.0)
            l32 = Law(l.card, l.scopes, [Float64.(Float32.(t)) for t in l.logs], l.observed)
            b = GraphBuilder()
            foreach(v -> variable!(b, name(v), l.card[v]), eachindex(l.card))
            for (f, s) in enumerate(l.scopes)
                factor!(b, Symbol(:f, f), TableFactor(NamedTuple{Tuple(ch.(eachindex(s)))}(l.card[s]), Float32.(l.logs[f])))
                foreach(j -> connect!(b, Symbol(:f, f), ch(j), name(s[j])), eachindex(s))
            end
            g, p = build(b), enumerated(l32)
            for m in (:elimination, :tree_messages, :cluster)
                a = budgeted_infer(g, :v2, nt, nt, certified(1.0); methods = m)
                isrefused(a) && (@test m === :tree_messages && !istree(g); continue)
                @test tv(a.marginals.v2, p[2]) <= a.error
                @test 1e-7 < a.error < 1e-2             # Float32 numbers do not get a Float64 bound
            end
        end
    end

    # Three variables in a triangle: flooding converges from every start to the belief 1/92, and the
    # probability is 0.43 (V128, `triangle_converges_to_wrong`).
    J, θ = log(100) / 2, log(91 / 100) / 2
    spin = (-1, 1)
    triangle = Law([2, 2, 2], [[1, 2], [2, 3], [3, 1], [1], [2], [3]],
        [[[J * s * t for s in spin, t in spin] for _ in 1:3]; [[θ * s for s in spin] for _ in 1:3]], Dict{Int,Int}())

    @testset "convergence is no certificate" begin
        g, p = graph(triangle), enumerated(triangle)
        elim = method(inference_methods(g, :v1, nt, nt), :elimination)
        # about 330 sweeps to a residual of 1e-8
        a = budgeted_infer(g, :v1, nt, nt; methods = :messages, sweeps = 1000)
        @test a isa InferenceAnswer && tv(a.marginals.v1, p[1]) > 0.4
        @test property_status(a, :error_bound) === :unknown && !all_verified(a) && a.error == Inf
        for m in (:messages, :sampling)
            r = budgeted_infer(g, :v1, nt, nt, certified(0.99); methods = m)
            @test isrefused(r) && property_status(r, m) === :unknown && isempty(r.sufficient) && isempty(r.possible)
        end
        # the cut ran, and its bound says that it may be as wrong as it is
        r = budgeted_infer(g, :v1, nt, nt, certified(0.5; cost = elim.cost - 1))
        @test isrefused(r) && first(r.sufficient).cost == elim.cost && only(r.possible).method === :cut_messages
        r = budgeted_infer(g, :v1, nt, nt, certified(0.5); methods = :cut_messages)
        @test isrefused(r) && property_check(r, :cut_messages).method === :run
        a = budgeted_infer(g, :v1, nt, nt; methods = :cut_messages, sweeps = 1000)
        # constants in place of the messages have the smaller range here: tanh(log(100) / 4) against 0.94 at the fixed point
        @test tv(a.marginals.v1, p[1]) <= a.error && a.error ≈ tanh(log(100) / 4)
    end

    @testset "a refusal names the smallest budget that would do" begin
        rng = Xoshiro(8)
        for i in 1:20
            g = graph(random_law(rng, 6; extra = rand(rng, 0:3)))
            r = budgeted_infer(g, :v3, nt, nt, certified(1e-8; cost = 0))
            @test isrefused(r) && !isempty(r.sufficient) && !all_verified(r)
            for m in r.sufficient
                a = budgeted_infer(g, :v3, nt, nt, certified(1e-8; cost = m.cost, memory = m.memory))
                @test !isrefused(a) && all_verified(a)
            end
            cheapest = first(r.sufficient).cost
            @test isrefused(budgeted_infer(g, :v3, nt, nt, certified(1e-8; cost = prevfloat(cheapest))))
            least = minimum(m.memory for m in r.sufficient)
            @test isrefused(budgeted_infer(g, :v3, nt, nt, certified(1e-8; memory = prevfloat(least))))
            @test budgeted_infer(g, :v3, nt, nt, certified(1e-8)).cost == cheapest
        end
        # no budget reaches an error below the rounding, and the refusal says so
        g = graph(triangle)
        r = budgeted_infer(g, :v1, nt, nt, certified(1e-30))
        @test isrefused(r) && isempty(r.sufficient) && all(c -> c.status !== :verified, property_checks(r))
        @test occursin("InferenceRefusal", sprint(show, MIME"text/plain"(), r))
        # without a certificate a budget can still be too small
        r = budgeted_infer(g, :v1, nt, nt, InferenceBudget(cost = 1))
        @test isrefused(r) && !isempty(r.sufficient)
        # a loop that is almost none: the bound is known before the run, from the tables
        weak = random_law(Xoshiro(1), 5; extra = 2, β = 1e-3)
        m = method(inference_methods(graph(weak), :v1, nt, nt), :cut_messages)
        @test m.error < 1e-2 && property_status(m, :error_bound) === :verified
    end

    @testset "predicted and counted cost, memory and width" begin
        rng = Xoshiro(21)
        for i in 1:20
            l = random_law(rng, 6; extra = rand(rng, 0:4), observe = isodd(i), triple = true)
            g = graph(l)
            a = budgeted_infer(g, [:v1, :v4], nt, nt; methods = :elimination)
            @test a.operations == a.cost                    # the order is replayed, so the count is exact
        end
        # width: a chain has 1, a ring 2, a complete graph on n variables n - 1, a 3 × 3 grid 3
        pairs_law(n, E) = Law(fill(2, n), [[i, j] for (i, j) in E], [randn(rng, 2, 2) for _ in E], Dict{Int,Int}())
        width(n, E; observed = Dict{Int,Int}()) = (l = pairs_law(n, E); method(inference_methods(graph(Law(l.card, l.scopes, l.logs, observed)), :v1, nt, nt), :elimination).width)
        @test width(6, [(i, i + 1) for i in 1:5]) == 1
        ring = [(i, mod1(i + 1, 6)) for i in 1:6]
        @test width(6, ring) == 2
        @test width(6, ring; observed = Dict(3 => 1)) == 1           # an observed variable opens the loop
        @test width(5, [(i, j) for i in 1:5 for j in i+1:5]) == 4
        grid = [[(3r + c, 3r + c + 1) for r in 0:2 for c in 1:2]; [(3r + c, 3r + c + 3) for r in 0:1 for c in 1:3]]
        @test width(9, grid) == 3
        # a graph that is too wide to enumerate, and narrow to eliminate
        long = [(i, i + 1) for i in 1:39]
        g = graph(pairs_law(40, [long; [(1, 40)]]))
        ms = inference_methods(g, :v1, nt, nt)
        @test property_status(method(ms, :cluster), :applicable) === :violated
        a = budgeted_infer(g, :v1, nt, nt, certified(1e-9))
        @test a.method === :elimination && all_verified(a)
    end

    @testset "sampling" begin
        l = random_law(Xoshiro(2), 4; extra = 1, β = 0.5, observe = true)
        a = budgeted_infer(graph(l), [:v1, :v2, :v3, :v4], nt, nt; methods = :sampling, samples = 2000, rng = Xoshiro(4))
        p = enumerated(l)
        @test maximum(tv(a.marginals[name(v)], p[v]) for v in 1:4) < 0.06
        @test property_status(a, :error_bound) === :unknown
    end

    # Gaussian loops, and a switch in one: against the joint in BigFloat.
    function gaussian(rng, ::Type{T}; scale = 1.0, switched = false) where {T}
        b = GraphBuilder()
        r = copy(rng)
        foreach(v -> variable!(b, v, 2), (:x, :y, :z)); switched && variable!(b, :k, 2)
        m, P = randn(r, 2), Matrix(1.0I, 2, 2) ./ scale
        factor!(b, :p, PriorFactor(:x, GaussianBelief(T.(P) * T.(m), T.(P)), identity)); connect!(b, :p, :x, :x)
        for (i, (u, v)) in enumerate(((:x, :y), (:y, :z), (:x, :z)))
            sw = switched && i == 1
            K = sw ? 2 : 1
            Q = sw ? cat(Matrix(1.0I, 2, 2), Matrix(2.0I, 2, 2); dims = 3) : Matrix(1.0I, 2, 2)
            factor!(b, Symbol(:f, i), Linear{T}(T.(randn(r, 2, 2)), T.(randn(r, 2, K)), T.(Q), sw))
            connect!(b, Symbol(:f, i), :x, u); connect!(b, Symbol(:f, i), :y, v); sw && connect!(b, Symbol(:f, i), :k, :k)
        end
        switched && (factor!(b, :pk, PriorFactor(:k, CategoricalBelief(Val(:log), T.([-0.5, -1.0]), nothing), identity)); connect!(b, :pk, :k, :k))
        factor!(b, :d, DataFactor(:x, T.([0.5, -1.0]))); connect!(b, :d, :x, :z; direction = Emitting())
        return build(b)
    end
    # a bound on the total variation between two Gaussians, by Pinsker's inequality
    function gauss_tv(a, b)
        m, S = big.(belief_mean(a)) - belief_mean(b), big.(Matrix(belief_cov(a)))
        R = belief_cov(b) \ S
        return Float64(sqrt(max(big(0.0), dot(m, belief_cov(b) \ m) + tr(R) - 2 - log(det(R)))) / 2)
    end

    @testset "Gaussian loops: the bound comes from the conditioning" begin
        bounds = Float64[]
        for i in 1:10, scale in (1.0, 1e6, 1e10)
            rng = Xoshiro(100 + i)
            g, ref = gaussian(rng, Float64; scale), gaussian(rng, BigFloat; scale)
            m = method(inference_methods(g, [:x, :y], nt, nt), :cluster)
            @test property_status(m, :error_bound) === :unknown && m.error == Inf
            a = budgeted_infer(g, [:x, :y], nt, nt, certified(1.0))
            exact = budgeted_infer(ref, [:x, :y], nt, nt; methods = :cluster)
            isrefused(a) && continue
            @test a.method === :cluster && property_check(a, :error_bound).method === :conditioning
            @test max(gauss_tv(a.marginals.x, exact.marginals.x), gauss_tv(a.marginals.y, exact.marginals.y)) <= a.error
            push!(bounds, a.error)
        end
        @test length(bounds) >= 20
        g = gaussian(Xoshiro(1), Float64)
        a = budgeted_infer(g, :x, nt, nt, certified(1e-9))
        @test all_verified(a)
        # a tighter error than the conditioning allows: the method ran and was refused
        r = budgeted_infer(g, :x, nt, nt, certified(a.error / 2))
        @test isrefused(r) && property_check(r, :cluster).method === :run
        # too small a budget: it may do, and a budget of its cost decides
        r = budgeted_infer(g, :x, nt, nt, certified(1e-9; cost = 1))
        @test isrefused(r) && isempty(r.sufficient) && only(r.possible).method === :cluster
        m = only(r.possible)
        @test all_verified(budgeted_infer(g, :x, nt, nt, certified(1e-9; cost = m.cost, memory = m.memory)))
        # a direction that nothing determines has no bound
        b = GraphBuilder(); variable!(b, :x, 2); variable!(b, :y, 2)
        factor!(b, :f, Linear{Float64}([1.0 0; 0 1], zeros(2, 1), Matrix(1.0I, 2, 2), false)); connect!(b, :f, :x, :x); connect!(b, :f, :y, :y)
        r = budgeted_infer(build(b), :x, nt, nt, certified(1.0))
        @test isrefused(r) && property_status(r, :cluster) === :violated
    end

    @testset "a switch in a Gaussian loop" begin
        for i in 1:10
            rng = Xoshiro(200 + i)
            g, ref = gaussian(rng, Float64; switched = true), gaussian(rng, BigFloat; switched = true)
            a = budgeted_infer(g, [:k, :x], nt, nt, certified(1e-8))
            exact = budgeted_infer(ref, [:k, :x], nt, nt; methods = :cluster)
            @test a.method === :cluster && all_verified(a)
            pk = exp.(exact.marginals.k.logp)
            @test tv(a.marginals.k, pk ./ sum(pk)) <= a.error
            for (u, v) in zip(a.marginals.x.components, exact.marginals.x.components)
                @test gauss_tv(u, v) <= a.error
            end
            @test property_status(method(a.methods, :elimination), :applicable) === :violated
        end
    end

    @testset "Gaussian tree: exact, without a bound on its rounding" begin
        b = GraphBuilder(); variable!(b, :x, 1); variable!(b, :y, 1)
        factor!(b, :p, PriorFactor(:x, GaussianBelief([1.0], [2.0;;]), identity)); connect!(b, :p, :x, :x)
        factor!(b, :r, RelayFactor(:in, :out)); connect!(b, :r, :in, :x); connect!(b, :r, :out, :y)
        g = build(b)
        a = budgeted_infer(g, :y, nt, nt)
        @test a.method === :tree_messages && belief_mean(a.marginals.y) ≈ [0.5]
        @test property_status(a, :error_bound) === :unknown
        @test isrefused(budgeted_infer(g, :y, nt, nt, certified(0.1)))
    end

    @testset "refused input" begin
        g = graph(triangle)
        @test_throws ArgumentError budgeted_infer(g, :nope, nt, nt)
        @test_throws ArgumentError budgeted_infer(g, [:v1, :v1], nt, nt)
        @test_throws ArgumentError budgeted_infer(g, Symbol[], nt, nt)
        @test_throws ArgumentError budgeted_infer(g, :v1, nt, nt; methods = :magic)
        @test_throws ArgumentError budgeted_infer(g, :v1, nt, nt; sweeps = 0)
        @test_throws ArgumentError InferenceBudget(cost = -1)
        @test_throws ArgumentError InferenceBudget(error = NaN)
        impossible = Law([2, 2], [[1, 2], [1, 2]], [[0.0 -Inf; -Inf -Inf], [-Inf 0.0; 0.0 0.0]], Dict{Int,Int}())
        @test_throws ArgumentError budgeted_infer(graph(impossible), :v1, nt, nt; methods = :elimination)
    end
end
end
