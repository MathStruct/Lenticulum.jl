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
function graph(l::Law, ::Type{T} = Float64) where {T}
    b = GraphBuilder()
    for (v, K) in enumerate(l.card)
        variable!(b, name(v), K)
    end
    for (f, (s, t)) in enumerate(zip(l.scopes, l.logs))
        factor!(b, Symbol(:f, f), TableFactor(NamedTuple{Tuple(ch.(eachindex(s)))}(size(t)), T.(t)))
        for (j, v) in enumerate(s)
            connect!(b, Symbol(:f, f), ch(j), name(v))
        end
    end
    for (v, k) in l.observed
        factor!(b, Symbol(:d, v), DataFactor(:x, k)); connect!(b, Symbol(:d, v), :x, name(v); direction = Emitting())
    end
    return build(b)
end
# The reference, always at 512 bits: `T` can be a BigFloat of a lower default precision, where the reference would round too.
enumerated(l::Law) = setprecision(() -> _enumerated(l), BigFloat, 512)
function _enumerated(l::Law)
    p = [big(0.0) for _ in CartesianIndices(Tuple(l.card))]
    for I in CartesianIndices(p)
        all(((v, k),) -> I[v] == k, l.observed) || continue
        p[I] = exp(sum(big(t[(I[v] for v in s)...]) for (s, t) in zip(l.scopes, l.logs)))
    end
    Z = sum(p)
    return [vec(sum(p; dims = Tuple(k for k in eachindex(l.card) if k != v))) ./ Z for v in eachindex(l.card)]
end
tv(b::CategoricalBelief, p) = setprecision(() -> (q = exp.(BigFloat.(b.logp)); Float64(sum(abs, q ./ sum(q) .- p) / 2)), BigFloat, 512)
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

    # Three variables in a triangle: flooding converges from every start to the belief 1/92, and the
    # probability is 0.43 (V128, `triangle_converges_to_wrong`).
    J, θ = log(100) / 2, log(91 / 100) / 2
    spin = (-1, 1)
    triangle = Law([2, 2, 2], [[1, 2], [2, 3], [3, 1], [1], [2], [3]],
        [[[J * s * t for s in spin, t in spin] for _ in 1:3]; [[θ * s for s in spin] for _ in 1:3]], Dict{Int,Int}())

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

    # Pairs of tables whose large entries cancel: what is left is a law of moderate size under the rounding of large sums.
    function cancelling(rng, l::Law, M, ::Type{T}) where {T}
        scopes, logs = copy(l.scopes), [Float64.(T.(t)) for t in l.logs]
        for _ in 1:3
            f = rand(rng, eachindex(l.scopes))
            t = Float64.(T.(M .* (1 .+ rand(rng, size(l.logs[f])...))))
            push!(scopes, l.scopes[f]); push!(logs, t)
            push!(scopes, l.scopes[f]); push!(logs, -t)
        end
        o = randperm(rng, length(scopes))
        return Law(l.card, scopes[o], logs[o], l.observed)
    end
    # every certificate of every method for every variable, against the enumeration; how many there were
    function check_certificates(g, p; kw...)
        q = name.(eachindex(p)); n = 0
        for m in (:elimination, :tree_messages, :cluster, :cut_messages, :messages, :sampling)
            a = budgeted_infer(g, q, nt, nt, certified(1.0; kw...); methods = m, samples = 10)
            isrefused(a) && continue
            @test m in (:elimination, :tree_messages, :cluster, :cut_messages)
            @test 0 < a.error <= 1 && all_verified(a) && a.operations <= a.cost
            @test maximum(tv(a.marginals[name(v)], p[v]) for v in eachindex(p)) <= a.error
            n += 1
        end
        return n
    end

    @testset "certificates in other number types, with large tables that cancel, and with zeros" begin
        rng, n, refused = Xoshiro(3), 0, 0
        function both(T, i)
            l = random_law(rng, rand(rng, 2:4); extra = i % 3, β = rand(rng, (0.1, 1.0, 3.0)), observe = i % 4 == 0, zeros = i % 2 == 0)
            M = rand(rng, (0.0, 1e2, 5e4, 1e7, 1e12, 1e20))
            T === Float16 && (M = min(M, 100.0))
            l = cancelling(rng, l, M, T)
            k = check_certificates(graph(l, T), enumerated(l))
            n += k; k == 0 && (refused += 1)
        end
        for i in 1:40, T in (Float16, Float32, Float64); both(T, i); end
        for bits in (24, 2048), i in 1:20          # the unit roundoff of 2048 bits is below the smallest Float64
            setprecision(() -> both(BigFloat, i), BigFloat, bits)
        end
        @test n > 150 && refused > 20              # both happen: a bound, and weights too large for one
    end

    @testset "the size of the bound" begin
        l = random_law(Xoshiro(3), 5; β = 2.0)
        for m in (:elimination, :tree_messages, :cluster)
            @test budgeted_infer(graph(l), :v2, nt, nt, certified(1.0); methods = m).error < 1e-11
            @test 1e-7 < budgeted_infer(graph(l, Float32), :v2, nt, nt, certified(1.0); methods = m).error < 1e-2
        end
    end

    @testset "review L-027: no false certificate" begin
        # 1. three tables on a switch that cancel, beside a Gaussian
        for T in (Float32, Float64), M in (5e4, 1e7, 1e20)
            b = GraphBuilder(); variable!(b, :k, 2); variable!(b, :x, 1)
            for (f, t) in enumerate(([M, M], [1.1, 0.3], [-M, -M]))
                factor!(b, Symbol(:f, f), TableFactor((c = 2,), T.(t))); connect!(b, Symbol(:f, f), :c, :k)
            end
            factor!(b, :p, PriorFactor(:x, GaussianBelief(T[1], T[2;;]), identity)); connect!(b, :p, :x, :x)
            g = build(b)
            r = budgeted_infer(g, :k, nt, nt, certified(1.0))
            @test isrefused(r) && isempty(r.sufficient)
            a = budgeted_infer(g, :k, nt, nt; methods = :cluster)
            @test a.error == Inf && property_status(a, :error_bound) === :unknown
            # the same tables without the Gaussian: a bound that holds, or none
            l = Law([2], [[1], [1], [1]], [Float64.(T.(t)) for t in ([M, M], [1.1, 0.3], [-M, -M])], Dict{Int,Int}())
            check_certificates(graph(l, T), enumerated(l))
        end
        # 3. an error of Inf does not turn "no bound" into a bound
        g = graph(triangle)
        r = budgeted_infer(g, :v1, nt, nt, certified(Inf); methods = :messages)
        @test isrefused(r) && isempty(r.sufficient)
        a = budgeted_infer(g, :v1, nt, nt, InferenceBudget(error = Inf); methods = :messages)
        @test !all_verified(a)
        # 4. the cut that is taken in the run costs no more than what was predicted
        rng = Xoshiro(4)
        for i in 1:40
            g = graph(random_law(rng, rand(rng, 4:7); extra = rand(rng, 2:5), β = rand(rng, (0.1, 1.0)), triple = isodd(i)))
            a = budgeted_infer(g, [:v1, :v3], nt, nt; methods = :cut_messages, sweeps = 3)
            isrefused(a) && continue
            @test a.operations <= a.cost && a.error <= only(m for m in a.methods if m.method === :cut_messages).error
        end
        # 5. ten free binary variables: ten tables, ten marginals, the sums of nine variables and a working array of two numbers
        l = Law(fill(2, 10), [[v] for v in 1:10], [randn(rng, 2) for _ in 1:10], Dict{Int,Int}())
        @test method(inference_methods(graph(l), name.(1:10), nt, nt), :elimination).memory == 8 * (20 + 20 + 9 + 2)
        # and the working arrays are those of the run
        for i in 1:40
            l = random_law(rng, 6; extra = rand(rng, 0:5), triple = true)
            t = Mycelium._budget_problem(graph(l), :v1, nt, nt).tables
            _, ops, peak = Mycelium._eliminate(t.card, t.scopes, t.logs, 1)
            @test Mycelium._elimination_order(t.card, t.scopes, 1)[2:3] == (ops, peak)
        end
        # 6. a zero in a factor that is kept, and none in one that is cut
        l = Law([2, 2, 2], [[1, 2], [2, 3], [3, 1], [1]], [[0.0 -Inf; -Inf 0.0], [0.01 0.0; 0.0 0.01], [0.0 0.02; 0.0 0.0], [0.3, 0.0]], Dict{Int,Int}())
        @test check_certificates(graph(l), enumerated(l); cost = Inf) == 3
        a = budgeted_infer(graph(l), :v1, nt, nt, certified(0.1); methods = :cut_messages)
        @test occursin("tilt_sub_le", property_check(a, :error_bound).assumptions)
    end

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

    @testset "Gaussian loops: an estimate from the conditioning, and no certificate" begin
        estimate(a) = parse(Float64, match(r"wrong by (\S+) ", property_check(a, :error_bound).reason)[1])
        estimates = Float64[]
        for i in 1:10, scale in (1.0, 1e6, 1e10), switched in (false, true)
            rng = Xoshiro(100 + i)
            g, ref = gaussian(rng, Float64; scale, switched), gaussian(rng, BigFloat; scale, switched)
            r = budgeted_infer(g, [:x, :y], nt, nt, certified(1.0))
            @test isrefused(r) && isempty(r.sufficient) && isempty(r.possible) && property_status(r, :cluster) === :unknown
            a = budgeted_infer(g, [:x, :y], nt, nt)
            exact = budgeted_infer(ref, [:x, :y], nt, nt; methods = :cluster)
            @test a.method === :cluster && a.error == Inf && !all_verified(a)
            parts(b) = b isa GaussianBelief ? [b] : b.components
            worst = maximum(gauss_tv(u, v) for q in (:x, :y) for (u, v) in zip(parts(a.marginals[q]), parts(exact.marginals[q])))
            @test worst < 1e-4
            switched || (@test worst <= estimate(a); push!(estimates, estimate(a)))
        end
        @test maximum(estimates) > 10 * minimum(estimates)          # it sees the conditioning
        b = GraphBuilder(); variable!(b, :x, 2); variable!(b, :y, 2)
        factor!(b, :f, Linear{Float64}([1.0 0; 0 1], zeros(2, 1), Matrix(1.0I, 2, 2), false)); connect!(b, :f, :x, :x); connect!(b, :f, :y, :y)
        @test estimate(budgeted_infer(build(b), :x, nt, nt)) == Inf   # a direction that nothing determines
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
