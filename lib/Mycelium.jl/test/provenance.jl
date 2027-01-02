# I56: `check_composition` against exact joints (`provenance.md`).
#
# The oracle: a world with a known joint law of y and the observations. Each model's message is
# computed from that law exactly as declared (posterior or likelihood, permuted or rotated
# coordinates, another reference measure, a repeated observation), stored in a factor of a real
# graph, and the marginal of `infer!` is compared with the conditional of the joint. With complete
# and true declarations the check must report a violation exactly when the two differ. With some of
# them left out it may say less, and must not say anything wrong.
using Test, Mycelium, LenticulumCore, LinearAlgebra, Random

module I56
using Mycelium, LenticulumCore, LinearAlgebra, Random

const DECLARED = (:message_meaning, :coordinates, :reference_measure, :priors_agree, :prior_counted_once, :prior_support, :evidence_distinct)
verified(r) = all_verified(r, DECLARED; allow_inapplicable = true)

simplex(rng, n) = (w = 0.1 .+ rand(rng, n); w ./ sum(w))
columns(rng, m, n) = reduce(hcat, [simplex(rng, m) for _ in 1:n])     # p(x | y), one column per y

# a stored message on one variable, whatever it means
message(b) = PriorFactor(:y, b, x -> 0.0)
function star(messages; space = nothing)
    b = GraphBuilder()
    variable!(b, :y, space)
    for (name, m) in messages
        factor!(b, name, message(m))
        connect!(b, name, :y, :y; direction = Emitting())
    end
    return b
end
function composed(b::GraphBuilder)
    g = build(b)
    _, _, _, store = infer!(g, tree_schedule(g), (;), (;))
    return marginal(store, g, 1)
end

without(p::Provenance, field) = Provenance(field === :meaning ? nothing : p.meaning;
    (f => (f === field ? nothing : getfield(p, f)) for f in (:coordinates, :reference, :prior, :evidence))...)

# A declaration that is a trait of the factor type.
struct Declaring{F} <: AbstractLenticulumFactor
    f::F
    declared::Provenance
end
LenticulumCore.channels(d::Declaring) = LenticulumCore.channels(d.f)
LenticulumCore.supports_polarity(d::Declaring, p::Polarity) = LenticulumCore.supports_polarity(d.f, p)
LenticulumCore.supported_polarities(d::Declaring) = LenticulumCore.supported_polarities(d.f)
Mycelium.factor_message(d::Declaring, a::Symbol, b, c, e, ps, st) = Mycelium.factor_message(d.f, a, b, c, e, ps, st)
Mycelium.declared_provenance(d::Declaring, ::Symbol) = d.declared

# One random composition on a finite table: y with K states, observations independent given y.
function table_case(rng)
    K, n = rand(rng, 2:4), rand(rng, 1:3)
    p = rand(rng) < 0.3 ? fill(1 / K, K) : simplex(rng, K)
    L = [columns(rng, 3, K) for _ in 1:n]                              # model i sees x_i …
    x = rand(rng, 1:3, n)
    ids = collect(1:n)
    n > 1 && rand(rng) < 0.25 && (ids[n] = 1; L[n] = L[1]; x[n] = x[1])   # … or the last sees x_1 again
    σ = rand(rng) < 0.2 ? circshift(1:K, 1) : collect(1:K)              # of the last model's states
    w = rand(rng) < 0.2 ? simplex(rng, K) : ones(K)                      # reference measure of the last posterior
    messages, declared = Pair{Symbol,Any}[], Pair{Symbol,Provenance}[]
    carriers = 0
    for i in 1:n
        lik = L[i][x[i], :]
        s, c = i == n ? (σ, σ == 1:K ? :class : :shifted) : (1:K, :class)
        v, ref = i == n ? (w, w == ones(K) ? :counting : :weighted) : (ones(K), :counting)
        if rand(rng) < 0.5
            carriers += 1
            push!(messages, Symbol(:m, i) => CategoricalBelief((p .* lik ./ v)[s]))
            push!(declared, Symbol(:m, i) => Provenance(rand(rng, (:posterior, :joint)); coordinates = c, reference = ref,
                prior = CategoricalBelief((p ./ v)[s]), evidence = (ids[i],)))
        else
            push!(messages, Symbol(:m, i) => CategoricalBelief(lik[s]))
            push!(declared, Symbol(:m, i) => Provenance(:likelihood; coordinates = c, prior = :none, evidence = (ids[i],)))
        end
    end
    # the joint law, summed over the observations nobody made: p(y | the distinct observations)
    distinct = unique(i -> ids[i], 1:n)
    joint = [p[y] * prod(L[i][x[i], y] for i in distinct) for y in 1:K]
    target = Provenance(:posterior; coordinates = :class, reference = :counting, prior = CategoricalBelief(p), evidence = unique(ids))
    b = star(messages)
    wrong = maximum(abs, probabilities(composed(b)) .- joint ./ sum(joint)) > 1e-9
    return b, declared, target, wrong
end

spd(rng, n) = (A = randn(rng, n, n); Matrix(Symmetric(A * A' + 0.5I)))
tilt(b::GaussianBelief, c::GaussianBelief) = GaussianBelief(b.η - c.η, Matrix(Symmetric(b.Λ - c.Λ)))
turn(b::GaussianBelief, Q) = GaussianBelief(Q * b.η, Matrix(Symmetric(Q * b.Λ * Q')))

# The same with y ∈ ℝ², x_i = A_i y + noise. The oracle is the dense joint covariance of (y, x), conditioned.
function gaussian_case(rng)
    d, n = 2, rand(rng, 1:3)
    m, S = randn(rng, d), spd(rng, d)
    prior = Gaussian(m, S)
    A = [randn(rng, 2, d) for _ in 1:n]
    R = [spd(rng, 2) for _ in 1:n]
    x = [randn(rng, 2) for _ in 1:n]
    ids = collect(1:n)
    n > 1 && rand(rng) < 0.25 && (ids[n] = 1; A[n] = A[1]; R[n] = R[1]; x[n] = x[1])
    c, s = cos(0.7), sin(0.7)
    Q = rand(rng) < 0.2 ? [c -s; s c] : Matrix(1.0I, 2, 2)
    base = rand(rng) < 0.2 ? Gaussian(zeros(d), 100.0 * Matrix(I, d, d)) : uninformative(d)
    messages, declared = Pair{Symbol,Any}[], Pair{Symbol,Provenance}[]
    for i in 1:n
        lik = GaussianBelief(A[i]' * (R[i] \ x[i]), Matrix(Symmetric(A[i]' * (R[i] \ A[i]))))
        q, cs = i == n ? (Q, Q == I ? :world : :body) : (Matrix(1.0I, 2, 2), :world)
        μ, ref = i == n ? (base, iszero(base.Λ) ? :lebesgue : :gauss) : (uninformative(d), :lebesgue)
        if rand(rng) < 0.5
            push!(messages, Symbol(:m, i) => turn(tilt(combine(prior, lik), μ), q))
            push!(declared, Symbol(:m, i) => Provenance(:posterior; coordinates = cs, reference = ref, prior = turn(tilt(prior, μ), q), evidence = (ids[i],)))
        else
            push!(messages, Symbol(:m, i) => turn(lik, q))
            push!(declared, Symbol(:m, i) => Provenance(:likelihood; coordinates = cs, prior = :none, evidence = (ids[i],)))
        end
    end
    distinct = unique(i -> ids[i], 1:n)
    H = reduce(vcat, A[distinct])
    V = H * S * H' + cat(R[distinct]...; dims = (1, 2))
    G = S * H' / V
    μ, Σ = m + G * (reduce(vcat, x[distinct]) - H * m), S - G * H * S
    target = Provenance(:posterior; coordinates = :world, reference = :lebesgue, prior, evidence = unique(ids))
    b = star(messages; space = d)
    y = composed(b)
    Λ = inv(Σ)                              # canonical, since the composition of likelihoods alone may be improper
    wrong = norm(y.Λ - Λ) + norm(y.η - Λ * μ) > 1e-7 * (norm(Λ) + norm(Λ * μ))
    return b, declared, target, wrong
end

# One to three pair tables on random pairs of up to five variables, each the likelihood of its own
# observation and the prior of every variable uniform. Both channels of a table may be on one variable.
function loopy_case(rng)
    nv, nf = rand(rng, 2:5), rand(rng, 1:3)
    ends = [(rand(rng, 1:nv), rand(rng, 1:nv)) for _ in 1:nf]
    tables = [0.05 .+ rand(rng, 2, 2) for _ in 1:nf]
    used = sort!(unique(collect(Iterators.flatten(ends))))
    b = GraphBuilder()
    foreach(v -> variable!(b, Symbol(:v, v), 2), used)
    decl = Pair{Symbol,Any}[]
    for (i, (s, t)) in enumerate(ends)
        f = Symbol(:f, i)
        factor!(b, f, TableFactor((s = 2, t = 2), log.(tables[i])))
        connect!(b, f, :s, Symbol(:v, s)); connect!(b, f, :t, Symbol(:v, t))
        P = Provenance(:likelihood; coordinates = :c, reference = :counting, prior = CategoricalBelief([0.5, 0.5]), evidence = (i,))
        push!(decl, f => (s = P, t = P))
    end
    g = build(b)
    joint = zeros(ntuple(_ -> 2, nv))
    for k in CartesianIndices(joint)
        joint[k] = prod(tables[i][k[s], k[t]] for (i, (s, t)) in enumerate(ends))
    end
    _, _, _, store = infer!(g, flooding_schedule(g), (;), (;); maxsweeps = 500, tol = 1e-12)
    wrong = any(enumerate(used)) do (i, v)
        exact = [sum(selectdim(joint, v, k)) for k in 1:2]
        maximum(abs, probabilities(marginal(store, g, i)) .- exact ./ sum(exact)) > 1e-9
    end
    targets = NamedTuple(Symbol(:v, v) => (Provenance(:posterior; prior = CategoricalBelief([0.5, 0.5]))) for v in used)
    return g, check_composition(g; declarations = NamedTuple(decl), targets), wrong, any(e -> e[1] == e[2], ends)
end
end # module I56

@testset "I56: evidence provenance" begin
    @testset "declarations" begin
        @test_throws ArgumentError Provenance(:belief)
        @test_throws ArgumentError Provenance(:posterior; prior = :none)
        @test_throws ArgumentError Provenance(; prior = :none)
        @test_throws ArgumentError Provenance(:likelihood; evidence = 3)
        @test Provenance().evidence === nothing
        @test Provenance(; evidence = ()).evidence == []
        @test Provenance(; evidence = :x).evidence == [:x]
        @test Provenance(; evidence = Set([1])).evidence == [1]
        @test declared_provenance(DataFactor(:x, 1.0), :x) === nothing
        L = Provenance(:likelihood; prior = :none)
        @test_throws ArgumentError check_composition(Pair{Symbol,Provenance}[])
        @test_throws ArgumentError check_composition([:a => L, :a => L])
        @test_throws ArgumentError check_composition([:a => L, :b => 1])
        @test_throws ArgumentError check_composition([:a => L]; target = L)
        @test_throws ArgumentError check_composition([:a => L]; target = CategoricalBelief([0.5, 0.5]))
        @test_throws ArgumentError check_composition([:a => L]; tol = NaN)
        b = I56.star([:a => CategoricalBelief([0.5, 0.5])])
        @test_throws ArgumentError check_composition(b; declarations = (c = (y = L,),))
        @test_throws ArgumentError check_composition(b; declarations = (a = (z = L,),))
        @test_throws ArgumentError check_composition(b; targets = (z = Provenance(),))
    end

    # Complete and true declarations: `violated` exactly where the product is not the joint answer.
    for (what, case, N) in (("tables", I56.table_case, 600), ("Gaussians", I56.gaussian_case, 400))
        @testset "random $what against the joint" begin
            rng = Xoshiro(56)
            nwrong, ngaps = 0, 0
            for _ in 1:N
                b, declared, target, wrong = case(rng)
                nwrong += wrong
                r = check_composition(b; declarations = NamedTuple(k => (y = v,) for (k, v) in declared), targets = (y = target,))
                @test has_violations(r) == wrong
                @test I56.verified(r) == !wrong
                @test (length(declared) > 1) == (property_status(r, :conditional_independence) === :unknown)
                direct = check_composition(declared; target)
                @test all(p -> property_status(direct, p) === property_status(r, p), I56.DECLARED)
                # The same without a target: what it says is still right about this joint, and a
                # product of likelihoods alone is not declared to be a posterior.
                r0 = check_composition(declared)
                @test !(wrong && I56.verified(r0))   ||
                      # the last model alone in its own coordinates or measure, which only a target contradicts
                      length(declared) == 1 || property_status(r, :reference_measure) === :violated
                # One field left out: never verified, and a reported violation is still one.
                i, field = rand(rng, eachindex(declared)), rand(rng, (:meaning, :coordinates, :prior, :evidence))
                partial = copy(declared)
                field === :prior && last(declared[i]).meaning === :likelihood || (partial[i] = first(declared[i]) => I56.without(
                    # `:none` belongs to a likelihood and goes with the meaning
                    last(declared[i]).prior === :none ? I56.without(last(declared[i]), :prior) : last(declared[i]), field))
                if partial[i] != declared[i]
                    ngaps += 1
                    rp = check_composition(partial; target)
                    field === :evidence && length(declared) == 1 || @test !I56.verified(rp)
                    @test !has_violations(rp) || wrong
                end
                # Nothing declared at all: nothing is verified and nothing violated.
                rn = check_composition(b; targets = (y = target,))
                @test !I56.verified(rn) && !has_violations(rn)
            end
            @test N ÷ 5 < nwrong < 4N ÷ 5     # both answers occur often
            @test ngaps > N ÷ 3
        end
    end

    @testset "random graphs with cycles against enumeration" begin
        rng = Xoshiro(307)
        nwrong, nself, nright = 0, 0, 0
        for _ in 1:400
            g, r, wrong, self = I56.loopy_case(rng)
            nwrong += wrong; nself += self; nright += !wrong
            passes = all_verified(r, (I56.DECLARED..., :acyclic_interfaces); allow_inapplicable = true)
            @test !(passes && wrong)
            @test !(all_verified(r) && wrong)
            # every connected part a tree: |V| + |F| - |E| is the number of parts
            forest = nvariables(g) + nfactors(g) - nedges(g) == length(unique(Mycelium._component_labels(nvariables(g), nfactors(g), g.edges)))
            @test passes == forest
            # only a factor that meets itself repeats an observation here, and then the answer is wrong
            @test has_violations(r) == self
            @test !self || wrong
        end
        @test nwrong > 80 && nself > 80 && nright > 80
    end

    @testset "one factor on one variable twice (review of #307)" begin
        b = GraphBuilder(); variable!(b, :y, 2)
        factor!(b, :f, TableFactor((s = 2, t = 2), log.([0.9 0.5; 0.5 0.1])))
        connect!(b, :f, :s, :y); connect!(b, :f, :t, :y)
        P(id) = Provenance(:posterior; coordinates = :c, reference = :counting, prior = CategoricalBelief([0.5, 0.5]), evidence = id)
        report(s, t) = check_composition(b; declarations = (f = (s = P(s), t = P(t)),))
        r = report((:x,), (:x,))
        @test !all_verified(r)
        @test properties_with_status(r, :violated) == [:evidence_distinct]
        @test property_status(r, :acyclic_interfaces) === property_status(r, :conditional_independence) === :unknown
        r = report((:x,), (:z,))                # different observations: still a cycle
        @test !has_violations(r) && !all_verified(r)
        @test property_status(r, :evidence_distinct) === :verified && property_status(r, :acyclic_interfaces) === :unknown
        @test property_status(report((:x,), nothing), :evidence_distinct) === :unknown
        # the same observation sent to two variables by one factor is one factor of the joint
        b = GraphBuilder(); variable!(b, :y, 2); variable!(b, :z, 2)
        factor!(b, :f, TableFactor((s = 2, t = 2), zeros(2, 2))); connect!(b, :f, :s, :y); connect!(b, :f, :t, :z)
        @test !has_violations(report((:x,), (:x,)))
    end

    a, u = CategoricalBelief([0.9, 0.1]), CategoricalBelief([0.5, 0.5])
    post(prior, id; kw...) = Provenance(:posterior; coordinates = :c, reference = :counting, prior, evidence = (id,), kw...)
    lik(prior, id) = Provenance(:likelihood; coordinates = :c, reference = :counting, prior, evidence = (id,))

    @testset "priors that differ" begin
        rng = Xoshiro(1)
        for _ in 1:50
            pa, pb = I56.simplex(rng, 3), I56.simplex(rng, 3)
            La, Lb = I56.columns(rng, 2, 3)[1, :], I56.columns(rng, 2, 3)[1, :]
            A, B = CategoricalBelief(pa), CategoricalBelief(pb)
            # both posteriors: no joint law has both marginals, and the product is the answer under neither prior
            r = check_composition([:a => post(A, 1), :b => post(B, 2)])
            @test properties_with_status(r, :violated) == [:priors_agree]
            q = probabilities(I56.composed(I56.star([:a => CategoricalBelief(pa .* La), :b => CategoricalBelief(pb .* Lb)])))
            for π in (pa, pb)
                right = π .* La .* Lb
                @test maximum(abs, q .- right ./ sum(right)) > 1e-6
                rt = check_composition([:a => post(A, 1), :b => post(B, 2)]; target = Provenance(:posterior; prior = CategoricalBelief(π)))
                @test property_status(rt, :prior_counted_once) === :violated
                @test property_status(rt, :priors_agree) === :inapplicable
            end
            # the first divided by its own prior: the exchange, right under the second one
            r = check_composition([:a => lik(A, 1), :b => post(B, 2)])
            @test I56.verified(r) && !has_violations(r)
            @test property_status(r, :stable_conditionals) === :unknown       # p(x | y) kept: an assumption
            q = probabilities(I56.composed(I56.star([:a => CategoricalBelief(pa .* La ./ pa), :b => CategoricalBelief(pb .* Lb)])))
            right = pb .* La .* Lb
            @test q ≈ right ./ sum(right)
        end
        # Two different priors whose product is the target, one of them constant: right under that target only.
        both = [:a => post(u, 1), :b => post(a, 2)]
        @test property_status(check_composition(both; target = Provenance(; prior = a)), :prior_counted_once) === :verified
        @test property_status(check_composition(both; target = Provenance(; prior = u)), :prior_counted_once) === :violated
        @test property_status(check_composition(both), :prior_counted_once) === :unknown
        @test property_status(check_composition(both), :priors_agree) === :violated
        same = check_composition([:a => lik(a, 1), :b => post(a, 2)])
        @test property_status(same, :stable_conditionals) === :inapplicable
    end

    @testset "missing priors" begin
        bare(id) = I56.without(post(a, id), :prior)
        r = check_composition([:a => bare(1), :b => bare(2)])
        @test !has_violations(r)
        @test property_status(r, :prior_counted_once) === property_status(r, :priors_agree) === :unknown
        r = check_composition([:a => bare(1), :b => lik(:none, 2)])
        @test !has_violations(r) && property_status(r, :prior_counted_once) === :unknown
        # a prior counted twice by two others is not mended by a third message that says nothing
        @test property_status(check_composition([:a => post(a, 1), :b => post(a, 2), :c => nothing]), :prior_counted_once) === :violated
        # … except under a target, which the third could complete: a ⋅ a ⋅ a⁻¹
        @test property_status(check_composition([:a => post(a, 1), :b => post(a, 2), :c => nothing]; target = Provenance(; prior = a)), :prior_counted_once) === :unknown
        # only likelihoods: nobody brings the prior
        two = [:a => lik(:none, 1), :b => lik(:none, 2)]
        @test property_status(check_composition(two), :prior_counted_once) === :unknown
        @test property_status(check_composition(two; target = Provenance(; prior = a)), :prior_counted_once) === :violated
        @test property_status(check_composition(two; target = Provenance(; prior = u)), :prior_counted_once) === :verified
        # a likelihood that does not say which prior was divided out: its support is not known
        @test property_status(check_composition([:a => lik(nothing, 1), :b => post(a, 2)]), :prior_support) === :unknown
        # priors known by name only
        named = check_composition([:a => post(:p, 1), :b => post(:p, 2)])
        @test property_status(named, :priors_agree) === :verified && property_status(named, :prior_counted_once) === :unknown
        @test property_status(check_composition([:a => post(:p, 1), :b => post(:q, 2)]), :priors_agree) === :unknown
        @test property_status(check_composition([:a => post(:p, 1), :b => post(a, 2), :c => post(a, 3)]), :prior_counted_once) === :violated
    end

    @testset "repeated observations" begin
        # a fair bit, read correctly 9 times in 10, and the same reading again: 81/82 instead of 9/10
        L = CategoricalBelief([0.9, 0.1])
        q = probabilities(I56.composed(I56.star([:a => L, :b => L])))
        @test q[1] ≈ 81 / 82
        r = check_composition([:a => post(u, :x), :b => post(u, :x)])
        @test properties_with_status(r, :violated) == [:evidence_distinct]
        # an observation that determines y can be repeated without harm. The declarations do not show it.
        D = CategoricalBelief([1.0, 0.0])
        @test probabilities(I56.composed(I56.star([:a => D, :b => D]))) == [1.0, 0.0]
        @test property_status(r, :evidence_distinct) === :violated
        # half a declaration can show a repetition, but not its absence
        half(id) = Provenance(:likelihood; coordinates = :c, prior = :none, evidence = id)
        @test property_status(check_composition([:a => half(:x), :b => half(nothing), :c => half(:x)]), :evidence_distinct) === :violated
        @test property_status(check_composition([:a => half(:x), :b => half(nothing), :c => half(:z)]), :evidence_distinct) === :unknown
    end

    @testset "no conditional independence: declarations cannot see it" begin
        rng = Xoshiro(2)
        for _ in 1:50
            p = I56.simplex(rng, 3)
            pair = [reshape(I56.simplex(rng, 4), 2, 2) for _ in 1:3]          # p(x₁, x₂ | y), dependent
            L1, L2 = [sum(t[1, :]) for t in pair], [sum(t[:, 1]) for t in pair]
            P = CategoricalBelief(p)
            decl = [:a => post(P, 1), :b => lik(:none, 2)]
            r = check_composition(decl)
            @test I56.verified(r) && !has_violations(r)
            @test property_status(r, :conditional_independence) === :unknown
            @test !all_verified(r)
            q = probabilities(I56.composed(I56.star([:a => CategoricalBelief(p .* L1), :b => CategoricalBelief(L2)])))
            joint = [p[y] * pair[y][1, 1] for y in 1:3]
            @test maximum(abs, q .- joint ./ sum(joint)) > 1e-6
            # the world with the same two channels and independence makes the same declarations, and there q is right
            indep = p .* L1 .* L2
            @test q ≈ indep ./ sum(indep)
        end
    end

    @testset "support" begin
        hole, full = CategoricalBelief([1.0, 0.0]), CategoricalBelief([0.5, 0.5])
        r = check_composition([:a => lik(hole, 1), :b => post(full, 2)])
        @test properties_with_status(r, :violated) == [:prior_support]
        # two channels that agree where the first prior has mass, with different answers under the second
        L = ([1.0, 1.0], [1.0, 0.0])
        @test CategoricalBelief([1.0, 0.0] .* L[1]).logp == CategoricalBelief([1.0, 0.0] .* L[2]).logp
        @test L[1] ./ sum(L[1]) != L[2] ./ sum(L[2])
        # the other way round it holds, and a prior constant on its support counts twice without harm
        @test property_status(check_composition([:a => lik(full, 1), :b => post(hole, 2)]), :prior_support) === :verified
        third = CategoricalBelief([0.5, 0.5, 0.0])
        @test property_status(check_composition([:a => post(third, 1), :b => post(third, 2)]), :prior_counted_once) === :verified
    end

    @testset "coordinates and measures" begin
        # different spaces show in the priors, and nothing is then said about them
        for (p, q) in ((a, CategoricalBelief([0.2, 0.3, 0.5])), (a, Gaussian(0.0, 1.0)), (Gaussian(0.0, 1.0), uninformative(2)),
                       (CategoricalBelief([0.9, 0.1]; labels = [:n, :v]), CategoricalBelief([0.9, 0.1]; labels = [:v, :n])))
            for kw in ((;), (; target = Provenance(; prior = p)))
                r = check_composition([:a => post(p, 1), :b => post(q, 2)]; kw...)
                @test properties_with_status(r, :violated) == [:coordinates]
                @test property_status(r, :prior_support) === :unknown
            end
            @test property_status(check_composition([:a => post(p, 1)]; target = Provenance(; prior = q)), :coordinates) === :violated
        end
        labels(l) = Provenance(:likelihood; coordinates = l, prior = :none, evidence = ())
        @test property_status(check_composition([:a => labels([:n, :v]), :b => labels([:n, :v])]), :coordinates) === :verified
        @test property_status(check_composition([:a => labels([:n, :v]), :b => labels([:v, :n])]), :coordinates) === :violated
        # undeclared measures: a violation stays, a pass does not
        r = check_composition([:a => I56.without(post(a, 1), :reference), :b => post(a, 2)])
        @test property_status(r, :reference_measure) === :unknown
        @test property_status(r, :priors_agree) === :unknown && property_status(r, :prior_counted_once) === :violated
        # the prior a likelihood was divided by is relative to a measure too
        other = Provenance(:likelihood; coordinates = :c, reference = :weighted, prior = a, evidence = (1,))
        r = check_composition([:a => other, :b => post(a, 2)])
        @test property_status(r, :reference_measure) === :inapplicable
        @test property_status(r, :prior_support) === property_status(r, :stable_conditionals) === :unknown
    end

    @testset "Gaussian comparison" begin
        rng = Xoshiro(3)
        for D in (Diagonal([1.0, 1.0]), Diagonal([1e-6, 1e6])), _ in 1:20     # whatever the units of the coordinates
            S, m = I56.spd(rng, 2), randn(rng, 2)
            scaled(m, S) = Gaussian(D * m, Matrix(Symmetric(D * S * D)))
            p = scaled(m, S)
            agree(q; kw...) = property_status(check_composition([:a => post(p, 1), :b => post(q, 2)]; kw...), :priors_agree)
            @test agree(scaled(m, S)) === :verified
            @test agree(scaled(m .+ [1e-3, 0], S)) === :violated
            @test agree(scaled(m, S + 1e-3I)) === :violated
            @test agree(scaled(m .+ [1e-3, 0], S); tol = 0.1) === :verified
        end
        flat = uninformative(2)
        @test property_status(check_composition([:a => post(flat, 1), :b => post(flat, 2)]), :prior_counted_once) === :verified
        nan = GaussianBelief([NaN], [1.0;;])
        r = check_composition([:a => post(nan, 1), :b => post(Gaussian(0.0, 1.0), 2)])
        @test !has_violations(r) && property_status(r, :priors_agree) === :unknown
        # a bound that overflows accepts nothing (review of #307)
        for (p, q) in ((GaussianBelief([0.0], [1e308;;]), GaussianBelief([0.0], [9e307;;])),
                       (GaussianBelief([1e308], [1.0;;]), GaussianBelief([9e307], [1.0;;])))
            r = check_composition([:a => post(p, 1)]; target = Provenance(; prior = q))
            @test property_status(r, :prior_counted_once) === :unknown && !all_verified(r)
            @test property_status(check_composition([:a => post(p, 1), :b => post(q, 2)]), :priors_agree) === :unknown
        end
        r = check_composition([:a => post(GaussianBelief([0.0], [1e3;;]), 1)]; target = Provenance(; prior = GaussianBelief([0.0], [9e2;;])))
        @test property_status(r, :prior_counted_once) === :violated
        f32 = GaussianBelief(Float32[1], Float32[2;;])
        @test property_status(check_composition([:a => post(f32, 1), :b => post(GaussianBelief([1.0], [2.0;;]), 2)]), :priors_agree) === :verified
    end

    @testset "graphs" begin
        # Two joint tables that share y, x and z observed: p(x, y) q(y, z). y's prior is in both, and
        # the third factor divides it out once.
        rng = Xoshiro(4)
        function joints(rng; divide, order = 1:3)
            py = I56.simplex(rng, 3)
            p, q = I56.columns(rng, 2, 3) .* py', I56.columns(rng, 2, 3) .* py'       # p(x, y), q(z, y)
            b = GraphBuilder()
            variable!(b, :x, 2); variable!(b, :y, 3); variable!(b, :z, 2)
            factor!(b, :p, TableFactor((x = 2, y = 3), log.(p))); connect!(b, :p, :x, :x); connect!(b, :p, :y, :y)
            factor!(b, :q, TableFactor((z = 2, y = 3), log.(q))); connect!(b, :q, :z, :z); connect!(b, :q, :y, :y)
            factor!(b, :dx, DataFactor(:v, 1)); connect!(b, :dx, :v, :x; direction = Emitting())
            factor!(b, :dz, DataFactor(:v, 2)); connect!(b, :dz, :v, :z; direction = Emitting())
            divide && (factor!(b, :divide, TableFactor((y = 3,), -log.(py))); connect!(b, :divide, :y, :y))
            exact = py .* (p[1, :] ./ py) .* (q[2, :] ./ py)
            return b, py, exact ./ sum(exact)
        end
        J(prior) = Provenance(:joint; coordinates = :c, reference = :counting, prior = CategoricalBelief(prior), evidence = ())
        for divide in (true, false)
            b, py, exact = joints(rng; divide)
            decl = (p = (y = J(py),), q = (y = J(py),))
            divide && (decl = merge(decl, (divide = (y = J(1 ./ py),),)))
            r = check_composition(b; declarations = decl, targets = (y = Provenance(:posterior; prior = CategoricalBelief(py)),))
            g = build(b)
            _, _, _, store = infer!(g, tree_schedule(g), (;), (;))
            right = isapprox(probabilities(marginal(store, g, 2)), exact; atol = 1e-10)
            @test right == divide
            at_y = Mycelium.property_checks(r, :y)
            @test property_status(at_y, :prior_counted_once) === (divide ? :verified : :violated)
            @test property_status(r, :acyclic_interfaces) === :verified
            @test property_status(r, :conditional_independence) === :unknown
            @test property_status(r, :evidence_distinct) === :unknown                 # the data factors declare nothing
            @test property_status(Mycelium.property_checks(r, :x), :message_meaning) === :unknown
            # a graph and its builder give the same report
            r2 = check_composition(g; declarations = decl, targets = (y = Provenance(:posterior; prior = CategoricalBelief(py)),))
            @test r2.checks == r.checks && r2.subjects == r.subjects
        end

        # an observation inside one model, and clamped again at another variable of the same part
        b, py, _ = joints(rng; divide = true)
        saw(id) = Provenance(:likelihood; prior = :none, evidence = id)
        r = check_composition(b; declarations = (p = (x = saw(:scan), y = saw(())), dz = (v = saw(:scan),)))
        @test property_status(r, :evidence_distinct) === :violated
        # two parts that are not connected cannot count anything twice
        b2 = GraphBuilder()
        for (v, f) in ((:y1, :f1), (:y2, :f2)); variable!(b2, v); factor!(b2, f, I56.message(a)); connect!(b2, f, :y, v); end
        r = check_composition(b2; declarations = (f1 = (y = saw(:scan),), f2 = (y = saw(:scan),)))
        @test Set(properties_with_status(r, :inapplicable)) == Set((:evidence_distinct, :conditional_independence, :acyclic_interfaces))
        @test length(property_checks(r)) == 3 && !all_verified(r)

        # Three bits with x = y, y = z, x ≠ z: every two laws agree, and there is no joint law.
        b3 = GraphBuilder()
        foreach(v -> variable!(b3, v, 2), (:x, :y, :z))
        eq, ne = [0.0 -Inf; -Inf 0.0], [-Inf 0.0; 0.0 -Inf]
        decl = Pair{Symbol,Any}[]
        for (f, s, t, T) in ((:f, :x, :y, eq), (:g, :y, :z, eq), (:h, :x, :z, ne))
            factor!(b3, f, TableFactor((s = 2, t = 2), T)); connect!(b3, f, :s, s); connect!(b3, f, :t, t)
            push!(decl, f => (s = J([0.5, 0.5]), t = J([0.5, 0.5])))
        end
        r = check_composition(b3; declarations = NamedTuple(decl))
        @test I56.verified(r) && !has_violations(r)
        @test property_status(r, :acyclic_interfaces) === :unknown && !all_verified(r)

        # a declaration made by the factor type, and one given at the call that takes precedence
        b4 = GraphBuilder(); variable!(b4, :y)
        for f in (:f, :g)
            factor!(b4, f, I56.Declaring(I56.message(a), post(a, f))); connect!(b4, f, :y, :y; direction = Emitting())
        end
        @test properties_with_status(check_composition(b4), :violated) == [:prior_counted_once]
        r = check_composition(b4; declarations = (g = (y = lik(a, :g),),))
        @test !has_violations(r) && I56.verified(r)
        @test occursin("prior_counted_once: violated", sprint(show, MIME("text/plain"), check_composition(b4)))

        # a sink sends nothing: no message to compare
        b5 = I56.star([:f => a]); factor!(b5, :loss, LossFactor((:y,), abs2)); connect!(b5, :loss, :y, :y; direction = Absorbing())
        @test isempty(Mycelium.property_checks(check_composition(b5), :y))
    end
end
