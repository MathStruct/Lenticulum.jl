# G13: from a relation to a probability kernel by giving every answer of an input the same mass.
#
# Every pair of composable total relations R : X → Y, S : Y → Z on sets of sizes 1 to 3, in exact
# fractions. K(R) divides each row of R by its number of ones.
#
# 1. Support and probability mismatches of K(R)K(S) against K(R∘S), split by which of the two are maps.
# 2. Classes of relations: is the class closed under composition, and does K preserve composition on it?
# 3. K and the tensor product.
# 4. Bayes inversion on observations of positive evidence: the composition law of the inversions of
#    K(R), K(S), and whether the inversions of K(R)K(S) and K(R∘S) differ when the kernels do.
# 5. The two counterexamples of the vault, and one on two-element sets.
# A statement that the note calls proved is asserted here; the script fails when one does not hold.
#   julia bench/relation_kernels.jl        (standard library only; LENTICULUM_SMOKE=true: sizes 1 and 2)
using LinearAlgebra: I, kron
using Printf: @printf

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const SIZES = 1:(SMOKE ? 2 : 3)
const Relation = Matrix{Bool}
const Kernel = Matrix{Rational{Int}}

"All total relations from `m` to `n` elements: every row is a nonempty subset."
function relations(m, n)
    rows = [Bool[(s >> (j - 1)) & 1 for j in 1:n] for s in 1:(2^n - 1)]
    return [Relation(permutedims(reduce(hcat, choice))) for choice in vec(collect(Iterators.product(ntuple(_ -> rows, m)...)))]
end

"Relational composition, from its definition: some intermediate point is a witness."
compose(R, S) = Relation([any(y -> R[x, y] && S[y, z], axes(S, 1)) for x in axes(R, 1), z in axes(S, 2)])
normalise(R) = Kernel(R .// sum(R; dims = 2))
support(K) = Relation(K .> 0)

ismap(R) = all(==(1), sum(R; dims = 2))
constant(v) = all(==(first(v)), v)
outregular(R) = constant(sum(R; dims = 2))
biregular(R) = outregular(R) && constant(sum(R; dims = 1))
"A coset of a subgroup of ℤ/m × ℤ/n: closed under a - b + c."
function isaffine(R)
    m, n = size(R)
    pts = [(x, z) for x in 0:m-1 for z in 0:n-1 if R[x+1, z+1]]
    return all(R[mod(a[1] - b[1] + c[1], m)+1, mod(a[2] - b[2] + c[2], n)+1] for a in pts, b in pts, c in pts)
end

"Bayes inversion `B[y, x]` of `K` under the prior `p`; `nothing` for an observation without mass."
function inversion(K, p)
    evidence = vec(p' * K)
    return [e == 0 ? nothing : [p[x] * K[x, y] // e for x in axes(K, 1)] for (y, e) in enumerate(evidence)]
end

"The inversions of `K` and `L` composed as lenses: that of `L` uses the prior pushed through `K`."
function composed_inversion(K, L, p)
    back1, back2 = inversion(K, p), inversion(L, vec(p' * K))
    return [b === nothing ? nothing :
        sum(b[y] .* back1[y] for y in eachindex(b) if b[y] > 0) for b in back2]
end

priors(m) = unique([fill(1 // m, m), [2x // (m * (m + 1)) for x in 1:m], [Rational(Int(x == 1)) for x in 1:m]])

function main()
    rels = Dict((m, n) => relations(m, n) for m in SIZES for n in SIZES)
    kernels = Dict(k => normalise.(v) for (k, v) in rels)
    classes = ("maps" => ismap, "constant out-degree" => outregular,
        "constant out- and in-degree" => biregular, "affine, cyclic groups" => isaffine)
    member = Dict((name, k) => test.(v) for (name, test) in classes for (k, v) in rels)

    byclass = Dict(name => zeros(Int, 3) for (name, _) in classes)   # pairs, not closed, probabilities
    split = Dict((a, b) => zeros(Int, 2) for a in (false, true) for b in (false, true))  # pairs, probabilities
    pairs = supports = mismatches = 0
    law = zeros(Int, 3)       # observations checked, without evidence, failures
    seen = zeros(Int, 3)      # uniform prior, kernels differ: pairs, inversions differ, inversions agree
    for m in SIZES, k in SIZES, n in SIZES
        for (i, R) in enumerate(rels[m, k]), (j, S) in enumerate(rels[k, n])
            K, L = kernels[m, k][i], kernels[k, n][j]
            RS = compose(R, S)
            KL, K_RS = K * L, normalise(RS)
            differ = KL != K_RS
            pairs += 1
            supports += support(KL) != RS
            mismatches += differ
            split[ismap(R), ismap(S)] .+= (1, differ)
            for (name, test) in classes
                member[name, (m, k)][i] && member[name, (k, n)][j] || continue
                byclass[name] .+= (1, !test(RS), differ)
            end
            for p in priors(m)
                direct, composed = inversion(KL, p), composed_inversion(K, L, p)
                law[1] += count(!isnothing, direct)
                law[2] += count(isnothing, direct)
                law[3] += count(direct .!= composed)
            end
            if differ
                p = fill(1 // m, m)
                hidden = inversion(KL, p) == inversion(K_RS, p)
                seen .+= (1, !hidden, hidden)
            end
        end
    end

    println("sizes ", SIZES, ": ", pairs, " composable pairs")
    println("support mismatches ", supports, ", probability mismatches ", mismatches)
    println("\nfirst is a map, second is a map: pairs, probability mismatches")
    for key in sort!(collect(keys(split)))
        @printf("  %-5s %-5s %8d %8d\n", key..., split[key]...)
    end
    println("\nclass: pairs, composite outside the class, probability mismatches")
    for (name, _) in classes
        @printf("  %-28s %8d %8d %8d\n", name, byclass[name]...)
    end
    @assert supports == 0
    @assert split[true, true][2] == split[true, false][2] == 0
    @assert byclass["maps"][2:3] == [0, 0] && byclass["affine, cyclic groups"][2:3] == [0, 0]
    @assert mismatches > 0

    small = [R for m in 1:2 for n in 1:2 for R in rels[m, n]]
    tensor = count(normalise(Relation(kron(R, S))) != kron(normalise(R), normalise(S)) for R in small, S in small)
    println("\ntensor product, sizes 1 and 2: ", length(small)^2, " pairs, ", tensor, " mismatches")
    @assert tensor == 0

    println("\nBayes inversion, priors uniform, 1:2:…, and all mass on the first input")
    println("  composition law: ", law[1], " observations, ", law[2], " without evidence, ", law[3], " failures")
    println("  uniform prior, kernels differ in ", seen[1], " pairs: inversions differ in ", seen[2], ", agree in ", seen[3])
    @assert law[3] == 0

    println("\ncounterexamples: K(R)K(S), K(R∘S)")
    one3, fibres = Relation([1 1 1]), Relation([1 0; 0 1; 0 1])
    one2, branch = Relation([1 1]), Relation([1 0; 1 1])
    for (name, R, S, a) in (("a map with fibres of sizes 1 and 2", one3, fibres, [1//3 2//3]),
            ("u to a, v to a and b", one2, branch, [3//4 1//4]))
        @assert normalise(R) * normalise(S) == a && normalise(compose(R, S)) == [1//2 1//2]
        println("  ", name, ": ", a, ", ", normalise(compose(R, S)))
    end
    # A choice other than K does not help. The swap forces (1/2, 1/2) on 1 → 2. With mass q on a from
    # v, u to a and v to {a, b} compose to (1 + q)/2 on a, which is 1/2 only for q = 0: b alone.
    swap = Relation([0 1; 1 0])
    @assert compose(one2, swap) == one2 && compose(one2, branch) == one2
    qs = [q for q in 0//1:1//12:1//1 if [1//2 1//2] * [1 0; q 1-q] == [1//2 1//2]]
    @assert qs == [0//1]

    # The backward answer of a many-to-one map depends on the prior: both inputs reach one output.
    K = normalise(Relation(ones(Bool, 2, 1)))
    println("backward answer of 2 → 1: ", [only(inversion(K, p)) for p in priors(2)])
    return nothing
end

main()
