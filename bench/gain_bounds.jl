# I41: when does a nonnegative gain matrix certify a whole sweep, and how often does it stay undecided?
#
# For a linear update x ← Tx + b with one coordinate per message, K = |T|. A vector w > 0 with Kw ≤ qw, q < 1,
# proves the factor q in the norm max |x_i|/w_i. Verdicts: certified, or undecided. Never "divergent".
#
# 1. The nilpotent pair and the cancellation matrix of `vault/Design/Compositional Inference and Optimisation.md` §6 and RQ-010.
# 2. Random rational matrices, in exact arithmetic up to the spectral radii: flooding (all coordinates from the
#    old state) and a sequential sweep in order. The one w for K has to bound both.
# 3. Mycelium's flooding and sequential sweeps on the resistive divider, and on four variables with four
#    factors of three where the means diverge. The precisions are held at their fixed point, where
#    the linear terms follow a linear map exactly. Bounds against the spectrum and the measured ratios.
# 4. The factorwise certificate of `vault/Gaussian Graphs/Loopy Message Passing.md` ("When the means converge"), read off the factors.
# A certified map with spectral radius ≥ 1 stops the script.
#   julia --project=bench bench/gain_bounds.jl          (LENTICULUM_SMOKE=true: fewer matrices)
include("divider.jl")
using LinearAlgebra: Diagonal, I, eigvals
using Random: Xoshiro, randn

const Exact = Rational{BigInt}
radius(T) = maximum(abs, eigvals(Float64.(T)))

"""
`(w, q)` with w > 0, Kw ≤ qw and q < 1, checked in exact arithmetic, or `nothing`. For K ≥ 0 such a w exists
exactly when the spectral radius of K is below 1, and (I - K)⁻¹1 is one.
"""
function certificate(K)
    K = Exact.(K)
    w = try
        rationalize.(BigInt, Float64.((I - Float64.(K)) \ ones(size(K, 1))); tol = 1e-12)
    catch
        return nothing
    end
    all(>(0), w) || return nothing
    q = maximum((K * w) ./ w)
    return q < 1 ? (; w, q) : nothing
end
"The operator norm of T in max |x_i|/w_i."
weighted(T, w) = maximum((abs.(T) * w) ./ w)

"One sequential sweep: coordinate 1 first, each from the current state."
function sequential(T)
    S = Matrix{eltype(T)}(I, size(T))
    for i in axes(T, 1)
        S[i, :] = vec(T[i:i, :] * S)
    end
    return S
end

verdict(c, ρ) = c !== nothing ? (@assert(ρ < 1); "certified, q = $(round(Float64(c.q); digits = 4))") : "undecided"

function small()
    F, G = Exact[0 2; 0 0], Exact[0 0; 2 0]
    cancel = Exact[3//5 -3//5; 3//5 -3//5]
    println("small maps: spectral radius, radius of |T|, verdict")
    for (name, T) in (("(x, y) -> (2y, 0)", F), ("(x, y) -> (0, 2x)", G), ("their composite", G * F),
            ("both at once", F + G), ("cancellation", cancel), ("cancellation, sequential", sequential(cancel)))
        @printf("  %-26s %.3f  %.3f  %s\n", name, radius(T), radius(abs.(T)), verdict(certificate(abs.(T)), radius(T)))
    end
end

function random_maps(rng)
    count_ = Dict{Tuple{Symbol,Symbol},Int}()
    bump(k...) = count_[k] = get(count_, k, 0) + 1
    slowest = 0.0; disagree = zeros(Int, 2)       # only flooding converges, only the sequential sweep does
    for trial in 1:(SMOKE ? 100 : 3000)
        n = rand(rng, 2:6)
        T = [rand(rng) < 0.5 ? rand(rng, -12:12) // (4n) : 0 // 1 for _ in 1:n, _ in 1:n] .|> Exact
        c = certificate(abs.(T)); S = sequential(T)
        for (sweep, X) in ((:flooding, T), (:sequential, S))
            ρ = radius(X)
            c === nothing || @assert ρ < 1
            bump(sweep, c !== nothing ? :certified : ρ < 1 ? :converges : :radius1)
        end
        disagree .+= (radius(T) < 1 <= radius(S), radius(S) < 1 <= radius(T))
        # the gain of the composed sweep itself: |S| forgets fewer cancellations than K does
        own = certificate(abs.(S))
        own === nothing || @assert radius(S) < 1
        c === nothing && own !== nothing && bump(:sequential, :own)
        # the gains of the single updates, multiplied in order: certifiable exactly when K is
        @assert (certificate(sequential(abs.(T))) !== nothing) == (c !== nothing)
        if c !== nothing
            @assert weighted(S, c.w) <= c.q
            c.q > 0 && (slowest = max(slowest, Float64(weighted(S, c.w) / c.q)))
        end
    end
    println("random maps, 2 to 6 coordinates")
    for sweep in (:flooding, :sequential)
        println("  ", rpad(sweep, 11), " certified ", get(count_, (sweep, :certified), 0), ", undecided but converges ",
            get(count_, (sweep, :converges), 0), ", undecided with radius at least 1 ", get(count_, (sweep, :radius1), 0),
            sweep == :sequential ? "; of the undecided, $(get(count_, (sweep, :own), 0)) certified by the gain of the composed sweep" : "")
    end
    println("  only flooding converges in ", disagree[1], ", only the sequential sweep in ", disagree[2])
    println("  largest norm of a sequential sweep over the q of flooding: ", round(slowest; digits = 3))
end

# --- Mycelium ------------------------------------------------------------------------------------------

"Four variables with prior variance 3; the sum of each three is observed as 1 with variance 1."
function wide_graph()
    b = GraphBuilder(); names = (:x1, :x2, :x3, :x4)
    foreach(v -> variable!(b, v, 1), names)
    ps, st = Dict{Symbol,Any}(), Dict{Symbol,Any}()
    for k in 1:4
        vs = Tuple(v for v in names if v !== names[k]); f = Symbol(:sum, k)
        factor!(b, f, LinearConstraintFactor(NamedTuple{vs}((1, 1, 1)), 1; noise = Ones1))
        foreach(v -> connect!(b, f, v, v; direction = Bidirectional()), vs)
        ps[f] = (A = NamedTuple{vs}((Ones1, Ones1, Ones1)), c = [1.0]); st[f] = NamedTuple()
        r = Symbol(:reg, names[k])
        factor!(b, r, GaussianPrior(names[k], [0.0], fill(3.0, 1, 1)))
        connect!(b, r, names[k], names[k]; direction = Bidirectional())
        ps[r] = NamedTuple(); st[r] = NamedTuple()
    end
    return validate(build(b)), (; ps...), (; st...)
end

"""
The factorwise row matrix Σ_f |A_f| / Λ of the joint precision, from rows (coefficients by variable, noise variance)
and the prior precision.
"""
function factorwise(rows, n, prior)
    Λ = fill(Exact(prior), n); R = zeros(Exact, n, n)
    for (a, variance) in rows, (i, p) in a, (j, q) in a
        i == j ? (Λ[i] += Exact(p * q) / variance) : (R[i, j] += abs(Exact(p * q)) / variance)
    end
    return R ./ Λ
end

function sweeps(name, (g, ps, st), rows, prior; settle)
    println("\n", name)
    flood = flooding_schedule(g); inplace = SequentialSchedule(Mycelium.all_tasks(g))
    s = MessageStore(g)
    foreach(_ -> sweep!(s, g, flood, ps, st), 1:settle)
    x0 = getstate(s); ηi = 1:2:length(x0); Λi = 2:2:length(x0)
    x0[ηi] .= 0                                                     # the precisions stay, the linear terms restart
    step(sched, x) = (t = setstate!(deepcopy(s), x); sweep!(t, g, sched, ps, st); getstate(t))
    c = certificate(factorwise(rows, length(g.variables), prior))
    println("  factorwise certificate: ", c === nothing ? "undecided" : "certified, slack 1 - q = $(round(Float64(1 - c.q); sigdigits = 3))")
    x1 = step(flood, x0)
    @assert maximum(abs, x1[Λi] .- x0[Λi]) <= 1e-8 * maximum(abs, x0[Λi])
    local w, q
    for (label, sched) in (("flooding", flood), ("sequential", inplace))
        at0 = step(sched, x0)[ηi]
        h = maximum(abs, at0)
        T = reduce(hcat, [(y = copy(x0); y[j] += h; (step(sched, y)[ηi] .- at0) ./ h) for j in ηi])
        T[abs.(T) .< 1e-12] .= 0                                     # rounding
        # a linear map: the same matrix has to predict a random state
        z = copy(x0); z[ηi] .= h .* randn(Xoshiro(1), length(ηi))
        @assert step(sched, z)[ηi] ≈ at0 .+ T * z[ηi] rtol = 1e-8
        own = certificate(abs.(T))
        @printf("  %-10s spectral radius %.5f, of the gain matrix %.5f: %s\n", label, radius(T), radius(abs.(T)), verdict(own, radius(T)))
        if label == "flooding"
            own === nothing && return own
            w, q = Float64.(own.w), Float64(own.q)
        end
        norm_ = weighted(T, w)
        @assert norm_ <= q * (1 + 1e-9)                               # one w for both orders
        # errors of real sweeps, in the weighted norm
        exact = (I - T) \ at0
        size_(e) = maximum(abs.(e) ./ w)
        x = z; e = size_(x[ηi] .- exact); worst = 0.0; loosest = Inf; e0 = e
        n = 0
        while e > 1e-6e0 && n < (SMOKE ? 40 : 400)
            y = step(sched, x); f = size_(y[ηi] .- exact)
            worst = max(worst, f / e)
            bound = size_(y[ηi] .- x[ηi]) / (1 - q)                   # residual bound on the old error
            @assert e <= bound * (1 + 1e-6)
            loosest = min(loosest, e / bound)
            x, e = y, f; n += 1
        end
        @printf("             norm of the sweep with flooding's w %.5f; %d real sweeps: largest ratio %.5f, mean ratio %.5f, error/bound at least %.3f\n",
            norm_, n, worst, (e / e0)^(1 / n), loosest)
    end
end

function main()
    small()
    random_maps(Xoshiro(41))
    noise = Exact(1, 1000)
    for (R₁, R₂) in (SMOKE ? ((2, 3),) : ((2, 3), (2, 2)))       # (2, 2) needs the long settling
        rows = [((1 => 1, 2 => R₁), noise), ((1 => 1, 3 => -R₂), noise), ((2 => 1, 3 => -1), noise)]
        sweeps("divider, R = ($R₁, $R₂)", divider_graph(float(R₁), float(R₂), 1e4), rows, Exact(1, 10_000); settle = R₁ == R₂ ? 100_000 : SMOKE ? 400 : 3000)
    end
    rows = [(Tuple(j => 1 for j in 1:4 if j != k), Exact(1)) for k in 1:4]
    sweeps("four variables, four factors of three", wide_graph(), rows, Exact(1, 3); settle = 100)
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()          # not when `compositional.jl` includes it
