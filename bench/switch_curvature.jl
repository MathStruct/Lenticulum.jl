# I47: is a soft choice between quadratics convex at a point? A small matrix, one row per alternative, decides it.
#
# E = -T log Σ exp(-E_i/T) has the Hessian H = A - UU' with A the mean branch Hessian and U_i = √(p_i/T)(g_i - ḡ). For A ≻ 0
# the matrix S = I - U'A⁻¹U has as many negative and zero eigenvalues as H. With approximate solves A Ŵ ≈ U, residual
# R = U - A Ŵ and A ⪰ μI, the eigenvalues of sym(I - U'Ŵ) are within ‖U‖‖R‖/μ of those of S; signs beyond that are
# certified, the others are unresolved. (`vault/Design/Curvature of Soft Switches.md`)
#
# 1. Two centres ±a, one quadratic: the sign changes at T = a'Λa. Temperature through the threshold, solves of several accuracies.
# 2. Random models with several switches: false certificates, unresolved signs, and the errors of trusting the sign without the bound.
# 3. What the certificate does not cover: a singular base, and one switch counted as two.
# 4. Time and memory against an eigendecomposition and an LDL' of H.
#   julia bench/switch_curvature.jl [threshold] [random] [invalid] [cost]     (standard libraries only; LENTICULUM_SMOKE=true: small)
using LinearAlgebra: BLAS, I, SymTridiagonal, Symmetric, bunchkaufman, cholesky, dot, eigvals, ldlt, mul!, norm, pinv
using Printf: @printf
using Random: Xoshiro, randn

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
negatives(M; tol = 0) = count(<(-tol), eigvals(Symmetric(M)))

"One switch at the point x: branch energies (x - m_i)'Λ_i(x - m_i)/2 + c_i. Returns A and U. The energies are
compared in 256 bits: large offsets would swallow their differences."
function switch(x, Λs, ms, cs, T)
    E = [(r = big.(x) - big.(m); dot(r, big.(Λ) * r) / 2 + big(c)) for (Λ, m, c) in zip(Λs, ms, cs)]
    w = exp.(-Float64.(E .- minimum(E)) ./ T); p = w ./ sum(w)
    G = reduce(hcat, [Λ * (x - m) for (Λ, m) in zip(Λs, ms)])
    return sum(p .* Λs), (G .- G * p) .* sqrt.(p ./ T)'
end

"Conjugate gradients per column, to a relative residual `tol`: Ŵ and the products with A."
function solve(A, U, tol)
    W = zero(U); products = 0
    for k in axes(U, 2)
        r = U[:, k]; stop = tol * norm(r); q = copy(r); ρ = dot(r, r); w = zero(r)
        while sqrt(ρ) > stop && products < 100_000
            Aq = A * q; products += 1; α = ρ / dot(q, Aq); w += α * q; r -= α * Aq
            new = dot(r, r); q = r + new / ρ * q; ρ = new
        end
        W[:, k] = w
    end
    return W, products
end

"""
Signs of the eigenvalues of S from approximate solves: how many are certified negative, positive, or unresolved. The bound is
that of the note plus an allowance for rounding in forming S and R, `20 n eps` times the sizes involved. The allowance is a rule of thumb, no proof.
A, U and μ are first scaled by powers of two so that μ is about 1, which leaves S as it is and keeps the bound from underflowing.
The statement is about the A and U given: errors made in computing them from a model are not in the bound.
"""
function certificate(A, U, W, μ)
    k = -(exponent(μ) ÷ 2); A, U, W, μ = ldexp.(A, 2k), ldexp.(U, k), ldexp.(W, -k), ldexp(μ, 2k)
    n, m = size(U); R = U - A * W; M = U' * W; Ŝ = I - (M + M') / 2; u = eps(eltype(W))
    rounding = 20n * u * (1 + norm(U) * norm(W) + norm(U) * (norm(U) + norm(A) * norm(W)) / μ)
    bound = norm(U) * (norm(R) / μ) + rounding               # Frobenius norms, at least the spectral ones
    isfinite(bound) && all(isfinite, Ŝ) || return (; negative = 0, positive = 0, unresolved = m, bound = Inf, σ = fill(NaN, m))
    σ = eigvals(Symmetric(Ŝ)); negative, positive = count(<(-bound), σ), count(>(bound), σ)
    return (; negative, positive, unresolved = m - negative - positive, bound, σ)
end
"Solve again, each time to a tenth of the tolerance and from zero, until every sign is certified; at most `most` times."
function decide(A, U, μ; tol = 1e-2, most = 14)
    products = 0
    for k in 0:most
        W, n = solve(A, U, max(tol / 10.0^k, 1e-15)); products += n + size(U, 2)          # the residual is computed again
        c = certificate(A, U, W, μ)
        (c.unresolved == 0 || k == most) && return c, products
    end
end

function threshold()
    println("1. two centres, dimension 200: T over the threshold a'Λa, the eigenvalue of S that changes sign, and what is certified")
    rng = Xoshiro(47); d = 200; B = randn(rng, d, d); μ = 0.1; Λ = B * B' / d + μ * I; a = randn(rng, d); T₀ = dot(a, Λ * a)
    println("   T/T₀ - 1     exact 1 - T₀/T    solves to 1e-2        1e-4        1e-8        1e-12       refined until decided: products")
    for δ in (-0.5, -0.1, -1e-2, -1e-4, -1e-8, -1e-12, 0.0, 1e-12, 1e-8, 1e-4, 1e-2, 0.1, 1.0)
        T = T₀ * (1 + δ); A, U = switch(zeros(d), [Λ, Λ], [a, -a], [0.0, 0.0], T); exact = 1 - 1 / (1 + δ)
        label(c) = c.unresolved > 0 ? "unresolved" : c.negative == 1 ? "negative" : "positive"
        row = map((1e-2, 1e-4, 1e-8, 1e-12)) do tol
            c = certificate(A, U, first(solve(A, U, tol)), μ)
            # never a wrong sign
            @assert c.unresolved > 0 || c.negative == (exact < 0)
            label(c)
        end
        c, products = decide(A, U, μ); @assert c.unresolved > 0 || c.negative == (exact < 0)
        abs(exact) > 1e-8 && @assert c.unresolved == 0
        @printf("   %8.0e    %12.1e    %-18s  %-10s  %-10s  %-10s  %-10s %5d\n", δ, exact, row..., label(c), products)
    end
end

"Several switches with their own branches and ports: A summed with a prior μI, U concatenated."
function random_model(rng)
    d = rand(rng, 2:10); J = rand(rng, 1:4); μ = 10.0^(-2rand(rng)); T = 10.0^(2rand(rng) - 1); x = randn(rng, d)
    A = Matrix(μ * I, d, d); U = zeros(d, 0)
    for _ in 1:J
        K = rand(rng, 2:5); P = randn(rng, rand(rng, 1:d), d); k = size(P, 1)
        Λs = [(C = randn(rng, k, k); C * C' / k) for _ in 1:K]
        Aj, Uj = switch(P * x, Λs, [randn(rng, k) for _ in 1:K], randn(rng, K), T)
        A += P' * Aj * P; U = [U P' * Uj]
    end
    return A, U, μ
end
function random_study(trials)
    println("\n2. ", trials, " random models: dimension 2 to 10, 1 to 4 switches of 2 to 5 branches; signs of S per tolerance of the solves")
    println("   tolerance   all signs certified   unresolved somewhere   false certificates   wrong count if the bound is ignored")
    models = [random_model(Xoshiro(seed)) for seed in 1:trials]
    truth = map(models) do (A, U, μ)
        # signs of S and of H in 256 bits, by the two sides of the theorem
        a, u = big.(A), big.(U); S = I - u' * (cholesky(Symmetric(a)) \ u); H = a - u * u'
        ns, nh = inertia(S), inertia(H); @assert ns == nh; ns
    end
    println("   (negative directions of H and S agree in all of them, in 256 bits; ", count(>(0), truth), " models have one)")
    for tol in (1e-1, 1e-2, 1e-4, 1e-8, 1e-12)
        certified = unresolved = wrong = naive = 0
        for ((A, U, μ), n) in zip(models, truth)
            c = certificate(A, U, first(solve(A, U, tol)), μ)
            # partial certificates count too: at least `negative` and at most `negative + unresolved` directions
            c.negative <= n <= c.negative + c.unresolved || (wrong += 1)
            c.unresolved == 0 ? (certified += 1) : (unresolved += 1)
            naive += count(<(0), c.σ) != n
        end
        @printf("   %8.0e  %20d  %21d  %19d  %20d\n", tol, certified, unresolved, wrong, naive)
        @assert wrong == 0
    end
    refined = [decide(A, U, μ) for (A, U, μ) in models]
    println("   refined until decided: unresolved ", count(r -> r[1].unresolved > 0, refined), ", products with A per model ", round(sum(r -> r[2], refined) / trials; digits = 1))
    @assert all(((r, n),) -> r[1].negative <= n <= r[1].negative + r[1].unresolved, zip(refined, truth))
end
"Negative pivots of LDL' without pivoting, in the precision of M (random symmetric matrices have nonzero leading minors)."
function inertia(M)
    M = Matrix((M + M') / 2); n = size(M, 1); count_ = 0
    for k in 1:n
        M[k, k] < 0 && (count_ += 1)
        for i in k+1:n
            l = M[i, k] / M[k, k]; M[i, k:n] .-= l .* M[k, k:n]
        end
    end
    return count_
end

function invalid()
    println("\n3. outside the assumptions")
    # E± = ±x + μx²/2 at 0: H = μ - 1/T
    T = 1.0
    for μ in (0.0, 1e-3, 2.0)
        A = fill(μ, 1, 1); U = [1.0 -1.0] .* sqrt(0.5 / T); H = only(A - U * U')
        pseudo = negatives(I - U' * pinv(A) * U)
        if μ == 0
            seen = norm(U)       # the kernel of A is everything; U sees it
            println("   opposite slopes, no curvature: H = ", H, ", the pseudoinverse finds ", pseudo, " negative directions; the kernel of A is seen by U: ", seen > 0)
            @assert H ≈ -1 && pseudo == 0 && seen > 0
        else
            c, _ = decide(A, U, μ); println("   with a prior ", μ, ": H = ", round(H; digits = 3), ", certified negative ", c.negative, ", unresolved ", c.unresolved)
            @assert c.unresolved == 0 && c.negative == (H < 0)
        end
    end
    # LP-122: the bound must not underflow, and a common offset must not change the answer
    a = 2.0^-1070; u = nextfloat(sqrt(a / 2)); U = [u -u]; c = certificate(fill(a, 1, 1), U, 0.1 .* U ./ a, a); wrong = big(a) - 2big(u)^2 < 0
    println("   A = 2^-1070 with a rough solve: H negative ", wrong, ", certified positive ", c.positive, " of 2, unresolved ", c.unresolved); @assert wrong && c.positive < 2
    for offset in (0.0, 2.0^60)
        A, U = switch([1.0], [ones(1, 1), ones(1, 1)], [[2.0], [-2.0]], [offset, offset], 1.0); c, _ = decide(A, U, 1.0)
        @assert only(A - U * U') ≈ 1 - 4sech(2)^2 && c.negative == 0 && c.unresolved == 0
    end
    # a far branch whose offset cancels most of its energy: it stays negligible
    A, U = switch([1.0], fill(ones(1, 1), 3), [[2.0^31], [2.0], [-2.0]], [-2.0^60, 0.0, 0.0], 1.0); c, _ = decide(A, U, 1.0)
    @assert only(A - U * U') ≈ 1 - 4sech(2)^2 && c.negative == 0 && c.unresolved == 0
    println("   a common offset of 2^60, or one branch with offset -2^60, changes nothing")
    # one switch that chooses the centre of two factors, against two independent switches
    a, λ = 1.0, 1.0
    for T in (0.8, 1.5, 3.0)
        E(x, shared) = shared ? -T * log(exp(-(λ * (x - a)^2) / T) + exp(-(λ * (x + a)^2) / T)) : -2T * log(exp(-λ * (x - a)^2 / 2T) + exp(-λ * (x + a)^2 / 2T))
        curvature(shared) = (E(1e-3, shared) - 2E(0.0, shared) + E(-1e-3, shared)) / 1e-6
        one = 2λ - (2λ * a)^2 / T; two = 2(λ - (λ * a)^2 / T)
        @printf("   two factors at T = %.1f: curvature %6.3f with one shared switch, %6.3f with two switches\n", T, one, two)
        @assert isapprox(curvature(true), one; atol = 1e-4) && isapprox(curvature(false), two; atol = 1e-4)
    end
end

function cost()
    BLAS.set_num_threads(1)
    best(f) = (f(); minimum(@elapsed(f()) for _ in 1:3))
    println("\n4. milliseconds, one BLAS thread, best of three; m columns in U")
    println("   base          n     m  | H formed: eigenvalues      LDL'  | A factorised, S   with residual  | A already factorised, S   with residual")
    for (kind, ns) in (("dense", SMOKE ? (50,) : (100, 400, 1000)), ("tridiagonal", SMOKE ? (50,) : (100, 1000, 3000))), n in ns, m in (2, 16, 128)
        m < n || continue
        kind == "tridiagonal" && n == 3000 && m > 16 && continue
        rng = Xoshiro(n + m); U = randn(rng, n, m) ./ sqrt(n)
        A = kind == "dense" ? (B = randn(rng, n, n); B * B' / n + I) : SymTridiagonal(fill(3.0, n), fill(-1.0, n - 1))
        hessian() = (H = Matrix(A); mul!(H, U, U', -1, 1)); H = hessian(); fac(A) = kind == "dense" ? cholesky(Symmetric(A)) : ldlt(A); F = fac(A)
        small(F) = negatives(I - U' * (F \ U))
        checked(F) = (W = F \ U; norm(U - A * W) < 1e-8 ? negatives(I - U' * W) : -1)
        eig = n <= 1000 ? best(() -> negatives(hessian())) : NaN; direct = best(() -> bunchkaufman(Symmetric(hessian())))
        fresh, fresh_checked, reuse, reuse_checked = best(() -> small(fac(A))), best(() -> checked(fac(A))), best(() -> small(F)), best(() -> checked(F))
        n <= 1000 && @assert small(F) == checked(F) == negatives(H)
        @printf("   %-12s %4d  %4d  | %20.3f  %8.3f  | %15.3f  %14.3f  | %23.3f  %14.3f\n", kind, n, m, (1e3 .* (eig, direct, fresh, fresh_checked, reuse, reuse_checked))...)
    end
    println("   memory beyond A: n m numbers for W and m² for S, against n² for H")
end

parts = isempty(ARGS) ? ["threshold", "random", "invalid", "cost"] : ARGS
"threshold" in parts && threshold()
"random" in parts && random_study(SMOKE ? 100 : 2000)
"invalid" in parts && invalid()
"cost" in parts && cost()
