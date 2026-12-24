# Random checks of formulas in the vault, against finite differences or dense
# solves. Included by runtests.jl. Standard library only. They test the notes:
#   Local Clocks for Diffusion Factors, Square-Root Factors and Gaussian Branches,
#   Curvature of Soft Switches, Scalar and Multivariate Energy §4-6, Uniform Approximation of Compact Relations §5.
using LinearAlgebra, Random, Test

random_spd(rng, n) = (a = randn(rng, n, n); Symmetric(a*a' + .1I))

@testset "vault formulas" begin
    rng = Xoshiro(20261223)

    @testset "diffusion clocks" begin
        for _ in 1:100
            n = rand(rng, 2:5)
            u, v = randexp(rng), randexp(rng)
            variance(t) = 1-exp(-t)
            @test exp(-v)*variance(u) + variance(v) ≈ variance(u+v)
            # Order gap of two directional steps.
            a, b = normalize(randn(rng, n)), normalize(randn(rng, n))
            A, B = a*a', b*b'
            step(P, t) = I + (exp(-t/2)-1)*P
            gap = step(B,v)*step(A,u) - step(A,u)*step(B,v)
            @test gap ≈ (1-exp(-u/2))*(1-exp(-v/2))*(B*A-A*B) atol=1e-12
            # Port message against the joint Gaussian of (y, y_i), prior N(0,1).
            α, r, m = exp(-u/2), .1+randexp(rng), randn(rng)
            s² = 1-α^2
            Λ = [1+α^2/s² -α/s²; -α/s² 1/s²+1/r]
            J, h = α^2/(r+s²), α*m/(r+s²)
            @test (Λ \ [0, m/r])[1] ≈ h/(1+J)
            @test inv(Λ)[1,1] ≈ 1/(1+J)
        end
    end

    @testset "square-root factors" begin
        missed = 0
        for _ in 1:100
            n = rand(rng, 2:5)
            m = n+3
            R, d = randn(rng, m, n), randn(rng, m)
            J = Symmetric(R'R)
            x = J \ (R'd)
            F = qr(R)
            U, T = Matrix(F.Q), F.R
            @test T \ (U'd) ≈ x
            residual = norm(d-U*(U'd))^2
            @test -residual/2 - sum(log∘abs, diag(T)) ≈
                (dot(x,J,x)-dot(d,d))/2 - logdet(J)/2
            # Gradients with respect to offset and rows, for a linear readout.
            g = randn(rng, n)
            w, e = J \ g, R*x-d
            dR, dd, h = randn(rng, m, n), randn(rng, m), 1e-5
            f(t) = dot(g, (R+t*dR) \ (d+t*dd))
            exact = dot(R*w,dd) + dot(-e*w'-(R*w)*x', dR)
            measured = (f(h)-f(-h))/2h
            @test measured ≈ exact rtol=1e-5 atol=1e-6
            # Control: the gradient without the residual term must miss.
            missed += !isapprox(measured, exact + dot(e*w',dR); rtol=1e-3, atol=1e-3)
            D, B = Diagonal(.1 .+ rand(rng, n)), randn(rng, n, 2)
            W = D \ B
            S = I + B'W
            @test inv(D) - W*(S \ W') ≈ inv(D+B*B')
            @test det(D)*det(S) ≈ det(D+B*B')
        end
        @test missed > 80
    end

    @testset "soft-switch curvature" begin
        negative = 0
        for _ in 1:200
            n, K = rand(rng, 2:5), rand(rng, 2:4)
            T = exp(randn(rng))
            Hs = [random_spd(rng, n) for _ in 1:K]
            bs, cs = [randn(rng, n) for _ in 1:K], randn(rng, K)
            function branches(x)
                E = [dot(x,H,x)/2 + dot(b,x) + c for (H,b,c) in zip(Hs,bs,cs)]
                p = exp.(-(E .- minimum(E))/T)
                p ./= sum(p)
                G = reduce(hcat, [H*x+b for (H,b) in zip(Hs,bs)])
                p, G, G*p
            end
            x = randn(rng, n)
            p, G, g = branches(x)
            A = Symmetric(sum(p .* Hs))
            U = (G .- g) .* sqrt.(p/T)'
            H = Symmetric(A-U*U')
            h = 1e-5
            columns = [(branches(x+h*e)[3]-branches(x-h*e)[3])/2h for e in eachcol(Matrix(1.0I,n,n))]
            @test reduce(hcat, columns) ≈ H rtol=1e-5
            W = A \ U
            S = Symmetric(I-U'W)
            λH, λS = eigvals(H), eigvals(S)
            minimum(abs, [λH; λS]) > 1e-6 || continue   # sign unresolved
            count_negative = count(<(0), λH)
            negative += count_negative > 0
            @test count_negative == count(<(0), λS)
            @test count_negative <= min(n, K-1)
            b = randn(rng, n)
            y = A \ b
            @test H*(y+W*(S \ (U'y))) ≈ b rtol=1e-6
            @test det(H) ≈ det(A)*det(S) rtol=1e-6
            Ŵ = W + .1randn(rng, size(W)...)
            C = I-U'Ŵ
            @test opnorm(S-(C+C')/2) <= opnorm(U)*opnorm(U-A*Ŵ)/eigmin(A) + 1e-12
        end
        @test negative > 10   # the sample must contain indefinite cases
    end

    @testset "scalarisation and composition" begin
        # Two finite games X -> Y -> Z at one observation z, without latents. The
        # inversions are the exact Bayesian ones, the downstream one at the pushforward.
        dependent = wrong_prior = curved = 0
        for _ in 1:100
            k, nx, ny = rand(rng, 1:3), 4, 3
            π₀ = normalize(randexp(rng, nx), 1)
            c = randexp(rng, ny, nx)          # c[y,x] = P(y|x)
            c ./= sum(c; dims=1)
            q = rand(rng, ny)                 # q[y] = P(z|y) at the observed z
            pushed = c*π₀
            invert(prior) = normalize(q .* prior, 1)
            ν = invert(pushed)
            κ = (c .* π₀')' ./ pushed'        # κ[x,y] = P(x|y)
            l, H = rand(rng, k, nx, ny), .1rand(rng, k, ny)
            F = [sum(κ[x,y]*l[:,x,y] for x in 1:nx) - H[:,y] for y in 1:ny]
            mean = sum(ν .* F)
            # Chain rule against the joint law of (x,y).
            joint = sum(ν[y]*κ[x,y]*l[:,x,y] for x in 1:nx, y in 1:ny)
            @test joint - sum(ν[y]*H[:,y] for y in 1:ny) ≈ mean
            # Control: treating x and y as independent gives another value.
            marginal = κ*ν
            product = sum(ν[y]*marginal[x]*l[:,x,y] for x in 1:nx, y in 1:ny)
            dependent += !isapprox(product, joint; rtol=1e-3)
            # The downstream energy, by the composite posterior over (x,y) directly.
            # The downstream entropy enters the composite by definition: nothing to test.
            ld = rand(rng, ny)
            posterior = [π₀[x]*c[y,x]*q[y] for x in 1:nx, y in 1:ny]
            posterior ./= sum(posterior)
            @test posterior ≈ κ .* ν'
            Fd = dot(ν, ld)
            @test sum(posterior[x,y]*ld[y] for x in 1:nx, y in 1:ny) ≈ Fd
            # Control: inverting at another prior than the pushforward misses.
            wrong_prior += !isapprox(dot(invert(fill(1/ny, ny)), ld), Fd; rtol=1e-3)
            gap(σ) = sum(ν .* σ.(F)) - σ(mean)
            M = Symmetric((a = randn(rng, k, k); a*a'))
            C = sum(ν[y]*(F[y]-mean)*(F[y]-mean)' for y in 1:ny)
            λ = rand(rng, k)
            @test gap(e -> dot(λ,e)) ≈ 0 atol=1e-12
            @test gap(e -> dot(e,M,e)/2) ≈ tr(M*C)/2 atol=1e-12
            # Shift by the entropy bound: the values stay in the domain of the root.
            root = gap(e -> sum(sqrt, e .+ .1))
            @test root <= 1e-12
            curved += root < -1e-6
        end
        @test dependent > 90
        @test wrong_prior > 90
        @test curved > 90
    end

    @testset "gradient of the scalarisation gap" begin
        # F[y] = A[y]θ + sin.(B[y]θ) under a fixed law ν: the two scalar gradients differ by the
        # gradient of tr(Cov F)/2.
        differ = moved = 0
        for _ in 1:50
            k, n, ny = rand(rng, 1:3), 3, 4
            ν = normalize(randexp(rng, ny), 1)
            A, B = ([randn(rng, k, n) for _ in 1:ny] for _ in 1:2)
            θ, v = randn(rng, n), randn(rng, n)
            F(θ) = [A[y]*θ + sin.(B[y]*θ) for y in 1:ny]
            J = [A[y] + cos.(B[y]*θ) .* B[y] for y in 1:ny]
            f = F(θ)
            first_ = sum(ν[y]*J[y]'*f[y] for y in 1:ny)
            last_ = sum(ν .* J)'*sum(ν .* f)
            variance(g, m) = sum(ν[y]*sum(abs2, g[y]-m) for y in 1:ny)
            gap(θ) = variance(F(θ), sum(ν .* F(θ)))/2
            h = 1e-5
            @test dot(first_-last_, v) ≈ (gap(θ+h*v)-gap(θ-h*v))/2h rtol=1e-6 atol=1e-7
            differ += norm(first_-last_) > 1e-3*norm(first_)
            # The law moves with θ too: the mean loss then has the extra term ∗₀.
            W = randn(rng, ny, n)
            law(θ) = normalize(exp.(W*θ .- maximum(W*θ)), 1)
            p = law(θ)
            kept = sum(p .* J)*v
            star = sum(p[y]*dot(W[y,:]-W'*p, v)*f[y] for y in 1:ny)
            numeric = (sum(law(θ+h*v) .* F(θ+h*v)) - sum(law(θ-h*v) .* F(θ-h*v)))/2h
            @test kept + star ≈ numeric rtol=1e-6 atol=1e-7
            moved += !isapprox(kept, numeric; rtol=1e-3)
        end
        @test differ > 45
        @test moved > 45        # without ∗₀ the derivative misses
    end

    @testset "Fisher metric from conditional log-densities" begin
        # a₁, then a₂ given a₁, categorical with logits linear in a shared θ.
        softmax(u) = normalize(exp.(u .- maximum(u)), 1)
        averaged = 0
        for _ in 1:50
            n, k = 4, 3
            A, B, θ = randn(rng, k, n), [randn(rng, k, n) for _ in 1:k], randn(rng, n)
            unit(i) = [Float64(i == j) for j in 1:k]
            # Probability, energies and their Jacobian for each (a₁, a₂).
            function outcomes(θ)
                p, q = softmax(A*θ), [softmax(B[i]*θ) for i in 1:k]
                [(p[i]*q[i][j], -[log(p[i]), log(q[i][j])],
                  -hcat(A'*(unit(i)-p), B[i]'*(unit(j)-q[i]))') for i in 1:k for j in 1:k]
            end
            joint(θ) = [log(w) for (w, _, _) in outcomes(θ)]
            h = 1e-5
            scores = reduce(hcat, [(joint(θ+h*e)-joint(θ-h*e))/2h for e in eachcol(Matrix(1.0I, n, n))])
            law = outcomes(θ)
            fisher = sum(law[i][1]*scores[i,:]*scores[i,:]' for i in eachindex(law))
            @test sum(w*J'*J for (w, _, J) in law) ≈ fisher rtol=1e-6
            # Control: the Jacobian of the averaged energies, whose law moves with θ, misses it.
            mean(θ) = sum(w*l for (w, l, _) in outcomes(θ))
            D = reduce(hcat, [(mean(θ+h*e)-mean(θ-h*e))/2h for e in eachcol(Matrix(1.0I, n, n))])
            averaged += !isapprox(D'*D, fisher; rtol=1e-3)
        end
        @test averaged == 50
    end

    @testset "conditional total variation" begin
        tested = amplified = 0
        for _ in 1:500
            p, q = (normalize(randexp(rng, 12), 1) for _ in 1:2)
            q = .8p + .2q
            δ = sum(abs, p-q)/2
            event = rand(rng, 12) .< .5
            m = sum(p[event])
            m > δ || continue
            tested += 1
            conditional = sum(abs, p[event]/m - q[event]/sum(q[event]))/2
            @test conditional <= δ/m * (1 + 1e-12)
            amplified += conditional > δ
        end
        @test tested > 100
        # Without renormalisation the distance never exceeds δ.
        @test amplified > 10
    end
end
