# Random checks of formulas in the vault, against finite differences or dense
# solves. Included by runtests.jl. Standard library only. They test the notes:
#   Local Clocks for Diffusion Factors, Square-Root Factors and Gaussian Branches,
#   Curvature of Soft Switches, Uniform Approximation of Compact Relations §5.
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
            @test conditional <= 2δ/m
            amplified += conditional > δ
        end
        @test tested > 100
        # Without renormalisation the distance never exceeds δ.
        @test amplified > 10
    end
end
