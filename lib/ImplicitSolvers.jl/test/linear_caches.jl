include("support/reference_solvers.jl")

function check_linear_bits(actual, expected; nfe_offset=0)
    x, report = actual
    reference_x, reference = expected
    @test eltype(x) === eltype(reference_x)
    @test reinterpret(UInt8, x) == reinterpret(UInt8, reference_x)
    for field in fieldnames(typeof(report))
        target = field === :nfe ? reference.nfe + nfe_offset : getfield(reference, field)
        @test getfield(report, field) === target
    end
end

@testset "Q11a linear cache equivalence" begin
    rng = Xoshiro(1101)
    for T in (Float32, Float64, ComplexF64), family in (:nonsymmetric, :spd, :ill_conditioned),
            n in (1, 2, 10, 50, 200)
        A, b = krylov_oracle_system(rng, T, n, family)
        restart = n == 1 ? 1 : min(n - 1, 12)
        pairs = (
            (GMRES(; restart), ReferenceSolvers.GMRES(; restart)),
            (GMRES(restart=n+1), ReferenceSolvers.GMRES(restart=n+1)),
            (DenseSolve(), ReferenceSolvers.DenseSolve()),
        )
        if family !== :nonsymmetric
            alg, refalg = MINRES(), ReferenceSolvers.MINRES()
            for op in (A, v -> A * v)
                expected = ReferenceSolvers.linsolve(op, b, refalg)
                check_linear_bits(solve!(init(LinearSystem(op, b), alg)), expected)
                check_linear_bits(linsolve(op, b, alg), expected)
            end
        end
        for (alg, refalg) in pairs, op in (A, v -> A * v)
            jacobi = inv(Diagonal(diag(A)))
            sides = alg isa GMRES ? ((nothing, nothing), (v -> jacobi * v, nothing),
                (nothing, v -> jacobi * v), (v -> jacobi * v, v -> jacobi * v)) : ((nothing, nothing),)
            for (left, right) in sides
                expected = ReferenceSolvers.linsolve(op, b, refalg; left, right)
                check_linear_bits(solve!(init(LinearSystem(op, b), alg; left, right)), expected)
                check_linear_bits(linsolve(op, b, alg; left, right), expected)
            end
        end
        if family === :spd && T <: Real
            check_linear_bits(solve(LinearSystem(A, b), DenseSolve(spd=true)),
                ReferenceSolvers.linsolve(A, b, ReferenceSolvers.DenseSolve(spd=true)))
        end
    end
end

@testset "Q11a cache reuse, aliasing and starts" begin
    A = [4.0 1; 1 3]
    b1, b2 = [1.0, 2], [-2.0, 3]
    for alg in (GMRES(), MINRES(), DenseSolve(), DenseSolve(spd=true),
                KrylovJL(), KrylovJL(:minres), KrylovJL(:cg))
        cache = init(LinearSystem(A, b1), alg)
        x, report = solve!(cache)
        saved = copy(x)
        @test x !== b1 && x ≈ A \ b1
        @test reinit!(cache; b=b2) === cache
        y, _ = solve!(cache)
        @test y === x && y != saved && saved ≈ A \ b1
        @test report.converged
        check_linear_bits(solve!(cache), solve(LinearSystem(A, b2), alg))
        @test_throws DimensionMismatch reinit!(cache; b=[1.0])
        @test_throws ArgumentError reinit!(cache; b=Float32.(b2))
        @test_throws DimensionMismatch reinit!(cache; A=ones(3, 3))
        @test_throws ArgumentError reinit!(cache; A=identity)
        @test_throws DimensionMismatch reinit!(cache; u0=[1.0])
        @test_throws ArgumentError reinit!(cache; u0=Float32.(b2))
        reinit!(cache; A=2A)
        check_linear_bits(solve!(cache), solve(LinearSystem(2A, b2), alg))

        u0 = [2.0, -1.0]
        reinit!(cache; A, b=A*u0, u0)
        z, report = solve!(cache)
        @test z === x && z !== u0 && z == u0
        check_report(report, :converged, 0, 1)
        @test report.residual === 0.0
        reinit!(cache; b=b1, u0=nothing)
        check_linear_bits(solve!(cache), solve(LinearSystem(A, b1), alg))
    end

    calls = Ref(0)
    counted(B) = v -> (calls[] += 1; B * v)
    cache = init(LinearSystem(counted(A), b1), DenseSolve())
    @test calls[] == 2
    x, report = solve!(cache)
    @test calls[] == 3 && report.nfe == 3 && x ≈ A \ b1
    reinit!(cache; b=b2)
    x, report = solve!(cache)
    @test calls[] == 4 && report.nfe == 1 && x ≈ A \ b2
    reinit!(cache; A=counted(2A))
    @test calls[] == 6
    x, report = solve!(cache)
    @test calls[] == 7 && report.nfe == 3 && x ≈ (2A) \ b2
end

@testset "Q11a operator protocols" begin
    A, b = [4.0 1; 1 3], [1.0, 2]
    B = I - A
    tol = Tolerance(atol=1e-12, rtol=0)
    for alg in (GMRES(), MINRES(), DenseSolve(), KrylovJL())
        problem = LinearSystem(A, b)
        expected = solve(problem, alg; tol)
        for op in (v -> A*v, FixedPointOperator(B), FixedPointOperator(v -> B*v),
                   FixedPointOperator(InPlace((y, v) -> mul!(y, B, v))))
            x, report = solve(LinearSystem(op, b), alg; tol)
            @test norm(b - A*x) <= tol.atol && report.converged
        end
        check_linear_bits(solve(LinearSystem(InPlace((y, v) -> mul!(y, A, v)), b), alg; tol),
            expected; nfe_offset=alg isa DenseSolve ? length(b) : 0)
    end

    typed_op(v::Vector{Float64}) = A * v
    typed_precond(v::Vector{Float64}) = copy(v)
    x, report = linsolve(typed_op, b, GMRES(); tol, right=typed_precond)
    @test norm(b - A*x) <= tol.atol && report.converged
    x, report = linsolve(typed_op, b, GMRES(); tol)
    @test norm(b - A*x) <= tol.atol && report.converged

    P = Diagonal(diag(A))
    Mi = inv(P)
    for alg in (GMRES(), KrylovJL()), precond in (v -> Mi*v, Mi, 0.25I,
            InPlace((y, v) -> mul!(y, Mi, v)), Ldiv(P), Ldiv(lu(Matrix(P))))
        for (left, right) in ((precond, nothing), (nothing, precond), (Mi, precond), (precond, Mi))
            x, report = solve(LinearSystem(A, b), alg; tol, left, right, u0=[10.0, -7])
            @test norm(b - A*x) <= tol.atol && report.converged
        end
    end

    op = v -> Float64.(v)
    for alg in (GMRES(), MINRES(), DenseSolve(), KrylovJL())
        problem = LinearSystem(op, Float32[1, 2])
        message = "action returned Float64 for a Float32 workspace, set the eltype keyword at init"
        @test_throws ArgumentError(message) solve(problem, alg)
        x, report = solve(problem, alg; eltype=Float64)
        @test eltype(x) === Float64 && report.converged && x ≈ b
    end
end

@testset "Q11a edge cases" begin
    for (alg, refalg) in ((GMRES(restart=9), ReferenceSolvers.GMRES(restart=9)),
            (MINRES(), ReferenceSolvers.MINRES()), (DenseSolve(), ReferenceSolvers.DenseSolve()))
        for (A, b) in ((zeros(0, 0), Float64[]), ([3.0 1; 1 2], zeros(2)),
                       (fill(NaN, 2, 2), ones(2)), (zeros(2, 2), ones(2)))
            check_linear_bits(solve!(init(LinearSystem(A, b), alg)), ReferenceSolvers.linsolve(A, b, refalg))
        end
    end
    b, A = ones(2), [2.0 0; 0 3]
    for alg in (GMRES(), MINRES(), DenseSolve(), KrylovJL())
        x, report = solve(LinearSystem(A, b), alg; maxiters=0)
        check_report(report, :maxiters, 0, 1)
        @test x == zero(b)
        @test_throws ArgumentError init(LinearSystem(A, b), alg; maxiters=-1)
    end
end

function warm_linear_bytes(cache)
    solve!(cache)
    return @allocated solve!(cache)
end

@testset "Q11a warm host allocation budgets" begin
    rng = Xoshiro(1102)
    A, b = krylov_oracle_system(rng, Float64, 200, :spd)
    for op in (A, InPlace((y, v) -> mul!(y, A, v)))
        problem = LinearSystem(op, b)
        for alg in (GMRES(), MINRES())
            @test warm_linear_bytes(init(problem, alg)) == 0
        end
        P = Diagonal(diag(A))
        for precond in (Ldiv(P), InPlace((y, v) -> ldiv!(y, P, v)))
            for (left, right) in ((precond, nothing), (nothing, precond), (precond, precond))
                @test warm_linear_bytes(init(problem, GMRES(); left, right)) == 0
            end
        end
        for alg in (DenseSolve(), DenseSolve(spd=true))
            cache = init(problem, alg)
            solve!(cache)
            reinit!(cache; b=2b)
            @test warm_linear_bytes(cache) == 0
        end
    end
    # Krylov.jl's workspace is made once by `init` (Q12; LP-100 finding 1: this budget was claimed
    # in the Engineering Standard and not tested)
    for alg in (KrylovJL(:gmres), KrylovJL(:minres), KrylovJL(:cg))
        @test warm_linear_bytes(init(LinearSystem(A, b), alg)) == 0
    end
end

@testset "Q11a ForwardDiff cache corrections" begin
    tol = Tolerance(atol=1e-12, rtol=0)
    for (alg, refalg) in ((GMRES(), ReferenceSolvers.GMRES()), (MINRES(), ReferenceSolvers.MINRES())),
            T in (Float64, ComplexF64)
        a = T === Float64 ? 1.0 : 1 + 2im
        A(t) = [T(2) a*t; conj(a)*t T(4)]
        b = T[1, 0]
        direction = T[0, 1]
        function cached(t)
            rhs = b .+ t .* direction
            op = A(t)
            cache = init(LinearSystem(op, rhs), alg; tol)
            expected = ReferenceSolvers.linsolve(op, rhs, refalg;
                tol=ReferenceSolvers.Tolerance(atol=1e-12, rtol=0))
            check_linear_bits(solve!(cache), expected)
            reinit!(cache; b=2rhs)
            check_linear_bits(solve!(cache), linsolve(op, 2rhs, alg; tol))
            reinit!(cache; b=rhs)
            x, _ = solve!(cache)
            return vcat(real.(x), imag.(x))
        end
        direct(t) = begin
            x, _ = linsolve(A(t), b .+ t .* direction, alg; tol)
            vcat(real.(x), imag.(x))
        end
        derivative = ForwardDiff.derivative(cached, 0.0)
        @test derivative == ForwardDiff.derivative(direct, 0.0)
        @test derivative ≈ (direct(1e-5) - direct(-1e-5)) / 2e-5 atol=1e-9
        nested(f, t) = ForwardDiff.derivative(s -> f(t+s), 0.0)
        @test ForwardDiff.derivative(t -> nested(cached, t), 0.0) ==
            ForwardDiff.derivative(t -> nested(direct, t), 0.0)
    end
end

@testset "Q11a in-place dual operators and correction cache reuse" begin
    D(v, d) = ForwardDiff.Dual{:q11a}(v, d)
    matrix(offdiag) = [D(2.0, 0) D(0, offdiag); D(0, offdiag) D(4.0, 0)]
    as_action(A) = InPlace((y, v) -> mul!(y, A, v))
    b = D.([1.0, 0], [0.0, 2])
    tol = Tolerance(atol=1e-12, rtol=0)
    for alg in (GMRES(), MINRES(), KrylovJL(), KrylovJL(:minres), KrylovJL(:cg))
        cache = init(LinearSystem(as_action(matrix(1.0)), b), alg; tol)
        for offdiag in (1.0, 3.0)
            A = matrix(offdiag)
            reinit!(cache; A=as_action(A))
            x, report = solve!(cache)
            expected, _ = linsolve(A, b, DenseSolve(); tol)
            @test report.converged
            @test primal.(x) ≈ primal.(expected)
            @test ForwardDiff.partials.(x, 1) ≈ ForwardDiff.partials.(expected, 1)
        end
    end
end
