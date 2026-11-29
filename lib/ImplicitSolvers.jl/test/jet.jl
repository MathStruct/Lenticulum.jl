module ImplicitSolversJET

using Test, JET, ImplicitSolvers, Krylov, ForwardDiff
using ImplicitSolvers: init, solve, solve!, _bound, _status, _tr_step
using LinearAlgebra: Symmetric, dot, mul!

const OWN = (ImplicitSolvers, Base.get_extension(ImplicitSolvers, :ImplicitSolversKrylovExt),
             Base.get_extension(ImplicitSolvers, :ImplicitSolversForwardDiffExt))
opt_reports(f, args...) = JET.get_reports(report_opt(f, Base.typesof(args...); target_modules = OWN))

@testset "Q3 JET: ImplicitSolvers" begin
    for T in (Float64, Float32)
        A, b = T[4 1; 1 3], T[1, 2]
        next = 2b
        tol = Tolerance(nothing, T(1e-6))
        @test_opt target_modules = OWN Tolerance(nothing, T(1e-6))
        @test_opt target_modules = OWN primal(ForwardDiff.Dual(one(T), one(T)))
        @test_opt target_modules = OWN _bound(tol, one(T), T)
        @test_opt target_modules = OWN _status(zero(T), one(T), tol)
        @test_opt target_modules = OWN SolverReport(true, 1, zero(T), 2, :converged)

        problem = LinearSystem(A, b)
        for alg in (DenseSolve(), DenseSolve(spd=true), GMRES(), MINRES(),
                    KrylovJL(:gmres), KrylovJL(:minres), KrylovJL(:cg))
            cache = init(problem, alg)
            @test_opt target_modules = OWN solve(problem, alg)
            @test_opt target_modules = OWN init(problem, alg)
            if alg isa KrylovJL && alg.method === :cg
                # The CG exception handler accesses err.msg and checks its text
                # (ImplicitSolversKrylovExt.jl:148–151). Julia 1.12 also reports string interpolation.
                @test length(opt_reports(solve!, cache)) <= 3
            else
                @test_opt target_modules = OWN solve!(cache)
            end
            @test_opt target_modules = OWN reinit!(cache; b=next)
        end
        # GMRES wrappers hit JET's recursion limit in the init keyword path
        # (linsolve.jl:213–215). Dense adjoint dispatches to _init_linear with eltype
        # inferred as DataType (linsolve.jl:223).
        @test length(opt_reports(linsolve, A, b, GMRES())) <= 1
        @test length(opt_reports(adjoint_solve, A, b, DenseSolve())) <= 1
        @test length(opt_reports(fixed_point_adjoint, A / T(8), b, GMRES())) <= 1
        action = InPlace((out, v) -> mul!(out, A, v))
        @test_opt target_modules = OWN solve(LinearSystem(action, b), GMRES())
        @test_opt target_modules = OWN solve(LinearSystem(A, b), GMRES(); left=Ldiv(A))

        residual = u -> A * u / T(8) - b
        @test_opt target_modules = OWN fd_jacobian(residual, b)
        root = RootEquation(residual, b)
        for alg in (Picard(), Broyden(), LimitedBroyden())
            cache = init(root, alg)
            @test_opt target_modules = OWN solve_root(residual, b, alg)
            @test_opt target_modules = OWN init(root, alg)
            @test_opt target_modules = OWN solve!(cache)
            @test_opt target_modules = OWN reinit!(cache; u0=next)
        end

        # The quadratic fixture from the ColumnRoots cache tests.
        H = Symmetric(A)
        field(u) = H * (u - b)
        merit(u) = dot(u - b, field(u)) / 2
        quadratic = (residual = (U, cols) -> stack(map(field, eachcol(U))),
                     scale = (U, cols) -> map(ImplicitSolvers._primal_norm, eachcol(U)),
                     system = (U, cols) -> (fill(true, length(cols)), map(_ -> r -> H \ r, cols)),
                     merit = (U, R, cols) -> map(merit, eachcol(U)),
                     model = (U, R, cols) -> [(R[:, i], H) for i in axes(U, 2)],
                     stable = (U, cols) -> fill(true, length(cols)))
        U = zeros(T, 2, 2)
        columns = ColumnRoots(quadratic, U)
        for alg in (NewtonDescent(), TrustRegion())
            cache = init(columns, alg; tol, maxiters=20)
            @test_opt target_modules = OWN init(columns, alg; tol, maxiters=20)
            if T === Float32 && alg isa NewtonDescent
                # Julia 1.13 reports six broadcasts in descent.jl:204 and :215.
                # The direction branches return Float32 and Float64 vectors, so JET
                # sees D[a] as Vector. Julia 1.12 reports zero on both entry points.
                reports = @report_opt target_modules = OWN solve_columns(quadratic, U, alg; tol, maxiters=20)
                @test length(JET.get_reports(reports)) <= 6
                @test length(opt_reports(solve!, cache)) <= 6
            else
                @test_opt target_modules = OWN solve_columns(quadratic, U, alg; tol, maxiters=20)
                @test_opt target_modules = OWN solve!(cache)
            end
            @test_opt target_modules = OWN reinit!(cache; U0=U)
        end
        @test_opt target_modules = OWN _tr_step(TrustRegion(), b, H, one(T))
    end
end

end
