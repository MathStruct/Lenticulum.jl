module SmallCholeskyTests

using Test, Random, LinearAlgebra, LenticulumCore, ForwardDiff, Zygote, JET, JLArrays
const LC = LenticulumCore
const CRC = Zygote.ChainRulesCore

spd(rng, T, n) = (R = randn(rng, T, n, n); Matrix(Symmetric(R * R' + T(n + 1) * I)))

@testset "Q28 SmallCholesky oracle against LAPACK" begin
    rng = Xoshiro(2801)
    for T in (Float64, Float32)
        rtol = T === Float32 ? 1f-4 : 1e-11
        for n in (0, 1, 2, 3, 4, 8, 16, 24, 25, 32)
            A = n == 0 ? zeros(T, 0, 0) : spd(rng, T, n)
            b = randn(rng, T, n)
            C_lap = cholesky(Symmetric(A))

            # Concrete return type below and above _SMALL_CHOLESKY_MAX
            C = LC._small_cholesky(A)
            @test C isa LC.SmallCholesky{T}
            @test issuccess(C) && isposdef(C)
            @test eltype(C) === T && eltype(typeof(C)) === T
            @test size(C) == (n, n) && size(C, 1) == n && size(C, 2) == n

            @test Matrix(C.U) ≈ Matrix(C_lap.U) rtol = rtol atol = rtol
            @test Matrix(C.L) ≈ Matrix(C_lap.L) rtol = rtol atol = rtol
            @test LC._lower_matrix(C) ≈ Matrix(C_lap.L) rtol = rtol atol = rtol
            @test LC._cholesky_pivots(C) ≈ diag(C_lap.U) rtol = rtol atol = rtol

            x = C \ b
            @test x isa Vector{T}
            @test x ≈ C_lap \ b rtol = rtol atol = rtol
            x_in = copy(b)
            @test ldiv!(C, x_in) === x_in
            @test x_in ≈ x rtol = rtol atol = rtol

            for m in (0, 1, 3, 8, 30)
                B = randn(rng, T, n, m)
                X = C \ B
                @test X isa Matrix{T}
                @test X ≈ C_lap \ B rtol = rtol atol = rtol
                X_in = copy(B)
                @test ldiv!(C, X_in) === X_in
                @test X_in ≈ X rtol = rtol atol = rtol
            end

            P = inv(C)
            @test P isa Matrix{T}
            @test P == P'
            @test P ≈ inv(C_lap) rtol = rtol atol = rtol

            @test logdet(C) isa T
            @test logdet(C) ≈ logdet(C_lap) rtol = rtol atol = rtol

            Li = LC._triangular_inverse(C)
            @test Li isa LowerTriangular{T,Matrix{T}}
            @test Matrix(Li) ≈ Matrix(inv(C_lap.L)) rtol = rtol atol = rtol

            # Active triangle selection: garbage in inactive triangle is ignored
            if n >= 2
                Au = copy(A); Au[n, 1] = T(1e6)
                Al = copy(A); Al[1, n] = T(-1e6)
                Cu = LC._small_cholesky(Au)
                Cus = LC._small_cholesky(Symmetric(Au, :U))
                Cls = LC._small_cholesky(Symmetric(Al, :L))
                @test inv(Cu) ≈ inv(C_lap) rtol = rtol
                @test inv(Cus) ≈ inv(C_lap) rtol = rtol
                @test inv(Cls) ≈ inv(C_lap) rtol = rtol
                @test LC._small_isposdef(Au)
                @test LC._small_isposdef(Symmetric(Au, :U))
                @test LC._small_isposdef(Symmetric(Al, :L))
            end

            # Symmetric part factorisation on slightly perturbed matrix
            if n >= 2
                M = copy(A)
                M[1, n] += T(1e-5)
                M[n, 1] -= T(1e-5)
                Cs = LC._small_cholesky_sym(M)
                Cs_ref = cholesky(LC._symmetric_part(M))
                @test inv(Cs) ≈ inv(Cs_ref) rtol = rtol
                @test Cs \ b ≈ Cs_ref \ b rtol = rtol
            end

            # Symmetric helpers on SPD inputs
            @test LC._symmetric_inv(A) ≈ inv(Symmetric(A)) rtol = rtol atol = rtol
            @test LC._symmetric_solve(A, b) ≈ A \ b rtol = rtol atol = rtol
            @test LC._symmetric_logdet(A) ≈ logdet(A) rtol = rtol atol = rtol
        end

        # Indefinite invertible symmetric matrix: helpers fall back cleanly instead of failing
        indef = T[1 2; 2 1]
        @test LC._symmetric_inv(indef) ≈ inv(Symmetric(indef)) rtol = rtol
        @test LC._symmetric_solve(indef, T[1, 3]) ≈ indef \ T[1, 3] rtol = rtol
        @test !LC._small_isposdef(indef)
    end
end

@testset "Q28 SmallCholesky error paths, edge cases, and element promotion" begin
    for T in (Float64, Float32)
        # Non-square
        @test_throws DimensionMismatch LC._small_cholesky(zeros(T, 2, 3))
        @test_throws DimensionMismatch LC._small_cholesky_sym(zeros(T, 3, 2))
        @test !LC._small_isposdef(zeros(T, 2, 3))
        @test_throws DimensionMismatch LC._precision_isproper(zeros(T, 2, 3))

        # Exact first nonpositive pivot index
        for (A, expected_info) in (
            (fill(zero(T), 1, 1), 1),
            (fill(-one(T), 1, 1), 1),
            (T[1 1; 1 1], 2),
            (T[0 0; 0 1], 1),
            (T[2 0 0; 0 3 0; 0 0 -1], 3),
            (T[2 0 0; 0 -1 0; 0 0 3], 2),
            (fill(T(NaN), 1, 1), 1),
            (T[1 0; 0 NaN], 2),
            (T[1 NaN; NaN 1], 2),
        )
            C = LC._small_cholesky(A; check = false)
            @test !issuccess(C) && !isposdef(C)
            @test C.info == expected_info
            @test_throws PosDefException LC._small_cholesky(A; check = true)
            @test_throws PosDefException C \ ones(T, size(A, 1))
            @test_throws PosDefException C \ ones(T, size(A, 1), 2)
            @test_throws PosDefException ldiv!(C, ones(T, size(A, 1)))
            @test_throws PosDefException ldiv!(C, ones(T, size(A, 1), 2))
            @test_throws PosDefException inv(C)
            @test_throws PosDefException logdet(C)
            @test_throws PosDefException LC._triangular_inverse(C)
            @test !LC._small_isposdef(A)
        end

        # DimensionMismatch on solve
        C2 = LC._small_cholesky(T[2 0; 0 3])
        @test_throws DimensionMismatch C2 \ ones(T, 3)
        @test_throws DimensionMismatch C2 \ ones(T, 3, 2)
        @test_throws DimensionMismatch ldiv!(C2, ones(T, 3))
        @test_throws DimensionMismatch ldiv!(C2, ones(T, 3, 2))

        # Extreme scales (subnormal and near-floatmax)
        sub1 = fill(nextfloat(zero(T)), 1, 1)
        @test LC._precision_isproper(sub1)
        @test isproper(GaussianBelief(zeros(T, 1), sub1))
        huge1 = fill(T(0.75) * floatmax(T), 1, 1)
        @test isfinite(only(inv(LC._small_cholesky(huge1))))
        huge2 = Matrix(Diagonal(fill(T(0.75) * floatmax(T), 2)))
        @test all(isfinite, inv(LC._small_cholesky(huge2)))
        @test isfinite(only(LC._small_cholesky(huge1) \ ones(T, 1)))

        # Zero allocations on 1x1 and 2x2 properness checks (via function barrier)
        alloc_check(f, x) = (f(x); f(x); @allocated f(x))
        A1 = fill(T(2), 1, 1)
        A2 = T[2 0.3; 0.3 3]
        @test alloc_check(LC._small_isposdef, A1) == 0
        @test alloc_check(LC._small_isposdef, A2) == 0
        @test alloc_check(LC._precision_isproper, A1) == 0
        @test alloc_check(LC._precision_isproper, A2) == 0
    end

    # RHS type promotion (Integer, Float64 with Float32 factor, ForwardDiff.Dual)
    C32 = LC._small_cholesky(Float32[2 0.3; 0.3 3])
    @test C32 \ [1, 2] isa Vector{Float32}
    @test C32 \ [1.0, 2.0] isa Vector{Float64}
    @test C32 \ [1.0 2.0; 3.0 4.0] isa Matrix{Float64}
    C64 = LC._small_cholesky([2.0 0.3; 0.3 3.0])
    g_fd = ForwardDiff.gradient(v -> sum(abs2, C64 \ v), [1.0, -2.0])
    g_ref = ForwardDiff.gradient(v -> sum(abs2, cholesky(Symmetric([2.0 0.3; 0.3 3.0])) \ v), [1.0, -2.0])
    @test g_fd ≈ g_ref rtol = 1e-12
    # Above threshold with Dual RHS
    A26 = spd(Xoshiro(2802), Float64, 26)
    C26 = LC._small_cholesky(A26)
    v26 = randn(Xoshiro(2803), 26)
    @test ForwardDiff.gradient(v -> sum(abs2, C26 \ v), v26) ≈
          ForwardDiff.gradient(v -> sum(abs2, cholesky(Symmetric(A26)) \ v), v26) rtol = 1e-11
end

@testset "Q28 SmallCholesky Zygote rules against ForwardDiff" begin
    rng = Xoshiro(2804)
    for T in (Float64, Float32)
        rtol = T === Float32 ? 1f-3 : 1e-10
        # Exercise both plain-Julia (1, 2, 4, 8) and LAPACK-delegated (25) paths
        for n in (1, 2, 4, 8, 25)
            A0 = spd(rng, T, n)
            b0 = randn(rng, T, n)
            B0 = randn(rng, T, n, 3)
            w = randn(rng, T, n)
            W = randn(rng, T, n, n) # intentionally non-symmetric cotangent
            WB = randn(rng, T, n, 3)

            # 1. _small_cholesky_sym: solve vec, solve mat, inv, logdet, _triangular_inverse, _lower_matrix, .U, .L
            for (name, f_sym, f_ref) in (
                ("solve_vec", (M, b) -> dot(w, LC._small_cholesky_sym(M) \ b),
                              (M, b) -> dot(w, cholesky(LC._symmetric_part(M)) \ b)),
                ("solve_mat", (M, B) -> sum(WB .* (LC._small_cholesky_sym(M) \ B)),
                              (M, B) -> sum(WB .* (cholesky(LC._symmetric_part(M)) \ B))),
                ("inv",       (M, _) -> sum(W .* inv(LC._small_cholesky_sym(M))),
                              (M, _) -> sum(W .* inv(cholesky(LC._symmetric_part(M))))),
                ("logdet",    (M, _) -> logdet(LC._small_cholesky_sym(M)),
                              (M, _) -> logdet(cholesky(LC._symmetric_part(M)))),
                ("trtri",     (M, _) -> sum(W .* Matrix(LC._triangular_inverse(LC._small_cholesky_sym(M)))),
                              (M, _) -> sum(W .* Matrix(inv(cholesky(LC._symmetric_part(M)).L)))),
                ("lower",     (M, _) -> sum(W .* LC._lower_matrix(LC._small_cholesky_sym(M))),
                              (M, _) -> sum(W .* Matrix(cholesky(LC._symmetric_part(M)).L))),
                ("prop_U",    (M, _) -> sum(W .* Matrix(LC._small_cholesky_sym(M).U)),
                              (M, _) -> sum(W .* Matrix(cholesky(LC._symmetric_part(M)).U))),
                ("prop_L",    (M, _) -> sum(W .* Matrix(LC._small_cholesky_sym(M).L)),
                              (M, _) -> sum(W .* Matrix(cholesky(LC._symmetric_part(M)).L))),
            )
                rhs = name == "solve_mat" ? B0 : b0
                gM_z, gr_z = Zygote.gradient(f_sym, A0, rhs)
                gM_fd = ForwardDiff.gradient(M -> f_ref(M, rhs), A0)
                @test gM_z ≈ gM_fd rtol = rtol atol = rtol
                if name in ("solve_vec", "solve_mat")
                    gr_fd = ForwardDiff.gradient(r -> f_ref(A0, r), rhs)
                    @test gr_z ≈ gr_fd rtol = rtol atol = rtol
                end
            end

            # 2. _small_cholesky on plain Matrix (reads upper triangle only, matching cholesky(Symmetric(A)))
            gA_z = first(Zygote.gradient(A -> sum(W .* inv(LC._small_cholesky(A))), A0))
            gA_fd = ForwardDiff.gradient(A -> sum(W .* inv(cholesky(Symmetric(A)))), A0)
            @test gA_z ≈ gA_fd rtol = rtol atol = rtol
            if n >= 2
                @test all(iszero, tril(gA_z, -1))
            end

            # 3. _small_cholesky on Symmetric(:U) and Symmetric(:L)
            for uplo in (:U, :L)
                gs_z = first(Zygote.gradient(A -> logdet(LC._small_cholesky(Symmetric(A, uplo))), A0))
                gs_fd = ForwardDiff.gradient(A -> logdet(cholesky(Symmetric(A, uplo))), A0)
                @test gs_z ≈ gs_fd rtol = rtol atol = rtol
            end

            # 4. GaussianBelief accessors + _symmetric_inv/_solve/_logdet
            f_gb(η, Λ) = begin
                gb = GaussianBelief(η, Λ)
                dot(w, belief_mean(gb)) + sum(W .* belief_cov(gb)) + logpartition(gb)
            end
            gη_z, gΛ_z = Zygote.gradient(f_gb, b0, A0)
            gη_fd = ForwardDiff.gradient(η -> f_gb(η, A0), b0)
            gΛ_fd = ForwardDiff.gradient(Λ -> f_gb(b0, Λ), A0)
            @test gη_z ≈ gη_fd rtol = rtol atol = rtol
            @test gΛ_z ≈ gΛ_fd rtol = rtol atol = rtol
        end
    end
end

@testset "Q28 SmallCholesky JET and thread determinism" begin
    OWN = (LenticulumCore,)
    rng = Xoshiro(2805)
    for T in (Float64, Float32)
        A = spd(rng, T, 4)
        b = randn(rng, T, 4)
        B = randn(rng, T, 4, 3)
        C = LC._small_cholesky(A)
        @test_opt target_modules = OWN LC._small_cholesky(A)
        @test_opt target_modules = OWN LC._small_cholesky_sym(A)
        @test_opt target_modules = OWN LC._small_isposdef(A)
        @test_opt target_modules = OWN LC._precision_isproper(A)
        @test_opt target_modules = OWN C \ b
        @test_opt target_modules = OWN C \ B
        @test_opt target_modules = OWN ldiv!(C, copy(b))
        @test_opt target_modules = OWN inv(C)
        @test_opt target_modules = OWN logdet(C)
        @test_opt target_modules = OWN LC._triangular_inverse(C)
        @test_opt target_modules = OWN LC._lower_matrix(C)
        @test_opt target_modules = OWN LC._cholesky_pivots(C)
    end

    # Serial vs concurrent bitwise determinism
    mats = [spd(Xoshiro(3000 + i), Float64, mod1(i, 12)) for i in 1:64]
    vecs = [randn(Xoshiro(4000 + i), mod1(i, 12)) for i in 1:64]
    work(i) = begin
        C = LC._small_cholesky_sym(mats[i])
        (C \ vecs[i], inv(C), logdet(C), Matrix(LC._triangular_inverse(C)))
    end
    ref = [work(i) for i in eachindex(mats)]
    ntasks = max(4, 2 * Threads.nthreads())
    tasks = [Threads.@spawn [work(i) for i in eachindex(mats)] for _ in 1:ntasks]
    for t in tasks
        @test isequal(fetch(t), ref)
    end
end

@testset "Q28 review regressions (Codex F1-F9)" begin
    # F1: singular rank-1 matrix falls back cleanly instead of taking the SPD path
    for T in (Float64, Float32)
        S = fill(T(2), 2, 2)
        @test_throws SingularException LC._symmetric_solve(S, T[1, 0])
        @test_throws SingularException LC._symmetric_inv(S)
        @test LC._symmetric_logdet(S) == T(-Inf)
        # Genuinely SPD ill-conditioned diagonal matrices still succeed accurately
        D1 = Matrix(Diagonal(T[1, T === Float32 ? 1f-4 : 1e-12]))
        D2 = Matrix(Diagonal(T[1, T === Float32 ? 1f-8 : 1e-17]))
        @test LC._symmetric_inv(D1) ≈ inv(D1)
        @test LC._symmetric_inv(D2) ≈ inv(D2)
        @test LC._symmetric_solve(D2, T[1, 1]) ≈ D2 \ T[1, 1]
    end

    # F2: NaN pivots fail consistently both below and above _SMALL_CHOLESKY_MAX
    for T in (Float64, Float32), n in (24, 25, 32), pos in (1, 3, n)
        A = Matrix{T}(I, n, n)
        A[pos, pos] = T(NaN)
        C = LC._small_cholesky(A; check = false)
        @test !issuccess(C) && C.info == pos
        @test_throws PosDefException LC._small_cholesky(A; check = true)
    end
    # NaN earlier than a negative pivot reports the earlier NaN index
    A_early = Matrix{Float64}(I, 26, 26)
    A_early[3, 3] = NaN
    A_early[10, 10] = -1.0
    @test LC._small_cholesky(A_early; check = false).info == 3

    # F3: actively differentiating a failed Cholesky throws; inactive failure branch succeeds
    for f_fail in (
        A -> sum(LC._small_cholesky_sym(A; check = false).U),
        A -> sum(LC._small_cholesky(A; check = false).U),
        A -> sum(LC._small_cholesky(Symmetric(A); check = false).U),
    )
        @test_throws PosDefException Zygote.gradient(f_fail, [-1.0;;])
    end
    indef = [1.0 2.0; 2.0 1.0]
    W = [0.3 -0.7; 0.5 0.2]
    @test first(Zygote.gradient(A -> sum(W .* LC._symmetric_inv(A)), indef)) ≈
          ForwardDiff.gradient(A -> sum(W .* inv(Symmetric(A))), indef) rtol = 1e-10

    # F4: aliased ldiv! (views, vec, reshape) is rejected without mutating the Cholesky factor
    C_alias = LC._small_cholesky([4.0 2.0; 2.0 5.0])
    U_before = copy(Matrix(C_alias.U))
    @test_throws ArgumentError ldiv!(C_alias, view(C_alias.factors, :, 2))
    @test_throws ArgumentError ldiv!(C_alias, view(C_alias.factors, :, 1:2))
    @test_throws ArgumentError ldiv!(C_alias, reshape(C_alias.factors, 2, 2))
    @test_throws ArgumentError ldiv!(C_alias, view(vec(C_alias.factors), 1:2))
    C1_alias = LC._small_cholesky([4.0;;])
    @test_throws ArgumentError ldiv!(C1_alias, vec(C1_alias.factors))
    @test Matrix(C_alias.U) == U_before

    # F5: mixed CPU factor + device RHS rejected cleanly; _symmetric_solve adapts host A to device RHS
    JLArrays.allowscalar(false)
    A_cpu = [4.0 1.0; 1.0 3.0]
    C_cpu = LC._small_cholesky(A_cpu)
    b_dev = JLArray([1.0, 2.0])
    B_dev = JLArray(A_cpu)
    @test_throws ArgumentError C_cpu \ b_dev
    @test_throws ArgumentError C_cpu \ B_dev
    @test_throws ArgumentError ldiv!(C_cpu, copy(b_dev))
    @test_throws ArgumentError ldiv!(C_cpu, copy(B_dev))
    x_dev = LC._symmetric_solve(A_cpu, b_dev)
    @test x_dev isa JLArray{Float64,1}
    @test Array(x_dev) ≈ A_cpu \ [1.0, 2.0]

    # F6: structural Tangent cotangents in getproperty, _triangular_inverse, _lower_matrix rrules
    W2 = [1.2 -0.3; 0.7 0.9]
    yU, backU = CRC.rrule(getproperty, C_cpu, :U)
    tU = backU(CRC.Tangent{typeof(yU)}(; data = W2))[2]
    @test tU.factors == triu(W2)
    @test backU(CRC.Tangent{typeof(yU)}(; data = CRC.ZeroTangent()))[2] isa CRC.ZeroTangent
    @test backU(CRC.Tangent{typeof(yU)}())[2] isa CRC.ZeroTangent

    yL, backL = CRC.rrule(getproperty, C_cpu, :L)
    tL1 = backL(CRC.Tangent{typeof(yL)}(; data = W2))[2]
    @test tL1.factors == triu(W2')
    tL2 = backL(CRC.Tangent{typeof(yL)}(; data = CRC.Tangent{typeof(yL.data)}(; parent = W2)))[2]
    @test tL2.factors == triu(W2)
    @test backL(CRC.Thunk(() -> CRC.Tangent{typeof(yL)}(; data = W2)))[2].factors == triu(W2')

    yTi, backTi = CRC.rrule(LC._triangular_inverse, C_cpu)
    tTi_dense = backTi(W2)[2].factors
    tTi_struct = backTi(CRC.Tangent{typeof(yTi)}(; data = W2))[2].factors
    @test tTi_struct == tTi_dense

    # F7: _cholesky_pivots is differentiable through Zygote
    for T in (Float64, Float32)
        A_p = T[4 1; 1 3]
        gp_z = first(Zygote.gradient(A -> sum(LC._cholesky_pivots(LC._small_cholesky(A))), A_p))
        gp_fd = ForwardDiff.gradient(A -> sum(LC._cholesky_pivots(cholesky(Symmetric(A)))), A_p)
        @test gp_z ≈ gp_fd rtol = (T === Float32 ? 1f-3 : 1e-10)
    end

    # F9: opposite-sign floatmax entries symmetrise without overflow
    for T in (Float64, Float32)
        h = floatmax(T)
        M_opp = T[h h; -h h]
        C_opp = LC._small_cholesky_sym(M_opp; check = false)
        @test issuccess(C_opp)
        @test all(isfinite, Matrix(C_opp.U))
    end
end

@testset "Q28 review regressions (Claude M1, M3, L2)" begin
    # M1: asymmetric and rectangular matrices fall back to full A in _symmetric_solve/_logdet;
    # symmetric parameterisations give matching Zygote and ForwardDiff gradients (even for w != b)
    A_asym = [2.0 0.5; 0.3 2.0]
    b_asym = [1.0, -2.0]
    w_asym = [-0.7, 1.3]
    @test LC._symmetric_solve(A_asym, b_asym) ≈ A_asym \ b_asym rtol = 1e-12
    @test LC._symmetric_logdet(A_asym) ≈ logdet(A_asym) rtol = 1e-12
    A_skew_scale = [1e8 0.0; 1.0 1.0]
    @test LC._symmetric_solve(A_skew_scale, [1e8, 0.0]) ≈ A_skew_scale \ [1e8, 0.0] rtol = 1e-12
    @test LC._symmetric_logdet(A_skew_scale) ≈ logdet(A_skew_scale) rtol = 1e-12
    A_rect = [1.0 0.0; 0.0 1.0; 1.0 1.0]
    @test LC._symmetric_solve(A_rect, [1.0, 2.0, 3.0]) ≈ A_rect \ [1.0, 2.0, 3.0] rtol = 1e-12
    @test ForwardDiff.gradient(v -> sum(LC._symmetric_solve(A_asym, v)), b_asym) ≈
          ForwardDiff.gradient(v -> sum(A_asym \ v), b_asym) rtol = 1e-12

    A_sym = [3.0 0.4; 0.4 2.5]
    @test first(Zygote.gradient(M -> LC._symmetric_logdet(M), A_sym)) ≈
          ForwardDiff.gradient(M -> logdet(M), A_sym) rtol = 1e-10
    @test first(Zygote.gradient(R -> dot(w_asym, LC._symmetric_solve(R * R' + I, b_asym)), [1.2 0.3; -0.4 1.5])) ≈
          ForwardDiff.gradient(R -> dot(w_asym, (R * R' + I) \ b_asym), [1.2 0.3; -0.4 1.5]) rtol = 1e-10

    # M3: scale-invariant conditioning accepts wide-scale diagonal SPD and rejects scaled rank-1
    D_wide = Matrix(Diagonal(Float32[1f-4, 1f4]))
    C_wide = LC._small_cholesky(D_wide; check = false)
    @test LC._well_conditioned_cholesky(C_wide, D_wide)
    @test LC._symmetric_inv(D_wide) ≈ inv(D_wide)
    v_scaled = [1e6, 1e-6]
    A_rank1 = v_scaled * v_scaled'
    C_rank1 = LC._small_cholesky(A_rank1; check = false)
    @test !LC._well_conditioned_cholesky(C_rank1, A_rank1)
    @test_throws SingularException LC._symmetric_inv(A_rank1)

    # L2: ProjectTo preserves Float32 RHS cotangent type against Float64 factor
    C64 = LC._small_cholesky([4.0 1.0; 1.0 3.0])
    gb32 = first(Zygote.gradient(b -> sum(C64 \ b), Float32[1, 2]))
    @test gb32 isa Vector{Float32}
    @test gb32 ≈ Float32.(C64 \ [1.0, 1.0]) rtol = 1f-5
    gB32 = first(Zygote.gradient(B -> sum(C64 \ B), Float32[1 2; 3 4]))
    @test gB32 isa Matrix{Float32}
end

end # module SmallCholeskyTests
