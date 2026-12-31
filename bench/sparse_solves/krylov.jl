# The Krylov methods of `bench/sparse_solves.jl` on `v -> R'(R v)`, through ImplicitSolvers' `init` and `solve!`.

const RTOL = 1e-10
const RESTART = 40

mutable struct RowOperator                   # reads the values it is given last
    R::SparseMatrixCSC{Float64,Int}
    t::Vector{Float64}
end
(A::RowOperator)(y, v) = (mul!(A.t, A.R, v); mul!(y, A.R', A.t))

struct BlockJacobi                           # the inverses of the diagonal blocks of R'R
    blocks::Vector{UnitRange{Int}}
    inverse::Vector{Matrix{Float64}}
    pairs::Vector{NTuple{4,Int}}             # inverse[k][p] += V[a] * V[b]
end
function BlockJacobi(s::Rows)
    R = s.R
    pairs = NTuple{4,Int}[]
    for (k, cols) in enumerate(s.blocks), (v, c) in enumerate(cols), (u, r) in enumerate(cols)
        # rows are sorted inside a column of a CSC matrix, so two columns are merged
        A, B = nzrange(R, r), nzrange(R, c)
        a, b = first(A), first(B)
        while a <= last(A) && b <= last(B)
            i, j = rowvals(R)[a], rowvals(R)[b]
            i == j && push!(pairs, (k, (v - 1) * length(cols) + u, a, b))
            i <= j && (a += 1)
            j <= i && (b += 1)
        end
    end
    return BlockJacobi(s.blocks, [zeros(length(c), length(c)) for c in s.blocks], pairs)
end
function refresh!(M::BlockJacobi, s::Rows)
    foreach(B -> fill!(B, 0.0), M.inverse)
    V = nonzeros(s.R)
    @inbounds for (k, p, a, b) in M.pairs
        M.inverse[k][p] += V[a] * V[b]
    end
    for B in M.inverse                       # Gauss–Jordan in place; the blocks are positive definite
        @inbounds for p in axes(B, 1)
            π = inv(B[p, p])
            B[p, p] = 1.0
            for j in axes(B, 2)
                B[p, j] *= π
            end
            for i in axes(B, 1)
                i == p && continue
                t = B[i, p]
                B[i, p] = 0.0
                for j in axes(B, 2)
                    B[i, j] -= t * B[p, j]
                end
            end
        end
    end
    return M
end
function (M::BlockJacobi)(y, v)
    for (cols, B) in zip(M.blocks, M.inverse)
        @inbounds for (i, c) in enumerate(cols)
            t = 0.0
            for (j, q) in enumerate(cols)
                t += B[i, j] * v[q]
            end
            y[c] = t
        end
    end
    return y
end

mutable struct KrylovPlan
    A::RowOperator
    M::Union{Nothing,BlockJacobi}
    cache::Any
    b::Vector{Float64}
    iterations::Int
    converged::Bool
    vectors::Int
end
function KrylovPlan(alg, side, s::Rows)
    m, n = size(s.R)
    A = RowOperator(s.R, zeros(m))
    M = side === :none ? nothing : BlockJacobi(s)
    keep = side === :none ? (;) : (; side => InPlace(M))
    cache = init(LinearSystem(InPlace(A), zeros(n)), alg; tol = Tolerance(atol = 0.0, rtol = RTOL), keep...)
    vectors = alg isa GMRES ? min(alg.restart, n) + 6 : alg isa MINRES ? 9 : alg.method === :gmres ? min(alg.memory, n) + 6 : 9
    return KrylovPlan(A, M, cache, zeros(n), 0, true, vectors)
end
function refill!(P::KrylovPlan, s::Rows)
    P.A.R = s.R
    P.M === nothing || refresh!(P.M, s)
    mul!(P.b, s.R', s.d)
    P.iterations, P.converged = 0, true
    return true                              # the reports of the solves decide
end
solution!(x, P::KrylovPlan) = solution!(x, P, P.b)
function solution!(w, P::KrylovPlan, g)
    ImplicitSolvers.reinit!(P.cache; b = g)
    x, report = try
        ImplicitSolvers.solve!(P.cache)
    catch err
        # a block of the preconditioner is singular (rank loss): a loud failure, recorded as one
        occursin("reconditioner is not positive definite", sprint(showerror, err)) || rethrow()
        P.converged = false
        return fill!(w, NaN)
    end
    P.iterations += report.iterations
    P.converged &= report.converged
    return copyto!(w, x)
end
stored(P::KrylovPlan) = P.vectors * length(P.b) + (P.M === nothing ? 0 : sum(length, P.M.inverse))

budget(s) = min(4size(s.R, 2), 4000)
const KRYLOV = [
    "MINRES" => s -> KrylovPlan(MINRES(maxiters = budget(s)), :none, s),
    "KrylovJL MINRES" => s -> KrylovPlan(KrylovJL(:minres; maxiters = budget(s)), :none, s),
    "KrylovJL MINRES + BJ" => s -> KrylovPlan(KrylovJL(:minres; maxiters = budget(s)), :left, s),
    "KrylovJL CG + BJ" => s -> KrylovPlan(KrylovJL(:cg; maxiters = budget(s)), :left, s),
    "GMRES + BJ" => s -> KrylovPlan(GMRES(restart = RESTART, maxiters = budget(s)), :right, s),
    "KrylovJL GMRES + BJ" => s -> KrylovPlan(KrylovJL(:gmres; memory = RESTART, maxiters = budget(s)), :right, s),
]
