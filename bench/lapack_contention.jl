# Q10a: do small dense factorisations scale across Julia threads?
#
# The threaded flooding sweep (`bench/parallel_flooding.jl`) stops near 2× on eight threads, and a
# profile puts its work in LAPACK (`potrf`, `potri`, `potrs`) on d × d matrices. This script times
# the same total number of small Cholesky factorisations on one thread and spread over all
# threads, through LAPACK (`cholesky`, `LAPACK.potrf!`) and through a plain Julia loop, with one and
# with `nthreads()` BLAS threads. Run with several Julia threads:
#   julia -t 8 --project=bench bench/lapack_contention.jl
# LENTICULUM_SMOKE=true makes the loops short.
using LinearAlgebra: BLAS, LAPACK, Symmetric, cholesky, I
using OhMyThreads: StaticScheduler, tmapreduce
using Printf: @printf
using Random: Xoshiro, randn

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"

# Upper Cholesky in place, plain Julia (no BLAS call).
function julia_chol!(A)
    n = size(A, 1)
    @inbounds for j in 1:n
        s = A[j, j]
        for k in 1:j-1
            s -= A[k, j]^2
        end
        s > 0 || throw(ArgumentError("not positive definite"))
        r = sqrt(s)
        A[j, j] = r
        for i in j+1:n
            t = A[j, i]
            for k in 1:j-1
                t -= A[k, j] * A[k, i]
            end
            A[j, i] = t / r
        end
    end
    return A
end

via_cholesky(A) = cholesky(Symmetric(A)).U[1]
via_potrf(A) = LAPACK.potrf!('U', copy(A))[1][1]
via_julia(A) = julia_chol!(copy(A))[1]

function calls(f, A, n)
    acc = 0.0
    for _ in 1:n
        acc += f(A)
    end
    return acc
end

function main()
    nt = Threads.nthreads()
    N = SMOKE ? 1_000 : 400_000
    println("Julia ", VERSION, ", Threads=", nt, ", BLAS ", BLAS.get_config().loaded_libs[1].libname)
    println("BLAS thr   d  kernel          ns/call (1 thread)  speedup on $nt threads (same work)")
    for bt in unique((1, nt)), d in (1, 8)
        BLAS.set_num_threads(bt)
        A0 = randn(Xoshiro(d), d, d)
        A = A0' * A0 + d * I
        for (name, f) in (("cholesky", via_cholesky), ("potrf!", via_potrf), ("julia loop", via_julia))
            calls(f, A, 10)
            tmapreduce(_ -> calls(f, A, 10), +, 1:2nt)
            t1 = @elapsed calls(f, A, nt * N)
            tn = @elapsed tmapreduce(_ -> calls(f, A, N), +, 1:nt; scheduler = StaticScheduler())
            @printf("%8d %3d  %-14s %18.1f %10.2f\n", bt, d, name, 1e9 * t1 / (nt * N), t1 / tn)
        end
    end
end

main()
