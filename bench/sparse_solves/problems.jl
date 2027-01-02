# The problems of `bench/sparse_solves.jl`: whitened rows `R x ≈ d` of the library's Gaussian graphs, as sparse
# matrices with the block partition of the variables. `checks` compares the builders with `infer!`.

struct Rows
    family::String
    param::String
    R::SparseMatrixCSC{Float64,Int}
    d::Vector{Float64}
    blocks::Vector{UnitRange{Int}}          # the columns of each variable
    C::Union{Nothing,SparseMatrixCSC{Float64,Int}}   # a readout the rows determine, where they lose rank
    ȳ::Vector{Float64}                      # the cotangent of `x`, or of `C x`
end
cotangent(s::Rows) = s.C === nothing ? s.ȳ : s.C' * s.ȳ

mutable struct RowBuilder
    I::Vector{Int}; J::Vector{Int}; V::Vector{Float64}; d::Vector{Float64}; blocks::Vector{UnitRange{Int}}
end
RowBuilder(sizes) = (ends = cumsum(sizes); RowBuilder(Int[], Int[], Float64[], Float64[], [e-s+1:e for (e, s) in zip(ends, sizes)]))
function rows!(B::RowBuilder, weight, offset, terms...)
    first = length(B.d)
    append!(B.d, weight .* offset)
    for (k, A) in terms, (j, c) in enumerate(B.blocks[k]), i in axes(A, 1)
        iszero(A[i, j]) || (push!(B.I, first + i); push!(B.J, c); push!(B.V, weight * A[i, j]))
    end
    return B
end
matrix(B::RowBuilder) = sparse(B.I, B.J, B.V, length(B.d), last(B.blocks[end]))

# `kalman_chain(T)` of `benchmark/kalman.jl`; `ys` are the observed positions and velocities.
function chain_rows(T, rng; ys = [randn(rng, 2) for _ in 1:T])
    B = RowBuilder(fill(2, T + 1))
    A, E = [1.0 1.0; 0.0 1.0], [1.0 0.0; 0.0 1.0]
    rows!(B, 1.0, zeros(2), (1, E))
    for t in 1:T
        rows!(B, 1 / sqrt(0.1), zeros(2), (t + 1, E), (t, -A))
        rows!(B, 1 / sqrt(0.5), ys[t], (t + 1, E))
    end
    return Rows("chain", "T=$T", matrix(B), B.d, B.blocks, nothing, randn(rng, 2T + 2))
end

# `grid_graph` of `bench/divider.jl`, w × L; `pv = Inf` leaves out the priors, and one direction free.
function grid_rows(w, L, pv, rng; m = randn(rng, w * L))
    B, one1 = RowBuilder(fill(1, w * L)), ones(1, 1)
    idx(i, j) = (j - 1) * w + i
    isinf(pv) || foreach(k -> rows!(B, 1 / sqrt(pv), m[k:k], (k, one1)), 1:w*L)
    first = length(B.d)
    for j in 1:L, i in 1:w, (di, dj) in ((1, 0), (0, 1))
        (i + di <= w && j + dj <= L) || continue
        # with priors as in the library; without them the offsets carry the information
        rows!(B, 1.0, isinf(pv) ? randn(rng, 1) : [0.0], (idx(i, j), one1), (idx(i + di, j + dj), -one1))
    end
    R = matrix(B)
    C = isinf(pv) ? R[first+1:end, :] : nothing
    param = "$(w)x$(L) pv=$(isinf(pv) ? "none" : round(Int, pv))"
    return Rows(isinf(pv) ? "rank loss" : "grid", isinf(pv) ? "grid $param" : param, R, B.d, B.blocks, C,
                randn(rng, C === nothing ? w * L : size(C, 1)))
end

const PLATE_W, PLATE_U, PLATE_VAR = randn(Xoshiro(2), 3, 2), randn(Xoshiro(3), 3, 4), 0.7
# x_i = W z_i + U u + ε with every x_i observed; the shared u is the last block.
function plate_rows(N, rng; priors = true, X = randn(rng, 3, N))
    B = RowBuilder([fill(2, N); 4])
    if priors
        foreach(i -> rows!(B, 1.0, zeros(2), (i, Matrix(1.0I, 2, 2))), 1:N)
        rows!(B, 1.0, zeros(4), (N + 1, Matrix(1.0I, 4, 4)))
    end
    first = length(B.d)
    foreach(i -> rows!(B, 1 / sqrt(PLATE_VAR), X[:, i], (i, PLATE_W), (N + 1, PLATE_U)), 1:N)
    R = matrix(B)
    C = priors ? nothing : R[first+1:end, :]
    return Rows(priors ? "plate" : "rank loss", priors ? "N=$N" : "plate N=$N, no priors", R, B.d, B.blocks, C,
                randn(rng, priors ? 2N + 4 : 3N))
end

# x_{i+1} - x_i measured twice (`bench/gauges.jl`); `anchor` is the weight of x_1 ≈ 0.3, 0 for none.
function difference_rows(n, anchor, rng)
    B, one1 = RowBuilder(fill(1, n)), ones(1, 1)
    iszero(anchor) || rows!(B, anchor, [0.3], (1, one1))
    for i in 1:n-1, weight in (1.0, 0.5)
        rows!(B, weight, randn(rng, 1), (i + 1, one1), (i, -one1))
    end
    C = iszero(anchor) ? sparse([1:n-1; 1:n-1], [2:n; 1:n-1], [ones(n - 1); -ones(n - 1)], n - 1, n) : nothing
    return iszero(anchor) ? Rows("rank loss", "differences n=$n", matrix(B), B.d, B.blocks, C, randn(rng, n - 1)) :
                            Rows("weak anchor", "n=$n weight=$anchor", matrix(B), B.d, B.blocks, nothing, randn(rng, n))
end

function problems(smoke)
    list = Any[rng -> chain_rows(T, rng) for T in (smoke ? (4,) : (4, 32, 256, 1024, 8192))]
    append!(list, [rng -> grid_rows(w, L, pv, rng) for (w, L, pv) in (smoke ? ((2, 4, 100.0),) :
        ((2, 64, 100.0), (4, 64, 100.0), (8, 64, 100.0), (16, 64, 100.0), (32, 64, 100.0), (64, 64, 100.0),
         (128, 128, 100.0), (16, 64, 1.0), (16, 64, 1e4)))])
    append!(list, [rng -> plate_rows(N, rng) for N in (smoke ? (5,) : (10, 100, 1000, 10_000))])
    append!(list, [rng -> difference_rows(n, 0.0, rng) for n in (smoke ? (6,) : (64, 512))])
    push!(list, rng -> grid_rows((smoke ? (3, 3) : (16, 16))..., Inf, rng))
    push!(list, rng -> plate_rows(smoke ? 5 : 100, rng; priors = false))
    append!(list, [rng -> difference_rows(smoke ? 6 : 128, a, rng) for a in (smoke ? (1e-4,) : (1e-4, 1e-8))])
    return list
end

# The builders against the library's own inference on the same graphs.
function checks()
    dense(s) = Matrix(s.R) \ s.d
    # the chain, a tree
    g, ps, st = kalman_chain(5)
    marg = first(infer!(g, tree_schedule(g), ps, st))
    x = dense(chain_rows(5, Xoshiro(1); ys = [fill(0.3t, 2) for t in 1:5]))
    e1 = maximum(norm(belief_mean(marg[Symbol(:x, t)]) - x[2t+1:2t+2]) for t in 0:5)
    # the grid: Gaussian belief propagation has exact means at a fixed point
    g, ps, st, exact, _ = grid_graph(4, 100.0)
    marg = first(infer!(g, spanning_tree_schedule(g), ps, st; maxsweeps = 20_000, tol = 1e-12))
    x = dense(grid_rows(4, 4, 100.0, Xoshiro(1); m = randn(Xoshiro(1), 16)))
    e2 = maximum(abs(belief_mean(marg[Symbol(:x, i, :_, j)])[1] - x[(j-1)*4+i]) for i in 1:4, j in 1:4)
    # the plate, a tree
    X = randn(Xoshiro(4), 3, 6)
    b = GraphBuilder(); ps = Dict{Symbol,Any}(:pu => (;))
    variable!(b, :u, 4); factor!(b, :pu, GaussianPrior(:x, zeros(4), Matrix(1.0I, 4, 4))); connect!(b, :pu, :x, :u)
    for i in 1:6
        z, x, p, l, d = Symbol.((:z, :x, :p, :l, :d), i)
        variable!(b, z, 2); variable!(b, x, 3)
        factor!(b, p, GaussianPrior(:x, zeros(2), Matrix(1.0I, 2, 2))); connect!(b, p, :x, z)
        factor!(b, l, LinearConstraintFactor((x = 3, z = 2, u = 4), 3; noise = PLATE_VAR))
        connect!(b, l, :x, x); connect!(b, l, :z, z); connect!(b, l, :u, :u)
        factor!(b, d, DataFactor(:v, X[:, i])); connect!(b, d, :v, x; direction = Emitting())
        ps[p] = ps[d] = (;); ps[l] = (A = (x = Matrix(1.0I, 3, 3), z = -PLATE_W, u = -PLATE_U), c = zeros(3))
    end
    g = build(b)
    marg = first(infer!(g, tree_schedule(g), (; (f.name => ps[f.name] for f in g.factors)...), (;)))
    x = dense(plate_rows(6, Xoshiro(1); X))
    e3 = max(norm(belief_mean(marg[:u]) - x[13:16]), maximum(norm(belief_mean(marg[Symbol(:z, i)]) - x[2i-1:2i]) for i in 1:6))
    @printf("builders against infer!: chain %.1e, grid %.1e, plate %.1e\n", e1, e2, e3)
    max(e1, e2, e3) < 1e-8 || error("a problem builder does not reproduce the library's graph")
end
