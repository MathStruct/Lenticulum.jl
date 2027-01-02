# The direct methods of `bench/sparse_solves.jl`. A plan is made from the rows' pattern and the blocks by its
# constructor. `refill!(plan, s)` takes new values; then `solution!(x, plan)` is the minimiser and
# `solution!(w, plan, g)` solves `R'R w = g`. `stored(plan)` counts the entries of the factor.

prepare!(P, s) = P          # what a plan adds before its second use

# A fill-reducing order of the blocks: CHOLMOD's (AMD) on the graph of the blocks.
function block_order(R, blocks)
    owner = Vector{Int}(undef, size(R, 2))
    foreach(k -> owner[blocks[k]] .= k, eachindex(blocks))
    I, J, _ = findnz(R)
    B = sparse(I, owner[J], 1.0, size(R, 1), length(blocks))
    G = B' * B
    nonzeros(G) .= 1.0
    return cholesky(Symmetric(G + 2length(blocks) * LinearAlgebra.I)).p
end

# ---- block QR: multifrontal, one front per variable -------------------------------------------

mutable struct BlockQR{T}
    order::Vector{Int}
    cols::Vector{Vector{Int}}       # the columns of each front, its own `npiv` first
    npiv::Vector{Int}
    fronts::Vector{Matrix{T}}       # the offsets are the last column
    children::Vector{Vector{NTuple{2,Int}}}  # (child, first row of its rows in this front)
    maps::Vector{Vector{Int}}       # where a child's remaining columns lie in its parent
    entry::Vector{NTuple{2,Int}}    # (front, linear index) of each stored entry of R
    offset::Vector{NTuple{2,Int}}   # the same for d
    live::Vector{Vector{Int}}       # the row of each pivot column, 0 for a dropped one
    y::Vector{T}
    g::Vector{T}
    rank::Int
end

function BlockQR(s::Rows, ::Type{T} = Float64) where {T}
    R, blocks = s.R, s.blocks
    order, N = block_order(R, blocks), length(blocks)
    place = invperm(order)
    owner = Vector{Int}(undef, size(R, 2))
    foreach(k -> owner[blocks[k]] .= place[k], eachindex(blocks))      # columns by elimination step
    Rt = sparse(R')
    home = [minimum(owner[j] for j in view(rowvals(Rt), nzrange(Rt, i))) for i in axes(R, 1)]
    own = zeros(Int, N)                                                  # rows that start in this front
    local_row = map(k -> (own[k] += 1), home)
    later = [Set{Int}() for _ in 1:N]
    for i in axes(R, 1), j in view(rowvals(Rt), nzrange(Rt, i))
        owner[j] == home[i] || push!(later[home[i]], owner[j])
    end
    cols, npiv, nrows = Vector{Vector{Int}}(undef, N), zeros(Int, N), copy(own)
    children, maps = [NTuple{2,Int}[] for _ in 1:N], [Int[] for _ in 1:N]
    steps = Vector{Vector{Int}}(undef, N)
    for k in 1:N
        steps[k] = sort!(collect(later[k]))
        npiv[k] = length(blocks[order[k]])
        cols[k] = reduce(vcat, (collect(blocks[order[q]]) for q in steps[k]); init = collect(blocks[order[k]]))
        isempty(steps[k]) && continue
        parent = first(steps[k])
        union!(later[parent], view(steps[k], 2:length(steps[k])))
        push!(children[parent], (k, nrows[parent] + 1))
        nrows[parent] += min(nrows[k], length(cols[k]) - npiv[k])
    end
    position = zeros(Int, size(R, 2))
    entry, offset = Vector{NTuple{2,Int}}(undef, nnz(R)), Vector{NTuple{2,Int}}(undef, size(R, 1))
    rows_of = [Int[] for _ in 1:N]
    foreach(i -> push!(rows_of[home[i]], i), axes(R, 1))
    where_nz = SparseMatrixCSC(size(Rt)..., SparseArrays.getcolptr(Rt), rowvals(Rt),
                               round.(Int, nonzeros(sparse(SparseMatrixCSC(size(R)..., SparseArrays.getcolptr(R), rowvals(R), collect(1.0:nnz(R)))'))))
    for k in 1:N
        foreach(((p, c),) -> position[c] = p, enumerate(cols[k]))
        for i in rows_of[k]
            offset[i] = (k, length(cols[k]) * nrows[k] + local_row[i])
            for q in nzrange(where_nz, i)
                entry[nonzeros(where_nz)[q]] = (k, (position[rowvals(where_nz)[q]] - 1) * nrows[k] + local_row[i])
            end
        end
        foreach(((c, _),) -> maps[c] = position[view(cols[c], npiv[c]+1:length(cols[c]))], children[k])
    end
    fronts = [zeros(T, nrows[k], length(cols[k]) + 1) for k in 1:N]
    return BlockQR{T}(order, cols, npiv, fronts, children, maps, entry, offset, [zeros(Int, p) for p in npiv],
                      zeros(T, size(R, 2)), zeros(T, size(R, 2)), 0)
end

# One Householder reflection that clears column j below row r.
function reflect!(F::Matrix{T}, r, j) where {T}
    m = size(F, 1)
    σ = zero(T)
    @inbounds @simd for i in r+1:m
        σ += F[i, j]^2
    end
    iszero(σ) && return nothing
    @inbounds begin
        α = F[r, j]
        β = α > 0 ? -sqrt(α^2 + σ) : sqrt(α^2 + σ)
        v1 = α - β
        τ = -v1 / β                                    # H = I - τ [1; v] [1; v]'
        @simd for i in r+1:m
            F[i, j] /= v1
        end
        F[r, j] = β
        for c in j+1:size(F, 2)
            t = F[r, c]
            @simd for i in r+1:m
                t += F[i, j] * F[i, c]
            end
            iszero(t) && continue
            t *= τ
            F[r, c] -= t
            @simd for i in r+1:m
                F[i, c] -= t * F[i, j]
            end
        end
        @simd for i in r+1:m
            F[i, j] = zero(T)
        end
    end
    return nothing
end

below(F::Matrix{T}, r, j) where {T} = (t = zero(T); @inbounds(for i in r:size(F, 1); t += F[i, j]^2; end); sqrt(t))

function refill!(P::BlockQR{T}, s::Rows) where {T}
    foreach(F -> fill!(F, zero(T)), P.fronts)
    V, d = nonzeros(s.R), s.d
    longest = 0.0
    @inbounds for j in axes(s.R, 2)
        t = 0.0
        for q in nzrange(s.R, j)
            k, p = P.entry[q]
            P.fronts[k][p] = V[q]
            t += V[q]^2
        end
        longest = max(longest, t)
    end
    @inbounds for i in eachindex(d)
        k, p = P.offset[i]
        P.fronts[k][p] = d[i]
    end
    tol = 20 * sum(size(s.R)) * eps(T) * sqrt(longest)      # SPQR's default
    P.rank = 0
    for k in eachindex(P.fronts)
        F, live = P.fronts[k], P.live[k]
        for (c, start) in P.children[k]
            Fc, map = P.fronts[c], P.maps[c]
            top = count(!iszero, P.live[c])
            n = min(size(Fc, 1) - top, length(map))
            @inbounds for (q, j) in enumerate(map)
                for i in 1:min(n, q)
                    F[start+i-1, j] = Fc[top+i, P.npiv[c]+q]
                end
            end
            @inbounds for i in 1:n
                F[start+i-1, end] = Fc[top+i, end]
            end
        end
        r = 1
        for j in 1:P.npiv[k]                               # a tiny pivot is dropped, its row used for the next
            if r > size(F, 1) || below(F, r, j) <= tol
                live[j] = 0
            else
                reflect!(F, r, j)
                live[j] = r
                r += 1
            end
        end
        P.rank += r - 1
        for j in P.npiv[k]+1:size(F, 2)-1
            r <= size(F, 1) || break
            reflect!(F, r, j)
            r += 1
        end
    end
    return P.rank == length(P.y)
end

# T x = y with y[c] the value for pivot column c; dropped coordinates are zero.
function _back!(x, P::BlockQR{T}, y) where {T}
    for k in length(P.fronts):-1:1
        F, cols, live = P.fronts[k], P.cols[k], P.live[k]
        @inbounds for j in P.npiv[k]:-1:1
            r = live[j]
            r == 0 && (x[cols[j]] = zero(T); continue)
            t = y[cols[j]]
            for c in j+1:length(cols)
                t -= F[r, c] * x[cols[c]]
            end
            x[cols[j]] = t / F[r, j]
        end
    end
    return x
end
function solution!(x, P::BlockQR)
    for k in eachindex(P.fronts), j in 1:P.npiv[k]
        r = P.live[k][j]
        P.y[P.cols[k][j]] = r == 0 ? 0 : P.fronts[k][r, end]
    end
    return _back!(x, P, P.y)
end
function solution!(w, P::BlockQR{T}, g) where {T}
    copyto!(P.g, g)
    for k in eachindex(P.fronts)
        F, cols, live = P.fronts[k], P.cols[k], P.live[k]
        @inbounds for j in 1:P.npiv[k]
            r = live[j]
            r == 0 && (P.y[cols[j]] = zero(T); continue)
            t = P.y[cols[j]] = P.g[cols[j]] / F[r, j]
            for c in j+1:length(cols)
                P.g[cols[c]] -= F[r, c] * t
            end
        end
    end
    return _back!(w, P, P.y)
end
stored(P::BlockQR) = sum(k -> (p = P.npiv[k]; p * (p + 1) ÷ 2 + p * (length(P.cols[k]) - p)), eachindex(P.cols))

# ---- SPQR: only the column order can be kept --------------------------------------------------

mutable struct SPQR
    p::Vector{Int}
    from::Vector{Int}                       # entry of R behind each entry of the permuted matrix
    A::SparseMatrixCSC{Float64,Int}
    F::Any
    T::UpperTriangular{Float64,SparseMatrixCSC{Float64,Int}}
    live::Vector{Int}                       # the column of x behind each column of T
    permuted::Bool                          # is F a factorisation of A, or still of R?
    d::Vector{Float64}
end
SPQR(s::Rows) = SPQR(Int[], Int[], s.R, qr(s.R), UpperTriangular(spzeros(0, 0)), Int[], false, s.d)
function prepare!(P::SPQR, s::Rows)
    P.p = P.F.pcol
    index = SparseMatrixCSC(size(s.R)..., SparseArrays.getcolptr(s.R), rowvals(s.R), collect(1.0:nnz(s.R)))[:, P.p]
    P.from, P.A, P.permuted = round.(Int, nonzeros(index)), s.R[:, P.p], true
    return P
end
function refill!(P::SPQR, s::Rows)
    if P.permuted
        nonzeros(P.A) .= view(nonzeros(s.R), P.from)
        P.F = qr(P.A; ordering = SparseArrays.SPQR.ORDERING_FIXED)
    end
    # Under rank loss and a given order SPQR leaves the dropped columns in place ("squeezed" R), where
    # `F \ d` of SparseArrays throws. A column is live if it reaches one row further than those before it.
    R, r = P.F.R, 0
    live = Int[]
    for j in axes(R, 2)
        range = nzrange(R, j)
        isempty(range) || rowvals(R)[last(range)] <= r || (r += 1; push!(live, j))
    end
    P.T = UpperTriangular(R[1:r, live])
    q = isempty(P.F.pcol) ? axes(R, 2) : P.F.pcol          # empty for the order as given
    P.live = P.permuted ? P.p[q[live]] : q[live]
    P.d = s.d
    return r == size(s.R, 2)
end
solution!(x, P::SPQR) = (fill!(x, 0); x[P.live] = P.T \ (P.F.Q' * P.d[P.F.prow])[1:length(P.live)]; x)
solution!(w, P::SPQR, g) = (fill!(w, 0); w[P.live] = P.T \ (P.T' \ g[P.live]); w)
stored(P::SPQR) = nnz(P.F.R)

# ---- the precision, reassembled in place ------------------------------------------------------

struct Precision
    J::SparseMatrixCSC{Float64,Int}         # the upper triangle
    pairs::Vector{NTuple{3,Int}}            # J[k] += V[a] * V[b]
end
function Precision(s::Rows)
    R = s.R
    J = triu(R' * R)
    Rt = sparse(SparseMatrixCSC(size(R)..., SparseArrays.getcolptr(R), rowvals(R), collect(1.0:nnz(R)))')
    pairs = NTuple{3,Int}[]
    sizehint!(pairs, sum(i -> (n = length(nzrange(Rt, i)); n * (n + 1) ÷ 2), axes(Rt, 2)))
    for i in axes(Rt, 2)
        range = nzrange(Rt, i)
        for (u, a) in enumerate(range), b in view(range, u:length(range))
            r, c = rowvals(Rt)[a], rowvals(Rt)[b]
            k = first(nzrange(J, c)) + searchsortedfirst(view(rowvals(J), nzrange(J, c)), r) - 1
            push!(pairs, (k, round(Int, nonzeros(Rt)[a]), round(Int, nonzeros(Rt)[b])))
        end
    end
    return Precision(J, pairs)
end
function assemble!(P::Precision, s::Rows)
    J, V = nonzeros(P.J), nonzeros(s.R)
    fill!(J, 0.0)
    @inbounds for (k, a, b) in P.pairs
        J[k] += V[a] * V[b]
    end
    return P.J
end

# ---- CHOLMOD ----------------------------------------------------------------------------------

mutable struct SparseCholesky
    Q::Union{Nothing,Precision}             # nothing until the plan is used again
    F::SparseArrays.CHOLMOD.Factor{Float64,Int}
    b::Vector{Float64}
end
function SparseCholesky(s::Rows)
    return SparseCholesky(nothing, cholesky(Symmetric(s.R' * s.R); check = false), zeros(size(s.R, 2)))
end
prepare!(P::SparseCholesky, s) = (P.Q = Precision(s); P)
function refill!(P::SparseCholesky, s::Rows)
    P.Q === nothing || cholesky!(P.F, Symmetric(assemble!(P.Q, s)); check = false)
    mul!(P.b, s.R', s.d)
    return issuccess(P.F)
end
solution!(x, P::SparseCholesky) = solution!(x, P, P.b)
solution!(w, P::SparseCholesky, g) = issuccess(P.F) ? copyto!(w, P.F \ g) : fill!(w, NaN)
stored(P::SparseCholesky) = issuccess(P.F) ? nnz(sparse(P.F.L)) : -1

# ---- dense, the library's -----------------------------------------------------------------------

mutable struct DenseCholesky
    Q::Precision
    J::Matrix{Float64}
    cache::Any
    b::Vector{Float64}
end
function _dense!(M, J)
    fill!(M, 0.0)
    for j in axes(J, 2), q in nzrange(J, j)
        i = rowvals(J)[q]
        M[i, j] = M[j, i] = nonzeros(J)[q]
    end
    return M
end
function DenseCholesky(s::Rows)
    Q, n = Precision(s), size(s.R, 2)
    J = _dense!(zeros(n, n), assemble!(Q, s))
    return DenseCholesky(Q, J, init(LinearSystem(J, zeros(n)), DenseSolve(spd = true)), zeros(n))
end
function refill!(P::DenseCholesky, s::Rows)
    _dense!(P.J, assemble!(P.Q, s))
    ImplicitSolvers.reinit!(P.cache; A = P.J)
    mul!(P.b, s.R', s.d)
    return issuccess(P.cache.work.factor)
end
solution!(x, P::DenseCholesky) = solution!(x, P, P.b)
solution!(w, P::DenseCholesky, g) = (ImplicitSolvers.reinit!(P.cache; b = g); copyto!(w, first(ImplicitSolvers.solve!(P.cache))))
stored(P::DenseCholesky) = (n = length(P.b); n * (n + 1) ÷ 2)

# ---- Schur elimination of an independent set of blocks -----------------------------------------

struct Star                                  # one eliminated block and its neighbours
    cols::Vector{Int}                        # its own columns
    kept::Vector{Int}                        # the neighbours' columns, numbered in the reduced system
    M::Matrix{Float64}                       # [U  W] with J_ee = U'U and W = U' \ J_es
    from::Vector{NTuple{2,Int}}              # (entry of J, place in M)
    into::Vector{Int}                        # places of the upper triangle of W'W in S
end
mutable struct Schur
    Q::Precision
    stars::Vector{Star}
    keep::Vector{Int}
    S::SparseMatrixCSC{Float64,Int}
    dense::Matrix{Float64}                   # 0 × 0 when the reduced system is sparse
    from::Vector{NTuple{2,Int}}              # (entry of J, entry of S)
    F::Any
    b::Vector{Float64}
    r::Vector{Float64}
    h::Vector{Float64}
end
const DENSE_REDUCED = 128

function Schur(s::Rows)
    Q, n = Precision(s), size(s.R, 2)
    J, N = Q.J, length(s.blocks)
    owner = Vector{Int}(undef, n)
    foreach(k -> owner[s.blocks[k]] .= k, 1:N)
    near = [Set{Int}() for _ in 1:N]
    for j in 1:n, q in nzrange(J, j)
        a, b = owner[rowvals(J)[q]], owner[j]
        a == b || (push!(near[a], b); push!(near[b], a))
    end
    gone, blocked = falses(N), falses(N)
    for k in sortperm(length.(near))         # greedy: few neighbours first
        blocked[k] && continue
        gone[k] = true
        foreach(b -> blocked[b] = true, near[k])
    end
    keep = reduce(vcat, (collect(s.blocks[k]) for k in 1:N if !gone[k]); init = Int[])
    number = zeros(Int, n)
    number[keep] = 1:length(keep)
    linear(j, i) = first(nzrange(J, j)) + searchsortedfirst(view(rowvals(J), nzrange(J, j)), i) - 1
    has(j, i) = (k = linear(j, i); k <= last(nzrange(J, j)) && rowvals(J)[k] == i ? k : 0)
    I0, J0 = Int[], Int[]
    entries = NTuple{3,Int}[]
    for c in keep, q in nzrange(J, c)
        r = number[rowvals(J)[q]]
        r == 0 && continue
        push!(I0, r); push!(J0, number[c]); push!(entries, (q, r, number[c]))
    end
    parts = map(findall(gone)) do e
        cols = collect(s.blocks[e])
        nbr = reduce(vcat, (collect(s.blocks[b]) for b in sort!(collect(near[e]))); init = Int[])
        from = NTuple{2,Int}[]
        for (v, c) in enumerate([cols; nbr]), (u, r) in enumerate(cols)
            q = c >= r ? has(c, r) : has(r, c)
            q == 0 || (v <= length(cols) && u > v) || push!(from, (q, (v - 1) * length(cols) + u))
        end
        (cols, number[nbr], from)
    end
    for (_, kept, _) in parts, b in eachindex(kept), a in 1:b
        push!(I0, kept[a]); push!(J0, kept[b])
    end
    S = sparse(I0, J0, 1.0, length(keep), length(keep))
    small = length(keep) <= DENSE_REDUCED
    D = small ? zeros(length(keep), length(keep)) : zeros(0, 0)
    place(a, b) = small ? (b - 1) * length(keep) + a :
        first(nzrange(S, b)) + searchsortedfirst(view(rowvals(S), nzrange(S, b)), a) - 1
    stars = [Star(cols, kept, zeros(length(cols), length(cols) + length(kept)), from,
                  [place(kept[a], kept[b]) for b in eachindex(kept) for a in 1:b]) for (cols, kept, from) in parts]
    return Schur(Q, stars, keep, S, D, [(q, place(a, b)) for (q, a, b) in entries], nothing,
                 zeros(n), zeros(n), zeros(length(keep)))
end

function refill!(P::Schur, s::Rows)
    J = nonzeros(assemble!(P.Q, s))
    S = isempty(P.dense) ? nonzeros(P.S) : vec(P.dense)
    fill!(S, 0.0)
    @inbounds for (q, p) in P.from
        S[p] = J[q]
    end
    mul!(P.b, s.R', s.d)
    ok = true
    for star in P.stars
        M, b = star.M, length(star.cols)
        fill!(M, 0.0)
        @inbounds for (q, p) in star.from
            M[p] = J[q]
        end
        @inbounds for j in axes(M, 2)                      # U'U = J_ee and U'W = J_es, column by column
            for i in 1:min(j, b)
                t = M[i, j]
                for k in 1:i-1
                    t -= M[k, i] * M[k, j]
                end
                if i == j
                    ok &= t > 0
                    M[i, i] = t > 0 ? sqrt(t) : NaN
                else
                    M[i, j] = t / M[i, i]
                end
            end
        end
        q = 0
        @inbounds for v in 1:length(star.kept), u in 1:v
            t = 0.0
            for i in 1:b
                t += M[i, b+u] * M[i, b+v]
            end
            S[star.into[q+=1]] -= t
        end
    end
    ok || return false
    if !isempty(P.dense)
        P.F = cholesky!(Symmetric(P.dense); check = false)
    elseif P.F === nothing
        P.F = cholesky(Symmetric(P.S); check = false)
    else
        cholesky!(P.F, Symmetric(P.S); check = false)
    end
    return issuccess(P.F)
end
solution!(x, P::Schur) = solution!(x, P, P.b)
function solution!(w, P::Schur, g)
    (P.F === nothing || !issuccess(P.F)) && return fill!(w, NaN)
    r = copyto!(P.r, g)
    P.h .= view(g, P.keep)
    @inbounds for star in P.stars
        M, b = star.M, length(star.cols)
        for i in 1:b                                         # r_e = U' \ g_e
            t = r[star.cols[i]]
            for k in 1:i-1
                t -= M[k, i] * r[star.cols[k]]
            end
            r[star.cols[i]] = t / M[i, i]
        end
        for (v, c) in enumerate(star.kept), i in 1:b
            P.h[c] -= M[i, b+v] * r[star.cols[i]]
        end
    end
    isempty(P.dense) ? copyto!(P.h, P.F \ P.h) : ldiv!(P.F, P.h)
    w[P.keep] .= P.h
    @inbounds for star in P.stars
        M, b = star.M, length(star.cols)
        for i in b:-1:1
            t = r[star.cols[i]]
            for (v, c) in enumerate(star.kept)
                t -= M[i, b+v] * P.h[c]
            end
            for k in i+1:b
                t -= M[i, k] * w[star.cols[k]]
            end
            w[star.cols[i]] = t / M[i, i]
        end
    end
    return w
end
function stored(P::Schur)
    (P.F === nothing || !issuccess(P.F)) && return -1
    own = sum(t -> (b = length(t.cols); b * (b + 1) ÷ 2 + b * length(t.kept)), P.stars; init = 0)
    return own + (isempty(P.dense) ? nnz(sparse(P.F.L)) : (n = length(P.keep); n * (n + 1) ÷ 2))
end
