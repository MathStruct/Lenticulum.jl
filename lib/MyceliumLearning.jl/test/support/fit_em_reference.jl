# The `fit_em` loop as it was before Q11c (commit e3603fc06, lib/MyceliumLearning.jl/src/em.jl
# lines 301–346), frozen as the reference for the EM cache's equivalence tests (Codex's review of
# Q11c, finding 8: comparing the cache with `fit_em` compares it with itself). Only the function name
# and the qualified internals changed. Do not edit it to follow the cache.
module FitEMReference

using LinearAlgebra
using MyceliumLearning: MyceliumLearning, em_step
using MyceliumLearning.Mycelium: MessageStore, FactorGraph, sweep!
const LenticulumCore = MyceliumLearning.LenticulumCore
const _push_energy! = MyceliumLearning._push_energy!
# `_dense` as it was (Q37 removed it from MyceliumLearning with the flat vector), so the loop stays as frozen
_dense(x::NamedTuple) = map(_dense, x)
_dense(x::Tuple) = map(_dense, x)
_dense(x::AbstractArray) = copy(x)
_dense(x) = x
const _try_estep = MyceliumLearning._try_estep

function fit_em_reference(g::FactorGraph, ps, st; schedule, sweeps::Int = 2, iters::Int = 100, tol::Real = 1e-8,
                store = nothing, accelerate::Bool = false, mstep = em_step)
    s = store === nothing ? MessageStore(g) : store
    estep(θ) = (for _ in 1:sweeps; sweep!(s, g, schedule, θ, st); end; first(LenticulumCore.scalar_free_energy(s, g, θ, st)))
    # extrapolate only the subtrees of learnable nodes: flattening the whole tree (one entry per
    # data node, say) compiles code the size of the graph for every new tree type
    # (`haskey` on the distinct keys, not per node: on a plate's tree that is O(nodes × keys), I20)
    lkeys = Tuple(filter(k -> haskey(ps, k), unique(fn.params for fn in g.factors if LenticulumCore.islearnable(fn.factor) && fn.freeze !== :all)))
    learned(p) = NamedTuple{lkeys}(map(k -> getfield(p, k), lkeys))
    flat(p) = LenticulumCore._flatten_active(learned(p))
    Fs = Union{}[]
    converged = false
    for _ in 1:iters
        F = estep(ps)
        Fs = _push_energy!(Fs, F)
        # |ΔF| < tol: with approximate beliefs F can rise, and a rise is not convergence (review of
        # 2026-11-05, Mistral)
        length(Fs) >= 2 && abs(Fs[end - 1] - F) < tol && (converged = true; break)
        if !accelerate
            ps = mstep(s, g, ps, st)
            continue
        end
        θ0 = flat(ps)
        p1 = mstep(s, g, ps, st); estep(p1)
        p2 = mstep(s, g, p1, st)
        r = flat(p1) .- θ0
        v = flat(p2) .- 2 .* flat(p1) .+ θ0
        nv = LinearAlgebra.norm(v)
        if nv == 0
            ps = p2
            continue
        end
        α = min(-LinearAlgebra.norm(r) / nv, -one(nv))
        # plain arrays, not views of the flat vector: a new parameter type recompiles inference
        pext = merge(ps, _dense(LenticulumCore._unflatten(θ0 .- 2α .* r .+ α^2 .* v, learned(ps))))
        Fext = _try_estep(estep, pext)
        if isfinite(Fext)
            pnew = mstep(s, g, pext, st)
            Fnew = _try_estep(estep, pnew)
            Fnew <= F && (ps = pnew; continue)
        end
        ps = p2                                   # the extrapolation went uphill: plain EM
    end
    converged || (Fs = _push_energy!(Fs, estep(ps)))             # the returned store and `Fs[end]` belong to `ps`
    return ps, Fs, s
end

end # module
