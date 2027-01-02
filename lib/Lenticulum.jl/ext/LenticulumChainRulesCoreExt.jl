module LenticulumChainRulesCoreExt
using Lenticulum: Lenticulum as LT
using LenticulumCore: LenticulumCore as LC
using ChainRulesCore: ChainRulesCore, AbstractZero, NoTangent, ProjectTo, ZeroTangent, unthunk
using LinearAlgebra: LinearAlgebra, Diagonal, Symmetric, eigen

# A mean-field node's product belief is built from the marginals, which the graph gradient holds
# fixed; only the parameters move.
ChainRulesCore.@non_differentiable LT._product_belief(names, dims, marginals)
ChainRulesCore.@non_differentiable LT._switch_product_belief(f, marginals)
# rank tests: structure, not values
ChainRulesCore.@non_differentiable LT._rank_deficient(A)
ChainRulesCore.@non_differentiable LT._rank_deficient_svd(A)
# the fixed output coefficient is a constant, not a parameter; only its number type follows the parameters (P34)
ChainRulesCore.@non_differentiable LT._fixed_at(C, f, ps)
# the SVD of the flat path is of values; `_range_complement` carries the derivative (P4)
ChainRulesCore.@non_differentiable LT._range_svd(B)
ChainRulesCore.@non_differentiable LT._partly_flat(b)
ChainRulesCore.@non_differentiable LT._unit_block(G, canon)
# true inside a reverse pass (Zygote): the batched plate path of HardConstraintFactor (P6) takes
# its decompositions on values only and steps aside for the per-replica path, which carries them
ChainRulesCore.rrule(::typeof(LT._within_gradient)) = true, _ -> (NoTangent(),)

# A stored covariance in the call's working type (Q4): the further arguments only choose the type, so
# they get no tangent, and the covariance's is the cotangent projected back. Without this rule Zygote
# traced the type selection on every message and free energy: +16 % on MyceliumLearning's
# `kalman/zygote_gradient` benchmark (LP-091).
function ChainRulesCore.rrule(::typeof(LT._covariance_at), Q, inputs...)
    project = ProjectTo(Q)
    covariance_at_pullback(dy) = (NoTangent(), project(unthunk(dy)), map(_ -> ZeroTangent(), inputs)...)
    return LT._covariance_at(Q, inputs...), covariance_at_pullback
end

function ChainRulesCore.rrule(::typeof(LT._device_precision_cholesky), device, log_diagonal, lower)
    L = LT._device_precision_cholesky(device, log_diagonal, lower)
    function pullback(dy)
        D = unthunk(dy)
        D isa AbstractZero && return (NoTangent(), NoTangent(), D, D)
        D = LC._on_device(device, D)
        diagonal = LC._device_diag(L) .* LC._device_diag(D)
        packed = vec(LC._matrix(D))[LT._strict_lower_indices(size(L, 1))]
        ld_device, lower_device = LC._device_leaf(log_diagonal), LC._device_leaf(lower)
        d_diagonal = ld_device === nothing ? LC._host_values(diagonal) : LC._on_device(ld_device, diagonal)
        d_lower = lower_device === nothing ? LC._host_values(packed) : LC._on_device(lower_device, packed)
        return NoTangent(), NoTangent(), d_diagonal, d_lower
    end
    return L, pullback
end

function ChainRulesCore.rrule(::typeof(LT._clip_precision), P, cap)
    device = LC._device_leaf(P)
    E = eigen(Symmetric(LC._host_values(P)))
    if maximum(E.values) < cap
        return P, dy -> begin
            D = unthunk(dy)
            D isa AbstractZero && return (NoTangent(), D, NoTangent())
            dP = device === nothing ? LC._host_values(D) : LC._on_device(device, D)
            return NoTangent(), dP, NoTangent()
        end
    end
    U = E.vectors
    result = LC._on_device(device, U * Diagonal(min.(E.values, cap)) * U')
    K = LT._clip_frechet(E.values, cap)
    function pullback(dy)
        D = unthunk(dy)
        D isa AbstractZero && return (NoTangent(), D, NoTangent())
        D = LC._host_values(D)
        # The primal reads the upper triangle through Symmetric(P).
        G = U * (K .* (U' * ((D + D') / 2) * U)) * U'
        dP = [i == j ? G[i, j] : i < j ? 2G[i, j] : zero(eltype(G))
              for i in axes(P, 1), j in axes(P, 2)]
        return NoTangent(), LC._on_device(device, dP), NoTangent()
    end
    return result, pullback
end
end
