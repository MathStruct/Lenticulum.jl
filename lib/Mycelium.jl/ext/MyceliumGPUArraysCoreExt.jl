module MyceliumGPUArraysCoreExt
using Mycelium: Mycelium as M
using LenticulumCore: stop_gradient, GaussianBelief, DiracBelief, isproper, belief_mean
using LinearAlgebra: Diagonal
using LenticulumCore: dimension
using GPUArraysCore: AbstractGPUArray
# Upload host integer metadata so the indexing pullback uses the device
# gather/scatter rule instead of iterating an index vector on the host.
function M._index_metadata(θ::AbstractGPUArray, indices)
    ii = similar(θ, Int, length(indices))
    copyto!(ii, indices)
    return ii
end
M._gather_active(θ::AbstractGPUArray, indices) = θ[M._index_metadata(θ, indices)]
function M._mask_gradient(θ::AbstractGPUArray, indices)
    mask = collect(M._active_mask(length(θ), indices))
    return ifelse.(M._index_metadata(θ, mask) .!= 0, θ, zero(eltype(θ)))
end
function M._pin_coordinates(θ::AbstractGPUArray, indices)
    mask = collect(M._active_mask(length(θ), indices))
    return ifelse.(M._index_metadata(θ, mask) .!= 0, θ, stop_gradient(θ))
end
# Device parameters retain their precision even with the default Float64 rule.
M.rule_put(r::M.GradientDescent, state, p::AbstractGPUArray, g) =
    (state, p .- convert(eltype(p), r.η) .* g)
M.rule_get(r::M.Nesterov, state, p::AbstractGPUArray) =
    p .+ convert(eltype(p), r.γ) .* state
for Rule in (:Momentum, :Nesterov)
    @eval function M.rule_put(r::M.$Rule, state, p::AbstractGPUArray, g)
        s = convert(eltype(p), r.γ) .* state .- convert(eltype(p), r.η) .* g
        return s, p .+ s
    end
end
function M.belief_distance(a::GaussianBelief{<:AbstractGPUArray,<:Diagonal{T,<:AbstractGPUArray}},
        b::GaussianBelief{<:AbstractGPUArray,<:Diagonal{S,<:AbstractGPUArray}}) where {T,S}
    dimension(a)==dimension(b) || return Inf
    # Convergence diagnostics are metadata, not differentiated objectives.
    dη = stop_gradient(a.η .- b.η)
    dλ = stop_gradient(a.Λ.diag .- b.Λ.diag)
    return max(maximum(abs,dη;init=zero(eltype(dη))),
               maximum(abs,dλ;init=zero(eltype(dλ))))
end

function M.belief_logdensity(b::GaussianBelief{<:AbstractGPUArray,<:Diagonal{T,<:AbstractGPUArray}}, x::AbstractVector) where {T}
    isproper(b) || throw(ArgumentError("belief_logdensity requires a proper Gaussian message"))
    d = x .- belief_mean(b)
    return -T(dimension(b))*log(T(2)*T(π))/2 + sum(log,b.Λ.diag)/2 -
           sum(b.Λ.diag .* abs2.(d))/2
end

function M._damp(a::DiracBelief{<:AbstractGPUArray}, b::DiracBelief{<:AbstractGPUArray}, α::Real)
    w = M._damp_coefficient(a, b, α)
    return DiracBelief(w .* a.value .+ (one(w) - w) .* b.value)
end
function M._damp(a::GaussianBelief{<:AbstractGPUArray,<:Diagonal{T,<:AbstractGPUArray}},
        b::GaussianBelief{<:AbstractGPUArray,<:Diagonal{S,<:AbstractGPUArray}}, α::Real) where {T,S}
    w = convert(promote_type(T, S, eltype(a.η), eltype(b.η)), α)
    η = w .* a.η .+ (one(w) - w) .* b.η
    d = w .* a.Λ.diag .+ (one(w) - w) .* b.Λ.diag
    # the same combined-support properness rule as on the CPU (GH-18); `_numerical_rank` of a
    # Diagonal reads its entries with reductions only, so it stays device-safe
    return GaussianBelief(η, Diagonal(d), M._damped_improper(a, b, Diagonal(d)))
end
function M.variable_entropy(b::GaussianBelief{<:AbstractGPUArray,<:Diagonal{T,<:AbstractGPUArray}}) where {T}
    isproper(b) || throw(ArgumentError("variable_entropy requires a proper Gaussian message"))
    return T(dimension(b))*(one(T)+log(T(2)*T(π)))/2 - sum(log,b.Λ.diag)/2
end
end
