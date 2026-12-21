module LenticulumCoreGPUArraysCoreChainRulesExt
using LenticulumCore: LenticulumCore as LC
using GPUArraysCore: AbstractGPUArray
using ChainRulesCore: ChainRulesCore, AbstractZero, NoTangent, ProjectTo, Tangent, ZeroTangent, unthunk
using LinearAlgebra: Diagonal, diag

function ChainRulesCore.rrule(::typeof(LC._on_device), prototype::AbstractGPUArray, x::AbstractArray)
    y = LC._on_device(prototype, x)
    project = LC._device_leaf(x) === nothing ? ProjectTo(x) : nothing
    function back(dy)
        Δ = unthunk(dy)
        Δ isa AbstractZero && return NoTangent(), NoTangent(), Δ
        leaf = LC._device_leaf(x)
        dx = if leaf !== nothing
            LC._on_device(leaf, Δ)
        else
            project(LC._host_values(Δ))
        end
        return NoTangent(), NoTangent(), dx
    end
    return y, back
end

function ChainRulesCore.rrule(::typeof(LC._on_device), prototype::AbstractGPUArray, x::Diagonal)
    y = LC._on_device(prototype, x)
    _, back = ChainRulesCore.rrule(LC._on_device, prototype, x.diag)
    function diagonal_back(dy)
        Δ = unthunk(dy)
        Δ isa AbstractZero && return NoTangent(), NoTangent(), Δ
        _, _, dx = back(Δ isa Tangent ? unthunk(Δ.diag) : LC._device_diag(Δ))
        return NoTangent(), NoTangent(), Tangent{typeof(x)}(; diag = dx)
    end
    return y, diagonal_back
end

function ChainRulesCore.rrule(::typeof(LC._matrix), x::Diagonal{T,<:AbstractGPUArray}) where {T}
    y = LC._matrix(x)
    function matrix_diag_back(dy)
        Δ = unthunk(dy)
        Δ isa AbstractZero && return NoTangent(), Δ
        return NoTangent(), Tangent{typeof(x)}(; diag = LC._device_diag(Δ))
    end
    return y, matrix_diag_back
end

# Device diagonal moments must return a structural diagonal cotangent, consistent
# with the elementwise mean/logdet paths and direct diagonal field reads.
function ChainRulesCore.rrule(::typeof(LC.belief_cov),
        b::LC.GaussianBelief{<:AbstractGPUArray,<:Diagonal{T,<:AbstractGPUArray}}) where {T}
    C = LC.belief_cov(b)
    function back(dC)
        dC = unthunk(dC)
        dC isa AbstractZero && return NoTangent(), ZeroTangent()
        d = dC isa Tangent ? unthunk(dC.diag) : diag(dC)
        return NoTangent(), Tangent{typeof(b)}(;η=ZeroTangent(),
            Λ=Tangent{typeof(b.Λ)}(;diag=.-d ./ abs2.(b.Λ.diag)))
    end
    return C, back
end
end
