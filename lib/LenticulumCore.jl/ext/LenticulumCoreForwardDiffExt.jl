module LenticulumCoreForwardDiffExt
using LenticulumCore: LenticulumCore, AbstractBelief, CategoricalBelief, DiracBelief, ExtendedGaussian,
    GaussianBelief, GradedEnergy, MixtureBelief, SampleBelief, stop_gradient
using ForwardDiff: ForwardDiff
using LinearAlgebra: Diagonal

LenticulumCore.stop_gradient(x::ForwardDiff.Dual) = stop_gradient(ForwardDiff.value(x))
LenticulumCore.stop_gradient(x::Complex{<:ForwardDiff.Dual}) =
    complex(stop_gradient(real(x)), stop_gradient(imag(x)))
function LenticulumCore.stop_gradient(x::AbstractArray{T}) where {T}
    T <: Union{ForwardDiff.Dual,Complex{<:ForwardDiff.Dual}} && return stop_gradient.(x)
    if !isconcretetype(T) || T <: Union{AbstractArray,Tuple,NamedTuple,AbstractBelief,GradedEnergy}
        return map(stop_gradient, x)
    end
    return x
end
LenticulumCore.stop_gradient(x::Diagonal) = Diagonal(stop_gradient(x.diag))
LenticulumCore.stop_gradient(x::NamedTuple) = map(stop_gradient, x)
LenticulumCore.stop_gradient(x::Tuple) = map(stop_gradient, x)
LenticulumCore.stop_gradient(b::DiracBelief) = DiracBelief(stop_gradient(b.value))
LenticulumCore.stop_gradient(b::GaussianBelief) = GaussianBelief(stop_gradient(b.η), stop_gradient(b.Λ), b.improper)
LenticulumCore.stop_gradient(b::CategoricalBelief) =
    CategoricalBelief(Val(:log), stop_gradient(b.logp), b.labels)
LenticulumCore.stop_gradient(b::ExtendedGaussian) =
    ExtendedGaussian(Val(:normalised), stop_gradient(b.μ), stop_gradient(b.Σ), stop_gradient(b.D))
LenticulumCore.stop_gradient(b::MixtureBelief) =
    MixtureBelief(Val(:log), stop_gradient(b.components), stop_gradient(b.logw))
LenticulumCore.stop_gradient(b::SampleBelief) =
    SampleBelief(stop_gradient(b.samples), stop_gradient(b.weights))
LenticulumCore.stop_gradient(e::GradedEnergy) = GradedEnergy(stop_gradient(e.parts))

# Whether every partial of `a` is that of `b` up to rounding: each parameter, coordinate and order by itself, so that a large one does not cover another.
# The tolerance is relative to the two partials alone. A partial that is zero on one side and rounding on the other is refused: how large the terms were
# that cancelled is not known here, and a refusal is an error, while a floor would let a real difference below it pass without a word.
const _DualValue = Union{ForwardDiff.Dual,AbstractArray{<:ForwardDiff.Dual}}
_same_partials(a, b) = true
_same_partials(a::D, b::D) where {D<:ForwardDiff.Dual} = _same_partials(ForwardDiff.value(a), ForwardDiff.value(b)) &&
    all(k -> _same_partial(ForwardDiff.partials(a, k), ForwardDiff.partials(b, k)), 1:ForwardDiff.npartials(D))
function _same_partial(p, q)
    x, y = stop_gradient(p), stop_gradient(q)
    return (x == y || abs(x - y) <= sqrt(eps(float(typeof(x)))) * max(abs(x), abs(y))) && _same_partials(p, q)
end
_same_dual_tangents(a, b) = all(xy -> _same_partials(promote(xy...)...), zip(LenticulumCore._host_values(a), LenticulumCore._host_values(b)))
LenticulumCore._same_tangents(a::_DualValue, b::_DualValue) = _same_dual_tangents(a, b)
LenticulumCore._same_tangents(a::_DualValue, b) = _same_dual_tangents(a, b)
LenticulumCore._same_tangents(a, b::_DualValue) = _same_dual_tangents(a, b)

LenticulumCore._has_nested_duals(::Type{<:ForwardDiff.Dual{Tag,<:ForwardDiff.Dual}}) where {Tag} = true

_replace(x::ForwardDiff.Dual{T}, y) where {T} = ForwardDiff.Dual{T}(y, ForwardDiff.partials(x))
_replace(x::Number, y) = y
# Broadcast the replacement so a scalar input with an array output works too (LC-L1).
function LenticulumCore.straight_through(f, s, x::ForwardDiff.Dual)
    return _replace.(s(x), f(ForwardDiff.value(x)))
end
function LenticulumCore.straight_through(f, s, x::AbstractArray{<:ForwardDiff.Dual})
    return _replace.(s(x), f(ForwardDiff.value.(x)))
end

# A tangent that changes a rank to first order (X = LᵀΔR ≠ 0, L and R the null spaces at the value)
# has no derivative in the extended Gaussian's decompositions (`extended_gaussian.jl`, P4). The
# tolerance is relative to the tangent's own size and the element type's precision: a large primal
# spectrum must not widen it, or a genuine rank change at a large scale would pass (LC-M1).
function LenticulumCore._check_constant_rank(X::AbstractArray{ForwardDiff.Dual{Tg,V,P}}, Δ, scale, what) where {Tg,V,P}
    isempty(X) && return nothing
    for k in 1:P
        Xk = map(x -> ForwardDiff.partials(x, k), X)
        Dk = map(x -> ForwardDiff.partials(x, k), Δ)
        tol = sqrt(eps(float(V))) * maximum(abs, Dk; init = zero(V))
        maximum(abs, Xk; init = zero(V)) <= tol || throw(ArgumentError(
            "$what: a derivative that changes its rank at first order has no derivative there \
             (the value jumps; extended_gaussian.md, \"Derivatives\")"))
    end
    return nothing
end
end
