# Beliefs ↔ the distributions of BayesBase / ExponentialFamily / Distributions, the types
# RxInfer.jl passes as messages. See `interop.md` in LenticulumCore's src/.
module LenticulumCoreExponentialFamilyExt

using LenticulumCore: LenticulumCore, GaussianBelief, DiracBelief, CategoricalBelief, MixtureBelief,
    SampleBelief, TrivialBelief, probabilities, mixture_weights, bernoulli
using ExponentialFamily: ExponentialFamily, MvNormalWeightedMeanPrecision, NormalWeightedMeanPrecision,
    UnivariateNormalDistributionsFamily, MultivariateNormalDistributionsFamily
using BayesBase: BayesBase, PointMass, SampleList, weightedmean_precision
using Distributions: Distributions, Normal, MvNormal, Categorical, Bernoulli, MixtureModel

# --- to distributions --------------------------------------------------------------------

function LenticulumCore.as_distribution(b::GaussianBelief; univariate::Bool = false)
    η, Λ = LenticulumCore._host_values(b.η), LenticulumCore._host_values(LenticulumCore._matrix(b.Λ))       # LP-125, R6
    if univariate
        length(b.η) == 1 || throw(ArgumentError("univariate = true needs a one-dimensional belief"))
        return NormalWeightedMeanPrecision(only(η), only(Λ))
    end
    return MvNormalWeightedMeanPrecision(collect(η), Matrix(Λ))
end
LenticulumCore.as_distribution(b::DiracBelief; kw...) = PointMass(b.value)
LenticulumCore.as_distribution(b::CategoricalBelief; kw...) = Categorical(probabilities(b))
LenticulumCore.as_distribution(b::MixtureBelief; kw...) =
    MixtureModel([LenticulumCore.as_distribution(c; kw...) for c in b.components], mixture_weights(b))
function LenticulumCore.as_distribution(b::SampleBelief; kw...)
    xs = b.samples isa AbstractMatrix ? [collect(c) for c in eachcol(b.samples)] : collect(b.samples)
    w = b.weights === nothing ? fill(1 / length(xs), length(xs)) : collect(float.(b.weights))
    maximum(w) > 0 || throw(ArgumentError("all sample weights are zero"))
    w ./= maximum(w)
    w ./= sum(w)
    return SampleList(xs, w)
end
LenticulumCore.as_distribution(::TrivialBelief; kw...) = throw(ArgumentError(
    "a TrivialBelief has no distribution counterpart; leave the message out instead"))

# --- from distributions ------------------------------------------------------------------

const _Univariate = Union{Normal,UnivariateNormalDistributionsFamily}
const _Multivariate = Union{MvNormal,MultivariateNormalDistributionsFamily}

function LenticulumCore.as_belief(d::_Univariate)
    ξ, w = weightedmean_precision(d)
    return GaussianBelief([float(ξ)], fill(float(w), 1, 1))
end
function LenticulumCore.as_belief(d::_Multivariate)
    ξ, W = weightedmean_precision(d)
    return GaussianBelief(collect(float.(ξ)), Matrix(float.(W)))
end
LenticulumCore.as_belief(d::PointMass) = DiracBelief(BayesBase.getpointmass(d))
LenticulumCore.as_belief(d::Categorical) = CategoricalBelief(Distributions.probs(d))
LenticulumCore.as_belief(d::Bernoulli) = bernoulli(Distributions.succprob(d))
LenticulumCore.as_belief(d::MixtureModel) =
    MixtureBelief([LenticulumCore.as_belief(c) for c in Distributions.components(d)], Distributions.probs(d))
# Scalar samples come out of a SampleList as zero-dimensional arrays; unwrap them, or the
# round trip turns `SampleBelief([1, 3])` into `[fill(1), fill(3)]` (LP-019 item 8).
_sample(x::AbstractArray{<:Any,0}) = x[]
_sample(x::Number) = x
_sample(x) = collect(x)
LenticulumCore.as_belief(d::SampleList) =
    SampleBelief([_sample(x) for x in BayesBase.get_samples(d)], collect(BayesBase.get_weights(d)))

end # module
