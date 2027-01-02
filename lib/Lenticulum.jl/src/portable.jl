# ---------------------------------------------------------------------------
# The types of this package in portable files (backlog O2): for each a tag, its description as plain
# data, the constructor call that rebuilds it, and the sizes of its parameters. The format and the
# rules are LenticulumCore's (`portable.jl` there). See `portable.md`.
# ---------------------------------------------------------------------------

import LenticulumCore: portable_description, portable_construct, portable_shapes, portable_shared, portable_refusal

# --- Initialisers: code, so only whether it is the constructor's own is stored ---

struct UnstoredInitialiser end
(::UnstoredInitialiser)(args...) = throw(ArgumentError(
    "this factor was loaded from a file and had an initialiser of its own; functions are not stored, so it cannot draw initial parameters. Use the parameters of the file"))

# A keyword constructor has one closure per default when it is called with keywords and another when it is
# called without, so the factors made in both ways are asked. A loaded factor gets the first kind: it then has the
# type of a factor made with keywords, and the code compiled for that one.
_with_default_inits(::Type{GaussianFactor}, T) = (GaussianFactor(1 => 1), GaussianFactor(1 => 1; noise = 1))
_with_default_inits(::Type{LinearConstraintFactor}, T) = (LinearConstraintFactor((x = 1,), 1), LinearConstraintFactor((x = 1,), 1; noise = 1))
_with_default_inits(::Type{HardConstraintFactor}, T) = (HardConstraintFactor((x = 1,), 1), HardConstraintFactor((x = 1,), 1; noise = 1))
_with_default_inits(::Type{SwitchingConstraintFactor}, T) = (SwitchingConstraintFactor((x = 1,), 1, 1), SwitchingConstraintFactor((x = 1,), 1, 1; noise = 1))
_with_default_inits(::Type{RegimeFactor}, T) = (RegimeFactor((x = 1,), 1, 1; noise = one(T)),)      # these hold the type of the noise

for F in (:GaussianFactor, :LinearConstraintFactor, :HardConstraintFactor, :SwitchingConstraintFactor, :RegimeFactor)
    @eval _with_default_inits(f::$F) = _with_default_inits($F, eltype(f.Q))
end

function _init_mark(f, field::Symbol)
    init = getfield(f, field)
    init === nothing && return nothing
    return any(g -> getfield(g, field) === init, _with_default_inits(f)) ? :default : :custom
end
function _init_from(F, T, field::Symbol, mark)
    mark === nothing && return nothing
    mark === :default && return getfield(last(_with_default_inits(F, T)), field)
    mark === :custom && return UnstoredInitialiser()
    throw(ArgumentError("an initialiser must be :default, :custom or nothing; got $mark"))
end
_init_marks(f, fields...) = NamedTuple{fields}(map(n -> _init_mark(f, n), fields))
_inits_from(F, d, fields...) = map(n -> _init_from(F, eltype(d.noise), n, d[n]), fields)

# --- The noise -------------------------------------------------------------------

portable_description(p::WishartPrecisionPrior) = (; df = p.df, scale = p.scale)
portable_construct(::Type{WishartPrecisionPrior}, d::NamedTuple) =
    WishartPrecisionPrior(d.df, _stored_matrix(d.scale, size(d.scale, 1), size(d.scale, 1), "the Wishart scale"))
portable_description(p::LogNormalVariancePrior) = (; logmean = p.logmean, logstd = p.logstd)
portable_construct(::Type{LogNormalVariancePrior}, d::NamedTuple) = LogNormalVariancePrior(d.logmean, d.logstd)

_learning_description(::Nothing) = nothing
_learning_description(c::NoiseLearning) =
    (; mode = c.isotropic ? :isotropic : c.diagonal ? :diagonal : :full, prior = c.prior, floor = c.floor)
_learning_keywords(::Nothing) = (;)
_learning_keywords(l::NamedTuple) = (; learn_noise = l.mode, noise_prior = l.prior, eigenvalue_floor = l.floor)
_noise_shapes(::Nothing, d) = (;)
_noise_shapes(c::NoiseLearning, d) = (; noise = c.diagonal ? (; log_precision = (c.isotropic ? 1 : d,)) :
                                                (; log_diagonal = (d,), lower = (d * (d - 1) ÷ 2,)))

# A covariance and a coefficient are stored as full matrices. Checked before the constructor sees them: it also takes
# a number or a diagonal and would build n × n from it, so that a small file could ask for any amount of memory.
function _stored_matrix(x, m, n, what)
    x isa Matrix || throw(ArgumentError("$what must be stored as a matrix; got a $(typeof(x))"))
    size(x) == (m, n) || throw(DimensionMismatch("$what must be $m × $n; got $(size(x))"))
    return x
end
_stored_noise(d, m) = _stored_matrix(d.noise, m, m, "the noise covariance")

# --- The linear-Gaussian factors ----------------------------------------------------

portable_description(f::GaussianFactor) =
    (; f.nin, f.nout, f.in_channel, f.out_channel, noise = f.Q, learning = _learning_description(f.noise_learning), _init_marks(f, :init_weight, :init_bias)...)
function portable_construct(::Type{GaussianFactor}, d::NamedTuple)
    _stored_noise(d, d.nout)
    init_weight, init_bias = _inits_from(GaussianFactor, d, :init_weight, :init_bias)
    return GaussianFactor(d.nin => d.nout; d.noise, channels = (d.in_channel, d.out_channel), init_weight, init_bias, _learning_keywords(d.learning)...)
end
portable_shapes(f::GaussianFactor) =
    (; ps = merge((; A = (f.nout, f.nin), b = (f.nout,)), _noise_shapes(f.noise_learning, f.nout)), st = (;))

portable_description(f::GaussianPrior) = (; f.channel, mean = f.μ, cov = f.Σ, learning = _learning_description(f.noise_learning))
function portable_construct(::Type{GaussianPrior}, d::NamedTuple)
    # a fixed covariance is kept as it is, also a diagonal one; a learned one is made dense
    d.learning === nothing || _stored_matrix(d.cov, length(d.mean), length(d.mean), "a learned covariance")
    return GaussianPrior(d.channel, d.mean, d.cov; _learning_keywords(d.learning)...)
end
portable_shapes(f::GaussianPrior) = (; ps = _noise_shapes(f.noise_learning, length(f.μ)), st = (;))

# --- The relations --------------------------------------------------------------------

_coefficient_shapes(f, names, more...) = NamedTuple{names}(map(n -> (f.m, f.dims[n], more...), names))
function _output_keywords(d)
    d.output === nothing && d.output_coeff === nothing && return (;)
    return (; d.output, output_coeff = _stored_matrix(d.output_coeff, d.m, d.m, "output_coeff"))
end

portable_description(f::LinearConstraintFactor) =
    (; f.dims, f.m, noise = f.Q, f.output, f.output_coeff, _init_marks(f, :init_coeff, :init_constant)...)
function portable_construct(::Type{LinearConstraintFactor}, d::NamedTuple)
    _stored_noise(d, d.m)
    init_coeff, init_constant = _inits_from(LinearConstraintFactor, d, :init_coeff, :init_constant)
    return LinearConstraintFactor(d.dims, d.m; d.noise, init_coeff, init_constant, _output_keywords(d)...)
end
portable_shapes(f::LinearConstraintFactor) = (; ps = (; A = _coefficient_shapes(f, _learned(f)), c = (f.m,)), st = (;))

portable_description(f::HardConstraintFactor) =
    (; f.dims, f.m, noise = f.Q, _init_marks(f, :init_coeff, :init_constant)...)
function portable_construct(::Type{HardConstraintFactor}, d::NamedTuple)
    _stored_noise(d, d.m)
    init_coeff, init_constant = _inits_from(HardConstraintFactor, d, :init_coeff, :init_constant)
    return HardConstraintFactor(d.dims, d.m; d.noise, init_coeff, init_constant)
end
portable_shapes(f::HardConstraintFactor) = (; ps = (; A = _coefficient_shapes(f, keys(f.dims)), c = (f.m,)), st = (;))

portable_description(f::SwitchingConstraintFactor) =
    (; f.dims, f.K, f.m, f.switch, noise = f.Q, f.output, f.output_coeff, _init_marks(f, :init_coeff, :init_offsets)...)
function portable_construct(::Type{SwitchingConstraintFactor}, d::NamedTuple)
    _stored_noise(d, d.m)
    init_coeff, init_offsets = _inits_from(SwitchingConstraintFactor, d, :init_coeff, :init_offsets)
    return SwitchingConstraintFactor(d.dims, d.K, d.m; d.switch, d.noise, init_coeff, init_offsets, _output_keywords(d)...)
end
portable_shapes(f::SwitchingConstraintFactor) =
    (; ps = (; A = _coefficient_shapes(f, _learned(f)), b = (f.m, f.K), logw = (f.K,)), st = (;))

portable_description(f::RegimeFactor) =
    (; f.dims, f.K, f.m, f.switch, noise = f.Q, f.learn_noise, f.output, f.output_coeff, _init_marks(f, :init_coeff, :init_offsets)...)
function portable_construct(::Type{RegimeFactor}, d::NamedTuple)
    # before the constructor allocates an m × m × K array
    d.noise isa Array{<:Real,3} && size(d.noise) == (d.m, d.m, d.K) || throw(DimensionMismatch("noise must be $(d.m) × $(d.m) × $(d.K)"))
    init_coeff, init_offsets = _inits_from(RegimeFactor, d, :init_coeff, :init_offsets)
    return RegimeFactor(d.dims, d.K, d.m; d.switch, d.noise, d.learn_noise, init_coeff, init_offsets, _output_keywords(d)...)
end
function portable_shapes(f::RegimeFactor)
    ps = (; A = _coefficient_shapes(f, _learned(f), f.K), b = (f.m, f.K), logw = (f.K,))
    return (; ps = f.learn_noise ? merge(ps, (; L = (f.m, f.m, f.K))) : ps, st = (;))
end

# --- Exact changes of variables, without a noise ----------------------------------------

portable_description(f::SumFactor) = (; f.total, f.terms, f.dim, f.weights)
portable_construct(::Type{SumFactor}, d::NamedTuple) = SumFactor(d.total, d.terms, d.dim; d.weights)
portable_shapes(::SumFactor) = (; ps = (;), st = (;))

portable_description(f::SplitFactor) = (; f.whole, f.pieces, f.dim)
portable_construct(::Type{SplitFactor}, d::NamedTuple) = SplitFactor(d.whole, d.pieces; d.dim)
portable_shapes(::SplitFactor) = (; ps = (;), st = (;))

function portable_description(f::ScaleShiftFactor)
    f.hard.Q isa Diagonal{Float64,Vector{Float64}} || throw(LenticulumCore.PortableError(
        "a ScaleShiftFactor whose zero noise is a $(typeof(f.hard.Q)), not the constructor's diagonal one, cannot be stored"))
    return (; f.x, f.z, f.dim, f.groups)
end
portable_construct(::Type{ScaleShiftFactor}, d::NamedTuple) = ScaleShiftFactor(d.x, d.z, d.dim; d.groups)
portable_shapes(f::ScaleShiftFactor) = (; ps = (; b = (f.ngroups,), logs = (f.ngroups,)), st = (;))

# --- A shared mean and variance -----------------------------------------------------------

portable_description(b::NormalGammaBelief) = (; b.ν, b.κ, b.m, b.S, b.e)
function portable_construct(::Type{NormalGammaBelief}, d::NamedTuple)
    v = (d.ν, d.κ, d.m, d.S, d.e)
    v isa NTuple{5,Vector{<:AbstractFloat}} && allequal(length, v) || throw(ArgumentError("the fields of a NormalGammaBelief must be vectors of one length and floating type"))
    all(>=(0), d.κ) && all(>=(0), d.S) || throw(ArgumentError("the count and the rate of a NormalGammaBelief must not be negative"))
    return NormalGammaBelief(Val(:centred), v...)
end
portable_shared(::Type{NormalGammaBelief}) = (:ν, :κ, :m, :S, :e)            # it is a message, too
portable_description(f::NormalGammaPrior) = (; f.channel, f.belief)
portable_construct(::Type{NormalGammaPrior}, d::NamedTuple) = NormalGammaPrior(d.channel, d.belief)
portable_shapes(::NormalGammaPrior) = (; ps = (;), st = (;))

portable_description(f::SharedNormalFactor) = (; f.dim, f.channels)
portable_construct(::Type{SharedNormalFactor}, d::NamedTuple) = SharedNormalFactor(d.dim; d.channels)
portable_shapes(::SharedNormalFactor) = (; ps = (;), st = (;))

# --- Likelihoods --------------------------------------------------------------------------

portable_description(L::PoissonLikelihood) = (; L.k, L.maxcount)
portable_construct(::Type{PoissonLikelihood}, d::NamedTuple) = PoissonLikelihood(d.k; d.maxcount)
portable_description(L::BivariatePoissonLikelihood) = (; L.maxcount)
portable_construct(::Type{BivariatePoissonLikelihood}, d::NamedTuple) = BivariatePoissonLikelihood(; d.maxcount)
portable_description(L::OrdinalProbitLikelihood) = (; L.cutpoints, L.scale)
portable_construct(::Type{OrdinalProbitLikelihood}, d::NamedTuple) = OrdinalProbitLikelihood(d.cutpoints; d.scale)
portable_description(m::Laplace) = (; m.iterations, m.tol)
portable_construct(::Type{Laplace}, d::NamedTuple) = Laplace(; d.iterations, d.tol)
portable_description(m::ExpectationPropagation) = (; m.order, m.iterations, m.tol)
portable_construct(::Type{ExpectationPropagation}, d::NamedTuple) = ExpectationPropagation(; d.order, d.iterations, d.tol)

portable_description(f::LikelihoodFactor) = (; f.lik, f.nin, f.A, f.b, f.in_channel, f.out_channel, f.method, f.x0)
function portable_construct(::Type{LikelihoodFactor}, d::NamedTuple)
    # without A the constructor would build npredictors × npredictors from a number in the file
    _stored_matrix(d.A, npredictors(d.lik), d.nin, "A")
    d.b isa Vector || throw(ArgumentError("b must be stored as a vector"))
    # the keyword constructor checks, but makes a Boolean A (the default identity) a Float64 one
    g = LikelihoodFactor(d.lik, d.nin; d.A, d.b, channels = (d.in_channel, d.out_channel), d.method, d.x0)
    return LikelihoodFactor(g.lik, g.nin, d.A, d.b, g.in_channel, g.out_channel, g.method, g.x0)
end
portable_shapes(::LikelihoodFactor) = (; ps = (;), st = (;))

# --- Left out: these are functions ------------------------------------------------------------

portable_refusal(::NonlinearFactor) = "it holds the function f (and perhaps its Jacobian), and functions are not stored; build the factor again in code"
portable_refusal(::FunctionFactor) = "it holds the function g, and functions are not stored; build the factor again in code"

const _PORTABLE = (GaussianFactor, GaussianPrior, LinearConstraintFactor, HardConstraintFactor, SwitchingConstraintFactor, RegimeFactor,
                   SumFactor, SplitFactor, ScaleShiftFactor, NormalGammaPrior, SharedNormalFactor, LikelihoodFactor,
                   WishartPrecisionPrior, LogNormalVariancePrior, NormalGammaBelief, PoissonLikelihood, BivariatePoissonLikelihood,
                   OrdinalProbitLikelihood, Laplace, ExpectationPropagation)
__init__() = foreach(T -> LenticulumCore.register_portable!("Lenticulum.$(nameof(T))", T), _PORTABLE)
