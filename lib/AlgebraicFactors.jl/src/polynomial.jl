"""
    PolynomialFactor(dims::NamedTuple, tab::ExponentTable, k; Σ=I, λ=0, iterations=1, branches=:single)

Soft relation `Θ*veronese(tab,z) ≈ 0` over named channels, concatenated in
`keys(dims)` order. Parameters `(Θ=...,)` are seeded Haar Grassmann(k,m) rows;
state is empty. Σ is a data-space PSD covariance, λ≥0.

`energy(f,x,a,y,ps,st)` accepts disjoint NamedTuples in x/y (or nothing), like
LinearConstraintFactor. Scalars represent one-dimensional channels. For Sampson
scalarisation and Jacobians use the packed convention `x=nothing, y=z::Vector`:
`wrt=:y` differentiates **all** data coordinates. Named splits only support the
raw residual; pack them before scalarising.

One polarity per target channel supplies a single-branch Gaussian likelihood site.
Observed beliefs must be Dirac or proper Gaussian; the target expansion point is
its proper Gaussian/Dirac cavity mean, or zero without a cavity. An informative
improper Gaussian cavity has no mean and throws, naming the target prior.
`iterations ≥ 1` relinearises at the current posterior mode (frozen-metric Gauss–Newton);
a Dirac cavity cannot move, so it returns the first site at once. The
returned site excludes the prior; `invert` pools it with the prior once.
Singular target precision is retained; singular residual covariance throws.
Set `branches=HomotopyBranches()` and load HomotopyContinuation for all isolated
roots of square systems; see [`polynomial_branches`](@ref). Exact game/free energy
requires degree one, `branches=:single`, a square nonsingular last-channel block,
positive-definite residual covariance and a proper pooled posterior. The last channel
defines the normalised conditional output; nonlinear games throw (LP-009).
`iterations` applies only to `branches=:single`.

Damping is λΘΘ′, invariant under invertible row gauges. Nonorthogonal basis
changes preserve undamped energy, but do not preserve this coefficient metric.
"""
struct PolynomialFactor{D,C,L,M} <: LenticulumCore.AbstractLenticulumFactor
    dims::D
    table::ExponentTable
    k::Int
    Σ::C
    λ::L
    iterations::Int
    branches::M
end

function PolynomialFactor(dims::NamedTuple, tab::ExponentTable, k::Integer;
                          Σ=LinearAlgebra.I, λ::Real=0, iterations::Integer=1, branches=:single)
    !isempty(dims) && all(d->d isa Integer && !(d isa Bool) && d>0, values(dims)) ||
        throw(ArgumentError("channel dimensions must be positive integers"))
    sum(values(dims)) == size(tab.exponents,1) || throw(DimensionMismatch("dims must sum to table dimension"))
    k isa Bool && throw(ArgumentError("k must be an integer dimension"))
    Grassmann(k,size(tab.exponents,2))
    cov = _polynomial_covariance(Σ, size(tab.exponents,1))
    LenticulumCore.SampsonNorm(;wrt=:y,Σ=cov,λ) # validation shared with core
    iterations >= 1 && !(iterations isa Bool) || throw(ArgumentError("iterations must be a positive integer"))
    branches === :single || branches isa HomotopyBranches || throw(ArgumentError("branches must be :single or HomotopyBranches()"))
    return PolynomialFactor(dims,tab,Int(k),cov,λ,Int(iterations),branches)
end

function _polynomial_covariance(Σ, N)
    cov = Σ isa LinearAlgebra.UniformScaling ? Matrix{typeof(float(Σ.λ))}(Σ,N,N) : Σ
    if cov !== nothing
        cov isa AbstractMatrix{<:Real} || throw(ArgumentError("Σ must be a real PSD covariance"))
        size(cov) == (N,N) || throw(DimensionMismatch("Σ must have size ($N,$N)"))
        LenticulumCore.SampsonNorm(;Σ=cov)
    end
    return cov
end

LuxCore.initialparameters(rng::AbstractRNG,f::PolynomialFactor) = (Θ=rand(rng,Grassmann(f.k,size(f.table.exponents,2))),)
LuxCore.initialstates(::AbstractRNG,::PolynomialFactor) = NamedTuple()
LuxCore.parameterlength(f::PolynomialFactor) = f.k*size(f.table.exponents,2)
LuxCore.statelength(::PolynomialFactor) = 0
LenticulumCore.islearnable(::PolynomialFactor) = true
LenticulumCore.channels(f::PolynomialFactor) = map((n,d)->LenticulumCore.Channel(n,d),keys(f.dims),values(f.dims))
LenticulumCore.pointwise_energyspace(f::PolynomialFactor) = LenticulumCore.EuclideanEnergySpace(f.k)
LenticulumCore.pointwise_scalarisation(f::PolynomialFactor) = LenticulumCore.SampsonNorm(;wrt=:y,Σ=f.Σ,λ=f.λ)

function _polynomial_data(f, x, y)
    if x === nothing && y isa AbstractVector
        y isa AbstractVector{<:Real} || throw(ArgumentError("packed data must be a real vector"))
        return y
    end
    x === nothing || x isa NamedTuple || throw(ArgumentError("x must be a NamedTuple or nothing"))
    y === nothing || y isa NamedTuple || throw(ArgumentError("y must be a NamedTuple or packed vector"))
    xs, ys = x === nothing ? (;) : x, y === nothing ? (;) : y
    isempty(intersect(keys(xs),keys(ys))) || throw(ArgumentError("channel values in x and y must be disjoint"))
    vals = merge(xs,ys)
    Set(keys(vals)) == Set(keys(f.dims)) || throw(ArgumentError("supply exactly the named channels $(keys(f.dims))"))
    parts = map(keys(f.dims)) do n
        v = vals[n] isa Real ? [vals[n]] : vals[n]
        v isa AbstractVector{<:Real} || throw(ArgumentError("channel :$n must be a real scalar/vector"))
        length(v) == f.dims[n] || throw(DimensionMismatch("wrong dimension for channel :$n"))
        v
    end
    return reduce(vcat,parts)
end

function LenticulumCore.energy(f::PolynomialFactor,x,a,y,ps,st)
    size(ps.Θ) == (f.k,size(f.table.exponents,2)) || throw(DimensionMismatch("wrong Θ shape"))
    return ps.Θ*veronese(f.table,_polynomial_data(f,x,y)),st
end

function LenticulumCore.energy_jacobian(f::PolynomialFactor,x,a,y,ps,st;
                                      wrt::Symbol=:y, ε::Real=1e-6, ad=nothing)
    if wrt === :ps
        return invoke(LenticulumCore.energy_jacobian,
            Tuple{LenticulumCore.AbstractLenticulumFactor,Any,Any,Any,Any,Any},
            f,x,a,y,ps,st; wrt, ε, ad)
    end
    wrt === :y && x === nothing && y isa AbstractVector || throw(ArgumentError(
        "PolynomialFactor Jacobian needs x=nothing, packed y=z, wrt=:y (all coordinates)"))
    return ps.Θ*veronese_jacobian(f.table,y)
end
LenticulumCore.sampson_damping(::PolynomialFactor,x,a,y,ps,st) = ps.Θ*ps.Θ'

# A polarity declares an algorithm, not a rank condition at an unknown point.
function LenticulumCore.supported_polarities(f::PolynomialFactor)
    names = keys(f.dims)
    return map(names) do t
        LenticulumCore.Polarity(NamedTuple{names}(map(names) do n
            n === t ? LenticulumCore.Unobserved() : LenticulumCore.Observed()
        end))
    end
end
function LenticulumCore.supports_polarity(f::PolynomialFactor, p::LenticulumCore.Polarity)
    keys(p) == keys(f.dims) || return false
    return length(LenticulumCore.unobserved_channels(p)) == 1 &&
        length(LenticulumCore.observed_channels(p)) == length(f.dims)-1
end

"""
    PolynomialModel(factor, polarity)

Single-target Gaussian model of a polynomial relation. By default it is local;
`HomotopyBranches()` supplies a mixture over regular real isolated roots. Its solver uses
exact polynomial Jacobians and frozen residual covariances, with Gauss–Newton
curvature (not the full Laplace Hessian away from a zero residual). The single-branch default does not enumerate roots. Neither inference mode
differentiates the solve by the implicit function theorem.
"""
struct PolynomialModel{F<:PolynomialFactor,P} <: LenticulumCore.AbstractOpenModel
    factor::F
    polarity::P
end
LenticulumCore.ispure(::PolynomialModel) = true
LenticulumCore.latentspace(::PolynomialModel) = nothing
function LenticulumCore.assemble(f::PolynomialFactor, p::LenticulumCore.Polarity, ps, st)
    LenticulumCore.supports_polarity(f,p) || throw(ArgumentError("unsupported PolynomialFactor polarity"))
    return LenticulumCore.BayesianLens(PolynomialModel(f,p),
        LenticulumCore.SolverInversion((iterations=f.iterations,))), st
end

function _polynomial_vector(v, n)
    x = v isa Real ? [float(v)] : v
    x isa AbstractVector{<:Real} && all(isfinite,x) ||
        throw(ArgumentError("channel values must be finite real scalars/vectors"))
    length(x) == n || throw(DimensionMismatch("channel needs $n coordinates"))
    return float.(x)
end

function _polynomial_moments(b, n, device = nothing)
    if b isa LenticulumCore.DiracBelief
        # the scalar point and its zero covariance are built on the coefficient
        # array's device (AF-M1): a host scalar observation meets device coefficients.
        x = _on_device(device, _polynomial_vector(b.value, n))
        return x, LenticulumCore._zeros_like(x, eltype(x), n, n)
    elseif b isa LenticulumCore.GaussianBelief
        length(b.η) == n || throw(DimensionMismatch("Gaussian channel needs $n coordinates"))
        LenticulumCore.isproper(b) || throw(ArgumentError("observed Gaussian must be proper"))
        return _on_device(device, _polynomial_vector(LenticulumCore.belief_mean(b), n)),
               _on_device(device, LenticulumCore.belief_cov(b))
    end
    throw(ArgumentError("observed channels require DiracBelief or proper GaussianBelief"))
end

# The site is defined even when it cannot itself be normalised. Never invert Λ.
function _polynomial_linearisation(f, target, inputs, x0, ps)
    size(ps.Θ) == (f.k,size(f.table.exponents,2)) || throw(DimensionMismatch("wrong Θ shape"))
    ps.Θ isa AbstractMatrix{<:Real} && all(isfinite,ps.Θ) ||
        throw(ArgumentError("Θ must be a finite real matrix"))
    names = keys(f.dims)
    ranges = let offset = 0
        map(values(f.dims)) do n
            r = offset+1:offset+n
            offset += n
            r
        end
    end
    blocks = NamedTuple{names}(ranges)
    device = _device_leaf(ps.Θ)
    parts = map(names) do n
        if n === target
            x0 = _on_device(device, x0)
            (x0, LenticulumCore._zeros_like(x0, eltype(x0), length(x0), length(x0)))
        else
            _polynomial_moments(get(inputs,n,nothing),f.dims[n],device)
        end
    end
    z = reduce(vcat,first.(parts))
    r = ps.Θ*veronese(f.table,z)
    J = ps.Θ*veronese_jacobian(f.table,z)
    # A host Σ meets device coefficients on their device (Q44 review, G3).
    A = f.Σ === nothing ? J*J' : J*LenticulumCore._at_eltype(eltype(J), _on_device(device, f.Σ))*J'
    for (n,(_,C)) in zip(names,parts)
        n === target && continue
        Jo = J[:,blocks[n]]
        A += Jo*C*Jo'
    end
    A += eltype(A)(f.λ)*(ps.Θ*ps.Θ')
    all(isfinite,A) && all(isfinite,r) && all(isfinite,J) ||
        throw(ArgumentError("polynomial linearisation must be finite"))
    return r, J[:,blocks[target]], A
end

function _polynomial_site(f, target, inputs, x0, ps)
    r, Ju, A = _polynomial_linearisation(f,target,inputs,x0,ps)
    ev = _eigvals(LinearAlgebra.Symmetric(LenticulumCore.stop_gradient(A)))
    threshold = f.k*eps(eltype(ev))*maximum(ev)
    minimum(ev)>threshold || throw(ArgumentError(
        "residual covariance A is numerically singular: cannot form a Gaussian residual likelihood; use positive λ with full-row-rank Θ (no pseudoinverse)"))
    chol = _symmetric_cholesky(A)
    numerical_rank = _host_spectral(LinearAlgebra.rank, LenticulumCore.stop_gradient(Ju))
    Λ = _matrix(LinearAlgebra.Symmetric(Ju'*(chol\Ju)))
    h = Λ*x0-Ju'*(chol\r)
    return LenticulumCore.GaussianBelief(h, Λ, numerical_rank < size(Ju, 2)), numerical_rank
end

function _polynomial_message(f, target, polarity, inputs, prior, ps, st)
    target in keys(f.dims) || throw(ArgumentError("unknown PolynomialFactor target :$target"))
    polarity isa LenticulumCore.Polarity && LenticulumCore.supports_polarity(f,polarity) &&
        only(LenticulumCore.unobserved_channels(polarity)) === target ||
        throw(ArgumentError("polarity must observe all channels except :$target"))
    f.branches === :single || return _homotopy_message(f.branches,f,target,inputs,prior,ps,st)
    q = f.dims[target]
    π = prior === nothing ? LenticulumCore.TrivialBelief() : prior
    if π isa LenticulumCore.GaussianBelief
        length(π.η) == q || throw(DimensionMismatch("target prior needs $q coordinates"))
        # An informative improper cavity has no mean, so it cannot supply an
        # expansion point; an uninformative one still expands at zero (AF-M7-improper).
        LenticulumCore.isuninformative(π) || LenticulumCore.isproper(π) ||
            throw(ArgumentError("the target prior is an improper Gaussian: it cannot supply an expansion point"))
    end
    T = LenticulumCore._compute_eltype(float(eltype(ps.Θ)), ps, inputs, π)
    device = _device_leaf(ps.Θ)
    x0 = π isa LenticulumCore.TrivialBelief ||
         (π isa LenticulumCore.GaussianBelief && LenticulumCore.isuninformative(π)) ?
         LenticulumCore._zeros_like(ps.Θ, T, q) : first(_polynomial_moments(π,q,device))
    msg, numerical_rank = _polynomial_site(f,target,inputs,x0,ps)
    # A Dirac cavity pools to itself, so relinearisation repeats the same point
    # (AF-M7-dirac): return the first site at once.
    π isa LenticulumCore.DiracBelief && return msg, st
    for _ in 2:f.iterations
        # No mode exists on a flat fibre without a proper cavity. Keep the site,
        # including rank-zero sites, rather than choosing a pseudoinverse mode.
        numerical_rank < q && !(π isa LenticulumCore.GaussianBelief && LenticulumCore.isproper(π)) &&
            !(π isa LenticulumCore.DiracBelief) && break
        post = Mycelium.combine(π,msg)
        x0 = first(_polynomial_moments(post,q))
        msg, numerical_rank = _polynomial_site(f,target,inputs,x0,ps)
    end
    return msg, st
end

"""
    Mycelium.factor_message(f::PolynomialFactor, target, polarity, inputs, prior, ps, st)

Single-branch extrinsic Gaussian site at the final expansion point `x0`:
`Λ = J_u'*(A\\J_u)`, `h = Λ*x0 - J_u'*(A\\r)`, with
`A = J*Σ*J' + sum(J_o*C_o*J_o') + λ*Θ*Θ'` (all data coordinates in Σ).
The Sampson metric is frozen per iteration; refreshing it is an approximation,
not differentiation of the full varying-metric Sampson objective. Rank-deficient
`J_u` gives an improper site, including zero precision at rank zero. Without a
proper posterior no further relinearisation is attempted; a Dirac cavity, which
pools to itself, returns the first site at once. No damping or
backtracking is automatic, and iterations have no general descent guarantee.
The target input is ignored; the cavity affects expansion but is excluded from
the returned canonical parameters. `invert` combines it exactly once.
"""
Mycelium.factor_message(f::PolynomialFactor,target::Symbol,p,inputs,prior,ps,st) =
    _polynomial_message(f,target,p,inputs,prior,ps,st)

function LenticulumCore.likelihood_message(
    lens::LenticulumCore.BayesianLens{<:PolynomialModel,<:LenticulumCore.SolverInversion},
    π,inputs,ps,st,
)
    p = lens.model.polarity
    return _polynomial_message(lens.model.factor,only(LenticulumCore.unobserved_channels(p)),
                              p,inputs,π,ps,st)
end
function LenticulumCore.invert(
    lens::LenticulumCore.BayesianLens{<:PolynomialModel,<:LenticulumCore.SolverInversion},
    π,inputs,ps,st,
)
    msg,st = LenticulumCore.likelihood_message(lens,π,inputs,ps,st)
    return Mycelium.combine(π === nothing ? LenticulumCore.TrivialBelief() : π,msg),st
end

# Exact degree-one residual potential. It is Gaussian in r=Jz+c, not necessarily a
# normalised joint law in z. Incoming messages must make the free coordinates proper.
LenticulumCore.energyspace(::PolynomialFactor) = LenticulumCore.GradedEnergySpace((
    fit=LenticulumCore.ScalarEnergySpace(), complexity=LenticulumCore.ScalarEnergySpace(),
    negentropy=LenticulumCore.ScalarEnergySpace()))
LenticulumCore.scalarisation(::PolynomialFactor) = LenticulumCore.GradedScalarisation((
    fit=LenticulumCore.IdentityScalarisation(), complexity=LenticulumCore.IdentityScalarisation(),
    negentropy=LenticulumCore.IdentityScalarisation()))
Mycelium.uses_cavity(::PolynomialFactor) = true

# The degree-one basis at zero: v(z) = v0 + V z exactly, so r = Θv(z) = Jz + c with c = Θv0
# and J = ΘV. It depends on the factor alone.
function _polynomial_basis(f, Θ, T = float(eltype(Θ)))
    f.table.degree == 1 && f.branches === :single || throw(ArgumentError(
        "PolynomialFactor exact games require degree one and branches=:single; a varying Sampson metric/branch solver supplies no normalised nonlinear law"))
    z0 = LenticulumCore._zeros_like(Θ, T, sum(values(f.dims)))
    return veronese(f.table,z0), veronese_jacobian(f.table,z0)
end

# The affine residual r = Jz + c of a degree-one factor, its residual covariance's Cholesky
# factor and log|det J_out|. `check = false` skips the eigenvalue test, which does not run on
# dual numbers; the frozen-belief path uses it after the value path has checked. The frozen
# path also passes the basis, so automatic differentiation never enters `veronese`.
function _polynomial_affine(f, ps; basis = _polynomial_basis(f, ps.Θ), check::Bool = true)
    v0, V = basis
    N = size(V, 2)
    c = ps.Θ*v0
    J = ps.Θ*V
    # Select the last declared channel as the normalised conditional output.
    q = last(values(f.dims))
    q == f.k || throw(ArgumentError("normalised degree-one game needs a square last-channel coefficient block"))
    Jout = J[:, N-q+1:N]
    ld, sign = _host_spectral(LinearAlgebra.logabsdet, Jout)
    sign != 0 && isfinite(ld) || throw(ArgumentError("normalised degree-one game needs a nonsingular last-channel coefficient block"))
    Q = f.Σ === nothing ? J*J' : J*LenticulumCore._at_eltype(eltype(J), _on_device(_device_leaf(ps.Θ), f.Σ))*J'
    Q += eltype(Q)(f.λ)*(ps.Θ*ps.Θ')
    if check
        ev = _eigvals(LinearAlgebra.Symmetric(LenticulumCore.stop_gradient(Q)))
        minimum(ev) > f.k*eps(eltype(ev))*maximum(ev) || throw(ArgumentError(
            "degree-one residual covariance must be positive definite; no pseudoinverse entropy"))
    end
    return c, J, _symmetric_cholesky(Q), ld
end

"""
    PolynomialBelief(z0, free, m, S, H, basis)

A frozen joint factor belief of a degree-one [`PolynomialFactor`](@ref): the Dirac channels'
values in `z0`, and a Gaussian `N(m, S)` with entropy `H` on the coordinates `free` (indices
into the concatenated channels). `basis` is the factor's degree-one basis `(v0, V)`, a constant
carried along so that differentiation does not enter it. Returned by `Mycelium.factor_belief`, read by
`Mycelium.belief_free_energy`.
"""
struct PolynomialBelief{V,I,M,T,B}
    z0::V
    free::I
    m::V
    S::M
    H::T
    basis::B
end

function _is_likelihood_precision(A)
    scale = maximum(abs, A)
    isfinite(scale) || return false
    iszero(scale) && return true
    # Scale before taking norms and eigenvalues so the check works across magnitudes.
    M = A ./ scale
    tol = sqrt(eps(float(eltype(A)))) * LinearAlgebra.norm(M)
    LinearAlgebra.norm(M - M') <= tol || return false
    return minimum(LinearAlgebra.eigvals(LenticulumCore._symmetric_part(M))) >= -tol
end

# The joint belief of the free coordinates: residual likelihood times the incoming messages.
function _polynomial_belief(f, msgs, c, J, C, basis)
    N = size(J, 2)
    T = LenticulumCore._compute_eltype(eltype(J), J, msgs)
    z0 = LenticulumCore._zeros_like(J, T, N)
    free = Int[]
    η = LenticulumCore._zeros_like(J, T, N)
    Λ = LenticulumCore._zeros_like(J, T, N, N)
    offset = 0
    for (name,n) in pairs(f.dims)
        idx = offset+1:offset+n
        b = get(msgs,name,nothing)
        if b isa LenticulumCore.DiracBelief
            z0[idx] .= _polynomial_vector(b.value,n)
        elseif b isa LenticulumCore.GaussianBelief
            length(b.η) == n || throw(DimensionMismatch("degree-one Gaussian channel dimension"))
            # Improper PSD likelihoods are allowed; the joint posterior is checked below.
            incoming = _matrix(b.Λ)
            all(isfinite, b.η) &&
                _host_spectral(_is_likelihood_precision, LenticulumCore.stop_gradient(incoming)) ||
                throw(ArgumentError("Gaussian likelihood must have finite information and symmetric PSD precision"))
            append!(free,idx)
            η[idx] .= b.η
            Λ[idx,idx] .= _matrix(LinearAlgebra.Symmetric(LenticulumCore._symmetric_part(incoming)))
        elseif b === nothing || b isa LenticulumCore.TrivialBelief
            append!(free,idx)
        else
            throw(ArgumentError("degree-one polynomial games require Gaussian/Dirac/trivial channel beliefs"))
        end
        offset += n
    end
    isempty(free) && return PolynomialBelief(z0, free, similar(z0, 0), similar(Λ, 0, 0), zero(T), basis)
    r = J*z0+c
    B = J[:,free]
    precision = B'*(C\B)+Λ[free,free]
    pev = _eigvals(LinearAlgebra.Symmetric(LenticulumCore.stop_gradient(precision)))
    minimum(pev) > length(free)*eps(eltype(pev))*maximum(pev) ||
        throw(ArgumentError("degree-one polynomial game has an improper joint posterior; supply anchoring messages"))
    P = _symmetric_cholesky(precision)
    m = P\(η[free]-B'*(C\r))
    H = (length(free)*(1+LenticulumCore._log2π(T))-LinearAlgebra.logdet(P))/2
    return PolynomialBelief(z0, free, m, _matrix(inv(P)), H, basis)
end

# E_b[r'Q⁻¹r]/2 and the normaliser, at the current parameters (c, J, C, ld) for a given belief.
function _polynomial_energies(f, c, J, C, ld, b::PolynomialBelief)
    r = J*b.z0+c
    fit = if isempty(b.free)
        LinearAlgebra.dot(r,C\r)/2
    else
        B = J[:,b.free]
        r = r+B*b.m
        (LinearAlgebra.dot(r,C\r)+LinearAlgebra.tr(C\(B*b.S*B')))/2
    end
    complexity = (f.k * LenticulumCore._log2π(typeof(fit)) + LinearAlgebra.logdet(C)) / 2 - ld
    return fit, complexity
end

function _polynomial_exact_statistics(f, msgs, ps)
    T = LenticulumCore._compute_eltype(float(eltype(ps.Θ)), ps, msgs)
    basis = _polynomial_basis(f, ps.Θ, T)
    c, J, C, ld = _polynomial_affine(f, ps; basis)
    b = _polynomial_belief(f, msgs, c, J, C, basis)
    fit, complexity = _polynomial_energies(f, c, J, C, ld, b)
    return fit, complexity, b.H
end

function Mycelium.local_free_energy(f::PolynomialFactor,msgs,ps,st)
    fit,complexity,H = _polynomial_exact_statistics(f,msgs,ps)
    return LenticulumCore.GradedEnergy((;fit,complexity,negentropy=-H)),st
end

"""
    Mycelium.factor_belief(f::PolynomialFactor, msgs, ps, st) -> PolynomialBelief
    Mycelium.belief_free_energy(f::PolynomialFactor, b::PolynomialBelief, ps, st)

The degree-one joint belief of `local_free_energy`, frozen, and the graded free energy at that
belief for the current `Θ`: `fit = E_b[r'Q⁻¹r]/2`, `complexity` the residual normaliser minus
`log|det J_out|`, `negentropy = -H(b)`. Its parameter derivative is the envelope gradient of the
Bethe free energy (LP-020). Same domain as `local_free_energy`: degree one, `branches=:single`.
"""
function Mycelium.factor_belief(f::PolynomialFactor, msgs, ps, st)
    T = LenticulumCore._compute_eltype(float(eltype(ps.Θ)), ps, msgs)
    basis = _polynomial_basis(f, ps.Θ, T)
    c, J, C, _ = _polynomial_affine(f, ps; basis)
    return _polynomial_belief(f, msgs, c, J, C, basis)
end
function Mycelium.belief_free_energy(f::PolynomialFactor, b::PolynomialBelief, ps, st)
    c, J, C, ld = _polynomial_affine(f, ps; basis = b.basis, check = false)
    length(b.z0) == size(J, 2) ||
        throw(DimensionMismatch("a PolynomialBelief needs $(size(J, 2)) coordinates"))
    fit, complexity = _polynomial_energies(f, c, J, C, ld, b)
    return LenticulumCore.GradedEnergy((;fit,complexity,negentropy=-b.H)),st
end
function _polynomial_game_messages(f,π,y)
    names = keys(f.dims)
    y isa NamedTuple || throw(ArgumentError("polynomial game: π belongs to the first channel; y must name all remaining channel beliefs"))
    keys(y) == Base.tail(names) || throw(ArgumentError("polynomial game observations must name remaining channels in channel order"))
    return merge(NamedTuple{(first(names),)}((π,)),y)
end
function LenticulumCore.free_energy(f::PolynomialFactor,π,y,ps,st)
    f.table.degree == 1 || throw(ArgumentError("nonlinear PolynomialFactor has no normalised branch law or exact game entropy"))
    return Mycelium.local_free_energy(f,_polynomial_game_messages(f,π,y),ps,st)
end
function LenticulumCore.entropy(f::PolynomialFactor,π,y,ps,st)
    f.table.degree == 1 || throw(ArgumentError("nonlinear PolynomialFactor has no normalised branch law or exact game entropy"))
    _,_,H = _polynomial_exact_statistics(f,_polynomial_game_messages(f,π,y),ps)
    return LenticulumCore.GradedEnergy((fit=zero(H),complexity=zero(H),negentropy=H)),st
end

Adapt.@adapt_structure PolynomialFactor
Adapt.@adapt_structure PolynomialModel
Adapt.adapt_structure(to, b::PolynomialBelief) = PolynomialBelief(
    Adapt.adapt(to, b.z0), b.free, Adapt.adapt(to, b.m), Adapt.adapt(to, b.S), b.H, Adapt.adapt(to, b.basis))
