# ---------------------------------------------------------------------------
# Proximal Diffusion Models (Fang, Díaz, Buchanan & Sulam, arXiv:2507.08956).
#
# Score-based diffusion discretises the reverse SDE *forwards* and needs ∇log p_t. ProxDM
# discretises it *backwards* and needs the proximal map of -log p_t instead:
#
#     prox_{-λ log p_t}(v) = argmin_u ½‖u - v‖² - λ log p_t(u)
#
# learned as f_θ(v; t, λ) = v - √λ ε_θ(v; t, λ) by "proximal matching". Three things here:
#
#   1. the interface `proximal(p, v, t, λ, ps, st)`, with a Lux wrapper (`ProxNetwork`) and an
#      exact oracle for Gaussian mixtures (`MixtureProx`);
#   2. the sampler, Algorithm 1 (PDA and PDA-hybrid);
#   3. deterministic proximal inference for the implicit learner: half-quadratic splitting
#      between the prior's prox and the clamp's prox (`prox_infer`), and the training loss.
#
# See `proxdm.md` and `ProxDM and Proximal Alternatives.md`.
# ---------------------------------------------------------------------------

"""
    AbstractProximalPredictor

Anything that can evaluate ``\\operatorname{prox}_{-\\lambda\\log p_t}(v)`` through
[`proximal`](@ref)`(p, v, t, λ, ps, st) -> (u, st)`.
"""
abstract type AbstractProximalPredictor end

"""
    proximal(p, v, t, λ, ps, st) -> (u, st)

``\\operatorname{prox}_{-\\lambda\\log p_t}(v) = \\arg\\min_u \\tfrac12\\lVert u-v\\rVert^2-\\lambda\\log p_t(u)``:
a MAP denoiser at level `t` with regularisation `λ`. Its optimality condition is
``u - v = \\lambda\\nabla\\log p_t(u)`` — a backward (implicit) gradient step.
"""
function proximal end

"""
    ProxNetwork(model, schedule; input = (v, t, λ) -> (v, t, λ), ad = nothing)

A learned proximal operator in ProxDM's parametrisation
``f_\\theta(v; t, \\lambda) = v - \\sqrt\\lambda\\,\\varepsilon_\\theta(v; t, \\lambda)``: the network predicts the
normalised residual of the prox, conditioned on **two** scalars, ``t`` and ``\\lambda``. `model` is
any Lux layer; `input` adapts ``(v, t, \\lambda)`` to what it expects. Parameters are the model's.
Train it with [`proximal_matching_loss`](@ref).

`ad` is an ADTypes backend (`AutoZygote()`, …; load DifferentiationInterface and the backend)
for the derivatives the adjoint of [`prox_infer`](@ref) needs: the parameter VJP, which has no
other route, and the input VJP, which otherwise falls back to finite differences.
"""
struct ProxNetwork{L,S<:AbstractNoiseSchedule,F,A} <: LuxCore.AbstractLuxWrapperLayer{:model}
    model::L
    schedule::S
    input::F
    ad::A
end
ProxNetwork(model, schedule::AbstractNoiseSchedule; input = (v, t, λ) -> (v, t, λ), ad = nothing) =
    ProxNetwork(model, schedule, input, ad)

function proximal(p::ProxNetwork, v, t, λ, ps, st)
    ε̂, st = LuxCore.apply(p.model, p.input(v, t, λ), ps, st)
    return (v .- sqrt(λ) .* ε̂, st)
end

"""
    MixtureProx(mixture::GaussianMixtureEps; tol = 1e-10, maxiters = 100)

The **exact** proximal operator of ``-\\log p_t`` for the Gaussian-mixture data distribution of
[`GaussianMixtureEps`](@ref), by a Newton solve with backtracking on the prox objective. It plays
the role a perfectly trained `ProxNetwork` would, so samplers and proximal inference can be
checked against arithmetic. Uses ``\\nabla\\log p_t`` directly (not ``\\varepsilon/\\sigma_t``), so it is
valid at ``t = 0``. Where ``-\\log p_t`` is not convex the prox can be multivalued; the solve
returns the local minimiser it reaches from ``v``, taking a modified Newton step (curvature
magnitudes) where ``I - \\lambda\\nabla^2\\log p_t`` is indefinite and escaping negative curvature at
stationary points. The escape direction is chosen deterministically from the primal
Hessian and has zero tangent. Derivatives follow the selected local branch. Throws if the iteration or line search fails; no global minimum is promised.
"""
# The residual test is floored at a multiple of eps of the working type: the default tol = 1e-10 is
# below Float32 rounding, which the residual of a Float32 prox cannot reach (Q24).
const _ROUNDING_TOL = 64

struct MixtureProx{G<:GaussianMixtureEps,T<:Real} <: AbstractProximalPredictor
    mixture::G
    tol::T
    maxiters::Int
end
MixtureProx(m::GaussianMixtureEps; tol = 1e-10, maxiters::Integer = 100) = MixtureProx(m, float(tol), Int(maxiters))

# ∇log p_t and its Hessian, straight from the mixture: -ū and -(I/v - Σ γ_j u_j (u_j - ū)ᵀ)
function _mixture_grad_hess(l::GaussianMixtureEps, x, t, μ)
    p = _mixture_parts(l, x, t, μ)
    ū = p.U * p.γ
    n = length(x)
    H = .-(Matrix{eltype(ū)}(I, n, n) ./ p.v .- (p.U .* p.γ') * (p.U .- ū)')
    return (.-ū, H)
end

# Where K = I - λ∇²log p_t is indefinite, Newton's step is no descent direction. Steepest descent
# (-r) zigzags across the stiff direction of a non-convex valley (P35: hundreds of iterations at
# condition ≈ 200). Instead scale r by the eigenvalue magnitudes, floored at √eps·max|κ|
# (Nocedal & Wright §3.4): d = -V |Κ|⁻¹ Vᵀ r, so dot(r, d) < 0 whenever r ≠ 0. The scaling is
# taken on primal values: ForwardDiff's eigen rule divides by eigenvalue gaps (NaN partials at a
# repeated eigenvalue), and the derivative of the answer comes from the last steps, which are
# Newton steps on a positive definite K.
function _modified_newton_direction(K, r)
    E = LinearAlgebra.eigen(Symmetric(LenticulumCore.stop_gradient(Matrix(K))))
    κ = abs.(E.values)
    κmin = sqrt(eps(eltype(κ))) * max(one(eltype(κ)), maximum(κ))
    return -(E.vectors * ((E.vectors' * r) ./ max.(κ, κmin)))
end

# Use the projection of the first represented coordinate onto the lowest eigenspace.
# The eigenspace and sign are independent of dual seeds and of the choice of eigenbasis.
function _escape_direction(E)
    κ = first(E.values)
    T = typeof(κ)
    atol = length(E.values) * eps(T) * max(one(T), maximum(abs, E.values))
    n = searchsortedlast(E.values, κ + atol)
    V = view(E.vectors, :, 1:n)
    j = findfirst(row -> norm(row) > sqrt(eps(T)), eachrow(V))
    d = V * view(V, j, :)
    return d / norm(d)
end

function proximal(p::MixtureProx, v, t, λ, ps, st)
    l = p.mixture
    obj(u) = sum(abs2, u .- v) / 2 - λ * mixture_logdensity(l, u, t, ps)
    # the size of the terms obj sums, for its rounding: f can be small while λ log p_t is not
    function objscale(u)
        m = _mixture_parts(l, u, t, ps.μ)
        return sum(abs2, u .- v) / 2 + abs(λ) * (abs(maximum(m.ℓ)) + abs(sum(log.(2π .* _vec(m.v, length(u))))) / 2)
    end
    # the iterate in the promotion of the arguments and the model's types from the start (Q4), so it
    # does not change type in the loop when v is narrower than the model (Q24)
    R₀ = float(promote_type(eltype(v), eltype(ps.μ), eltype(t), typeof(λ), eltype(l.logw), typeof(l.s),
                            typeof(alpha(l.schedule, first(t)))))
    u = R₀.(v)
    for _ in 1:(p.maxiters)
        g, H = _mixture_grad_hess(l, u, t, ps.μ)
        r = u .- v .- λ .* g                                  # optimality residual
        K = Symmetric(Matrix{eltype(u)}(I, length(u), length(u)) .- λ .* H)
        R = eltype(r)                                         # the constants below in r's type (Q24)
        rp = LenticulumCore.stop_gradient(r)
        up = LenticulumCore.stop_gradient(u)
        T = eltype(rp)
        curvature = zero(T)
        if norm(rp) ≤ max(p.tol, _ROUNDING_TOL * eps(T)) * (1 + norm(up))
            E = LinearAlgebra.eigen(Symmetric(LenticulumCore.stop_gradient(Matrix(K))))
            minimum(E.values) > 0 && return (u, st)
            iszero(minimum(E.values)) && error("MixtureProx cannot certify a flat stationary point")
            # A zero residual is also possible at a maximum or saddle. Take a descent
            # direction of negative curvature instead of accepting that stationary point.
            curvature = first(E.values)
            d = _escape_direction(E)
            dot(rp, d) > 0 && (d = -d)
        elseif isposdef(K)
            d = -(K \ r)
        else
            d = _modified_newton_direction(K, r)
        end
        η, f0 = one(R), obj(u)
        while obj(u .+ η .* d) > f0 - R(1e-4) * (η * abs(dot(r, d)) + η^2 * abs(curvature))
            # Near a minimum, objective differences can round flat before the
            # residual reaches tolerance. Accept a Newton step within roundoff
            # only if an independently recomputed optimality residual decreases.
            candidate = u .+ η .* d
            if isposdef(K) && obj(candidate) ≤ f0 + 8eps(T) * (1 + abs(f0) + objscale(u))
                gc, _ = _mixture_grad_hess(l, candidate, t, ps.μ)
                norm(candidate .- v .- λ .* gc) < norm(r) && break
            end
            η /= 2
            η > R(1e-10) || error("MixtureProx line search failed to find a local minimiser")
        end
        u = u .+ η .* d
    end
    error("MixtureProx exceeded maxiters=$(p.maxiters) without a local minimiser")
end

# --- 2. the sampler: Algorithm 1 -------------------------------------------------

"""
    proxdm_sample([F,] p, schedule, x, ps, st; steps = 50, scheme = :pda, rng = Random.default_rng(),
                  T = 1.0) -> (x₀, st)

ProxDM's sampler (Fang et al., Algorithm 1), started from `x` (pure noise for the full reverse
process). With ``\\gamma_k = \\int_{t_{k-1}}^{t_k}\\beta(s)\\,ds`` on a uniform grid ``0 = t_0 < \\dots < t_N = T``:

- **PDA** (backward Euler): ``X_{k-1} = \\operatorname{prox}_{-\\frac{2\\gamma_k}{2-\\gamma_k}\\log p_{t_{k-1}}}\\bigl(\\tfrac{2}{2-\\gamma_k}(X_k + \\sqrt{\\gamma_k}\\,z_k)\\bigr)``, which needs ``\\gamma_k < 2``;
- **PDA-hybrid** (`scheme = :hybrid`): ``X_{k-1} = \\operatorname{prox}_{-\\gamma_k\\log p_{t_{k-1}}}\\bigl((1+\\tfrac12\\gamma_k)X_k + \\sqrt{\\gamma_k}\\,z_k\\bigr)``, no step-size limit.
- **Trapezoidal** (`scheme = :trapezoidal`, second order): the drift averaged over both ends,
  ``X_{k-1} = X_k + \\tfrac{\\gamma_k}2\\bigl[(\\tfrac12X_k + s_k) + (\\tfrac12X_{k-1} + s_{k-1})\\bigr] + \\sqrt{\\gamma_k}\\,z_k``, i.e.
  ``X_{k-1} = \\operatorname{prox}_{-\\frac{2\\gamma_k}{4-\\gamma_k}\\log p_{t_{k-1}}}\\bigl(\\tfrac{(1+\\gamma_k/4)X_k + (\\gamma_k/2)s_k + \\sqrt{\\gamma_k}z_k}{1-\\gamma_k/4}\\bigr)``,
  which needs ``\\gamma_k < 4``. The explicit score ``s_k = \\nabla\\log p_{t_k}(X_k)`` costs nothing: the
  previous prox returned ``X_k = \\operatorname{prox}_\\lambda(v)``, and its optimality condition gives
  ``s_k = (X_k - v)/\\lambda``. The first step is a hybrid step, which supplies the first score.
  Still one prox call per step.

PDA and hybrid follow from discretising the drift of the reverse VP-SDE at the *new* point
(hybrid: the score term only), which turns each step into a proximal step; they are first order
in the step (the spread converges like ``1/N``), the trapezoidal scheme second order. Unlike
score-based samplers the last step denoises *after* adding noise, so no final denoising step is
needed. `hybrid = true` is the old spelling of `scheme = :hybrid`.

The sampler works in the floating type `F`, by default the input's (`float(eltype(x))`): `x`, the
time grid, the step sizes and the noise are in `F`, whatever the schedule's type, and each prox's
result is converted to `F`. The prox itself computes in the promotion of its arguments and the
model's parameters, so a Float32 sample of a Float64 model is Float32 but its arithmetic is not;
build the schedule and the model in Float32 for Float32 throughout.
"""
proxdm_sample(p, s::AbstractNoiseSchedule, x, ps, st; kwargs...) =
    proxdm_sample(float(eltype(x)), p, s, x, ps, st; kwargs...)

function proxdm_sample(::Type{F}, p, s::AbstractNoiseSchedule, x₀, ps, st; steps::Integer = 50, hybrid::Bool = false,
                       scheme::Symbol = hybrid ? :hybrid : :pda, rng::AbstractRNG = Random.default_rng(),
                       T = 1.0) where {F<:Real}
    scheme in (:pda, :hybrid, :trapezoidal) || throw(ArgumentError("scheme must be :pda, :hybrid or :trapezoidal, got :$scheme"))
    ts = range(zero(F), F(T); length = steps + 1)     # the grid, the step sizes and x in F (Q24)
    x = F.(x₀)                                        # a new binding, so x is inferred as F's array
    score = nothing                                   # ∇log p_t at x, once a prox has returned it
    for k in steps:-1:1
        γ = F(integrated_beta(s, ts[k + 1]) - integrated_beta(s, ts[k]))
        z = randn(rng, F, size(x))
        if scheme === :trapezoidal && score !== nothing
            γ < 4 || throw(ArgumentError("the trapezoidal scheme needs γ_k < 4 (got $γ at step $k); use more steps"))
            λ = (γ / 2) / (1 - γ / 4)
            v = ((1 + γ / 4) .* x .+ (γ / 2) .* score .+ sqrt(γ) .* z) ./ (1 - γ / 4)
            x, st = _sample_proximal(F, p, v, ts[k], λ, ps, st)
            score = (x .- v) ./ λ                     # the prox's optimality condition
        elseif scheme !== :pda                        # hybrid, and the trapezoidal scheme's first step
            v = (1 + γ / 2) .* x .+ sqrt(γ) .* z
            x, st = _sample_proximal(F, p, v, ts[k], γ, ps, st)
            score = (x .- v) ./ γ
        else
            γ < 2 || throw(ArgumentError("PDA needs γ_k < 2 (got $γ at step $k); use more steps or hybrid = true"))
            x, st = _sample_proximal(F, p, (2 / (2 - γ)) .* (x .+ sqrt(γ) .* z), ts[k], 2γ / (2 - γ), ps, st)
        end
    end
    return (x, st)
end

# The prox computes in the promotion of its inputs and the model's types (Q4); the sampler keeps
# its state in F, so a Float64 model under a Float32 sampler is rounded once per step.
function _sample_proximal(::Type{F}, p, v, t, λ, ps, st) where {F}
    u, st = proximal(p, v, t, λ, ps, st)
    return (eltype(u) === F ? u : F.(u), st)
end

# --- 3. proximal inference for the implicit learner, and training -----------------

"""
    prox_infer(p, z₀, ρ, t, ps, st; λ = 0.01, z_init = z₀, maxiters = 500, tol = nothing,
               linsolve = DenseSolve()) -> (ImplicitSolution, st)

Deterministic inference for the implicit learner with a **proximal** prior instead of a score:
half-quadratic splitting between the prior's prox at level `t` and the clamp's prox,

```math
u \\leftarrow \\operatorname{prox}_{-\\lambda\\log p_t}(w),\\qquad
w_i \\leftarrow \\frac{u_i/\\lambda + \\rho_i^2 z_{0,i}}{1/\\lambda + \\rho_i^2}\\quad(\\rho_i<\\infty),\\qquad
w_i \\leftarrow z_{0,i}\\quad(\\rho_i=\\infty).
```

A fixed point ``(u, w)`` is a stationary point of
``-\\log p_t(u) + \\tfrac1{2\\lambda}\\lVert u-w\\rVert^2 + \\tfrac12\\lVert P(w - z_0)\\rVert^2`` — the
relaxed problem whose ``\\lambda\\to0`` limit is the implicit learner's (`Deterministic
Relaxation.md`); this is the plug-and-play / DiffPIR splitting. Picard tests the norm of the
fixed-point residual at the current `w` against `tol * (1 + norm(w))`. `tol` defaults to
``\\max(10^{-9}, 30\\,\\epsilon)`` of the arithmetic, as for [`implicit_infer`](@ref) ([`default_tolerance`](@ref)). Hard clamps are exact.
Returns `w` as `z` and the primal norm `norm(u - w)` as the splitting gap in `residual`.
The solver reports `stable` as `true` when converged, without assessing stability.
Negative precisions and nonpositive or nonfinite `λ` raise an `ArgumentError`.
Zero precision leaves a coordinate unanchored.

Its derivative is [`prox_pullback`](@ref), which is also the `ChainRulesCore.rrule` of this
function. That rule differentiates the solution with respect to `z₀`, finite entries of
`ρ`, and `ps`. It treats the proximal predictor `p`, noise level `t`, model state `st`
and solver options as fixed. `linsolve` selects the adjoint's linear solver.
"""
function prox_infer(p, z₀, ρ, t, ps, st; λ = 0.01, z_init = z₀, maxiters::Integer = 500, tol = nothing,
                    linsolve::AbstractLinearSolve = DenseSolve())
    isfinite(λ) && λ > 0 || throw(ArgumentError("prox_infer needs λ to be finite and positive"))
    any(<(0), ρ) && throw(ArgumentError("prox_infer needs nonnegative precisions"))
    hard = isinf.(ρ)
    free = .!hard
    w₀ = float.(copy(z_init)); w₀[hard] .= z₀[hard]
    uref, stref = _prox_cells(p, w₀, t, λ, ps, st)
    ρ² = ρ[free] .^ 2
    targets = ρ² .* z₀[free]
    weights = 1 / λ .+ ρ²
    function residual(w)
        u, next_state = proximal(p, w, t, λ, ps, stref[])
        uref[] = u
        stref[] = next_state
        next = similar(w)
        next[hard] .= z₀[hard]
        next[free] .= (u[free] ./ λ .+ targets) ./ weights
        return w .- next
    end
    bound = tol === nothing ? _prox_tolerance(p, w₀, ps) : tol
    tolerance = ImplicitSolvers.Tolerance(; atol = bound, rtol = bound)
    w, report = ImplicitSolvers.solve_root(residual, w₀, ImplicitSolvers.Picard(; damping = 1);
                                          tol = tolerance, maxiters = Int(maxiters))
    gap = norm(ImplicitSolvers.primal.(uref[] .- w))
    return (ImplicitSolution(w, gap, report.iterations, report.converged, report.converged), stref[])
end

# `default_tolerance` for a prox, whose arithmetic is that of the coarser of its state and parameters: a network's
# rounding follows the parameters even where the state is wider.
function _prox_tolerance(w, ps)
    e = Float64(eps(float(eltype(w))))
    Tp = _coarsest_type(ps)
    return max(1e-9, 30 * (Tp === nothing ? e : max(e, Float64(eps(Tp)))))
end
_prox_tolerance(p, w, ps) = _prox_tolerance(w, ps)
# `MixtureProx` iterates in the promotion of both, so parameters narrower than the state do not limit it
_prox_tolerance(::MixtureProx, w, ps) = max(1e-9, 30 * Float64(eps(float(eltype(w)))))

_prox_cells(p, w, t, λ, ps, st) = (Ref{Any}(w), Ref{Any}(st))

# These dense host iterates keep their type throughout Picard: each residual subtracts
# two vectors of that type. Other arrays can change type when copied or when the solver
# allocates its buffers. Keep an untyped cell whenever a proximal result can change type
# (LP-109). The type of u can depend on the state, so check the state first.
function _prox_cells(p, w::Vector{<:Union{Float32,Float64}}, t, λ, ps, st)
    R = Base.promote_op(proximal, typeof(p), typeof(w), typeof(t), typeof(λ), typeof(ps), typeof(st))
    R <: Tuple{Any,typeof(st)} || return Ref{Any}(w), Ref{Any}(st)
    return (R <: Tuple{typeof(w),Any} ? Ref(w) : Ref{Any}(w)), Ref(st)
end

"""
    proximal_matching_loss(p::ProxNetwork, x_t, t, λ, ε, ζ, ps, st) -> (ℓ, st)

One sample of ProxDM's training objective (their Eq. 9):
``\\ell_{PM}\\bigl(\\varepsilon_\\theta(x_t + \\sqrt\\lambda\\,\\varepsilon; t, \\lambda), \\varepsilon; \\zeta\\bigr)`` with
``\\ell_{PM}(a, b; \\zeta) = 1 - \\exp\\bigl(-\\lVert a-b\\rVert^2/(d\\zeta^2)\\bigr)``. As ``\\zeta\\to0`` its minimiser is
the prox (a MAP denoiser), where the squared loss would give the MMSE denoiser. Shrink ``\\zeta``
during training. `x_t` is a sample of ``p_t``, `ε` a fresh standard normal.
"""
function proximal_matching_loss(p::ProxNetwork, x_t, t, λ, ε, ζ, ps, st)
    ε̂, st = LuxCore.apply(p.model, p.input(x_t .+ sqrt(λ) .* ε, t, λ), ps, st)
    d = length(ε)
    return (1 - exp(-sum(abs2, ε̂ .- ε) / (d * ζ^2)), st)
end

# --- 4. the adjoint of proximal inference -------------------------------------------

"""
    prox_vjp_input(p, v, t, λ, ps, st, y) -> v̄

``(\\partial_v \\operatorname{prox}_{-\\lambda\\log p_t}(v))^\\top y``. Exact for [`MixtureProx`](@ref) (the
implicit function theorem on the prox's optimality condition: ``(I - \\lambda\\nabla^2\\log p_t(u))^{-1}y``);
through `ad` for a [`ProxNetwork`](@ref); by central differences otherwise.
"""
prox_vjp_input(p, v, t, λ, ps, st, y) = prox_jacobian(p, v, t, λ, ps, st)' * y

"""
    prox_vjp_params(p, v, t, λ, ps, st, y) -> ps̄

``(\\partial_\\theta \\operatorname{prox}_{-\\lambda\\log p_t}(v))^\\top y``, shaped like `ps`. Exact for
[`MixtureProx`](@ref); through `ad` for a [`ProxNetwork`](@ref).
"""
prox_vjp_params(p, v, t, λ, ps, st, y) = throw(ArgumentError(
    "prox_vjp_params has no method for $(typeof(p)): implement it, or use a ProxNetwork with an AD backend"))

"""
    prox_jacobian(p, v, t, λ, ps, st) -> Matrix

The input Jacobian of the prox at `v`. Exact for [`MixtureProx`](@ref); through `ad` for a
[`ProxNetwork`](@ref); central differences (step ``10^{-6}(1 + \\lVert v\\rVert_\\infty)``) otherwise.
"""
function prox_jacobian(p, v, t, λ, ps, st)
    v = float.(collect(v))
    T = eltype(v)
    h = _fd_step(maximum(abs, v; init = zero(T)), T)
    return _fd_columns(eachindex(v), T) do j
        e = h .* (eachindex(v) .== j)
        fp = first(proximal(p, v .+ e, t, λ, ps, st))
        fm = first(proximal(p, v .- e, t, λ, ps, st))
        return vec(fp .- fm) ./ (2h)
    end
end

# MixtureProx: u - v = λ g(u; μ) with g = ∇log p_t, so du = K⁻¹(dv + λ ∂g/∂μ dμ), K = I - λ∇²log p_t(u),
# which is symmetric. (∂g/∂μ_j)ᵀ q = -α γ_j [-q/v_t + u_j (u_j - ū)ᵀ q], the ε formula of
# `epsilon_vjp_params` without the factor σ_t, so it holds at t = 0 too.
function _prox_K(p::MixtureProx, v, t, λ, ps, st)
    u, _ = proximal(p, v, t, λ, ps, st)
    _, H = _mixture_grad_hess(p.mixture, u, t, ps.μ)
    return (u, Symmetric(Matrix{eltype(u)}(I, length(u), length(u)) .- λ .* (H .+ H') ./ 2))
end
prox_jacobian(p::MixtureProx, v, t, λ, ps, st) = inv(last(_prox_K(p, v, t, λ, ps, st)))
prox_vjp_input(p::MixtureProx, v, t, λ, ps, st, y) = last(_prox_K(p, v, t, λ, ps, st)) \ y
function prox_vjp_params(p::MixtureProx, v, t, λ, ps, st, y)
    u, K = _prox_K(p, v, t, λ, ps, st)
    q = K \ y
    m = _mixture_parts(p.mixture, u, t, ps.μ)
    ū = m.U * m.γ
    c = (m.U .- ū)' * q
    return (μ = (-λ * m.a) .* ((.-q ./ m.v) .* m.γ' .+ m.U .* (m.γ .* c)'),)
end

# ProxNetwork: prox(v) = v - √λ ε̂(v), so the VJPs are y - √λ (∂ε̂/∂v)ᵀy and -√λ (∂ε̂/∂θ)ᵀy
prox_vjp_input(p::ProxNetwork, v, t, λ, ps, st, y) =
    p.ad === nothing ? prox_jacobian(p, v, t, λ, ps, st)' * y : y .- sqrt(λ) .* _prox_ad_vjp_input(p.ad, p, v, t, λ, ps, st, y)
prox_jacobian(p::ProxNetwork, v, t, λ, ps, st) =
    p.ad === nothing ? invoke(prox_jacobian, Tuple{Any,Any,Any,Any,Any,Any}, p, v, t, λ, ps, st) :
    I - sqrt(λ) .* _prox_ad_jacobian(p.ad, p, v, t, λ, ps, st)
function prox_vjp_params(p::ProxNetwork, v, t, λ, ps, st, y)
    p.ad === nothing && throw(ArgumentError(
        "prox_vjp_params needs an AD backend: ProxNetwork(model, schedule; input, ad = AutoZygote()), " *
        "with DifferentiationInterface and the backend package loaded"))
    return _scale(-sqrt(λ), _prox_ad_vjp_params(p.ad, p, v, t, λ, ps, st, y))
end
_scale(a, x::NamedTuple) = map(xi -> _scale(a, xi), x)
_scale(a, x::AbstractArray) = a .* x
_scale(a, x::Real) = a * x

# the extension adds methods for ADTypes backends
_prox_ad_vjp_input(ad, p, v, t, λ, ps, st, y) = _no_prox_ad(ad)
_prox_ad_vjp_params(ad, p, v, t, λ, ps, st, y) = _no_prox_ad(ad)
_prox_ad_jacobian(ad, p, v, t, λ, ps, st) = _no_prox_ad(ad)
_no_prox_ad(ad) = throw(ArgumentError(
    "ad = $(ad) given, but no extension implements it: load DifferentiationInterface (and the backend package)."))

"""
    prox_pullback(p, sol, z₀, ρ, t, z̄, ps, st; λ = 0.01, linsolve = DenseSolve())
        -> (z₀ = z̄₀, ρ = ρ̄, ps = ps̄)

Reverse-mode derivative of [`prox_infer`](@ref)'s answer ``w^\\star(z_0, \\rho, \\theta)`` by the
adjoint method; `λ` and `t` must be the ones inference used. The fixed point of the splitting
satisfies, on the coordinates that are not hard-clamped (``F``),

```math
w_F = a\\odot\\operatorname{prox}(w)_F + (1-a)\\odot z_{0,F},\\qquad a_i = \\frac1{1+\\lambda\\rho_i^2},
```

and ``w_C = z_{0,C}`` on the clamped ones. With ``D`` the prox's input Jacobian at ``w`` and
``u = \\operatorname{prox}(w)``, solve once

```math
(I - \\operatorname{diag}(a)\\,D_{FF})^\\top\\mu = \\bar z_F,\\qquad y = (a\\odot\\mu \\text{ on } F,\\ 0 \\text{ on } C),
```

and read off every gradient:

| w.r.t. | cotangent |
|---|---|
| parameters ``\\theta`` | ``(\\partial_\\theta\\operatorname{prox})^\\top y`` (via [`prox_vjp_params`](@ref)) |
| hard-clamped inputs ``z_{0,C}`` | ``\\bar z_C + (D^\\top y)_C`` |
| soft and free targets ``z_{0,F}`` | ``(1-a)\\odot\\mu`` |
| precisions ``\\rho_F`` | ``-2\\lambda\\rho_F\\odot a^2\\odot(u_F - z_{0,F})\\odot\\mu`` |

`KrylovSolve()` runs shared GMRES on prox vector-Jacobian products. `DenseSolve()` forms
``D`` ([`prox_jacobian`](@ref)) and solves with the shared dense solver. Throws if `sol` did not
converge. See `proxdm.md` §5.
The dense adjoint raises an `ArgumentError` at a singular or nearly singular primal free block.
"""
function prox_pullback(p, sol::ImplicitSolution, z₀, ρ, t, z̄, ps, st; λ = 0.01,
                       linsolve::AbstractLinearSolve = DenseSolve())
    sol.converged || throw(ArgumentError("prox_pullback: the solve did not converge, so there is no fixed point to differentiate"))
    w = sol.z
    n = length(w)
    T = float(promote_type(eltype(w), eltype(z̄)))
    F = findall(!isinf, ρ)
    C = findall(isinf, ρ)
    a = 1 ./ (1 .+ λ .* T.(ρ[F]) .^ 2)
    μ = _prox_adjoint(linsolve, p, w, t, λ, ps, st, F, a, T.(z̄[F]))
    y = zeros(T, n)
    y[F] .= a .* μ
    z̄₀ = zeros(T, n)
    z̄₀[F] .= (1 .- a) .* μ
    if !isempty(C)
        q = prox_vjp_input(p, w, t, λ, ps, st, y)
        z̄₀[C] .= z̄[C] .+ q[C]
    end
    ρ̄ = zeros(T, n)
    if any(>(0), ρ[F])
        u, _ = proximal(p, w, t, λ, ps, st)
        ρ̄[F] .= -2λ .* ρ[F] .* a .^ 2 .* (u[F] .- z₀[F]) .* μ
    end
    ps̄ = _hasparams(ps) ? prox_vjp_params(p, w, t, λ, ps, st, y) : ps
    return (z₀ = z̄₀, ρ = ρ̄, ps = ps̄)
end

function _prox_adjoint(ls::DenseSolve, p, w, t, λ, ps, st, F, a, b)
    D = prox_jacobian(p, w, t, λ, ps, st)
    A = I - Diagonal(a) * D[F, F]
    if !isempty(F)
        primal = LenticulumCore.stop_gradient(Matrix(A))
        κ = LinearAlgebra.cond(primal, 1)
        _near_singular(κ, eltype(primal)) && throw(ArgumentError(
            "prox_pullback: the free-block Jacobian is singular or nearly so at the solution (cond₁ = $κ), " *
            "where the implicit function theorem does not apply"))
    end
    return _dense_adjoint_solve(ls, A', b)
end

function _prox_adjoint(ls::KrylovSolve, p, w, t, λ, ps, st, F, a, b)
    ls.method === :minres && throw(ArgumentError(
        "KrylovSolve(method = :minres) requires a symmetric system; ProxDM uses GMRES"))
    y = zeros(eltype(b), length(w))
    function vjp(μ)                                  # (Dᵀ y)_F with y = a⊙μ on F
        fill!(y, 0)
        y[F] .= a .* μ
        return prox_vjp_input(p, w, t, λ, ps, st, y)[F]
    end
    μ, report = ImplicitSolvers.fixed_point_adjoint(vjp, b, _shared_solver(ls); tol = _linear_tolerance(ls))
    report.converged || @warn "prox_pullback: GMRES stopped after $(report.iterations) Arnoldi steps without reaching rtol = $(ls.rtol); the gradient is approximate"
    return μ
end

# --- 5. as a factor's inversion ------------------------------------------------------

"""
    ProxDM(prox; t = 0.005, λ = 0.01, tol = nothing, maxiters = 500, linsolve = DenseSolve(),
           nodes = nothing)

Proximal inference ([`prox_infer`](@ref)) as a [`DiffusionFactor`](@ref)'s inversion, in place
of [`REDDiff`](@ref) or [`ImplicitProx`](@ref):

```julia
f = DiffusionFactor((x = 1, y = 1), pred; prox = ProxDM(MixtureProx(mixture)))
ps, st = LuxCore.setup(rng, f)          # (predictor = …, prox = …), two parameter trees
```

`prox` is the proximal predictor ([`MixtureProx`](@ref), a [`ProxNetwork`](@ref), or any
[`AbstractProximalPredictor`](@ref)); `t` and `λ` are the prox's noise level and the
splitting's coupling. Inversion runs `prox_infer` on the factor's state space with the
polarity's precisions (`Inf` = hard clamp), warm-started at the incoming points, and returns a
`DiracBelief` on the target; [`implicit_solution`](@ref) returns the report and
[`implicit_factor_pullback`](@ref) the backward pass (through [`prox_pullback`](@ref), with
`linsolve`). `tol = nothing` is the default tolerance of `prox_infer`.

**Two parameter trees.** The factor keeps its `NoisePredictor`, which the free energy's score
summand needs; the prox is a second model with its own parameters. The factor's parameters and
states are therefore `(predictor = …, prox = …)`, and the inversion reads only `prox`. A
`ProxNetwork` must be a Lux layer; a `MixtureProx` gets `(μ = …,)`.

`nodes` (a [`FieldNodes`](@ref) of the factor's dimension) fix the score summand of the free
energy, as for `ImplicitProx` with ``\\lambda = 1``; by default 8 nodes from `Xoshiro(0)`.
"""
struct ProxDM{P,T<:Real,L<:AbstractLinearSolve,N}
    prox::P
    t::T
    λ::T
    tol::Union{T,Nothing}
    maxiters::Int
    linsolve::L
    nodes::N
end
function ProxDM(prox; t = nothing, λ = nothing, tol = nothing, maxiters::Integer = 500,
                linsolve::AbstractLinearSolve = DenseSolve(), nodes::Union{Nothing,FieldNodes} = nothing)
    T = promote_type(map(x -> x === nothing ? Union{} : typeof(float(x)), (t, λ, tol))...)
    T === Union{} && (T = Float64)
    t = T(t === nothing ? 0.005 : t)
    λ = T(λ === nothing ? 0.01 : λ)
    tol = tol === nothing ? nothing : T(tol)
    return ProxDM(prox, t, λ, tol, Int(maxiters), linsolve, nodes)
end

# MixtureProx is not a Lux layer, but a factor has to set it up: its parameters are the means
LuxCore.initialparameters(::AbstractRNG, p::MixtureProx) = (μ = copy(p.mixture.μ₀),)
LuxCore.initialstates(::AbstractRNG, ::MixtureProx) = NamedTuple()
LuxCore.parameterlength(p::MixtureProx) = length(p.mixture.μ₀)
LuxCore.statelength(::MixtureProx) = 0
