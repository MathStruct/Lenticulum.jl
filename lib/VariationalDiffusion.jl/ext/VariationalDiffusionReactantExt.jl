# ---------------------------------------------------------------------------
# `NoisePredictor(model, schedule; ad = AutoReactant())`: the network's forward pass, its
# parameter VJP and its input Jacobian, each compiled once by Reactant (XLA) and cached per
# argument shape, with Enzyme as the differentiator inside the compiled program. For an
# `EnergyNetwork`, the gradient, Hessian-vector products and the mixed derivative likewise
# (nested Enzyme, forward over reverse).
#
# DifferentiationInterface has no Reactant backend, hence this separate extension. Inputs and
# outputs stay ordinary Julia arrays: the solvers in this package are CPU code that calls the
# network a few times per iteration, so each call moves its arguments to the device and the
# result back. That is cheap for the small models this package is about and keeps the solvers
# unchanged; time `t` is passed as a traced number, so a new `t` does not recompile.
# See `backends.md`.
# ---------------------------------------------------------------------------
module VariationalDiffusionReactantExt

using VariationalDiffusion: VariationalDiffusion, NoisePredictor, EnergyNetwork
using LuxCore: LuxCore
using ADTypes: AutoReactant, ReverseMode, ForwardOrReverseMode, mode
using Reactant: Reactant
const Enzyme = Reactant.Enzyme

mutable struct Compilation
    lock::ReentrantLock
    program::Any
end
Compilation() = Compilation(ReentrantLock(), nothing)

const COMPILED = Dict{Any,Compilation}()
const COMPILED_LOCK = ReentrantLock()

_dev(a) = Reactant.to_rarray(a)
_host(a::AbstractArray) = Array(a)
_host(a::Union{NamedTuple,Tuple}) = map(_host, a)
_host(a) = a
_shape(a::AbstractArray) = (typeof(a), size(a))
_shape(a) = typeof(a)

_fwd(pred, x, t, ps, st) = first(LuxCore.apply(pred.model, pred.input(x, t), ps, st))
_dot(pred, x, t, ps, st, w) = sum(vec(_fwd(pred, x, t, ps, st)) .* vec(w))   # shapes may differ (n×1 vs n)

function _vjp_ps(pred, x, t, ps, st, w)
    f(ps) = _dot(pred, x, t, ps, st, w)
    return only(Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), ps))
end

function _vjp_x(pred, x, t, ps, st, w)
    f(x) = _dot(pred, x, t, ps, st, w)
    return only(Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), x))
end

function _compiled(compile, key)
    entry = lock(COMPILED_LOCK) do
        get!(Compilation, COMPILED, key)
    end
    return lock(entry.lock) do
        entry.program === nothing && (entry.program = compile())
        entry.program
    end
end

function VariationalDiffusion.clear_reactant_cache!()
    lock(COMPILED_LOCK) do
        empty!(COMPILED)
    end
    return nothing
end

# Check on ordinary values before tracing. Test all calls because state updates can
# depend on the input. A private copy protects the caller from in-place state updates.
function _check_state(pred, x, t, ps, st)
    model = pred.model isa EnergyNetwork ? pred.model.model : pred.model
    y, next = LuxCore.apply(model, pred.input(x, t), ps, deepcopy(st))
    isequal(next, st) || throw(ArgumentError("stateful layers are not supported under Reactant"))
    return y
end

_dense(T, x) = collect(T.(x))
_time(::Type{T}, t::Number) where {T} = T(t)
_time(::Type{T}, t::AbstractArray) where {T} = _dense(T, t)
_trace_time(t::Number) = Reactant.ConcreteRNumber(t)
_trace_time(t::AbstractArray) = t

function _prepare(pred, x, t, ps, st, seeds)
    T = float(eltype(x))
    xd, td = _dense(T, x), _time(T, t)
    y = _check_state(pred, xd, td, ps, st)
    # Energy programs already prepare their weights and input directions explicitly.
    ws = pred.model isa EnergyNetwork ? map(w -> _dense(float(eltype(w)), w), seeds) :
                                        map(w -> _dense(eltype(y), w), seeds)
    return (xd, _trace_time(td), ps, st, ws...)
end

# Compile once per (function, predictor, argument shapes), independently for each key.
function _run(f, pred, x, t, ps, st, seeds...)
    dargs = map(_dev, _prepare(pred, x, t, ps, st, seeds))
    key = (f, pred, map(_shape, dargs))
    g = _compiled(() -> Reactant.@compile(f(pred, dargs...)), key)
    return g(pred, dargs...)
end

function VariationalDiffusion._apply(::AutoReactant, pred::NoisePredictor, x, t, ps, st)
    return (Array(_run(_fwd, pred, x, t, ps, st)), st)
end

function VariationalDiffusion._ad_vjp_params(::AutoReactant, pred::NoisePredictor, x, t, ps, st, w)
    return _host(_run(_vjp_ps, pred, x, t, ps, st, w))
end

VariationalDiffusion._jacobian_rows(ad::AutoReactant) = mode(ad) isa Union{ReverseMode,ForwardOrReverseMode}

# one compiled input-VJP, called once per output coordinate; dim Z is small here
function VariationalDiffusion._ad_jacobian(ad::AutoReactant, pred::NoisePredictor, x, t, ps, st)
    T = float(eltype(x))
    m = length(first(VariationalDiffusion._apply(ad, pred, x, t, ps, st)))
    J = zeros(T, m, length(x))
    for i in 1:m
        w = zeros(T, m)
        w[i] = 1
        J[i, :] = vec(Array(_run(_vjp_x, pred, x, t, ps, st, w)))
    end
    return J
end

# the free-coordinate block, one compiled input-VJP per free coordinate: row i of
# Σ_b w_b ∂ε(x_b)/∂x_b is the VJP with cotangent e_i w' (every column of X at once)
function VariationalDiffusion._ad_jacobian_block(ad::AutoReactant, pred::NoisePredictor, X, t, ps, st, idx, w)
    T = float(eltype(X))
    n = size(X, 1)
    J = zeros(T, length(idx), length(idx))
    for (a, i) in enumerate(idx)
        W = zeros(T, size(X))
        reshape(W, n, :)[i, :] .= w
        X̄ = Array(_run(_vjp_x, pred, X, t, ps, st, W))
        J[a, :] = vec(sum(reshape(X̄, n, :); dims = 2))[idx]
    end
    return J
end

function VariationalDiffusion._ad_vjp_input(ad::AutoReactant, pred::NoisePredictor, X, t, ps, st, W)
    return reshape(Array(_run(_vjp_x, pred, X, t, ps, st, reshape(W, size(X)))), size(X))
end


# --- energy-parametrised predictors: nested Enzyme inside the compiled program -------------
# Enzyme's forward-over-reverse fails on Julia code (energy_network.md §4) but is exact on the
# traced program, so every second derivative is forward mode over a compiled reverse gradient.
# The energy is weighted per column, Σ_b w_b E(x_b), so one program serves the plain gradient
# (w = 1) and the free-coordinate block (w the field's weights).
_ew(pred, x, t, ps, st, w) = sum(vec(first(LuxCore.apply(pred.model.model, pred.input(x, t), ps, st))) .* vec(w))
_ew_ps(ps, pred, x, t, st, w) = _ew(pred, x, t, ps, st, w)

_egrad(pred, x, t, ps, st, w) =
    Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(_ew), Enzyme.Const(pred), x, Enzyme.Const(t), Enzyme.Const(ps),
                    Enzyme.Const(st), Enzyme.Const(w))[2]
_egrad_ps(pred, x, t, ps, st, w) =
    first(Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(_ew_ps), ps, Enzyme.Const(pred), Enzyme.Const(x), Enzyme.Const(t),
                          Enzyme.Const(st), Enzyme.Const(w)))

# ∇²E v, column by column (x-direction v), and ∂_θ⟨∇ₓE, v⟩: the forward derivative in x of
# the x-gradient and of the θ-gradient
_ehvp(pred, x, t, ps, st, w, v) =
    only(Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(_egrad), Enzyme.Const(pred), Enzyme.Duplicated(x, v), Enzyme.Const(t),
                         Enzyme.Const(ps), Enzyme.Const(st), Enzyme.Const(w)))
_emixed(pred, x, t, ps, st, w, v) =
    only(Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(_egrad_ps), Enzyme.Const(pred), Enzyme.Duplicated(x, v),
                         Enzyme.Const(t), Enzyme.Const(ps), Enzyme.Const(st), Enzyme.Const(w)))

_ncols(x) = x isa AbstractVector ? 1 : prod(size(x)[2:end])
_ones(x, T) = ones(T, _ncols(x))

function VariationalDiffusion._energy_grad(::AutoReactant, pred::NoisePredictor{<:EnergyNetwork}, x, t, ps, st)
    T = float(eltype(x))
    return reshape(Array(_run(_egrad, pred, x, t, ps, st, _ones(x, T))), size(x))
end

function VariationalDiffusion._energy_hvp(::AutoReactant, pred::NoisePredictor{<:EnergyNetwork}, X, t, ps, st, W)
    T = float(eltype(X))
    V = _dense(T, reshape(W, size(X)))
    return reshape(Array(_run(_ehvp, pred, X, t, ps, st, _ones(X, T), V)), size(X))
end

# one compiled Hessian-vector product per coordinate; dim Z is small here
function VariationalDiffusion._energy_hessian(ad::AutoReactant, pred::NoisePredictor{<:EnergyNetwork}, x, t, ps, st)
    T = float(eltype(x))
    x = _dense(T, vec(x))
    n = length(x)
    H = zeros(T, n, n)
    for i in 1:n
        H[:, i] = VariationalDiffusion._energy_hvp(ad, pred, x, t, ps, st, T.(1:n .== i))
    end
    return (H .+ H') ./ 2
end

function VariationalDiffusion._energy_mixed(::AutoReactant, pred::NoisePredictor{<:EnergyNetwork}, x, t, ps, st, w)
    T = float(eltype(x))
    V = _dense(T, reshape(w, size(x)))
    return _host(_run(_emixed, pred, x, t, ps, st, _ones(x, T), V))
end

end
