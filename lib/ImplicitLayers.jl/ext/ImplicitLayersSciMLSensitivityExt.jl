module ImplicitLayersSciMLSensitivityExt
using ImplicitLayers: ImplicitLayers as IL
using LuxCore: LuxCore
using LenticulumCore: LenticulumCore as LC
using SciMLBase: ODEProblem, solve, successful_retcode
using SciMLSensitivity: ForwardDiffSensitivity

function IL._flow(f, u, ps, st, t0, t1, itg::IL.SciMLIntegrator)
    # Loading sensitivities must preserve primal evaluation-state threading.
    (f.state_policy === :fixed || IL._empty_flow_state(st)) || return invoke(IL._flow,
        Tuple{Any,Any,Any,Any,Any,Any,IL.AbstractIntegrator}, f, u, ps, st, t0, t1, itg)
    t0, t1 = IL._flow_times(u, t0, t1)
    u_init = IL._flow_initial_state(u, t0, t1)
    t0 == t1 && return u_init, st
    θ = LC._flatten_active(ps)
    # ForwardDiffSensitivity converts u0 to the parameter vector's dual value type.
    # Widen θ whenever its value type is narrower than u_init's primal float type,
    # without injecting u_init's Dual tag into θ.
    T_primal = float(typeof(real(LC.stop_gradient(zero(eltype(u_init))))))
    Tθ = promote_type(eltype(θ), T_primal)
    if Tθ !== eltype(θ)
        θ = Tθ.(θ)
    end
    offs = LC.offset_tree(ps)
    # Capture only a zero-valued shape template, never the learnable parameters.
    template = LC._unflatten(zero(θ), offs, ps)
    dynamics, input = f.dynamics, f.input
    fixed = f.state_policy === :fixed
    rhs = function (z, p, t)
        du, state = LuxCore.apply(dynamics, input(z, t), LC._unflatten(p, offs, template), st)
        (fixed || IL._empty_flow_state(state)) || throw(ArgumentError(
            "SciMLSensitivity NeuralODE dynamics must return empty Lux state"))
        return IL._sciml_widen(du, z)
    end
    prob = ODEProblem(rhs, u_init, (t0, t1), θ)
    opts = itg.kwargs
    if haskey(opts, :dt)
        opts = merge(opts, (; dt = sign(t1 - t0) * convert(typeof(t0), opts.dt)))
    end
    opts = merge(opts, (; save_everystep=false, save_start=false, save_end=true,
                         saveat=(), save_idxs=nothing, dense=false))
    # Continuous adjoints need the forward trajectory. In particular SciML's
    # endpoint-only checkpoint reconstruction fails for decreasing time spans.
    if itg.sensealg !== nothing && (fixed || t1 < t0)
        opts = merge(opts, (; save_everystep=true, save_start=true, dense=true))
    end
    sensealg = itg.sensealg === nothing ? ForwardDiffSensitivity() : itg.sensealg
    sol = solve(prob, itg.alg; sensealg, opts...)
    successful_retcode(sol) && last(sol.t) == t1 || error(
        "SciMLIntegrator did not reach the final time $t1 (retcode=$(sol.retcode))")
    z = last(sol.u)
    return z, IL._endpoint_state(f, z, ps, st, t1, Val(f.state_policy))
end
end
