module ImplicitLayersOrdinaryDiffEqExt

using ImplicitLayers: ImplicitLayers, SciMLIntegrator
using SciMLBase: ODEProblem, solve, successful_retcode

function ImplicitLayers._sciml_integrate(vf, u₀, t₀, t₁, itg::SciMLIntegrator)
    t₀, t₁ = ImplicitLayers._flow_times(u₀, t₀, t₁)
    u_init = ImplicitLayers._flow_initial_state(u₀, t₀, t₁)
    t₀ == t₁ && return u_init
    opts = itg.kwargs
    if haskey(opts, :dt)
        opts = merge(opts, (; dt = sign(t₁ - t₀) * convert(typeof(t₀), opts.dt)))
    end
    rhs(u, p, t) = ImplicitLayers._sciml_widen(vf(u, t), u)
    prob = ODEProblem(rhs, u_init, (t₀, t₁))
    # These storage settings are invariants of this final-state-only interface.
    opts = merge(opts, (; save_everystep = false, save_start = false, save_end = true,
                         saveat = (), save_idxs = nothing, dense = false))
    sol = solve(prob, itg.alg; opts...)
    successful_retcode(sol) && last(sol.t) == t₁ || error(
        "SciMLIntegrator did not reach the final time $t₁ (retcode=$(sol.retcode))")
    return last(sol.u)
end

function ImplicitLayers._sciml_divergence(vf, u₀, t₀, t₁, itg::SciMLIntegrator)
    n = length(u₀)
    augmented = vcat(u₀, zero(eltype(u₀)))
    rhs = function (v, t)
        u = v[1:n]
        du, div = ImplicitLayers._value_and_divergence(vf, u, t)
        return vcat(du, div)
    end
    final = ImplicitLayers.integrate(rhs, augmented, t₀, t₁, itg)
    return (final[1:n], final[n + 1])
end

end
