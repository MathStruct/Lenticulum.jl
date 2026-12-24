# The circle energy (h'h - b)²/4 of the symmetry fixtures as a relation of VariationalDiffusion, so that
# its own solver, stability test and adjoint run on it. The state is z = (h1, h2, b), b is clamped in a query.
# Used by the adapter in families.jl and by bench/symmetry_learner.jl. Needs VariationalDiffusion and LuxCore.
module Circle
import LuxCore
import VariationalDiffusion as VD
using VariationalDiffusion: EnergyNetwork, ImplicitDiffusion, NoisePredictor, VPSDE, alpha, density_lambda, noisefree_nodes

struct CircleEnergy <: LuxCore.AbstractLuxLayer
    α::Float64                                                 # the network input is αz
end
LuxCore.initialparameters(rng, ::CircleEnergy) = NamedTuple()
LuxCore.initialstates(rng, ::CircleEnergy) = NamedTuple()

energy(z) = (z[1]^2 + z[2]^2 - z[3])^2 / 4
gradient(z) = (d = z[1]^2 + z[2]^2 - z[3]; [d * z[1], d * z[2], -d / 2])
function hessian(z)
    x, y, b = z
    d = x^2 + y^2 - b
    return [2x^2+d 2x*y -x; 2x*y 2y^2+d -y; -x -y 0.5]
end
(l::CircleEnergy)((x, t), ps, st) = (stack(c -> [energy(c ./ l.α)], eachcol(reshape(x, 3, :))), st)

"Closed-form derivatives in place of an AD backend, through the hooks its extensions implement."
struct ClosedForm end
columns(f, X) = reshape(stack(f, eachcol(reshape(X, 3, :))), size(X))
VD._energy_grad(::ClosedForm, p, x, t, ps, st) = columns(c -> gradient(c ./ p.model.model.α) ./ p.model.model.α, x)
VD._energy_hessian(::ClosedForm, p, x, t, ps, st) = hessian(vec(x) ./ p.model.model.α) ./ p.model.model.α^2
function VD._energy_hvp(::ClosedForm, p, x, t, ps, st, V)
    α = p.model.model.α
    X, W = reshape(x, 3, :), reshape(V, 3, :)
    return reshape(stack(i -> hessian(X[:, i] ./ α) * W[:, i] ./ α^2, axes(X, 2)), size(x))
end

const LEVEL = 0.01                                             # the energy does not depend on it
"λ is chosen so that the field of the relation is the gradient of the energy in z."
function relation(predictor)
    nodes = noisefree_nodes(3, LEVEL)
    return ImplicitDiffusion(predictor, nodes; λ = density_lambda(predictor.schedule, nodes))
end
exact() = relation(NoisePredictor(EnergyNetwork(CircleEnergy(alpha(VPSDE(), LEVEL))), VPSDE(); ad = ClosedForm()))
end
