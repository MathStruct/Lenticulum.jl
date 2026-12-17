module ImplicitLayersForwardDiffExt
using ImplicitLayers: ImplicitLayers as IL
using DifferentiationInterface: DifferentiationInterface as DI
using ForwardDiff: ForwardDiff as FD
using LenticulumCore: LenticulumCore as LC
using LinearAlgebra: dot
IL._solve_metadata(x::AbstractVector{<:FD.Dual}) = FD.value.(x)
IL._check_message_ad(::Nothing, ::Type{<:FD.Dual}) = throw(ArgumentError(
    "Raw ForwardDiff DEQ message AD cannot select an IFT backend; use free_energy_gradient(...; ad=AutoForwardDiff(), schedule=...)"))

function IL._implicit_state(ad, f, u::AbstractVector{FD.Dual{Tag,V,N}}, like, offs, st, z0) where {Tag,V,N}
    V <: AbstractFloat && ad isa DI.ADTypes.AutoForwardDiff || throw(ArgumentError(
        "Nested DEQ solve AD is unsupported; use deq_hvp(...; ad=AutoForwardDiff()) for second order."))
    primal = FD.value.(u)
    z, rep, stnew = IL._implicit_state(ad, f, primal, like, offs, st, FD.value.(z0))
    Jz = IL._ift_prepare(ad, f, primal, z, like, offs, st, false, IL._solve_history(rep))
    if N == 0
        # Zero-partial duals have no directions: rebuild the solved state with a typed
        # empty partial tuple instead of hcat()'s empty map (IL-M4-zero-partials).
        dualz = broadcast(z) do zi
            FD.Dual{Tag}(zi, FD.Partials{0,typeof(zi)}(()))   # z's own type (Q44 review, G7)
        end
        return dualz, rep, stnew
    end
    # A residual JVP and IFT solve for each dual direction.
    dirs = ntuple(k -> map(v -> FD.partials(v)[k], u), N)
    rhs = DI.pushforward(IL._joint_residual, ad, primal, dirs, DI.Constant(f),
        DI.Constant(z), DI.Constant(like), DI.Constant(offs), DI.Constant(st))
    dz = -hcat(map(b -> IL._ift_solve(Jz, b), rhs)...)
    columns = ntuple(k -> view(dz, :, k), N)
    dualz = broadcast(z, columns...) do zi, partials...
        FD.Dual{Tag}(zi, FD.Partials(partials))
    end
    return dualz, rep, stnew
end

function IL._deq_hvp(::DI.ADTypes.AutoForwardDiff, loss, f, x, ps, st, direction, wrt, z0)
    IL._check_deq_input(f, x)
    # Every active input gets the same device check, before flattening and solving
    # (IL-M4-device-checks): a device direction, initial state or parameter tree
    # must fail with the device error, not deeper down.
    IL._check_hvp_device(x)
    IL._check_hvp_device(ps)
    IL._check_hvp_device(direction)
    IL._check_hvp_device(z0)
    θ, offs = LC._flatten_active(ps), LC.offset_tree(ps)
    u = IL._joint_vector(x, θ)
    eltype(u) <: AbstractFloat ||
        throw(ArgumentError("deq_hvp requires real floating-point primal vectors; AD nesting is unsupported"))
    if !(eltype(direction) <: AbstractFloat)
        # A real direction (an integer basis vector) is converted to the primal
        # float type on assignment; AD nesting and non-real directions are refused
        # (IL-M4-integer-direction).
        (eltype(direction) <: Real && !(eltype(direction) <: FD.Dual)) ||
            throw(ArgumentError("deq_hvp requires real floating-point primal vectors; AD nesting is unsupported"))
    end
    nx = length(x)
    inds = wrt === :ps ? (nx+1:length(u)) : wrt === :x ? (1:nx) : (1:length(u))
    length(direction) == length(inds) || throw(ArgumentError("deq_hvp direction has the wrong length for wrt=$wrt"))
    v = zero(u)
    v[inds] .= direction
    z, _, _ = IL._implicit_state(DI.ADTypes.AutoForwardDiff(), f, u, ps, offs, st, z0)
    n = length(z)
    R(w) = IL._joint_residual(w[(n+1):end], f, w[1:n], ps, offs, st)
    w = vcat(z, u)
    D = FD.jacobian(R, w)
    J, B = D[:,1:n], D[:,(n+1):end]
    tangent = -IL._ift_solve(J, B*v)
    Jt = IL._dense_ift_system(J, true)       # one factorisation for both adjoint solves
    λ = IL._ift_solve(Jt, FD.gradient(loss, z))
    # Contract the residual Hessians with the adjoint before differentiating.
    curvature = FD.hessian(w -> dot(λ, R(w)), w) * vcat(tangent, v)
    dλ = IL._ift_solve(Jt, FD.hessian(loss, z)*tangent - curvature[1:n])
    hv = -B'*dλ - curvature[(n+1):end]
    return hv[inds]
end
end
