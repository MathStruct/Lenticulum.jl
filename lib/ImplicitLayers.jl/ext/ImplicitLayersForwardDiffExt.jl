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
    R(z′, u′) = IL._joint_residual(u′, f, z′, ps, offs, st)
    o = zero(eltype(u))
    # ż from Jż = -Bv: the state Jacobian, and one directional derivative in place of B
    J = FD.jacobian(z′ -> R(z′, u), z)
    ż = -IL._ift_solve(J, FD.derivative(ε -> R(z, u .+ ε .* v), o))
    Jt = IL._dense_ift_system(J, true)       # one factorisation for both adjoint solves
    λ = IL._ift_solve(Jt, FD.gradient(loss, z))
    # d/dε of λ'R along (ż, v). Its gradient is the residual Hessian, contracted with λ and with the direction.
    along(z′, u′) = FD.derivative(ε -> dot(λ, R(z′ .+ ε .* ż, u′ .+ ε .* v)), o)
    lossH = FD.derivative(ε -> FD.gradient(loss, z .+ ε .* ż), o)
    dλ = IL._ift_solve(Jt, lossH - FD.gradient(z′ -> along(z′, u), z))
    # only the selected coordinates of u are differentiated
    function place(y)
        u′ = similar(y, length(u)); u′ .= u; u′[inds] = y
        return u′
    end
    return -FD.gradient(y -> (u′ = place(y); dot(dλ, R(z, u′)) + along(z, u′)), u[inds])
end
end
