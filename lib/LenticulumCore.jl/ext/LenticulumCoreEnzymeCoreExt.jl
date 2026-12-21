module LenticulumCoreEnzymeCoreExt

using LenticulumCore: stop_gradient
using EnzymeCore: EnzymeCore as EC
using EnzymeCore: EnzymeRules as ER

_zero_shadow(config, x) = ER.width(config) == 1 ? EC.make_zero(x) :
    ntuple(_ -> EC.make_zero(x), Val(ER.width(config)))

function ER.forward(config::ER.FwdConfig, ::EC.Const{typeof(stop_gradient)},
                    ::Type{<:EC.Annotation}, x::EC.Annotation)
    val = stop_gradient(x.val)
    ER.needs_shadow(config) || return ER.needs_primal(config) ? val : nothing
    shadow = _zero_shadow(config, val)
    ER.needs_primal(config) || return shadow
    return ER.width(config) == 1 ? EC.Duplicated(val, shadow) : EC.BatchDuplicated(val, shadow)
end

function ER.augmented_primal(config::ER.RevConfig, ::EC.Const{typeof(stop_gradient)},
                             ::Type{<:EC.Annotation}, x::EC.Annotation)
    val = stop_gradient(x.val)
    # Downstream writes to the return shadow must never reach the input shadow.
    shadow = ER.needs_shadow(config) ? _zero_shadow(config, val) : nothing
    return ER.AugmentedReturn(ER.needs_primal(config) ? val : nothing, shadow, nothing)
end

function ER.reverse(config::ER.RevConfig, ::EC.Const{typeof(stop_gradient)},
                    ::Union{EC.Active,Tuple{Vararg{EC.Active}},Type{<:EC.Annotation}},
                    ::Nothing, x::EC.Annotation)
    return (x isa EC.Active ? _zero_shadow(config, x.val) : nothing,)
end

end
