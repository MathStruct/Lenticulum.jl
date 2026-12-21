module ImplicitLayersGPUArraysCoreExt
using ImplicitLayers: ImplicitLayers as IL
using GPUArraysCore: AbstractGPUArray
using LinearAlgebra: lu

IL._initial_guess(x::AbstractGPUArray, n) = fill!(similar(x, n), 0)
function IL._dense_ift_system(J::AbstractGPUArray, transposed)
    try
        return lu(transposed ? J' : J)
    catch err
        err isa InterruptException && rethrow()
        throw(ArgumentError("DenseIFT requires a device LU factorisation, unavailable for $(typeof(J)); use KrylovIFT(). Underlying error: $(sprint(showerror, err))"))
    end
end
IL._divergence(vf, u::AbstractGPUArray, t; ε=nothing, f0=nothing) =
    throw(ArgumentError("Device finite-difference flow divergence is unsupported"))
function IL._check_solve_device(ad, u::AbstractGPUArray)
    nameof(typeof(ad)) in (:AutoForwardDiff, :AutoZygote) || throw(ArgumentError(
        "Device DEQ IFT is tested with AutoForwardDiff and AutoZygote only; Enzyme/Mooncake device rules are unsupported"))
end
end
