# The device tests of every package on a CUDA GPU (Q8).
#
#     julia --project=gpu -e 'using Pkg; Pkg.instantiate()'     # once; its Manifest is not tracked
#     julia --project=gpu gpu/runtests.jl                        # all packages
#     julia --project=gpu gpu/runtests.jl Lenticulum Mycelium   # some
#
# The same files run on JLArrays in each package's own suite. Here `Main.LENTICULUM_DEVICE_ARRAY`
# is CuArray, which each file reads into its `DeviceArray` (and `DeviceMatrix.device_array()`),
# so every device array of the tests is a CuArray, with scalar indexing off. JLArrays runs its
# kernels on the CPU and so accepts some of what CUDA refuses: a host vector in a matrix-vector
# product, `dot` of a device and a host vector, a kernel that is not GPU-compilable
# (`gpu/jlarrays_vs_cuda.jl`; the suites' hook `strict_jlarrays.jl` makes it refuse host arrays in
# broadcasts, Q21). That is what this job catches. Each package's files
# are included into a module of their own, after the `using` lines its runtests.jl gives them.
# No CI job runs it: `gpu/check.sh` runs it on the newest `master` on a computer of your own, weekly if you like.

using CUDA, Test

CUDA.functional() || error("gpu/runtests.jl needs a working CUDA device; see CUDA.versioninfo()")
const LENTICULUM_DEVICE_ARRAY = CuArray
ENV["LENTICULUM_DEVICE_TESTS"] = "true"     # Mycelium's device files check it
CUDA.allowscalar(false)

const LIB = normpath(joinpath(@__DIR__, "..", "lib"))

# package => (the `using` lines its files expect, the files under its test/). A file listed before
# the device files defines helpers they use (and runs its own CPU tests on the way).
const SUITES = [
    :ImplicitSolvers => (:(using ImplicitSolvers, LinearAlgebra, Test, Random, ForwardDiff, JLArrays, Krylov;
                           using ImplicitSolvers: init, solve!, solve, DenseSolve, reinit!),   # not re-exported (Q11, C1)
                         ["tolerance_report.jl", "krylov_oracle.jl", "device.jl", "krylovjl.jl"]),
    :LenticulumCore => (:(using LenticulumCore, LinearAlgebra, Test),
                        ["device_arrays.jl", "matrix_stacks.jl", "cuda_ext.jl"]),
    :Mycelium => (:(using Mycelium, LenticulumCore, LinearAlgebra, Test;
                    using LenticulumCore: DiracBelief, TrivialBelief, Observed, Unobserved, Latent, Polarity),
                  ["lp019.jl", "device_improper.jl", "matrix_stack_blocks.jl"]),
    :MyceliumLearning => (:(using MyceliumLearning, Mycelium, LenticulumCore, LinearAlgebra, Test;
                            using LenticulumCore: DiracBelief, TrivialBelief, Observed, Unobserved, Latent, Polarity),
                          ["graph_adjoint.jl", "graph_adjoint_devices.jl"]),
    :Lenticulum => (:(using Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random, Test;
                      using LenticulumCore: DiracBelief, TrivialBelief, Observed, Unobserved, Latent),
                    ["device_arrays.jl", "device_graphs.jl", "device_gradients.jl", "device_inference.jl", "device_paths.jl", "lp092.jl", "device_wide.jl", "device_spectrum.jl", "plate_stacks.jl"]),
    :VariationalDiffusion => (nothing, ["device_arrays.jl"]),
    :AlgebraicFactors => (:(using AlgebraicFactors, LenticulumCore, Mycelium, LinearAlgebra, LuxCore, Random, Test),
                          ["device_arrays.jl"]),
    :ImplicitLayers => (:(using ImplicitLayers, LenticulumCore, Mycelium, MyceliumLearning, LuxCore, LinearAlgebra, Random, Test;
                          using LenticulumCore: DiracBelief, TrivialBelief, Observed, Unobserved, Polarity),
                        ["device_arrays.jl"]),
]

const CHOSEN = isempty(ARGS) ? first.(SUITES) : Symbol.(ARGS)
for name in CHOSEN
    name in first.(SUITES) || error("unknown package $name; known: $(join(first.(SUITES), ", "))")
end

CUDA.versioninfo()
@testset verbose = true "Device tests on CUDA ($(CUDA.name(CUDA.device())))" begin
    for (name, (preamble, files)) in SUITES
        name in CHOSEN || continue
        @testset "$name" begin
            if name === :VariationalDiffusion
                # Resolve Lux and the package's dependencies from its own test
                # environment. Use the GPU environment as a fallback for CUDA.
                project = joinpath(LIB, "$name.jl", "test")
                cmd = `$(Base.julia_cmd()) --project=$project $(joinpath(project, only(files)))`
                run(addenv(cmd, "JULIA_LOAD_PATH" => "@:$(@__DIR__):@stdlib"))
            else
                mod = Module(Symbol(name, :DeviceTests))
                Core.eval(mod, :(include(path) = Base.include($mod, path)))
                Core.eval(mod, preamble)
                for file in files
                    Base.include(mod, joinpath(LIB, "$name.jl", "test", file))
                end
                if name === :LenticulumCore
                    @testset "Type audit (LenticulumCoreCUDAExt)" begin
                        script = normpath(joinpath(@__DIR__, "..", "tools", "type_audit.jl"))
                        cmd = `$(Base.julia_cmd()) --project=$(@__DIR__) $script --check --require-extension LenticulumCoreCUDAExt LenticulumCore`
                        @test success(cmd)
                    end
                end
            end
        end
    end
end
