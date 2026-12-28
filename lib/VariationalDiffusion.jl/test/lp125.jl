# LP-125, R2 (VD-H7): noise levels per block for x on a device, with the times on the host or on the device.
using VariationalDiffusion, LuxCore, Test, ForwardDiff
using JLArrays: JLArrays, JLArray

struct LP125Net <: LuxCore.AbstractLuxLayer end
(::LP125Net)((x, t), ps, st) = (x .* 0.5f0 .+ sum(t; dims = 1), st)          # reads the times beside x

@testset "LP-125 R2: noise blocks on device arrays" begin
    JLArrays.allowscalar(false)
    p = NoisePredictor(LP125Net(), VPSDE(βmin = 0.1f0, βmax = 20f0); blocks = NoiseBlocks([[1, 3], [2]]))
    X = Float32[1 2; 3 4; 5 6]
    for (x, ts) in ((X[:, 1:1], (0.3f0, [0.1f0, 0.5f0])), (X, (0.3f0, [0.1, 0.5], Float32[0.1 0.2; 0.5 0.6], Float32[0.1 0.2]))), t in ts
        for f in (epsilon, score, denoise), move in (identity, t -> JLArray(Float32.(t)))
            t isa Number && move !== identity && continue
            y = first(f(p, JLArray(x), move(t), (;), (;)))
            @test y isa JLArray{Float32} && Array(y) ≈ first(f(p, x, t, (;), (;)))
        end
        ε = reverse(x; dims = 1)
        @test first(denoising_loss(p, JLArray(x), t, JLArray(ε), (;), (;))) ≈ first(denoising_loss(p, x, t, ε, (;), (;)))
    end
    v = X[:, 1]
    @test Array(first(score(p, JLArray(v), [0.1f0, 0.5f0], (;), (;)))) ≈ first(score(p, v, [0.1f0, 0.5f0], (;), (;)))
end

@testset "LP-125: impossible particle weights under ForwardDiff" begin
    D(v, p) = ForwardDiff.Dual{:lp125}(v, p)
    @test_throws "cannot be normalised" VariationalDiffusion._relative_weights([D(-Inf, 1.0), D(-Inf, -2.0)])
    @test ForwardDiff.value.(VariationalDiffusion._relative_weights([D(-Inf, 0.0), D(0.5, -2.0)])) == [0, 1]
end
