# T3: the time of the two kernels whose dynamic dispatch JET found and T3 removed: the Gaussian
# message for a partly flat input (`_flat_message`) and the plate block kernel of the linear
# constraint (`factor_messages` on blocks, behind its barrier `_block_messages`). The minimum over
# repeated batches of calls, host Float64. Run at a commit before T3 and after it to compare;
# the numbers are in `lib/Lenticulum.jl/src/gaussian.md`, "Type stability".
#
#     julia --project=bench bench/t3_dispatch.jl
using Lenticulum, LenticulumCore, Mycelium, LinearAlgebra, Random, Printf
using LenticulumCore: GaussianBelief
using Mycelium: factor_message, factor_messages, GaussianBlock

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const DIMS = SMOKE ? (2,) : (2, 8)
const BATCH, REPEATS = SMOKE ? (10, 3) : (2_000, 30)

spd(rng, d) = (M = randn(rng, d, d); M * M' / d + I)

# the minimum over REPEATS batches of the mean time of one call, in μs
function per_call(f::F) where {F}
    f()
    best = Inf
    for _ in 1:REPEATS
        t = @elapsed for _ in 1:BATCH
            f()
        end
        best = min(best, t / BATCH)
    end
    return best * 1e6
end

rng = Xoshiro(1)
for d in DIMS
    gauss = GaussianFactor(d => d; noise = 0.25)
    gps = (A = randn(rng, d, d), b = randn(rng, d))
    η = [ones(d - 1); 0.0]
    flat = LenticulumCore.extended(GaussianBelief(η, Matrix(Diagonal(η)), true))   # flat along the last coordinate
    lin = LinearConstraintFactor((x = d, y = d), d; noise = 0.5)
    lps = (A = (x = randn(rng, d, d), y = -Matrix(1.0I, d, d)), c = randn(rng, d))
    N = 64
    fs = fill(lin, N)
    blk = (y = GaussianBlock(randn(rng, d, N), spd(rng, d), fill(false, N)),)
    priors = fill(nothing, N)
    t1 = per_call(() -> factor_message(gauss, :y, nothing, (x = flat,), nothing, gps, (;)))
    t2 = per_call(() -> factor_messages(fs, :x, nothing, blk, priors, lps, (;)))
    @printf("d = %d: flat Gaussian message %.2f μs; linear-constraint block kernel, N = %d: %.2f μs\n", d, t1, N, t2)
end
