# `smooth_trajectory` (I49, `lib/Mycelium.jl/src/trajectory.md`): iterations and time over the length, from two starts: dead reckoning (the model without noise) and the extended Kalman filter (the default).
#
#     julia --project=bench bench/trajectory.jl
#
# A vehicle with position, heading and speed; the sensor gives a distance to a beacon and one coordinate. One thread, minimum of 3 runs.
# Smoke (LENTICULUM_SMOKE=true): a short trajectory.
using Mycelium, ForwardDiff, LinearAlgebra, Random, Printf

const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
const dt = 0.1f0                                             # Float32, so that drive keeps the type of the states
drive(X) = vcat(X[1:1, :] .+ dt .* X[4:4, :] .* cos.(X[3:3, :]), X[2:2, :] .+ dt .* X[4:4, :] .* sin.(X[3:3, :]), X[3:3, :] .+ 0.03f0, X[4:4, :])
sense(X) = vcat(sqrt.((X[1:1, :] .- 3) .^ 2 .+ (X[2:2, :] .+ 2) .^ 2 .+ 1), X[2:2, :])
function vehicle(rng, N; T = Float64)
    sq, sr = [0.01, 0.01, 0.01, 0.02], [0.1, 0.1]; m0 = [0.0, 0, 0, 1]; X = zeros(4, N); X[:, 1] = m0 + 0.1randn(rng, 4)
    for k in 2:N; X[:, k:k] = drive(X[:, k-1:k-1]) + sq .* randn(rng, 4, 1); end
    y = sense(X) + sr .* randn(rng, 2, N); start = zeros(4, N); start[:, 1] = m0
    for k in 2:N; start[:, k:k] = drive(start[:, k-1:k-1]); end                 # dead reckoning
    return map(v -> T.(v), (; Q = Matrix(Diagonal(sq .^ 2)), R = Matrix(Diagonal(sr .^ 2)), y, m0, P0 = Matrix(0.01I, 4, 4), start)), X
end
println("| N | start | type | method | iterations | converged | ms | rms error of the position | of dead reckoning |\n|---|---|---|---|---|---|---|---|---|")
for N in (SMOKE ? (20,) : (1000, 10_000)), dead in (true, false), T in (Float64, Float32), method in (:sequential, :scan)
    m, X = vehicle(Xoshiro(1), N; T); N > 1000 && (dead || T == Float32) && (T == Float64 && method === :scan || continue)
    run() = smooth_trajectory(drive, sense; m..., start = dead ? m.start : nothing, method, maxiter = 30); s = run(); t = minimum(@elapsed(run()) for _ in 1:(N > 1000 ? 1 : 3))
    rms(Z) = sqrt(sum(abs2, Z[1:2, :] - X[1:2, :]) / N)
    @printf("| %d | %s | %s | %s | %d | %s | %.1f | %.3f | %.2f |\n", N, dead ? "dead reckoning" : "filter", T, method, s.report.iterations, s.report.converged, 1e3t, rms(s.mean), rms(m.start))
end
