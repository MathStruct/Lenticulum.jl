# The position-velocity Kalman chain of `state_scaling.jl` and `sweep_profile.jl`: T steps, three
# factors per step (transition, observation, data). `chain(T)` returns the graph, `ps` and `st`;
# `coupling` is every edge's gradient coupling (`coupled_scaling.jl` uses `ExactCoupling()`).
using Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, Random, LuxCore

function chain(T; nx = 2, H = [1.0 0.0; 0.0 1.0], A = [1.0 1.0; 0.0 1.0], coupling = DiagonalCoupling())
    b = GraphBuilder()
    for t in 0:T; variable!(b, Symbol(:x, t), nx); end
    factor!(b, :prior, GaussianPrior(:x, zeros(nx), Matrix(1.0I, nx, nx))); connect!(b, :prior, :x, :x0; coupling)
    for t in 1:T
        factor!(b, Symbol(:f, t), GaussianFactor(nx => nx; noise = 0.1, channels = (:a, :b)))
        connect!(b, Symbol(:f, t), :a, Symbol(:x, t - 1); coupling); connect!(b, Symbol(:f, t), :b, Symbol(:x, t); coupling)
        variable!(b, Symbol(:y, t), size(H, 1))
        factor!(b, Symbol(:h, t), GaussianFactor(nx => size(H, 1); noise = 0.5, channels = (:a, :b)))
        connect!(b, Symbol(:h, t), :a, Symbol(:x, t); coupling); connect!(b, Symbol(:h, t), :b, Symbol(:y, t); coupling)
        factor!(b, Symbol(:d, t), DataFactor(:v, fill(0.3t, size(H, 1))))
        connect!(b, Symbol(:d, t), :v, Symbol(:y, t); direction = Emitting(), coupling)
    end
    g = build(b)
    rng = Xoshiro(1)
    ps = LuxCore.initialparameters(rng, g); st = LuxCore.initialstates(rng, g)
    kv = Dict{Symbol,Any}(pairs(ps))
    for t in 1:T
        kv[Symbol(:f, t)] = (A = A, b = zeros(nx))
        kv[Symbol(:h, t)] = (A = H, b = zeros(size(H, 1)))
    end
    ks = keys(ps)
    return g, NamedTuple{ks}(Tuple(kv[k] for k in ks)), st
end

# The same chain with position-only sensors and random data, as plain data and as a graph (`rxinfer_baseline.jl`, `compositional.jl`).
# `q`, `r` and `p` scale the noises and the prior variance of the model (`compositional.jl`); x0 is drawn with p = 1
function ssm_data(rng, T; q = 1, r = 1, p = 1)
    A = [1.0 1.0; 0.0 1.0]
    H = [1.0 0.0]
    Q = q * [0.05 0.0; 0.0 0.02]
    R = r * fill(0.5, 1, 1)
    μ0, P0 = [0.0, 1.0], Matrix(1.0I, 2, 2)
    x = μ0 + cholesky(P0).L * randn(rng, 2)
    ys = Vector{Vector{Float64}}(undef, T)
    for t in 1:T
        x = A * x + cholesky(Q).L * randn(rng, 2)
        ys[t] = H * x + sqrt(R[1]) * randn(rng, 1)
    end
    return (; A, H, Q, R, μ0, P0 = p * P0, ys, T)
end

# `seen[t]`: whether step t has a sensor
function ssm_lenticulum_graph(m; seen = trues(m.T))
    gb = GraphBuilder()
    for t in 0:m.T; variable!(gb, Symbol(:x, t), 2); end
    factor!(gb, :prior, GaussianPrior(:x, m.μ0, m.P0)); connect!(gb, :prior, :x, :x0)
    for t in 1:m.T
        f, h, d, y = Symbol(:f, t), Symbol(:h, t), Symbol(:d, t), Symbol(:y, t)
        factor!(gb, f, GaussianFactor(2 => 2; noise = m.Q, channels = (:a, :b)))
        connect!(gb, f, :a, Symbol(:x, t - 1)); connect!(gb, f, :b, Symbol(:x, t))
        seen[t] || continue
        variable!(gb, y, 1)
        factor!(gb, h, GaussianFactor(2 => 1; noise = m.R, channels = (:a, :b)))
        connect!(gb, h, :a, Symbol(:x, t)); connect!(gb, h, :b, y)
        factor!(gb, d, DataFactor(:v, m.ys[t])); connect!(gb, d, :v, y; direction = Emitting())
    end
    g = validate(build(gb))
    ps0 = LuxCore.initialparameters(Xoshiro(0), g)
    kv = Dict{Symbol,Any}(pairs(ps0))
    for t in 1:m.T
        kv[Symbol(:f, t)] = (A = m.A, b = zeros(2))
        seen[t] && (kv[Symbol(:h, t)] = (A = m.H, b = zeros(1)))
    end
    ps = NamedTuple{keys(ps0)}(Tuple(kv[k] for k in keys(ps0)))
    return g, ps, LuxCore.initialstates(Xoshiro(0), g)
end
