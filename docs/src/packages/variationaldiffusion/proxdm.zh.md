# [ProxDM](@id vd-proxdm)

```@meta
CurrentModule = VariationalDiffusion
```

## 近端扩散模型

ProxDM（Fang 等，2025）通过 ``\operatorname{prox}_{-\lambda\log p_t}`` 而非得分来查询先验。`proximal` 是接口，`ProxNetwork` 是学得的近端
（``v - \sqrt\lambda\,\varepsilon_\theta(v; t, \lambda)``），`MixtureProx` 是高斯
混合的精确近端。`proxdm_sample` 是论文的采样器（PDA 与 PDA-hybrid），`prox_infer` 是隐式
学习器经半二次分裂的查询，`proximal_matching_loss` 是训练损失。

## 穿过近端推断求微分

`prox_pullback(p, sol, z₀, ρ, t, z̄, ps, st; λ, linsolve)` 是 `prox_infer` 的伴随：用
``(I - \operatorname{diag}(a)D_{FF})^\top`` 做一次求解——其中 ``D`` 是近端的输入
Jacobian，``a_i = 1/(1+\lambda\rho_i^2)``——给出钳制、目标、精度与
近端参数的余切。它也是 `prox_infer` 的 `ChainRulesCore.rrule`，所以 Zygote
可以穿过它求微分。`MixtureProx` 有精确导数；`ProxNetwork` 的导数来自其
`ad` 后端。当 `linsolve = KrylovSolve()` 时只用近端的 VJP。

## 在因子图中

`DiffusionFactor(blocks, pred; prox = ProxDM(prox; t, λ))` 以 `prox_infer` 求逆。该
因子于是有两棵参数树，`(predictor = …, prox = …)`：求逆读近端的，自由能的
得分项读预测器的。`implicit_solution` 与
`implicit_factor_pullback` 与 `ImplicitProx` 的用法相同，后者经 `prox_pullback`。

`proxdm_sample(…; scheme = :trapezoidal)` 是与 PDA 同代价的二阶
采样器：每步一次近端，显式得分由上一次近端读出。

已知缺口：该因子的消息只是点（没有 Laplace 高斯）。

## API

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["proxdm.jl"]
```
