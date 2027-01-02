# [ProxDM](@id vd-proxdm)

```@meta
CurrentModule = VariationalDiffusion
```

## 近端扩散模型

ProxDM（Fang 等，2025）通过 ``\operatorname{prox}_{-\lambda\log p_t}`` 而非得分来查询先验。`proximal` 是接口，`ProxNetwork` 是学习得到的近端（``v - \sqrt\lambda\,\varepsilon_\theta(v; t, \lambda)``），`MixtureProx` 是高斯混合的精确近端。`proxdm_sample` 是论文中的采样器（PDA 和 PDA-hybrid），`prox_infer` 是隐式学习器通过半二次分裂进行的查询，`proximal_matching_loss` 是训练损失。

## 穿过近端推断求微分

`prox_pullback(p, sol, z₀, ρ, t, z̄, ps, st; λ, linsolve)` 是 `prox_infer` 的伴随：对
``(I - \operatorname{diag}(a)D_{FF})^\top`` 执行一次求解，其中 ``D`` 是近端的输入
Jacobian，``a_i = 1/(1+\lambda\rho_i^2)``，即可得到钳制、目标、精度和近端参数的余切。它也是 `prox_infer` 的 `ChainRulesCore.rrule`，因此 Zygote
可以通过它求微分。`MixtureProx` 的导数精确；`ProxNetwork` 的导数由其
`ad` 后端提供。`linsolve = KrylovSolve()` 时仅使用近端 VJP。

## 在因子图中

`DiffusionFactor(blocks, pred; prox = ProxDM(prox; t, λ))` 通过 `prox_infer` 求逆。该因子因此有两棵参数树，`(predictor = …, prox = …)`：求逆读取近端参数树，自由能得分项读取预测器参数树。`implicit_solution` 和
`implicit_factor_pullback` 的用法与 `ImplicitProx` 相同，后者通过 `prox_pullback`。

`proxdm_sample(…; scheme = :trapezoidal)` 是与 PDA 代价相同的二阶采样器：每步计算一次近端，显式得分从上一次近端读取。

已知缺口：该因子的消息仅为点（没有 Laplace 高斯消息）。

## API

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["proxdm.jl"]
```
