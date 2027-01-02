# [Factors](@id vd-factors)

```@meta
CurrentModule = VariationalDiffusion
```

`DiffusionFactor` 将一个向量空间划分为命名通道块；`Polarity` 决定哪些块被钳制以及钳制强度，即选择矩阵形式
``P = \rho_{in}P_{in} + \rho_{out}P_{out} + \rho_{latent}P_{latent}``。

其求逆由 `prox` 选择：

| `prox =` | 求逆 | 消息 |
|---|---|---|
| `REDDiff(λ, steps)` | RED-Diff 的随机近端求解 | 一个 `DiracBelief` |
| `ImplicitProx(nodes; …)` | 确定性隐式求解器，报告收敛性和稳定性（`implicit_solution`），并支持反向传播（`implicit_factor_pullback`） | 一个 `DiracBelief`，或在 `message = :gaussian` 时给出除去目标锚后的 Laplace 高斯 |
| `ProxDM(prox; t, λ, …)` | 近端推断（`prox_infer`），使用学习得到的或精确近端；报告和反向传播相同（经 `prox_pullback`） | 一个 `DiracBelief` |

使用 `ProxDM` 时，该因子有**两棵参数树**，`(predictor = …, prox = …)`：自由能得分项使用 `NoisePredictor`，求逆使用近端（[ProxDM](@ref vd-proxdm)）。

`ImplicitProx(nodes; batched = true, linsolve = KrylovSolve())` 将
[隐式推断](@ref vd-implicit)的代价选项传给该因子。

## API

### RED-Diff

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["reddiff.jl"]
```

### 因子

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["src/factor.jl"]
```

### 以隐式求解器为求逆

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["implicit_factor.jl"]
```

## 一致性与博弈层面的限制

`test/conformance.jl` 对全部五个接受的二元指派和一元点极性运行共享默认透镜检查器。固定零噪声求积和单位高斯预测器提供独立的线性场与能量夹具，包括由 `N(0,I)` 锚和精度为
`c I` 的 site 得到的二坐标后验。

`supported_polarities` 列出最多四个通道的全部 `3^n - 2^n` 个指派（65 项），单目标、其余全观测的条目排在最前。超过该上限会抛出异常；请使用
`supports_polarity` 或惰性的 `polarities` 迭代器。结构性 sink/方向检查不枚举。联合求逆和似然消息按通道顺序拼接未观测块。高斯/混合消息将全状态构造限制在这些块上；似然消息除去其对角锚。反常混合分量因归一化权重未定义而抛出异常。图的 `factor_message` 仍逐目标处理。

LP-017 测试集检查完整列表、惰性遍历、超过上限时的结构性回答、联合点/高斯/混合消息、相关协方差和锚移除。其中四个原先失败的断言现在通过。博弈检查保留显式退出：图的得分坐标是去噪替代量，不是后验熵，且图推断的极性/平凡先验无法保持显式博弈的拆分和精度（LP-009）。这些检查不对任意先验、联合隐后验、随机 REDDiff 或学习得到的 ProxDM 作担保。


## 带标签的有限链 ELBO 界

`LenticulumCore.free_energy_upper_bound(f,x,ps,st;times)` 在完整联合点 `x` 上定义归一化的有限 VP
反向链：终端为 `N(0,I)`，反向方差为 `βᵢ I`，解码器为高斯解码器，前向链变分律以 `x` 为条件。它包含所有归一化常数。解析单高斯预测器返回 `FreeEnergyUpperBound(value)`。一般预测器使用 `estimate_free_energy_upper_bound(...;times,rng,nsamples)`，并返回
`FreeEnergyBoundEstimate(value,standard_error,nsamples)`。采样估计本身不是数值上界。必须显式访问 `.value`；两个包装都不是数字，也不被普通标量化接受。精确博弈熵和部分证据仍不受支持。图替代量是另一目标。

```@docs
LenticulumCore.free_energy_upper_bound
LenticulumCore.estimate_free_energy_upper_bound
```
