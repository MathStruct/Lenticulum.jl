# [Factors](@id vd-factors)

```@meta
CurrentModule = VariationalDiffusion
```

`DiffusionFactor` 把一个向量空间切成命名的通道块；`Polarity` 决定
哪些块被钳制、钳制多强，即选择矩阵的表述
``P = \rho_{in}P_{in} + \rho_{out}P_{out} + \rho_{latent}P_{latent}``。

其求逆由 `prox` 选择：

| `prox =` | 求逆 | 消息 |
|---|---|---|
| `REDDiff(λ, steps)` | RED-Diff 的随机近端求解 | 一个 `DiracBelief` |
| `ImplicitProx(nodes; …)` | 确定性的隐式求解器，报告收敛与稳定性（`implicit_solution`），并有反向传播（`implicit_factor_pullback`） | 一个 `DiracBelief`，或以 `message = :gaussian` 给出除掉目标锚后的 Laplace 高斯 |
| `ProxDM(prox; t, λ, …)` | 近端推断（`prox_infer`），配学得的或精确的近端；同样的报告与反向传播（经 `prox_pullback`） | 一个 `DiracBelief` |

用 `ProxDM` 时该因子有**两棵参数树**，`(predictor = …, prox = …)`：自由能
得分项用 `NoisePredictor`，求逆用近端
（[ProxDM](@ref vd-proxdm)）。

`ImplicitProx(nodes; batched = true, linsolve = KrylovSolve())` 把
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

`test/conformance.jl` 对全部五个被接受的二元指派与一元点极性运行共享的默认透镜
检查器。固定的零噪声求积与单位高斯
预测器提供独立的线性场与能量夹具，包括由 `N(0,I)` 锚与精度为
`c I` 的 site 得到的二坐标后验。

`supported_polarities` 列出四通道以内的全部 `3^n - 2^n` 个指派（65 项），
一目标/其余全观测的条目排在最前。超过该上限会抛出异常；请用
`supports_polarity` 或惰性的 `polarities` 迭代器。结构性的 sink/方向检查不枚举。联合求逆与似然消息按通道顺序拼接未观测的块。高斯/混合
消息把全状态的构造限制在这些块上；似然消息除掉其对角锚。反常的混合分量
因其归一化权重未定义而抛出异常。图的 `factor_message` 保持逐目标。

LP-017 测试集检查完整列表、惰性遍历、上限以上的结构性回答、
联合点/高斯/混合消息、相关协方差与锚的移除。其中四个
原先失败的断言现在通过。博弈检查保留显式退出：图的得分
坐标是去噪的替代量，不是后验熵，且其推断的极性/平凡
先验无法保持显式博弈的拆分与精度（LP-009）。这些检查不为任意
先验、联合隐后验、随机 REDDiff 或学得的 ProxDM 作担保。


## 带标签的有限链 ELBO 界

`LenticulumCore.free_energy_upper_bound(f,x,ps,st;times)` 在完整联合点 `x` 上定义一条归一化的有限 VP
反向链：终端 `N(0,I)`、反向方差 `βᵢ I`、
高斯解码器，以及以 `x` 为条件的前向链变分律。它包含
全部归一化常数。解析的单高斯预测器返回 `FreeEnergyUpperBound(value)`。
一般预测器用 `estimate_free_energy_upper_bound(...;times,rng,nsamples)`，返回
`FreeEnergyBoundEstimate(value,standard_error,nsamples)`。采样估计本身不是
数值上界。`.value` 的访问是显式的；两个包装都不是
数字，也不被普通的标量化接受。精确的博弈熵与部分证据
仍不受支持。图的替代量是另一个目标。

```@docs
LenticulumCore.free_energy_upper_bound
LenticulumCore.estimate_free_energy_upper_bound
```
