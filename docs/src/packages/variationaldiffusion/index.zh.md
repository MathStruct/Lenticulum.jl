# [VariationalDiffusion](@id variationaldiffusion)

```@meta
CurrentModule = VariationalDiffusion
```

**扩散模型作为因子**：包装训练好的噪声预测器，将其用作因子联合空间上的先验，并通过求根（隐式学习器）、RED-Diff 近端求解或 ProxDM 学习得到的近端查询。

本包*使用*训练好的 ``\varepsilon_\theta``（提供训练损失，而非训练循环），且不依赖任何自动微分包：导数来自闭式解、有限差分，或用户通过包扩展选择的后端。

| 页 | 覆盖 |
|---|---|
| 本页 | 各个部件、调度、λ 的选择、已知缺口 |
| [预测器与后端](@ref vd-predictors) | `NoisePredictor`、闭式与核预测器、AD 与 Reactant 后端、能量网络 |
| [隐式推断](@ref vd-implicit) | 求解器、所有答案及其不确定性、多个自由坐标、采样、穿过推断的梯度、乘积 |
| [Factors](@ref vd-factors) | 以 RED-Diff 或隐式求解器为求逆的 `DiffusionFactor` |
| [ProxDM](@ref vd-proxdm) | 近端扩散模型：近端、采样器、近端推断 |

## 各个部件

```julia
sched = VPSDE()                                   # 前向过程
pred  = NoisePredictor(my_unet, sched)            # ε_θ(x, t) — 任意 Lux 模型
prox  = REDDiff(λ = 0.25, steps = 200)            # 求逆
f     = DiffusionFactor((obs = 4, hidden = 4), pred; prox)
```

### 调度

`VPSDE` 是 Song 等人的方差保持 SDE：``x_t = \alpha_t x_0 + \sigma_t
\varepsilon``，且 ``\alpha_t^2 + \sigma_t^2 = 1``。用 `alpha`、`sigma`、`snr`、
`perturb`、`sample_time` 查询它。

### 预测器

细节、后端与能量网络：[预测器与后端](@ref vd-predictors)。


`NoisePredictor` 包装任意 `LuxCore.AbstractLuxLayer`，并从中导出三项功能：

| 函数 | 是什么 | 注 |
|---|---|---|
| `epsilon` | 网络本身 | 唯一求值网络的地方 |
| `score` | ``-\varepsilon_\theta/\sigma_t`` | ``\approx \nabla_x \log p_t(x)`` |
| `denoise` | ``(x - \sigma_t\varepsilon_\theta)/\alpha_t`` | Tweedie——MMSE 去噪器 |

参数与被包装模型完全相同，不作改动：`LuxCore.setup(rng, pred) == LuxCore.setup(rng, unet)`。

### 因子

细节：[Factors](@ref vd-factors)。


`DiffusionFactor` 将一个向量空间划分为命名通道块。`Polarity` 决定哪些块被钳制以及钳制强度，这正是选择矩阵形式
``P = \rho_{in}P_{in} + \rho_{out}P_{out} + \rho_{latent}P_{latent}``，亦即图像修补（inpainting）。`Observed()` 默认 ``\rho = \infty``，即通过投影施加的硬钳制。

求逆运行 `REDDiff` 并返回一个 `DiracBelief`，因为 RED-Diff 的变分族是点质量。这是论文的选择，并非此处的简化。

## 选择 λ

论文将 `λ` 作为需调优的超参数（他们使用 `0.25`）。对于高斯数据分布，它是*可推导的*：恰好存在一个值使隐含先验正确，
`calibrate_lambda(schedule, v₀)` 返回该值。

调 `λ` 的实际作用值得了解：它设定**学得先验的强度**。单个标量只能校准相关先验的一个特征方向，因此对高方差方向正则化过度，对低方差方向正则化不足。

## 已知缺口

- `ProxDM` 因子仅发送点消息；近端推断尚无 Laplace 高斯。
- RED-Diff 求逆返回点，因此不确定性不传播；隐式求解器的 `message = :gaussian` 确实发送 Laplace 高斯。
- `implicit_sample` 只接受硬钳制；软证据需要似然引导。
- 乘积的分隔符是用户提供的关系（在共享边际上训练），并非从因子推导而来。
- 自由坐标多于 Lanczos 步数和探测数时，`KrylovSolve` 的稳定性检验和对数行列式均为估计值。

## 索引

```@index
Modules = [VariationalDiffusion]
```

## API

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["VariationalDiffusion.jl", "schedule.jl"]
```
