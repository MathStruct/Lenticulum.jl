# [VariationalDiffusion](@id variationaldiffusion)

```@meta
CurrentModule = VariationalDiffusion
```

**扩散模型作为因子**：包装一个训练好的噪声预测器，把它用作因子联合空间上的先验，通过求根（隐式学习器）、RED-Diff 的近端求解或 ProxDM 的学得近端来查询。

这个包*消费*一个训练好的 ``\varepsilon_\theta``（它提供训练损失，而非训练循环），且不依赖任何自动微分包：导数来自闭式解、有限差分，或用户通过包扩展选择的后端。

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


`NoisePredictor` 包装任意 `LuxCore.AbstractLuxLayer` 并从中导出三件事：

| 函数 | 是什么 | 注 |
|---|---|---|
| `epsilon` | 网络本身 | 唯一被求值的地方 |
| `score` | ``-\varepsilon_\theta/\sigma_t`` | ``\approx \nabla_x \log p_t(x)`` |
| `denoise` | ``(x - \sigma_t\varepsilon_\theta)/\alpha_t`` | Tweedie——MMSE 去噪器 |

参数就是被包装模型的参数，原封不动：`LuxCore.setup(rng, pred) == LuxCore.setup(rng, unet)`。

### 因子

细节：[Factors](@ref vd-factors)。


`DiffusionFactor` 把一个向量空间切成命名的通道块。`Polarity` 决定
哪些块被钳制、钳制多强，这正是选择矩阵的表述
``P = \rho_{in}P_{in} + \rho_{out}P_{out} + \rho_{latent}P_{latent}``——换言之，图像修补（inpainting）。`Observed()` 默认 ``\rho = \infty``，一个由投影施加的硬钳制。

求逆运行 `REDDiff` 并返回一个 `DiracBelief`，因为 RED-Diff 的变分族是点质量。这是论文的选择，不是这里的简化。

## 选择 λ

论文把 `λ` 当作调出来的超参数（他们用 `0.25`）。对高斯数据分布它是*可推导的*——恰好存在一个值使隐含先验正确，
`calibrate_lambda(schedule, v₀)` 返回它。

值得知道调 `λ` 实际上做什么：它设定**学得先验有多强**。
单个标量只能校准相关先验的一个特征方向，所以它
对高方差方向过度正则化，对低方差方向正则化不足。

## 已知缺口

- `ProxDM` 因子只发送点消息；近端推断还没有 Laplace 高斯。
- RED-Diff 的求逆返回一个点，不确定性不传播；隐式
  求解器的 `message = :gaussian` 确实发送 Laplace 高斯。
- `implicit_sample` 只接受硬钳制；软证据需要似然引导。
- 乘积的分隔符是用户提供的关系（在共享边际上训练）；它
  不是从因子推导出来的。
- 当自由坐标多于 Lanczos 步数与探测数时，`KrylovSolve` 的稳定性
  检验与对数行列式都是估计。

## 索引

```@index
Modules = [VariationalDiffusion]
```

## API

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["VariationalDiffusion.jl", "schedule.jl"]
```
