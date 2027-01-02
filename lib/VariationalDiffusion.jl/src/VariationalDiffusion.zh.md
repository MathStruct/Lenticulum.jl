#implementation

> 扩散模型作为**统计博弈**。[[Implicit Learners]] 三个族中的第三个，也是唯一一个其 Bayesian 求逆既不精确也不是求根的族。

> 来源：代码：`VariationalDiffusion.jl`、`factor.jl`、`lens.jl`、`predictor.jl`、`reddiff.jl`、`schedule.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 文件

| 文件 | 笔记 | 提供 |
|---|---|---|
| `schedule.jl` | [[schedule]] | VP-SDE：$\alpha_t,\sigma_t$，且 $\alpha_t^2+\sigma_t^2=1$ |
| `predictor.jl` | [[predictor]] | 包装 Lux 模型的 $\varepsilon_\theta$；得分与 Tweedie |
| `reddiff.jl` | [[reddiff]] | 近端算子；命题 2；λ 校准 |
| `factor.jl` | [[factor]] | `LenticulumFactor`；由极性得出的 $P$ |
| `analytic.jl` | [[analytic]] | 高斯混合的闭式 ε*：一个精确得分关系（oracle） |
| `kernel.jl` | [[kernel]] | 作为关系的核密度估计：带带宽选择的批量 KDE、一个支持在线遗忘的 KDE |
| `implicit.jl` | [[implicit]] | 确定性的隐式推断及其伴随反向传播 |
| `orbits.jl` | [[orbits]] | 已知对称性轨道上的解：稳定性以及跨该轨道的拉回 |
| `energy_network.jl` | [[energy_network]] | 能量参数化的预测器：$\varepsilon = \sigma_t\nabla_x E_\theta$，保守得分，关系的能量 |
| `product.jl` | [[product]] | 同一组变量上关系的乘积：交集，并带有进入每个因子的伴随 |
| `implicit_factor.jl` | [[implicit_factor]] | 带 `ImplicitProx` 的 `DiffusionFactor`：报告与逐通道拉回 |
| `proxdm.jl` | [[proxdm]] | 近端扩散模型：近端接口、精确 oracle、采样器、近端推断 |
| `ext/` | [[backends]] | 网络的导数穿过任意 AD 后端（DifferentiationInterface、Reactant） |

概念笔记在 `vault/Families/Diffusion/`，入口 [[The Diffusion Family]]。

## `LenticulumCore` 已经有的东西

核心包无需改动，这迄今是最有力的证据，说明它的抽象选对了：

- `ProximalInversion(prox)` 存在于 `lens.jl`，其 docstring 早已点名*这个包*与 *RED-Diff*。该定义在尚未有任何实现时就已写下。
- 带逐通道精度的 `Polarity` 恰是 $P = \rho_{in}P_{in} + \rho_{out}P_{out} + \rho_{latent}P_{latent}$，包括 `default_precision(Observed()) = Inf`。
- `GradedEnergySpace` 无需新类型即可表达 `(clamp, score)` 拆分。
- `DiracBelief` 正是 RED-Diff 变分族实际产生的东西。

它*没有*处理的一处接口情形，如今已从两个方向得到确认：`energy(factor, x, a, y, ps, st)` 签名假定因果的 $X/Y$ 拆分。`constraint.md` §3 从非因果一侧暴露了这一限制；`factor.md` §4 在这里再次暴露。两个独立的因子族都遇到同一问题，说明这是接口 bug，而非小毛病。

## 两个值得先说的性质

**可选的自动微分。**RED-Diff 使用前向传播和钳制梯度
$P^2(z-z_0)$。模型实现 `LuxCore.AbstractLuxLayer`。隐式和近端推断使用 `ImplicitSolvers` 进行 Picard 迭代和线性求解（[[Shared Solver Layer]]）。对于学得网络的导数，用户通过
`NoisePredictor(…; ad = AutoZygote())` 或任何其他 ADTypes 对象选择后端，具体实现由包扩展提供（[[backends]]）。去噪器本身的训练就是普通的 Lux 训练。

**求逆返回 `DiracBelief`。**这正是论文自身采用的变分族（$\sigma\to0$），并不是捷径；它也是把该因子放进图中后诸多不便的根源——见 [[factor]] §5。

## 它如何被测试

恰好有一个闭式扩散模型，测试套件就建立在这个模型上：对高斯数据 $x_0\sim\mathcal{N}(0,\Sigma)$，

$$
p_t = \mathcal{N}(0,\ \alpha_t^2\Sigma+\sigma_t^2 I),
\qquad
\varepsilon_\theta(x,t) = \sigma_t(\alpha_t^2\Sigma+\sigma_t^2I)^{-1}x
$$

其中的噪声预测器是*训练得完美的*。以它为对照：

- Tweedie 的 `denoise` 在浮点精度内重现精确的线性高斯后验均值；
- RED-Diff 的正则项退化为线性收缩 $\kappa x$，且 $\kappa$ 有闭式；
- 使用校准后的 $\lambda$ 时，RED-Diff 的不动点**就是**精确的高斯后验均值，二者之差只在 Monte-Carlo 噪声范围内，而该噪声对种子取平均后会消去；
- 而对于相关先验，任何单一 $\lambda$ 都无法做到这一点——见 [[reddiff]] §4.2。

这与父包中 `GaussianFactor` 的做法相同：构造一个一切皆可计算的情形，用算术结果检验框架，而不是让框架与自身对照。

相关：[[Implicit Learners]]、[[The Diffusion Family]]、[[ImplicitREDDiff]]、
[[Factors are Parameterized Statistical Games]]、[[Channels and Polarity]]

## 带标签的变分界（2026-10-27，LP-009）

该模块在 [[factor]] 之后加载 [[bound]]。它扩展 LenticulumCore 中各自独立的
`free_energy_upper_bound` 与 `estimate_free_energy_upper_bound` API。新增的有限 VP 链似然已经归一化，并包含终端律和高斯解码器；图中的
`(clamp,score)` 表达仍只是去噪替代量，而不是后验熵或 ELBO。

加载 Reactant 后，`clear_reactant_cache!()` 会释放包缓存中对已编译程序及其预测器的引用。
