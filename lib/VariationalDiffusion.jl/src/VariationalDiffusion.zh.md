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
| `kernel.jl` | [[kernel]] | 作为关系的核密度估计：带带宽选择的批量 KDE、一个在线遗忘的 KDE |
| `implicit.jl` | [[implicit]] | 确定性的隐式推断及其伴随反向传播 |
| `orbits.jl` | [[orbits]] | 已知对称轨道上的答案：稳定性与跨它的拉回 |
| `energy_network.jl` | [[energy_network]] | 能量参数化的预测器：$\varepsilon = \sigma_t\nabla_x E_\theta$，保守得分，关系的能量 |
| `product.jl` | [[product]] | 同一组变量上关系的乘积：交，带进入每个因子的伴随 |
| `implicit_factor.jl` | [[implicit_factor]] | 带 `ImplicitProx` 的 `DiffusionFactor`：报告与逐通道拉回 |
| `proxdm.jl` | [[proxdm]] | 近端扩散模型：近端接口、精确 oracle、采样器、近端推断 |
| `ext/` | [[backends]] | 网络的导数穿过任意 AD 后端（DifferentiationInterface、Reactant） |

概念笔记在 `vault/Families/Diffusion/`，入口 [[The Diffusion Family]]。

## `LenticulumCore` 已经有的东西

core 无需改动，这是迄今最强的证据，说明它的
抽象选对了：

- `ProximalInversion(prox)` 存在于 `lens.jl`，其 docstring 早已点名*这个
  包*与 *RED-Diff*。它写在有任何实现之前。
- 带逐通道精度的 `Polarity` 恰是 $P = \rho_{in}P_{in} +
  \rho_{out}P_{out} + \rho_{latent}P_{latent}$，包括 `default_precision(Observed()) = Inf`。
- `GradedEnergySpace` 无需新类型即可表达 `(clamp, score)` 拆分。
- `DiracBelief` 正是 RED-Diff 变分族实际产生的东西。

它*没有*的一样东西，如今从两个方向得到确认：`energy(factor, x, a, y, ps, st)` 签名假定因果的 $X/Y$ 拆分。`constraint.md` §3 从
非因果一侧撞上它；`factor.md` §4 在这里又撞上。两个独立的因子族
意味着这是接口 bug 而非小毛病。

## 两个值得先说的性质

**可选的自动微分。**RED-Diff 用前向传播与钳制梯度
$P^2(z-z_0)$。模型实现 `LuxCore.AbstractLuxLayer`。隐式与近端推断
用 `ImplicitSolvers` 做 Picard 迭代与线性求解（[[Shared Solver Layer]]）。对
学得网络的导数，用户用
`NoisePredictor(…; ad = AutoZygote())` 或任何其他 ADTypes 对象选择后端，由包扩展
提供（[[backends]]）。训练去噪器本身是普通的 Lux 训练。

**求逆返回 `DiracBelief`。**那是论文自己的变分族
（$\sigma\to0$），不是捷径，也是把该因子放进图后诸多别扭的根源——见 [[factor]] §5。

## 它如何被测试

恰好存在一个闭式的扩散模型，测试套件就建立在它上面：对高斯
数据 $x_0\sim\mathcal{N}(0,\Sigma)$，

$$
p_t = \mathcal{N}(0,\ \alpha_t^2\Sigma+\sigma_t^2 I),
\qquad
\varepsilon_\theta(x,t) = \sigma_t(\alpha_t^2\Sigma+\sigma_t^2I)^{-1}x
$$

是一个*完美训练的*噪声预测器。以它为对照：

- Tweedie 的 `denoise` 到浮点精度重现精确的线性高斯后验均值；
- RED-Diff 的正则化塌缩为线性收缩 $\kappa x$，$\kappa$ 有闭式；
- 配校准的 $\lambda$，RED-Diff 的不动点**就是**精确的高斯后验
  均值，差在随种子平均消去的 Monte-Carlo 噪声内；
- 而任何单个 $\lambda$ 都无法对相关先验做到同样——见 [[reddiff]] §4.2。

这与父包中 `GaussianFactor` 的做法相同：构造出一切都可算的
那一个情形，让框架对照算术而非对照
它自己。

相关：[[Implicit Learners]]、[[The Diffusion Family]]、[[ImplicitREDDiff]]、
[[Factors are Parameterized Statistical Games]]、[[Channels and Polarity]]

## 带标签的变分界（2026-10-27，LP-009）

该模块在 [[factor]] 之后加载 [[bound]]。它扩展 LenticulumCore 分离的
`free_energy_upper_bound` 与 `estimate_free_energy_upper_bound` API。新的归一化
有限 VP 链似然包含终端律与高斯解码器；图的
`(clamp,score)` 表达仍是去噪替代量，不是后验熵或 ELBO。

加载 Reactant 后，`clear_reactant_cache!()` 释放包对已编译程序
及其预测器的缓存引用。
