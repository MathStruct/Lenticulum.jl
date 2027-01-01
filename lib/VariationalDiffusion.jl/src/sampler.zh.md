#implementation

> 查询的样本，而不只是其模式：反向扩散、每步替换硬钳坐标。根查找返回每个盆
> 的最典型答案；`implicit_sample` 返回 $p(z_F \mid z_C)$ 的抽取，因而是对
> `implicit_mixture` 从 Laplace 质量估计的分支权的独立检查。

> 来源：代码：`sampler.jl`、`twisted.jl`；Wu et al., *Practical and Asymptotically Exact Conditional Sampling in Diffusion Models*, NeurIPS 2023（§6）；Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020（祖先步）；Song et al., *Score-Based Generative Modeling through SDEs*, ICLR 2021（以替换做修补）；Lugmayr et al., *RePaint*, CVPR 2022（重采样）；Kingma et al., *Variational Diffusion Models*, NeurIPS 2021（log-SNR）
>
> 文献：[[Bibliography#^wu2023tds|Wu et al. 2023]] · [[Bibliography#^ho2020ddpm|Ho et al. 2020]] · [[Bibliography#^song2021sde|Song et al. 2021]] · [[Bibliography#^lugmayr2022repaint|Lugmayr et al. 2022]] · [[Bibliography#^kingma2021vdm|Kingma et al. 2021]] · [[Bibliography#^ho2022cfg|Ho & Salimans 2022]]
>
> 理论：[[Implicit Diffusion Learners]] · [[Inference Signatures]] · [[Mixture Belief]]

## 1. 采样器

从 $x_T \sim \mathcal N(0, I)$ 出发，每步 $t \to u < t$ 从 Gaussian
$q(x_u \mid x_t, \hat x_0)$ 抽取，Tweedie 的
$\hat x_0 = (x_t - \sigma_t\hat\varepsilon)/\alpha_t$（DDPM 的祖先步，为
VP-SDE 的 $\alpha_t, \sigma_t$ 改写），然后把被钳坐标覆写为
$\alpha_u z_{0,C} + \sigma_u\xi$，钳自己的前向边际。最后一步返回设好钳的
$\hat x_0$。`resample = r` 时每步之后重加噪 $u \to t$ 并重复，$r$ 次
（RePaint），使自由坐标赶上钳。

`ρ` 用求解器的极性编码：`Inf` 是钳、`0` 是自由。软证据（有限正 `ρ`）需要
`twisted = true`（§6），这是自洽的。没有它调用被拒绝：仅 guidance（DPS 及
亲戚）是近似的，这里静默的近似会破坏采样器作为检查的用途。

## 2. 设计决策

- **用预测器、不用节点。**场的固定节点是根查找的求积；采样器需要整个噪声
  范围。
- **log-SNR 上均匀的网格。**$t$ 上均匀的网格几乎不把步花在低噪声处，而密度
  的细结构在那里：单位圆混合（数据宽 0.05）上 100 步的样本径向散布是
  0.034；log-SNR 网格下是 0.047。实现用
  $\log(\alpha_t/\sigma_t)$，[[schedule]] §3 的幂 log-SNR 的一半。常数因子
  不改变均匀网格（LP-018.10）。
- **像场一样批处理。**`m.batched` 时所有链每步一次网络调用；否则每链一
  次。同一 `rng` 下两者抽取相同。

## 3. 在圆上实测

单位圆上 128 分量的混合（宽 0.05），上半重三倍：

| | upper branch | $\lvert y\rvert$ |
|---|---|---|
| 精确，给定 $x = 0.3$ | 0.75 | $0.952 \pm 0.052$ |
| `implicit_sample`，100 步，无重采样 | 0.74 | $0.927 \pm 0.065$ |
| `implicit_sample`，100 步，`resample = 3` | 0.75 | $0.951 \pm 0.048$ |
| `implicit_mixture`（Laplace 权） | 0.78 | 模式在 $\pm 0.954$ |

朴素替换把分支频率搞对、但把样本拉向中心：自由坐标的早期历史不知道钳在哪
里。三次重采样修复它，代价四倍。无条件（无钳）下样本半径
$0.999 \pm 0.047$，数据是 $1.001 \pm 0.050$。

## 4. 校正步与重加权

`corrector = :langevin | :mala` 在每个噪声水平加 Markov 链步，`smc = true`
把链作为水平上的序贯 Monte Carlo 采样器加权重采样。单模型下反向过程本就
一致，这些选项只细化它。它们为关系的乘积而存在，其求和的得分不是被噪化的
乘积的得分（[[product]] §5）。`smc` 下被钳坐标跟 $\alpha_u z_{0,C}$ 无噪
走；在上面的圆上、钳在 $x = 0.3$，它给上分支 0.75 而无需 RePaint 的重采
样（一个测试）。

学得的能量下 `smc` 给分支该能量的权，去噪在低噪声处可能保持错误。
[[energy_shares]] 中带 10% 质量的圆就这样丢了，而 `resample = 3` 保住它。

## 5. 保持钳与 guidance

对带噪声块的预测器（[[predictor]] §6），`clamp_level = tmin` 把每个全钳块
在整个反向扩散中保持在该水平，而非用其前向边际替换。网络看到干净的钳，如
同用独立块时间训练时，自由坐标跟条件得分。只部分被钳的块（半个图像）仍被
替换。`guidance = w` 混入无条件预测，
$(1 + w)\,\hat\varepsilon(x, z_C) - w\,\hat\varepsilon(x, \varnothing)$，
保持的块在其为噪声处取水平 1（无分类器 guidance，Ho & Salimans 2022）。

在 $(\pm1, \pm1)$、宽 0.1 的两个分量上，$x$ 钳在 1，2000 次抽取（精确条件
$\mathcal N(1, 0.1^2)$）：

| | mean of $y$ | std of $y$ |
|---|---|---|
| replacement | 0.981 | 0.142 |
| held clean | 1.005 | 0.098 |
| held, guidance 2 | 1.010 | 0.094 |

替换落后于钳、出来偏宽；保持它给出条件。精确模型下 guidance 只变尖；它是
为条件太弱的学得模型准备的（MNIST，[[MNIST in Both Directions]] §6）。保
持钳不与校正器或 SMC 组合。

## 6. 软证据：twisted 采样器

`twisted = true` 采样模型的反向过程乘似然
$g_0(x)=\exp(-\tfrac12\sum_i\rho_i^2(x_i-z_{0,i})^2)$（Wu et al. 2023，
backlog F4f）。链的当前状态 $x_t$ 经 Tweedie 估计给出该似然的猜测，

$$\tilde g_t(x_t)=\prod_{i:\rho_i>0}\mathcal N\!\left(z_{0,i};\ \hat x_{0,i}(x_t),\ \rho_i^{-2}+\sigma_t^2\right),$$

到每水平一个常数因子：代码略去归一化，它对所有链相同。每个祖先步
$\mathcal N(\mu, s^2I)$ 被移到
$\mathcal N(\mu+s^2\nabla\log\tilde g_t, s^2I)$，权

$$w=\frac{\mathcal N(x_u;\mu,s^2)}{\mathcal N(x_u;\mu+s^2\nabla\log\tilde g_t,s^2)}\cdot\frac{\tilde g_u(x_u)}{\tilde g_t(x_t)}$$

修正移动。权的乘积只留下最后的 $\tilde g$，即似然本身（那里 $\sigma$ 设为
0）。所以猜测只影响方差，抽取随 $n$ 增长一致。少于一半链有效时重采样。梯
度需要噪声预测的向量-Jacobian 乘积（`epsilon_vjp_input`），不需要能量。

oracle 测试（`test/f4f_twisted.jl`）对照随机混合的精确后验，并在 8 步处
——反向过程不再是混合时——对照被重加权的那过程。

**证据可以多尖？**`examples/twisted_sampler.jl`：4 个 Gaussian 的混合、宽
0.1、每坐标宽 $1/\rho$ 的证据、100 步、2000 链、10 个随机情形的均值：

| $d$ | $\rho$ | 均值误差（以后验标准差计） | spread / exact | distinct draws |
|---|---|---|---|---|
| 2 | 1, 10, 100 | 0.04, 0.08, 0.03 | 0.99, 0.98, 1.00 | 90 %, 79 %, 59 % |
| 8 | 1, 10, 100 | 0.03, 0.06, 0.06 | 0.97, 0.97, 1.00 | 89 %, 82 %, 36 % |
| 32 | 1, 10, 100 | 0.03, 0.08, 0.32 | 0.95, 0.97, 1.03 | 89 %, 78 %, 11 % |

200 链时最后的均值偏 0.72，400 步也只把 0.32 降到 0.24。2 维下分量份额至多
偏 0.025（TV）。8 与 32 维下证据多半指名一个分量，所以这些情形对份额说得
少。

**硬钳**（F55）。软证据旁或单独的 `ρ` 中的 `Inf` 是极限
$\rho_i^{-2}=0$。最后一步中被钳坐标设为 $\alpha z_{0,i}$，链被祖先步在该
值的密度加权。与 `smc` 同一约定，但不需要能量。数据外的钳耗费链：份额
0.3 与 0.7 的两个分量、都距钳 $\delta$ 个标准差、200 步、10 次运行
（`examples/twisted_sampler.jl`）：

| $\delta$ | 0 | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| 份额误差，1000 链 | 0.021 | 0.061 | 0.052 | 0.050 | 0.073 | 0.233 |
| 份额误差，8000 链 | 0.006 | 0.008 | 0.011 | 0.015 | 0.041 | 0.087 |

跨运行均值在 0.29 与 0.32 之间，所以这是散布不是偏置。

**带训练的网络**（`examples/twisted_network.jl`：[[energy_shares]] 的能
量网络与查询、两个种子、1000 链、5 次运行），分支份额对规律的均值 TV：

| | twisted | `resample = 3` |
|---|---|---|
| D 曲线，钳 | 0.038 | 0.042 |
| 圆，钳 | 0.051 | 0.024 |
| D 曲线，$x\sim\mathcal N(0.5,0.3^2)$ | 0.022 | 不可行 |
| 圆，$x\sim\mathcal N(0.5,0.3^2)$ | 0.025 | 不可行 |

所以软证据用它，仅钳用 `resample`。钳下 twisted 采样器只在 D 曲线的
$x=0.8$ 与 $0.9$ 更好，那里 `resample` 每次运行偏约 0.1；其余处它散布更
大，一次运行到 0.19。证据若像这里这么宽，还有更简单的办法：不带证据抽
取、按似然给抽取加权。40000 个这样的抽取与规律相差 0.003 内。

DPS、ΠGDM、DiffPIR、DDRM、DAPS 与 MCG 曾在已知后验上与它比较
（[[posterior_samplers]]）。没有一个一样好，所以库只有这一个。

**乘积**（F56）。`ProductRelation` 也行，带或不带证据、不需要能量；权还修
正求和的得分（[[product]] §5）。它拒绝不是噪声的起点、比 `tmin` 处噪声窄
的关系、不留下可归一化律的权、以及太少的步。单关系下前两个不检查；那里误
差相同，如同朴素采样。

**作为函数的似然**（F60，`likelihood = f`；`test/f60_likelihood.jl`）。
`f(Z, v)` 返回 $Z$ 各列干净状态的对数似然，有梯度时返回梯度。它是
$\tilde g$ 的又一个因子：最后水平前取
$\exp f(\hat x_0(x_t), v)$，$v=\sigma_t^2$（乘积取 $\gamma\sigma_t^2$），
最后取抽取的 $g(Z)=\exp f(Z,0)$。记无引导步为 $r$、被引导的为 $\tilde
r$，链的权相乘为

$$\tilde g_T(x_T)\prod_{t\to u}\frac{r(x_u\mid x_t)}{\tilde r(x_u\mid x_t)}\,\frac{\tilde g_u(x_u)}{\tilde g_t(x_t)}=g(Z)\prod_{t\to u}\frac{r(x_u\mid x_t)}{\tilde r(x_u\mid x_t)} .$$

- *随 $n$ 增长精确*：律是模型的反向过程在给定步数下乘 $g$。$v>0$ 处的猜测
  相消。移动一步的向量可以是任何由当前状态算出的东西，所以梯度可以是错的
  或缺失的。为此猜测必须有限：早被排除的链回不来。$v=0$ 处允许
  `-Inf`，所以 $g$ 可以是硬约束。
- *近似*：反向过程本身（步、`tmin`、网络），与无似然时一样；乘积权的上
  限，也如前；以及有限 $n$ 处的一切，如下表。
- *钳*在函数被调用前填入。
- *guidance 受限*：每步每坐标至多 10 个噪声标准差，仅给了函数时。权对任何
  guidance 是对的，试运行里好猜测要 0.1 到 4（链上的均方根，一次运行的最
  大者）。没有该限制，下表中 $v$ 被忽略的 $d=2$、$\rho=100$ 情形误差是
  822 而非 0.19：一些运行把全部链扔到远处，41% 的互异抽取没显示出来。
- *未检查*：$g$ 乘模型有有限积分，以及梯度属于 $f$。

- *乘积的检查*（见 [[product]] §5 末尾）需要 $g$ 的曲率。它们在抽取处测量
  并像软证据一样计数。测量可能漏掉窄峰与墙，所以对函数它们在找不到可归一
  化律处警告而非拒绝。

猜测的代价，对作为函数给的宽 $1/\rho$ 的 Gaussian
（`examples/twisted_likelihood.jl`：4 个 Gaussian 的混合、宽 0.1、100 步、
2000 链、10 个随机情形的均值）。均值误差以后验标准差计，括号内是互异抽取
份额：

| $d$ | $\rho$ | widened by $v$ | $v$ ignored | widened, no gradient | 0 before $v=0$ |
|---|---|---|---|---|---|
| 2 | 1 | 0.04 (90 %) | 0.03 (89 %) | 0.03 (71 %) | 0.03 (64 %) |
| 2 | 10 | 0.08 (79 %) | 0.14 (88 %) | 0.08 (74 %) | 0.10 (20 %) |
| 2 | 100 | 0.03 (59 %) | 0.19 (83 %) | 0.04 (54 %) | 1.11 (1 %) |
| 8 | 1 | 0.03 (89 %) | 0.03 (90 %) | 0.03 (87 %) | 0.04 (25 %) |
| 8 | 10 | 0.06 (82 %) | 0.07 (82 %) | 0.07 (78 %) | 0.27 (8 %) |
| 8 | 100 | 0.06 (36 %) | 0.22 (71 %) | 0.08 (30 %) | 5.15 (0 %) |

互异抽取份额显示不出第二列的误差。所以把尖似然加宽。若 $-\log g$ 的曲率到
$\kappa$，因子 $1/(1+\kappa v)$ 即可，对全方向同宽的 Gaussian 精确。这里
梯度不如宽度要紧。

乘积权上限的代价（`_capped`，[[product]] §5）。它在尖 $g$ 在不同速率处有
峰的地方强烈起作用。例子：$\mathcal N(0,1)^2$ 与 0 和 3 处宽 0.02 的两个
峰，缩放到各占后验一半。24 次运行、2000 链中远峰份额（同一脚本；均值 ±
标准误，精确 0.5）：

| steps | 60 | 150 | 400 |
|---|---|---|---|
| with the cap | 0.590 ± 0.017 | 0.604 ± 0.023 | 0.623 ± 0.025 |
| without | 0.784 ± 0.010 | 0.633 ± 0.021 | 0.572 ± 0.020 |

所以 60 步处上限移动 0.19 的质量；#263 的评审用另一个猜测测得 0.27。这里
它碰巧有帮助。步数更多时差别在散布内，但份额仍偏约 0.1，带上限与否都一
样：这样的峰 2000 链太少，一次运行就散布约 0.1。不要相信远而尖的峰的份
额。

限制：不与校正器、`smc`、保持钳或 guidance 组合；权不返回（最后一次重采
样给等权）。未测：GPU 上的时间。Backlog F60。

相关：[[implicit]]、[[product]]、[[proxdm]]、[[MNIST in Both Directions]]

## LP-113 评审修复

log-SNR 网格曾对无效时间或步数在区间构造或反向步内失败。`implicit_sample`
在入口检查 `steps`、`schedule.tmin` 与 `T`。`LP-113 VD-H3` 覆盖指名的错
误并检查 VP 调度在零处的干净端点。

## LP-114 转移方差

VP 采样器用 `-expm1(-(t-u)β((t+u)/2))` 求值前向方差。仿射速率给出区间上
的精确积分，包括相邻浮点时间。祖先步、保持钳、SMC 与重加噪共享该计算。回
归在相邻 Float32 时间与分开的 Float64 时间下用 BigFloat 算术检查后验标准
差。

全部粒子对数权为 `-Inf` 或任一为 `NaN` 时，SMC 在 ESS 或重采样之前抛
`ArgumentError`。带 `-Inf` 的子集质量仍为零。

采样器以点、精度、调度与时间端点提升后的类型出发。默认结束时间是调度类型
的一。后续抽取用迭代量的类型。

保持钳接受 VP 调度闭区间 `[0, 1]` 内的噪声水平。

保持的采样器还在抽粒子与算时间前带非零 guidance 权重提升。精度向量是抽象元
素类型时，采样器用其值的类型提升。全 Float32 的混合把 SMC 对数权与重采样偏
移保持在 Float32。
