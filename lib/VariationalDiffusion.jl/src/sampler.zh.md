#implementation

> 查询返回的是样本，而不只是模式：反向扩散在每一步替换硬钳制坐标。根查找返回每个吸引盆中最典型的答案；`implicit_sample` 返回来自 $p(z_F \mid z_C)$ 的采样，因此可独立检查 `implicit_mixture` 根据 Laplace 质量估计的分支权重。

> 来源：代码：`sampler.jl`、`twisted.jl`；Wu et al., *Practical and Asymptotically Exact Conditional Sampling in Diffusion Models*, NeurIPS 2023（§6）；Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020（祖先步）；Song et al., *Score-Based Generative Modeling through SDEs*, ICLR 2021（以替换做修补）；Lugmayr et al., *RePaint*, CVPR 2022（重采样）；Kingma et al., *Variational Diffusion Models*, NeurIPS 2021（log-SNR）
>
> 文献：[[Bibliography#^wu2023tds|Wu et al. 2023]] · [[Bibliography#^ho2020ddpm|Ho et al. 2020]] · [[Bibliography#^song2021sde|Song et al. 2021]] · [[Bibliography#^lugmayr2022repaint|Lugmayr et al. 2022]] · [[Bibliography#^kingma2021vdm|Kingma et al. 2021]] · [[Bibliography#^ho2022cfg|Ho & Salimans 2022]]
>
> 理论：[[Implicit Diffusion Learners]] · [[Inference Signatures]] · [[Mixture Belief]]

## 1. 采样器

从 $x_T \sim \mathcal N(0, I)$ 出发，每一步 $t \to u < t$ 都从 Gaussian $q(x_u \mid x_t, \hat x_0)$ 采样，其中 Tweedie 估计为 $\hat x_0 = (x_t - \sigma_t\hat\varepsilon)/\alpha_t$（DDPM 的祖先采样步，按 VP-SDE 的 $\alpha_t, \sigma_t$ 写出）；随后用 $\alpha_u z_{0,C} + \sigma_u\xi$ 覆写钳制坐标，即钳制自身的前向边际。最后一步返回钳制坐标已精确设置的 $\hat x_0$。`resample = r` 时，每步之后重新加噪 $u \to t$ 并重复 $r$ 次（RePaint），使自由坐标赶上钳制。

`ρ` 采用求解器的极性编码：`Inf` 表示钳制，`0` 表示自由。软证据（有限的正 `ρ`）需要 `twisted = true`（§6），二者一致。缺少该选项时调用会被拒绝：仅靠引导（DPS 及其相关方法）是近似的，此处若静默近似，就会破坏采样器作为检查的用途。

## 2. 设计决策

- **使用预测器，而不是节点。**场的固定节点用于根查找的求积，而采样器需要整个噪声范围。
- **在 log-SNR 上均匀取值的网格。**在 $t$ 上均匀取值的网格几乎不在低噪声处花费步数，而密度的细结构正在那里：在单位圆混合（数据宽度 0.05）上，100 步所得样本的径向散布为 0.034；使用 log-SNR 网格时为 0.047。实现使用 $\log(\alpha_t/\sigma_t)$，即 [[schedule]] §3 中功率 log-SNR 的一半。常数因子不会改变均匀网格（LP-018.10）。
- **与场一样批处理。**`m.batched` 时，所有链每步只调用一次网络；否则每条链分别调用一次。相同 `rng` 下，两种方式得到相同的采样。

## 3. 在圆上实测

单位圆上有 128 个分量的混合（宽度 0.05），上半部分的权重是下半部分的三倍：

| | upper branch | $\lvert y\rvert$ |
|---|---|---|
| exact, given $x = 0.3$ | 0.75 | $0.952 \pm 0.052$ |
| `implicit_sample`, 100 steps, no resampling | 0.74 | $0.927 \pm 0.065$ |
| `implicit_sample`, 100 steps, `resample = 3` | 0.75 | $0.951 \pm 0.048$ |
| `implicit_mixture` (Laplace weights) | 0.78 | modes at $\pm 0.954$ |

单纯替换能得到正确的分支频率，但会把样本拉向中心：自由坐标的早期历史不知道钳制的位置。三次重采样可以修正这一点，但代价变为原来的四倍。无条件（没有钳制）时，样本半径为 $0.999 \pm 0.047$，而数据为 $1.001 \pm 0.050$。

## 4. 校正步与重加权

`corrector = :langevin | :mala` 在每个噪声水平增加马尔可夫链步，`smc = true` 则按水平对链加权并重采样，构成序列 Monte Carlo 采样器。对于单个模型，反向过程本身已经一致，这些选项只是进一步细化它。它们用于关系的乘积，因为求和后的得分并不是加噪后乘积的得分（[[product]] §5）。使用 `smc` 时，钳制坐标沿 $\alpha_u z_{0,C}$ 无噪声变化；在上面的圆上钳制 $x = 0.3$ 时，它无需 RePaint 重采样即可使上分支权重为 0.75（一项测试）。

使用学得的能量时，`smc` 会按该能量给分支加权，而低噪声下的去噪可能仍保留错误权重。[[energy_shares]] 中，一个圆因此丢失了 10% 的质量，而 `resample = 3` 保留了它。

## 5. 保持钳与 guidance

对于带噪声块的预测器（[[predictor]] §6），`clamp_level = tmin` 会让每个完全钳制的块在整个反向扩散中保持在该水平，而不是用其前向边际替换。网络看到干净的钳制，如同按独立块时间训练时一样，自由坐标则遵循条件得分。仅部分钳制的块（例如半个图像）仍会被替换。`guidance = w` 会混入无条件预测 $(1 + w)\,\hat\varepsilon(x, z_C) - w\,\hat\varepsilon(x, \varnothing)$，保持的块在其有噪声的位置取水平 1（无分类器引导，Ho & Salimans 2022）。

在 $(\pm1, \pm1)$、宽度 0.1 的两个分量上，将 $x$ 钳制在 1，进行 2000 次采样（精确条件分布为 $\mathcal N(1, 0.1^2)$）：

| | mean of $y$ | std of $y$ |
|---|---|---|
| replacement | 0.981 | 0.142 |
| held clean | 1.005 | 0.098 |
| held, guidance 2 | 1.010 | 0.094 |

替换会滞后于钳制，得到的分布过宽；保持钳制则得到条件分布。对于精确模型，引导只会使分布更尖；它用于条件分布过弱的学得模型（MNIST，[[MNIST in Both Directions]] §6）。保持钳制不能与校正器或 SMC 组合。

## 6. 软证据：twisted 采样器

`twisted = true` 采样“模型的反向过程乘以似然”所得分布，似然为 $g_0(x)=\exp(-\tfrac12\sum_i\rho_i^2(x_i-z_{0,i})^2)$（Wu et al. 2023，待办项 F4f）。链的当前状态 $x_t$ 通过 Tweedie 估计给出该似然的猜测，

$$\tilde g_t(x_t)=\prod_{i:\rho_i>0}\mathcal N\!\left(z_{0,i};\ \hat x_{0,i}(x_t),\ \rho_i^{-2}+\sigma_t^2\right),$$

每个水平只相差一个常数因子：代码略去了归一化，而它对所有链都相同。每个祖先采样步 $\mathcal N(\mu, s^2I)$ 都移动到 $\mathcal N(\mu+s^2\nabla\log\tilde g_t, s^2I)$，权重

$$w=\frac{\mathcal N(x_u;\mu,s^2)}{\mathcal N(x_u;\mu+s^2\nabla\log\tilde g_t,s^2)}\cdot\frac{\tilde g_u(x_u)}{\tilde g_t(x_t)}$$

用于修正这一移动。各权重相乘后只留下最后的 $\tilde g$，即似然本身（其中 $\sigma$ 设为 0）。因此猜测只影响方差，采样随 $n$ 增大而一致。有效链少于一半时重采样。梯度需要噪声预测的向量-Jacobian 乘积（`epsilon_vjp_input`），不需要能量。

oracle 测试（`test/f4f_twisted.jl`）与随机混合的精确后验对照，并在 8 步、反向过程已经不再是混合时，与重加权后的该过程对照。

**证据可以有多尖？**`examples/twisted_sampler.jl`：4 个宽度 0.1 的 Gaussian 混合，每个坐标上的证据宽度为 $1/\rho$，100 步、2000 条链，取 10 个随机情形的均值：

| $d$ | $\rho$ | error of the mean, in posterior standard deviations | spread / exact | distinct draws |
|---|---|---|---|---|
| 2 | 1, 10, 100 | 0.04, 0.08, 0.03 | 0.99, 0.98, 1.00 | 90 %, 79 %, 59 % |
| 8 | 1, 10, 100 | 0.03, 0.06, 0.06 | 0.97, 0.97, 1.00 | 89 %, 82 %, 36 % |
| 32 | 1, 10, 100 | 0.03, 0.08, 0.32 | 0.95, 0.97, 1.03 | 89 %, 78 %, 11 % |

使用 200 条链时，最后一个均值偏离 0.72；即使增加到 400 步，也只把 0.32 降到 0.24。2 维时，分量份额的偏差至多 0.025（TV）。8 和 32 维时，证据大多只指向一个分量，因此这些情形对份额能说明的问题很少。

**硬钳制**（F55）。软证据旁的 `ρ` 中的 `Inf`，或单独使用时，都表示极限 $\rho_i^{-2}=0$。最后一步把钳制坐标设为 $\alpha z_{0,i}$，并按祖先采样步在该值处的密度给链加权。这与 `smc` 使用同一约定，但不需要能量。数据范围外的钳制会消耗链：两个份额分别为 0.3 和 0.7 的分量，都距钳制 $\delta$ 个标准差，200 步、10 次运行（`examples/twisted_sampler.jl`）：

| $\delta$ | 0 | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| error of the share, 1000 chains | 0.021 | 0.061 | 0.052 | 0.050 | 0.073 | 0.233 |
| error of the share, 8000 chains | 0.006 | 0.008 | 0.011 | 0.015 | 0.041 | 0.087 |

各次运行的均值介于 0.29 和 0.32 之间，因此这是散布，不是偏置。

**使用训练后的网络**（`examples/twisted_network.jl`：[[energy_shares]] 的能量网络和查询、两个种子、1000 条链、5 次运行），分支份额相对律的平均 TV：

| | twisted | `resample = 3` |
|---|---|---|
| D-curve, clamps | 0.038 | 0.042 |
| circles, clamps | 0.051 | 0.024 |
| D-curve, $x\sim\mathcal N(0.5,0.3^2)$ | 0.022 | not possible |
| circles, $x\sim\mathcal N(0.5,0.3^2)$ | 0.025 | not possible |

因此，软证据使用 twisted 采样器，单独钳制使用 `resample`。钳制时，twisted 采样器只在 D 曲线的 $x=0.8$ 和 $0.9$ 处更好；那里 `resample` 每次运行的偏差约 0.1。其他位置 twisted 的散布更大，单次运行可达 0.19。如果证据像这里一样宽，还有更简单的方法：不带证据采样，再按似然给采样加权。40000 个这样的采样与律相差不超过 0.003。

DPS、ΠGDM、DiffPIR、DDRM、DAPS 和 MCG 曾在已知后验上与它比较（[[posterior_samplers]]）。没有一种方法表现得和它一样好，因此库中只保留这一种。

**乘积**（F56）。`ProductRelation` 也可使用，无论是否带证据，都不需要能量；权重还会修正求和后的得分（[[product]] §5）。它会拒绝非噪声起点、在 `tmin` 处比噪声更窄的关系、使权重无法归一化为律的情形，以及步数过少的情形。单个关系时不检查前两项；那里的错误与单纯采样相同。

**作为函数的似然**（F60，`likelihood = f`；`test/f60_likelihood.jl`）。`f(Z, v)` 返回 $Z$ 各列对应干净状态的对数似然，若具有梯度也会返回梯度。它是 $\tilde g$ 的又一个因子：最后一个水平之前取 $\exp f(\hat x_0(x_t), v)$，其中 $v=\sigma_t^2$（乘积时取 $\gamma\sigma_t^2$），最后一级取采样的 $g(Z)=\exp f(Z,0)$。记无引导步为 $r$、引导步为 $\tilde r$，链的权重相乘为

$$\tilde g_T(x_T)\prod_{t\to u}\frac{r(x_u\mid x_t)}{\tilde r(x_u\mid x_t)}\,\frac{\tilde g_u(x_u)}{\tilde g_t(x_t)}=g(Z)\prod_{t\to u}\frac{r(x_u\mid x_t)}{\tilde r(x_u\mid x_t)} .$$

- *随 $n$ 增大而精确*：律是模型反向过程在给定步数下的分布乘以 $g$。$v>0$ 处的猜测会相消。移动一步的向量可以是由当前状态计算的任何量，因此梯度可能错误或缺失。为此猜测必须有限：过早被排除的链无法返回。$v=0$ 处允许 `-Inf`，因此 $g$ 可以是硬约束。
- *近似*：反向过程本身（步数、`tmin`、网络），与没有似然时相同；乘积权重的上限也相同；有限 $n$ 下的一切同样近似，如下表。
- *钳制*在调用函数前填入。
- *引导受限*：仅在给定函数时，每步、每坐标最多限制为 10 个噪声标准差。权重对任何引导都正确；试运行中，良好的猜测需要 0.1 到 4 的引导强度（对链取均方根，再取一次运行中的最大值）。没有该限制时，下表中忽略 $v$ 的 $d=2$、$\rho=100$ 情形误差为 822，而不是 0.19：一些运行把所有链都抛到远处，而 41% 的互异采样没有显示这一点。
- *未检查*：$g$ 与模型的乘积是否具有有限积分，以及梯度是否属于 $f$。

- *乘积的检查*（见 [[product]] §5 末尾）需要 $g$ 的曲率，并在采样处测量，再像软证据一样计入。测量可能漏掉窄峰和墙，因此对于函数，在找不到可归一化律时会发出警告，而不是拒绝。

猜测的代价如下：以函数形式给出宽度为 $1/\rho$ 的 Gaussian（`examples/twisted_likelihood.jl`：4 个宽度 0.1 的 Gaussian 混合、100 步、2000 条链，取 10 个随机情形的均值）。均值误差以后验标准差计，括号内是互异采样的份额：

| $d$ | $\rho$ | widened by $v$ | $v$ ignored | widened, no gradient | 0 before $v=0$ |
|---|---|---|---|---|---|
| 2 | 1 | 0.04 (90 %) | 0.03 (89 %) | 0.03 (71 %) | 0.03 (64 %) |
| 2 | 10 | 0.08 (79 %) | 0.14 (88 %) | 0.08 (74 %) | 0.10 (20 %) |
| 2 | 100 | 0.03 (59 %) | 0.19 (83 %) | 0.04 (54 %) | 1.11 (1 %) |
| 8 | 1 | 0.03 (89 %) | 0.03 (90 %) | 0.03 (87 %) | 0.04 (25 %) |
| 8 | 10 | 0.06 (82 %) | 0.07 (82 %) | 0.07 (78 %) | 0.27 (8 %) |
| 8 | 100 | 0.06 (36 %) | 0.22 (71 %) | 0.08 (30 %) | 5.15 (0 %) |

互异采样的份额无法显示第二列的误差，因此应加宽尖锐的似然。若 $-\log g$ 的曲率最大为 $\kappa$，乘以因子 $1/(1+\kappa v)$ 即可；对于各方向宽度相同的 Gaussian，这是精确的。这里梯度不如宽度重要。

乘积权重上限的代价（`_capped`，[[product]] §5）。在尖锐的 $g$ 的峰值位于不同速率的位置时，它会强烈起作用。例如 $\mathcal N(0,1)^2$，以及 0 和 3 处宽度 0.02 的两个峰，缩放后各占后验的一半。24 次运行、每组 2000 条链中远峰的份额（同一脚本；均值 ± 标准误，精确值为 0.5）：

| steps | 60 | 150 | 400 |
|---|---|---|---|
| with the cap | 0.590 ± 0.017 | 0.604 ± 0.023 | 0.623 ± 0.025 |
| without | 0.784 ± 0.010 | 0.633 ± 0.021 | 0.572 ± 0.020 |

因此在 60 步时，上限移动了 0.19 的质量；#263 的评审使用另一个猜测测得 0.27。这里它碰巧有帮助。步数更多时，两者差别处于散布范围内，但份额仍偏差约 0.1，无论是否带上限：对于这样的峰，2000 条链太少，单次运行的散布就约 0.1。不要相信遥远而尖锐峰值的份额。

限制：不能与校正器、`smc`、保持钳制或引导组合；不返回权重（最后一次重采样给出等权）。未测量：GPU 上的耗时。待办项 F60。

相关：[[implicit]]、[[product]]、[[proxdm]]、[[MNIST in Both Directions]]

## LP-113 评审修复

log-SNR 网格过去会在构造区间或反向步中因无效时间或步数而失败。`implicit_sample` 在入口检查 `steps`、`schedule.tmin` 和 `T`。`LP-113 VD-H3` 覆盖这些指定错误，并检查 VP 调度在零处的干净端点。

## LP-114 转移方差

VP 采样器用 `-expm1(-(t-u)β((t+u)/2))` 计算前向方差。仿射速率给出区间上的精确积分，包括相邻浮点时间。祖先采样步、保持钳制、SMC 和重新加噪共享这一计算。回归测试在相邻的 Float32 时间和分开的 Float64 时间下，用 BigFloat 算术检查后验标准差。

如果所有粒子的对数权重都为 `-Inf`，或任一为 `NaN`，SMC 会在计算 ESS 或重采样之前抛出 `ArgumentError`。部分粒子为 `-Inf` 时，该子集的质量仍为零。

采样器以点、精度、调度和时间端点类型提升后的类型开始。默认结束时间取调度类型中的单位值。后续采样使用迭代量的类型。

保持钳制接受 VP 调度闭区间 `[0, 1]` 内的噪声水平。

保持钳制的采样器还会在抽取粒子和计算时间之前，按非零引导权重提升类型。精度向量的元素类型为抽象类型时，采样器按其值的类型提升。全 Float32 的混合会把 SMC 对数权重和重采样偏移保持在 Float32。
