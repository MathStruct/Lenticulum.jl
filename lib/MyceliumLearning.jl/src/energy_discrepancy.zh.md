#implementation #derivation

> 为一个并非其数据之归一化密度的学得能量准备的损失（[[LP-022 Constraint factors are normalised in their residual, not their channels|LP-022]]）：非归一化的环面因子、状态被观测的 DEQ、你自己的能量。它把每个数据点的能量与少数扰动
> 点的能量比较。不采样模型，不在数据中求导。它学到精确到常数的能量。

> 来源：Schröder, Ou, Lim, Li, Vollmer & Duncan, *Energy Discrepancies: A Score-Independent Loss for Energy-Based Models*, NeurIPS 2023（[arXiv:2307.06431](https://arxiv.org/abs/2307.06431)），§3（定理 2：短扰动是得分匹配，长扰动是极大似然）、§4（带 $w$ 的估计器，定理 3）、附录 B.1（偏差）、附录 D.3（二值数据）。§1 与 §2 的推导在此写出；$w=1$ 对每个 $M$ 都有正确的最小化子是在此推导的、未见于该论文。代码：`energy_discrepancy.jl`；测试：`lib/MyceliumLearning.jl/test/energy_discrepancy.jl`、`lib/AlgebraicFactors.jl/test/energy_discrepancy.jl`、`lib/ImplicitLayers.jl/test/energy_discrepancy.jl`；此前的测量：`lib/VariationalDiffusion.jl/examples/clean_energy.md`（F12）
>
> 文献：[[Bibliography#^schroeder2023discrepancy|Schröder et al. 2023]]

## 1. 损失

设 $p$ 为数据的律、$q(y\mid x)$ 为扰动一个点的核、$E$ 为能量。**能量差异**是

$$
\mathrm{ED}(E) = \mathbb E_{p(x)}[E(x)] - \mathbb E_{p(x)q(y\mid x)}\bigl[E_q(y)\bigr], \qquad E_q(y) = -\log\int q(y\mid x')\,e^{-E(x')}\,dx' .
$$

写 $p_E(x\mid y) = q(y\mid x)e^{-E(x)+E_q(y)}$。它对每个 $E_q$ 有限的 $E$ 都归一化，即便 $e^{-E}$ 本身没有有限积分。则

$$
\mathrm{ED}(E) = -\mathbb E\bigl[\log p_E(x\mid y)\bigr] + \mathbb E\bigl[\log q(y\mid x)\bigr],
\qquad
\mathrm{ED}(E) - \mathrm{ED}(-\log p) = \mathbb E_y\,\mathrm{KL}\bigl(p(x\mid y)\,\Vert\,p_E(x\mid y)\bigr) \ge 0 .
$$

所以它是"从扰动版本猜数据点"的负对数似然。若 $q>0$，取等需要 $e^{-E(x)}/p(x)$ 只是 $y$ 的函数、从而是常数：最小化子是 $E = -\log p$ 到加性常数。

**只扰动部分通道。**若 $q$ 不动通道 $c$，则 $y$ 决定 $x_c$，且同一论证对其每个值成立：最小化子是 $E(x) = -\log p(x_{\text{rest}}\mid x_c)$ 到一个 $x_c$ 的函数。这正适合能量沿自身平坦的关系，如 DEQ：其 $e^{-E}$ 在两个通道上没有有限积分，但在给定输入的状态上有。

## 2. 估计器

这里的核是对称的，$q(y\mid x') = q(x'\mid y)$，所以 $e^{-E_q(y)}$ 是对点 $x'_j\sim q(\cdot\mid y)$ 的期望。每个数据点一个 $y$、$M$ 个这样的点，

$$
L_{M,w} = \frac1N\sum_i \log\Bigl(\frac wM + \frac1M\sum_{j=1}^M e^{E(x_i)-E(x'_{ij})}\Bigr) .
$$

即论文带 $w$ 稳定化的对比形式。点从外部交给损失，所以求微分时它们是固定的。

**值的偏倚是 $O(1/M)$。**以 $v = \mathbb E[e^{E(x)-E(x')}\mid x,y]$，到领头阶

$$
\mathbb E[L_{M,w}] - \mathrm{ED} \approx \mathbb E\Bigl[\frac{w}{M v} - \frac{\operatorname{Var}(e^{E(x)-E(x')}\mid x,y)}{2Mv^2}\Bigr] .
$$

第二部分，Jensen 不等式，使损失偏低。优化器可以利用它：$w=0$ 时，在某个数据点的全部 $M$ 个点上都高的能量会无界地压低损失，尽管 $\\mathrm{ED}$ 有界。测试 "the value, its closed form and its bias" 有高斯的闭式。

**$w=1$ 时每个 $M$——包括 $M=1$——的最小化子都是对的。**此时

$$
L_{M,1} = -\frac1N\sum_i \log\frac{e^{-E(x_i)}}{e^{-E(x_i)}+\sum_j e^{-E(x'_{ij})}} - \log M ,
$$

即一个要在 $M+1$ 个点中找出数据点的分类器的交叉熵。给定 $y$ 与无序点 $u_0,\dots,u_M$，数据点是 $u_k$ 的概率正比于 $p(u_k\mid y)\prod_{l\ne k}q(u_l\mid y)$。由 $p(u\mid y)\propto p(u)q(y\mid u)$ 与 $q$ 对称，那正比于 $p(u_k)$。交叉熵在分类器取这些概率处最小，即 $e^{-E}\propto p$。所以期望损失在 $E=-\log p$ 处极小，对任何核宽都成立；$M$ 与宽度只改变采样误差的大小。它是噪声对比估计的一种形式，其中噪声由数据点制造。
F12 用了这个值，它也是默认。

其他 $w$ 下最小化子错一个随 $M\to\infty$ 消失的量：$w>1$ 过平、$w<1$ 过陡。测试 "w = 1 has the right minimiser" 不加采样地对四状态律的全部构形求和：真能量处梯度对 $w=1$、$M=1,2,3$ 低于 $10^{-14}$，对 $w=4$ 指向更平的能量、$w=1/4$ 指向更陡的。

**什么是精确的、什么不是。**精确：$w=1$ 时期望损失的最小化子；给定点下损失的导数。近似：值作为 $\\mathrm{ED}$ 的估计（偏倚 $O(1/M)$），以及从 $N$ 个数据点及其抽取点做的任何拟合（采样误差，比极大似然的大）。

## 3. 实现

- `energy_discrepancy(e, E)` 接受能量：数据的 `N` 个与扰动点的 `M × N` 个。能一次评一个批的网络用此形式。
- `energy_discrepancy(f, points, perturbed, ps, st)` 按**全部**通道在点上评一个因子，用它在图自由能中的那一项，逐点进行。没有值的通道被拒绝，因为因子会把它积分掉。
- `perturbed_points(rng, points, kernels; M)` 抽取。`GaussianPerturbation(σ)` 或 `GaussianPerturbation(lo, hi)`，每数据点一个宽度；`LabelPerturbation(labels; probability)`，把标签换成均匀的。全部通道取 `probability = 1` 时，$y$ 对 $x$ 什么都不说明，$\\mathrm{ED}$ 到加性常数就是负对数似然本身。

和的对数在减去 $\\max(\\max_j(E(x)-E(x'_j)),\log w)$ 之后取，该项在导数中保持常数（其导数相消）。只要差 $E(x)-E(x'_j)$ 是能量类型的数，结果既不溢出也不会变成 $\\log 0$。对类型而言过大的差被拒绝，远低于零的计为 $-\\infty$（$w=0$ 时若某数据点的每个差都如此则拒绝）。

能量为 $+\infty$ 的扰动点是支集之外的点。它对和与和的导数都无贡献，无论其能量的导数如何。这在参数移动时点保持在外的地方精确。在参数即将放它进来的地方不精确：对 $t=0$ 处的 $E(x')=-\log t$，该项是 $t\,e^{E(x)}$，斜率非零，但 $E$ 的导数无穷而损失取 0。

一步训练，任意规则或优化器：

```julia
P = perturbed_points(rng, batch, (z = GaussianPerturbation(0.05, 1.0),); M = 16)
g = parameter_gradient(p -> energy_discrepancy(f, batch, P, p, st), ps; ad = AutoForwardDiff())
```

## 4. 它做不到什么

- **常数。**$E$ 与 $E+c$ 的损失相同。带自由常数的能量会从自适应优化器放大的舍入误差中得到一个随机的常数（F12）。绝对水平归 L14。
- **相距甚远的模式的权重。**若没有扰动从一个模式通向另一个，其相对权重对损失没有影响：对 $\pm4$ 处的模式与 0.2 的步长，错误权重处的斜率低于 $10^{-12}$（一项 `@test_broken`）。宽度在 0.2 到 6 之间对数均匀时权重能找到。最宽的核必须够得着最远的模式。
- **只沿未扰动通道移动能量的参数**不被学习，得零梯度。
- **冻结参数、图与小批量循环。**该损失属于一个全部通道被观测的因子。它不是图自由能的项，`train!` 与 `freeze` 不认识它。带隐邻居的因子不覆盖。
- **多维。**这里没测过三维以上的。估计的方差必须预期随维数增长，因为多数扰动点那时是不太可能的点。NCE 训练的干净能量在带四个以上自由方向的曲面附近失败过（F53）。
- **设备数组。**接受能量的形式可以在上面跑（用 JLArrays 测试过，未在 GPU 上）。抽点与逐点评因子是宿主代码。
- `free_energy_gradient` 的警告（LP-022）不变：此损失是该梯度的替代，不是它的疗法。
