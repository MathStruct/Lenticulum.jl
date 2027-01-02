#implementation #derivation

> 一种针对学习得到的能量的损失，该能量并非其数据的归一化密度（[[LP-022 Constraint factors are normalised in their residual, not their channels|LP-022]]）：非归一化的环面因子、状态被观测的 DEQ、你自己的能量。它比较每个数据点与少量扰动点的能量。不对模型采样，也不对数据求导。它学习得到的能量只确定到相差一个加性常数。

> 来源：Schröder, Ou, Lim, Li, Vollmer & Duncan, *Energy Discrepancies: A Score-Independent Loss for Energy-Based Models*, NeurIPS 2023（[arXiv:2307.06431](https://arxiv.org/abs/2307.06431)），§3（定理 2：短扰动对应得分匹配，长扰动对应极大似然）、§4（带 $w$ 的估计器，定理 3）、附录 B.1（偏差）、附录 D.3（二值数据）。§1 与 §2 的推导在此写出；$w=1$ 对每个 $M$ 都有正确的最小化子，这是此处推导得到且未见于该论文的结论。代码：`energy_discrepancy.jl`；测试：`lib/MyceliumLearning.jl/test/energy_discrepancy.jl`、`lib/AlgebraicFactors.jl/test/energy_discrepancy.jl`、`lib/ImplicitLayers.jl/test/energy_discrepancy.jl`；此前的测量：`lib/VariationalDiffusion.jl/examples/clean_energy.md`（F12）
>
> 文献：[[Bibliography#^schroeder2023discrepancy|Schröder et al. 2023]]

## 1. 损失

设 $p$ 为数据的律，$q(y\mid x)$ 为扰动一个点的核，$E$ 为能量。**能量差异**是

$$
\mathrm{ED}(E) = \mathbb E_{p(x)}[E(x)] - \mathbb E_{p(x)q(y\mid x)}\bigl[E_q(y)\bigr], \qquad E_q(y) = -\log\int q(y\mid x')\,e^{-E(x')}\,dx' .
$$

记 $p_E(x\mid y) = q(y\mid x)e^{-E(x)+E_q(y)}$。对于每个使 $E_q$ 有限的 $E$，上述分布都归一化，即使 $e^{-E}$ 本身没有有限积分。于是

$$
\mathrm{ED}(E) = -\mathbb E\bigl[\log p_E(x\mid y)\bigr] + \mathbb E\bigl[\log q(y\mid x)\bigr],
\qquad
\mathrm{ED}(E) - \mathrm{ED}(-\log p) = \mathbb E_y\,\mathrm{KL}\bigl(p(x\mid y)\,\Vert\,p_E(x\mid y)\bigr) \ge 0 .
$$

所以它是"从扰动版本猜数据点"的负对数似然。若 $q>0$，取等号要求 $e^{-E(x)}/p(x)$ 只依赖 $y$，因而是常数：最小化子是 $E = -\log p$，相差一个加性常数。

**只扰动部分通道。**若 $q$ 保持通道 $c$ 不变，则 $y$ 决定 $x_c$，且同一论证对其每个值成立：最小化子是 $E(x) = -\log p(x_{\text{rest}}\mid x_c)$，相差一个关于 $x_c$ 的函数。这正适合能量在关系自身方向上平坦的情形，例如 DEQ：其 $e^{-E}$ 在两个通道上没有有限积分，但在给定输入的状态上有有限积分。

## 2. 估计器

这里的核是对称的，$q(y\mid x') = q(x'\mid y)$，所以 $e^{-E_q(y)}$ 是对点 $x'_j\sim q(\cdot\mid y)$ 的期望。每个数据点对应一个 $y$ 和 $M$ 个这样的点，

$$
L_{M,w} = \frac1N\sum_i \log\Bigl(\frac wM + \frac1M\sum_{j=1}^M e^{E(x_i)-E(x'_{ij})}\Bigr) .
$$

即论文中带 $w$ 稳定化的对比形式。点由外部传给损失，因此求微分时它们保持固定。

**值的偏倚是 $O(1/M)$。**令 $v = \mathbb E[e^{E(x)-E(x')}\mid x,y]$，保留主导阶项

$$
\mathbb E[L_{M,w}] - \mathrm{ED} \approx \mathbb E\Bigl[\frac{w}{M v} - \frac{\operatorname{Var}(e^{E(x)-E(x')}\mid x,y)}{2Mv^2}\Bigr] .
$$

第二部分就是 Jensen 不等式的作用，使损失偏低。优化器可以利用这一点：$w=0$ 时，若能量在某个数据点的全部 $M$ 个扰动点上都很高，损失可以无界地降低，尽管 $\mathrm{ED}$ 有界。测试 "the value, its closed form and its bias" 给出了高斯情形的闭式。

**$w=1$ 时，每个 $M$（包括 $M=1$）的最小化子都是正确的。**此时

$$
L_{M,1} = -\frac1N\sum_i \log\frac{e^{-E(x_i)}}{e^{-E(x_i)}+\sum_j e^{-E(x'_{ij})}} - \log M ,
$$

即一个要在 $M+1$ 个点中找出数据点的分类器的交叉熵。给定 $y$ 和无序点 $u_0,\dots,u_M$ 时，数据点为 $u_k$ 的概率正比于 $p(u_k\mid y)\prod_{l\ne k}q(u_l\mid y)$。由 $p(u\mid y)\propto p(u)q(y\mid u)$ 以及 $q$ 的对称性，该概率正比于 $p(u_k)$。当分类器采用这些概率（即 $e^{-E}\propto p$）时，交叉熵最小。因此，无论核的宽度如何，期望损失都在 $E=-\log p$ 处取得最小值；$M$ 与宽度只改变采样误差的大小。这是噪声对比估计的一种形式，其中噪声由数据点生成。
F12 使用了这个值，它也是默认值。

取其他 $w$ 值时，最小化子的误差会随 $M\to\infty$ 消失：$w>1$ 时过平，$w<1$ 时过陡。测试 "w = 1 has the right minimiser" 对四个状态上的律的所有构形求和，全程不采样：在真实能量处，$w=1$ 且 $M=1,2,3$ 时的梯度低于 $10^{-14}$；$w=4$ 时梯度指向更平的能量，$w=1/4$ 时指向更陡的能量。

**什么是精确的，什么不是。**精确：$w=1$ 时期望损失的最小化子；给定点时损失的导数。近似：将值作为 $\mathrm{ED}$ 的估计（偏倚 $O(1/M)$），以及用 $N$ 个数据点及其抽取点所作的任何拟合（采样误差大于极大似然的采样误差）。

## 3. 实现

- `energy_discrepancy(e, E)` 接受能量：数据点的 `N` 个能量值和扰动点的 `M × N` 个能量值。能够一次评估整个批次的网络使用此形式。
- `energy_discrepancy(f, points, perturbed, ps, st)` 在**全部**通道上逐点评估该因子，使用它在图自由能中对应的项。缺少取值的通道会被拒绝，因为因子会将它积分掉。
- `perturbed_points(rng, points, kernels; M)` 用于抽取扰动点。`GaussianPerturbation(σ)` 或 `GaussianPerturbation(lo, hi)`，每个数据点一个宽度；`LabelPerturbation(labels; probability)`，以均匀随机标签替换原标签。全部通道取 `probability = 1` 时，$y$ 不提供关于 $x$ 的任何信息，$\mathrm{ED}$ 与负对数似然本身只相差一个加性常数。

对求和结果取对数前，先减去 $\max(\max_j(E(x)-E(x'_j)),\log w)$，该项在求导时视为常数（其导数相消）。只要这些差值 $E(x)-E(x'_j)$ 都能以能量的数值类型表示，结果既不溢出也不会变成 $\log 0$。对该类型而言过大的差值会被拒绝，远低于零的差值则计为 $-\infty$（$w=0$ 时，若某数据点的每个差都如此，则拒绝）。

能量为 $+\infty$ 的扰动点是支集之外的点。它对和以及和的导数都没有贡献，无论其能量的导数如何。只要参数变化时该点始终位于支集外，上述结论就精确；当参数即将接纳该点时则不然：对于 $t=0$ 处的 $E(x')=-\log t$，该项为 $t\,e^{E(x)}$，斜率非零，但 $E$ 的导数无穷，而损失取值为 0。

使用任意规则或优化器的训练步骤：

```julia
P = perturbed_points(rng, batch, (z = GaussianPerturbation(0.05, 1.0),); M = 16)
g = parameter_gradient(p -> energy_discrepancy(f, batch, P, p, st), ps; ad = AutoForwardDiff())
```

## 4. 它做不到什么

- **常数。**$E$ 与 $E+c$ 的损失相同。具有自由常数的能量会因自适应优化器放大的舍入误差而获得一个随机常数（F12）。绝对水平见 L14。
- **相距甚远的模式的权重。**若没有扰动从一个模式通向另一个，其相对权重对损失没有影响：对于位于 $\pm4$ 的模式和步长 0.2，错误权重处的斜率低于 $10^{-12}$（一项 `@test_broken`）。当宽度在 0.2 到 6 之间对数均匀取值时，能够找到权重。最宽的核必须能够覆盖最远的模式。
- **只沿未扰动通道移动能量的参数**不会被学习，并得到零梯度。
- **冻结参数、图与小批量循环。**该损失针对一个全部通道都被观测的因子。它不是图自由能的项，`train!` 与 `freeze` 无法处理它。不适用于带隐邻居的因子。
- **多维。**这里没有测量超过三维的情形。应预期估计的方差随维数增长，因为多数扰动点那时是不太可能出现的点。NCE 训练的干净能量在带至少四个自由方向的曲面附近曾失败（F53）。
- **设备数组。**接受能量的形式可以在设备数组上运行（已用 JLArrays 测试，未在 GPU 上测试）。抽取扰动点和逐点评估因子都是宿主代码。
- `free_energy_gradient` 的警告（LP-022）不变：此损失可替代该梯度，但不能根治该梯度的问题。
