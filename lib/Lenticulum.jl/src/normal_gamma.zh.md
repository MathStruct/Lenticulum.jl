#implementation

> 被一个观测的盘子共享的均值与方差、作为一个带精确后验的变量：
> `NormalGammaBelief`、`NormalGammaPrior`、`SharedNormalFactor` 与构造器
> `shared_normal_plate!`。Backlog 行 U4。

> 来源：共轭更新是教科书式的，下面推导。代码：`normal_gamma.jl`；测试：`test/normal_gamma.jl`，对照数值积分。

## 理论

逐维、取 $\lambda=1/\sigma^2$，信念是
$q(\mu,\lambda)\propto\lambda^{\nu}\exp\bigl(-\tfrac\lambda2(\kappa(\mu-m)^2+S)\bigr)$：
$\lambda\sim\mathrm{Gamma}(\nu+\tfrac12,S/2)$、
$\mu\mid\lambda\sim\mathcal N(m,1/(\kappa\lambda))$。一个观测
$x\sim\mathcal N(\mu,1/\lambda)$ 送出
$(\nu,\kappa,m,S)=(\tfrac12,1,x,0)$。乘积是

$$
\nu=\nu_1+\nu_2,\quad \kappa=\kappa_1+\kappa_2,\quad m=\frac{\kappa_1m_1+\kappa_2m_2}{\kappa},\quad S=S_1+S_2+\frac{\kappa_1\kappa_2}{\kappa}(m_1-m_2)^2 .
$$

平常的和 $\sum x$ 与 $\sum x^2$ 需要算
$\sum x^2-(\sum x)^2/n$，均值远大于散布时在 `Float32` 中丢位；这里不
做大数相减。在均值是散布 1000 倍、2000 个观测的测试中，`Float32` 把方差算
到 $10^{-3}$。

**自由能。**每维取
$Z(q)=\int\!\!\int q=\sqrt{2\pi/\kappa}\,\Gamma(a)\,b^{-a}$
（$a=\nu+\tfrac12$、$b=S/2$），带进入消息 $m$ 的因子 $f$ 与信念
$q\propto fm$ 贡献 $-\log\int fm+\langle\log m\rangle_q$，与 $m$ 的尺度无
关。树上 Bethe 自由能恰是 $-\log p(x)$。

**一个新观测**有 $2a$ 个自由度的 Student-t 分布（`predictive`）。作为消息
按其均值与方差的 Gaussian 发送。

**舍入。**信念把均值存为舍入后的数与舍入取走的余部（`m` 与 `e`）。没有余
部，之后每次到均值的距离都差至多最后一位的一半，在散布小时要紧：两个
`Float32` 观测在 $10^6+0.0625$ 处曾给出证据 2.195 而非 0.405（LP-124,
61）。消息传递的残差把均值与其余部一起比较（72）。

## 对照批归一化

批归一化保持均值与方差的滑动平均并在测试时使用它们。这里后验取代它们的位
置：`shared_moments` 给 $\mathbb E\mu$ 与 $\mathbb E\sigma^2$、`predictive`
补充小批说得多少。它不是批归一化的前向：那个使每个副本依赖整个批、且不是
密度。

```julia
b = GraphBuilder()
shared_normal_plate!(b, :features, X; prior = (mean = 0, count = 0.1, shape = 2, rate = 1))     # X is (d, n)
g = build(b); ps, st = LuxCore.setup(rng, g)
marginals, = infer!(g, tree_schedule(g), ps, st)
shared_moments(marginals[:features]).variance
```

## 限制

- $x$ 必须被观测或未知。$x$ 上的 Gaussian 消息（带噪量测、$\mu$ 之下的随
  机效应）没有共轭答案、抛出；平均场消息是下一步。
- $\mu$ 只在形状超过 1/2 时有均值：`belief_mean` 之下抛出、`shared_moments`
  给 `NaN`。信念持有形状减 1/2，所以在那里舍入到零的形状（`Float32` 的
  $10^{-8}$）被拒绝（LP-124, 19）。
- 各维独立；完全协方差需要 normal-Wishart 信念。
- 到未知 $x$ 的消息只保留 Student-t 的两个矩、形状超过 1 前是平的。所以因
  子不声明为精确。
- 带权重的盘子（minibatch）不能共享变量（`plate!`）。
- 设备上：经 `test/device_inference.jl` 的夹具在 JLArrays 上测试；CUDA 上
  `Float32` 的 400 个观测的盘子与闭式一致（编排者的脚本、不在仓库中）。
