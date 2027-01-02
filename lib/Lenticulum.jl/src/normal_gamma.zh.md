#implementation

> 盘中的观测共享一个均值和一个方差，二者合为一个具有精确后验的变量：`NormalGammaBelief`、`NormalGammaPrior`、`SharedNormalFactor` 和构造器 `shared_normal_plate!`。Feature Backlog 中的第 U4 行。

> 来源：共轭更新是教科书中的标准结果，下面给出推导。代码：`normal_gamma.jl`；测试：`test/normal_gamma.jl`，对照数值积分。

## 理论

按维度分别取 $\lambda=1/\sigma^2$，信念是 $q(\mu,\lambda)\propto\lambda^{\nu}\exp\bigl(-\tfrac\lambda2(\kappa(\mu-m)^2+S)\bigr)$：$\lambda\sim\mathrm{Gamma}(\nu+\tfrac12,S/2)$，且 $\mu\mid\lambda\sim\mathcal N(m,1/(\kappa\lambda))$。一个观测 $x\sim\mathcal N(\mu,1/\lambda)$ 送出 $(\nu,\kappa,m,S)=(\tfrac12,1,x,0)$。乘积是

$$
\nu=\nu_1+\nu_2,\quad \kappa=\kappa_1+\kappa_2,\quad m=\frac{\kappa_1m_1+\kappa_2m_2}{\kappa},\quad S=S_1+S_2+\frac{\kappa_1\kappa_2}{\kappa}(m_1-m_2)^2 .
$$

若使用通常的和 $\sum x$ 与 $\sum x^2$，就需要计算 $\sum x^2-(\sum x)^2/n$；均值远大于离散程度时，这种算法会在 `Float32` 中损失有效数字；这里不进行大数相减。在均值是离散程度的 1000 倍且有 2000 个观测的测试中，`Float32` 将方差计算到 $10^{-3}$ 的精度。

**自由能。**每维取 $Z(q)=\int\!\!\int q=\sqrt{2\pi/\kappa}\,\Gamma(a)\,b^{-a}$（$a=\nu+\tfrac12$、$b=S/2$）。对于具有输入消息 $m$ 的因子 $f$ 及信念 $q\propto fm$，其贡献为 $-\log\int fm+\langle\log m\rangle_q$，与 $m$ 的尺度无关。树上 Bethe 自由能恰是 $-\log p(x)$。

**一个新观测**有 $2a$ 个自由度的 Student-t 分布（`predictive`）。作为消息时，用其均值和方差构造 Gaussian 发送。

**舍入。**信念保存舍入后的均值，以及舍入产生的余量（`m` 与 `e`）。如果没有余量，之后每次计算到均值的距离都会产生至多最低位半个单位的误差；离散程度很小时这很重要：两个 `Float32` 观测在 $10^6+0.0625$ 处曾给出证据 2.195 而非 0.405（LP-124, 61）。消息传递的残差会同时比较均值及其舍入余量（72）。

## 对照批归一化

批归一化保持均值与方差的滑动平均并在测试时使用它们。这里改用后验：`shared_moments` 给出 $\mathbb E\mu$ 与 $\mathbb E\sigma^2$，而 `predictive` 还说明小批量能提供的信息非常有限。这里并非批归一化的前向过程：后者会让每个副本依赖整个批，而且本身不是密度。

```julia
b = GraphBuilder()
shared_normal_plate!(b, :features, X; prior = (mean = 0, count = 0.1, shape = 2, rate = 1))     # X is (d, n)
g = build(b); ps, st = LuxCore.setup(rng, g)
marginals, = infer!(g, tree_schedule(g), ps, st)
shared_moments(marginals[:features]).variance
```

## 限制

- $x$ 只能是已观测或未知的。$x$ 上的 Gaussian 消息（带噪量测、$\mu$ 之下的随机效应）没有共轭解，因此会抛出异常；平均场消息可作为下一步。
- $\mu$ 仅在形状超过 1/2 时有均值：低于该值时 `belief_mean` 抛出异常，而 `shared_moments` 返回 `NaN`。信念保存的是形状减去 1/2，因此，上述差值舍入为零时，相应的形状（`Float32` 的 $10^{-8}$）会被拒绝（LP-124, 19）。
- 各维独立；完全协方差需要 normal-Wishart 信念。
- 到未知 $x$ 的消息只保留 Student-t 的两个矩，且在形状超过 1 之前是平的。因此该因子未被声明为精确的。
- 带权重的盘（小批量）不能共享变量（`plate!`）。
- 设备上：通过 `test/device_inference.jl` 的夹具在 JLArrays 上测试；在 CUDA 上，`Float32` 下 400 个观测的盘与闭式结果一致（编排者的脚本，不在仓库中）。
