#implementation

> [RED-Diff](https://arxiv.org/abs/2305.04391)（Mardani et al. 2023）作为近端
> 算子。后验是**点质量**、先验梯度是 **stop-gradient** 的变分推断，两者合起
> 来使整个求逆只有前向。

> 来源：代码：`reddiff.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Gradient Based Learning with Parametric Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Gradient-Based-Learning-with-Parametric-Lenses)

## 1. 目标

把论文的 Eq. 8 特化到 [[ImplicitREDDiff]] 的线性钳制：

$$
E(z; z_0) \;=\;
\underbrace{\mathbb{E}_{t,\varepsilon}\bigl[\omega(t)\|\varepsilon_\theta(\alpha_t z+\sigma_t\varepsilon,\,t)-\varepsilon\|^2\bigr]}_{\text{the learned prior}}
\;+\;
\underbrace{\tfrac12\|P(z-z_0)\|^2}_{\text{data consistency}}
$$

变分族是 $q(z\mid z_0) = \mathcal{N}(\mu,\sigma^2 I)$ 且 $\sigma\to 0$。
**后验按论文自己的构造就是 Dirac**，不是这里做的简化——图上这要付出什么见
`factor.md` §5。

> [!note] 记号
> RED-Diff 写 $x_0$ 表干净信号、$y$ 表量测；[[ImplicitREDDiff]] 写 $x$ 表状
> 态、$x_0$ 表钳制。本 vault 按固定于 [[Channels and Polarity]] §"Notation"
> 的写法，写 $z \in Z$ 表联合状态、$z_0$ 表证据（钳值与锚）。

## 2. Proposition 2 就是整个实现

$$
\nabla_z\,\mathrm{reg}(z)
\;=\;
\mathbb{E}_{t,\varepsilon}\bigl[\lambda_t\,\bigl(\underbrace{\varepsilon_\theta(x_t,t)}_{\text{stop-gradient}}-\varepsilon\bigr)\bigr],\qquad
\lambda_t = \frac{\lambda}{\sqrt{\mathrm{SNR}_t}} = \frac{\lambda\sigma_t}{\alpha_t}
$$

该公式里发生着两件不同的事，值得分开：

- **重参数化被保留**：$x_t = \alpha_t z + \sigma_t\varepsilon$ 对 $x$ 可微，
  该路径的 $\alpha_t$ 被吸收进 $\lambda_t$；
- **去噪器 Jacobian 被丢弃**：真梯度在 $(\varepsilon_\theta - \varepsilon)$
  前面带 $J_\theta^\top = (\partial\varepsilon_\theta/\partial x_t)^\top$，
  RED-Diff 把它换成恒等。

所以它是*预条件子*近似，不是无偏估计。用 vault 的词汇（[[abstract_types]]）：
采样路径是 `PathwiseCoupling`，网络 Jacobian 被停——这恰不对应四个
`AbstractGradientCoupling` 构造器中的任何一个，值得记作第五种情形而非硬塞进
已有的。这是数学比较，不是实现所用的耦合论证：非默认的图注记在构造时被拒
绝（LP-011 选项 2）。RED-Diff 的闭式正则项与计划中的逐边梯度机制是分开
的。

> [!important] 这就是本包没有 AD 依赖的原因
> 正则项每个 Monte-Carlo 抽取需要一次**前向**。钳制的梯度是闭式的
> $P^2(z-z_0)$。所以整个求逆是前向加算术，`Project.toml` 里只有 `LuxCore`、
> `Random` 与 `LinearAlgebra`。stop-gradient 通常被当作内存优化来推销；这里
> 它是依赖 Zygote 的包与不依赖的包之间的差别。

## 3. 场权重与似然界

RED-Diff 的 $\lambda_t=\lambda\sigma_t/\alpha_t=\lambda/\sqrt{\mathrm{SNR}_t}$
随噪声陡峭增长，但对默认 VP 调度在 $t=1$ 处有限：
$\alpha_1=e^{-5.025}>0$、$\lambda_1=\lambda\sqrt{e^{10.05}-1}$。发散要求调
度的终局信号消失。

按幂约定 $\mathrm{SNR}_t=\alpha_t^2/\sigma_t^2$，$dt$ 下连续 ELBO 的平方
噪声误差系数是 $-\tfrac12(d/dt)\log\mathrm{SNR}_t=\beta(t)/(2\sigma_t^2)$
（[[schedule]] §3）。$t\sim U[t_{\min},1]$ 下其系数含 $1-t_{\min}$。
RED-Diff 加权的是该均匀分布下的 stop-gradient 残差场；它丢掉去噪器
Jacobian。通过把权重平方来比较这两个量既不建立似然界也不解释模式寻求。其
点变分族与调好的代理目标是重建而非后验校准。下面的 Gaussian 校准直接测量
所得的先验强度。

## 4. λ 可推导，而不只是可调——且一个 λ 不够

这是本包对 RED-Diff 说出的最尖锐的话，两半都在测试套件里断言。

### 4.1 对各向同性 Gaussian 数据恰有一个正确的 λ

对数据 $z\sim p_0=\mathcal{N}(0,v_0 I)$ 模型有闭式
$\varepsilon_\theta(x,t) = \sigma_t x/D_t$，$D_t = \alpha_t^2v_0+\sigma_t^2$，
期望坍缩：

$$
\mathbb{E}_\varepsilon\bigl[\varepsilon_\theta(\alpha_t z + \sigma_t\varepsilon,t)-\varepsilon\bigr]
= \frac{\sigma_t\alpha_t}{D_t}\,z
\qquad\Longrightarrow\qquad
\nabla_z\mathrm{reg}(z) = \kappa z,
\quad
\kappa = \frac{\lambda}{1-t_{\min}}\!\int_{t_{\min}}^{1}\!\frac{\sigma_t^2}{D_t}\,dt
$$

真先验梯度是 $z/v_0$。所以 RED-Diff 的正则项**就是**精度为 $\kappa$ 的
Gaussian 先验——而它是*对的*先验恰在 $\kappa = 1/v_0$ 时。`calibrate_lambda`
用求积返回那个 $\lambda$。

有了它，RED-Diff 不动点 $\kappa z + \rho^2(z-z_0) = 0$ 给出
$z = \rho^2z_0/(1/v_0+\rho^2)$，**恰好**是 Gaussian 后验均值。测试套件在
Monte-Carlo 噪声内检查它，并检查噪声被平均掉。

> 调 $\lambda$ 不是"多少正则化感觉合适"的旋钮。它是**在选学得先验有多强**
> ，错的值按可计算的因子偏置每个后验。论文调出的 $\lambda = 0.25$ 与默认调
> 度下单位方差数据的 $\lambda^\star \approx 1.379826$ 是不同的量。

### 4.2 对相关数据没有单个 λ 可用

推广到 $p_0=\mathcal{N}(0,\Sigma)$。$\kappa$ 与 $\Sigma^{-1}$ 都是 $\Sigma$
的函数、可同时对角化，所以对每个特征值 $s$ 要求
$\lambda\,s\,I(s) = 1$，其中
$I(s) = \frac{1}{1-t_{\min}}\int_{t_{\min}}^1\sigma_t^2/(\alpha_t^2 s+\sigma_t^2)\,dt$。
这要求 $s\,I(s)$ **对 $s$ 常数**。它不是：

| $s$ | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| $s\,I(s)$ | 0.206878 | 0.389614 | 0.724729 | 1.331492 | 2.417511 |

16 倍的特征值跨度上差约 12 倍。于是在 $s=1$ 处校准会

- 对高方差方向**过度**正则（$s=4$ 得到约 $3.3\times$ 过多），且
- 对低方差方向**欠**正则（$s=0.25$ 得到约 $0.29\times$）。

这是一个**过度平滑偏置**——而过度平滑的重建恰是 RED-Diff 在经验上被批评
的。理论预言了已知的伪影。测试套件用纯求积断言，无 Monte Carlo。

## 5. 实现困难

### 5.1 不动点只被接近、从未到达

梯度是随机的、在最优处不消失，所以常数步长的下降在半径
$\propto \mathrm{lr}\cdot\sqrt{\mathrm{Var}}$ 的邻域徘徊。测试套件里，单次
运行落在精确后验均值的 2.184% 之内，*跨种子平均*在 0.915% 之内。
`REDDiff` 里没有递减步长、Polyak 平均或收敛检查——`reddiff_solve` 恰好跑
`steps` 次迭代然后返回。

**没有 `ConvergenceReport`。**本项目里其他每个求逆都报告是否收敛；这个不
能，因为没有可测的残差。这是相对 `Mycelium` 约定的真实缺口。

### 5.2 Adam 是手写的

五行、内联。`Mycelium` 有带 `GradientDescent`、`Momentum` 与 `Nesterov` 的
`AbstractUpdateRule`，复用它们被考虑过并拒绝：那些是*图中参数更新的透镜*
（[Learning Components as Parametric Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Gradient-Based-Learning-with-Parametric-Lenses)），而这个循环优化的是**信念**、不是参数。不同的对象、不同的位置。若此
文件需要第三个优化器，该判断应重审。

### 5.3 `calibrate_lambda` 只懂 Gaussian

对各向同性 Gaussian 数据精确、其余无意义——没有真实图像先验的校准程序，
而 §4.2 说单个标量本来就表达不了。它的价值是诊断性的：它告诉你 $\lambda$
*意味着*什么，在唯一答案可算的那个族上。

### 5.4 硬钳制是投影、不是极限

$\rho_{in} = \infty$ 不能进梯度，所以无穷精度的坐标在每步后被**覆写**
（`_project!`）。这是正确的读法——它是 [[Open Models and Latent Channels]]
的范畴 *cup*——但这意味着两个钳制区走不同的代码路径，且有限 $\rho$ 路径
随 $\rho$ 增长从不连续地接近无穷的那个。它只是变硬，最终病态。

### 5.5 `samples = 1` 是论文的设置且噪声很大

Algorithm 1 每步抽一个 $(t,\varepsilon)$。对真实图像走几千步时可行；在这
里的小问题上需要几十的 `samples` 才能在几百步内给出稳定答案。默认是 1，
与论文一致；测试把它调高。

相关：[[schedule]]、[[predictor]]、[[factor]]、[[RED-Diff as a Statistical
Game]]、[[ProxDM and Proximal Alternatives]]、[[ImplicitREDDiff]]

## LP-018 校准测量（2026-10-29）

时间在 `[tmin,1]` 上均匀；上面的收缩与 `I(s)` 都含 `1/(1-tmin)`。
`examples/lp018_calibration.jl` 复现该表（独立的 20,000 点中点求积）、默认校
准值 `1.379825576009811`（之前是 `1.3812067827926036`）与六个种子的
Gaussian 后验测量。钳制精度 1 与 2 处，最大相对误差是 2.1833% 与 1.4030%；
六个种子均值的误差是 0.9147% 与 0.5028%。设置与既有的 Gaussian 后验回归一
致：1,500 步、64 个样本、学习率 0.1、无 Adam。单位 lambda 对应的终局权重
是 `152.16697028394637`。

### 跨任务的随机流

直接的 RED-Diff 调用接受任务拥有的 `rng`。配置了的显式流属于 `REDDiff`
实例、在其锁下按每个时间/噪声对前进，模型求值在锁外。默认是 Julia 的任务
局部 RNG。见 [[Thread Safety]]。锁不是配置值的一部分：`==`、`isequal` 与
`hash` 比较八个数值与标志字段、流按同一性（LP-111）。

初始迭代在第一次噪声抽取前被浮点化。硬钳制用掩码广播，掩码与值在设备上与
迭代并排放置。
