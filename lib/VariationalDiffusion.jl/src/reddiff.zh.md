#implementation

> [RED-Diff](https://arxiv.org/abs/2305.04391)（Mardani et al. 2023）作为近端算子。这是一种变分推断：后验是**点质量**，先验梯度使用 **stop-gradient**，两者合起来使整个求逆只需前向计算。

> 来源：代码：`reddiff.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Gradient Based Learning with Parametric Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Gradient-Based-Learning-with-Parametric-Lenses)

## 1. 目标

把论文的式 8 特化到 [[ImplicitREDDiff]] 的线性钳制：

$$
E(z; z_0) \;=\;
\underbrace{\mathbb{E}_{t,\varepsilon}\bigl[\omega(t)\|\varepsilon_\theta(\alpha_t z+\sigma_t\varepsilon,\,t)-\varepsilon\|^2\bigr]}_{\text{the learned prior}}
\;+\;
\underbrace{\tfrac12\|P(z-z_0)\|^2}_{\text{data consistency}}
$$

变分族为 $q(z\mid z_0) = \mathcal{N}(\mu,\sigma^2 I)$，且 $\sigma\to 0$。
**后验按论文自身的构造就是 Dirac**，并不是这里做的简化——在图上这样做的代价见
`factor.md` §5。

> [!note] 记号
> RED-Diff 用 $x_0$ 表示干净信号，用 $y$ 表示量测；[[ImplicitREDDiff]] 用 $x$ 表示状态，用 $x_0$ 表示钳制。本 vault 采用 [[Channels and Polarity]] §"Notation"
> 固定的写法：$z \in Z$ 表示联合状态，$z_0$ 表示证据（钳值与锚）。

## 2. Proposition 2 就是整个实现

$$
\nabla_z\,\mathrm{reg}(z)
\;=\;
\mathbb{E}_{t,\varepsilon}\bigl[\lambda_t\,\bigl(\underbrace{\varepsilon_\theta(x_t,t)}_{\text{stop-gradient}}-\varepsilon\bigr)\bigr],\qquad
\lambda_t = \frac{\lambda}{\sqrt{\mathrm{SNR}_t}} = \frac{\lambda\sigma_t}{\alpha_t}
$$

该公式同时发生两件不同的事，值得分开讨论：

- **重参数化予以保留**：$x_t = \alpha_t z + \sigma_t\varepsilon$ 对 $x$ 可微，该路径中的 $\alpha_t$ 被吸收到 $\lambda_t$ 中；
- **去噪器的 Jacobian 被丢弃**：真梯度在 $(\varepsilon_\theta - \varepsilon)$
  前面带有 $J_\theta^\top = (\partial\varepsilon_\theta/\partial x_t)^\top$，
  而 RED-Diff 将其替换为恒等矩阵。

因此，它是*预条件子*近似，而不是无偏估计。用 vault 的词汇（[[abstract_types]]）说，采样路径是 `PathwiseCoupling`，网络 Jacobian 被停止——这并不对应四个
`AbstractGradientCoupling` 构造器中的任何一个，值得记成第五种情形，而不必硬塞进已有构造器。这是数学比较，并不是实现所用的耦合论证：非默认的图注记在构造时会被拒绝（LP-011 选项 2）。RED-Diff 的闭式正则项与计划中的逐边梯度机制相互独立。

> [!important] 这就是本包没有 AD 依赖的原因
> 正则项每次 Monte-Carlo 抽取都需要一次**前向**计算。钳制的梯度具有闭式
> $P^2(z-z_0)$。因此，整个求逆只是前向计算加算术，`Project.toml` 中只有 `LuxCore`、
> `Random` 和 `LinearAlgebra`。stop-gradient 通常被当作内存优化来宣传；在这里，它造成了依赖 Zygote 的包与不依赖 Zygote 的包之间的差别。

## 3. 场权重与似然界

RED-Diff 的 $\lambda_t=\lambda\sigma_t/\alpha_t=\lambda/\sqrt{\mathrm{SNR}_t}$
随噪声急剧增长，但在默认 VP 调度下于 $t=1$ 处仍有限：
$\alpha_1=e^{-5.025}>0$，$\lambda_1=\lambda\sqrt{e^{10.05}-1}$。要使其发散，调度的终端信号必须消失。

按幂次约定 $\mathrm{SNR}_t=\alpha_t^2/\sigma_t^2$，在 $dt$ 下，连续 ELBO 的平方噪声误差系数是 $-\tfrac12(d/dt)\log\mathrm{SNR}_t=\beta(t)/(2\sigma_t^2)$
（[[schedule]] §3）。$t\sim U[t_{\min},1]$ 下其系数含 $1-t_{\min}$。
RED-Diff 加权的是该均匀分布下的 stop-gradient 残差场；它丢掉去噪器
Jacobian。仅通过平方权重来比较这两个量，既不能建立似然界，也不能解释模式寻求。其点变分族和调好的代理目标针对的是重建，而不是后验校准。下面的 Gaussian 校准直接测量由此得到的先验强度。

## 4. λ 可推导，而不只是可调——且一个 λ 不够

这是本包关于 RED-Diff 最尖锐的论点，两部分都在测试套件中有断言。

### 4.1 对各向同性 Gaussian 数据恰有一个正确的 λ

对于数据 $z\sim p_0=\mathcal{N}(0,v_0 I)$，模型具有闭式
$\varepsilon_\theta(x,t) = \sigma_t x/D_t$，其中 $D_t = \alpha_t^2v_0+\sigma_t^2$，期望随之坍缩：

$$
\mathbb{E}_\varepsilon\bigl[\varepsilon_\theta(\alpha_t z + \sigma_t\varepsilon,t)-\varepsilon\bigr]
= \frac{\sigma_t\alpha_t}{D_t}\,z
\qquad\Longrightarrow\qquad
\nabla_z\mathrm{reg}(z) = \kappa z,
\quad
\kappa = \frac{\lambda}{1-t_{\min}}\!\int_{t_{\min}}^{1}\!\frac{\sigma_t^2}{D_t}\,dt
$$

真实先验梯度是 $z/v_0$。因此，RED-Diff 的正则项**就是**精度为 $\kappa$ 的
Gaussian 先验——而它成为*正确*先验，恰在 $\kappa = 1/v_0$ 时。`calibrate_lambda`
通过求积返回这个 $\lambda$。

有了它，RED-Diff 的不动点方程 $\kappa z + \rho^2(z-z_0) = 0$ 给出
$z = \rho^2z_0/(1/v_0+\rho^2)$，**恰好**是 Gaussian 后验均值。测试套件在
Monte-Carlo 噪声范围内检查这一结果，并检查噪声会被平均掉。

> 调节 $\lambda$ 不是在旋动“多少正则化感觉合适”的旋钮。它**是在选择学得先验有多强**，
> 错误的值会按一个可计算的因子使每个后验产生偏差。论文调出的 $\lambda = 0.25$ 与默认调度下单位方差数据的 $\lambda^\star \approx 1.379826$ 是不同的量。

### 4.2 对相关数据没有单个 λ 可用

推广到 $p_0=\mathcal{N}(0,\Sigma)$。$\kappa$ 和 $\Sigma^{-1}$ 都是 $\Sigma$
的函数，可以同时对角化，因此对每个特征值 $s$，要求
$\lambda\,s\,I(s) = 1$，其中
$I(s) = \frac{1}{1-t_{\min}}\int_{t_{\min}}^1\sigma_t^2/(\alpha_t^2 s+\sigma_t^2)\,dt$。这要求 $s\,I(s)$ **不随 $s$ 变化**。但事实并非如此：

| $s$ | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| $s\,I(s)$ | 0.206878 | 0.389614 | 0.724729 | 1.331492 | 2.417511 |

在特征值跨度为 16 倍的范围内，相应值约相差 12 倍。因此在 $s=1$ 处校准会

- 对高方差方向**过度**正则（$s=4$ 时多出 $\approx 3.3\times$），且
- 对低方差方向**欠**正则（$s=0.25$ 时只有 $\approx 0.29\times$）。

这是一种**过度平滑偏置**——而过度平滑的重建恰是 RED-Diff 在经验上受到的批评。理论预言了这一已知伪影。测试套件仅用求积作出断言，没有使用 Monte Carlo。

## 5. 实现困难

### 5.1 不动点只被接近、从未到达

梯度是随机的，而且在最优处不消失，因此常数步长的下降会在半径
$\propto \mathrm{lr}\cdot\sqrt{\mathrm{Var}}$ 的邻域内徘徊。测试套件中，单次运行与精确后验均值相差不超过 2.184%，*跨种子平均*后相差不超过 0.915%。
`REDDiff` 中没有递减步长、Polyak 平均或收敛检查——`reddiff_solve` 恰好运行
`steps` 次迭代然后返回。

**没有 `ConvergenceReport`。**本项目中其他每次求逆都会报告是否收敛；这个不能，因为没有可测量的残差。这与 `Mycelium` 的约定相比是一个真实缺口。

### 5.2 Adam 是手写的

只有五行，且直接内联。`Mycelium` 有带 `GradientDescent`、`Momentum` 和 `Nesterov` 的
`AbstractUpdateRule`；复用它们曾被考虑并拒绝：那些是*图中参数更新的透镜*
（[Learning Components as Parametric Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Gradient-Based-Learning-with-Parametric-Lenses)），而这个循环优化的是**信念**，不是参数。对象和位置都不同。若此文件将来需要第三个优化器，应重新审视这一判断。

### 5.3 `calibrate_lambda` 只懂 Gaussian

它对各向同性 Gaussian 数据是精确的，对其他数据则无意义——没有针对真实图像先验的校准程序，而 §4.2 指出单个标量本来就无法表达这样的先验。它的价值在于诊断：在唯一答案可算的那个族上，它告诉你 $\lambda$
*意味着*什么。

### 5.4 硬钳制是投影、不是极限

$\rho_{in} = \infty$ 不能进入梯度，因此无穷精度的坐标在每步之后都会被**覆写**
（`_project!`）。这样理解是正确的——它是 [[Open Models and Latent Channels]]
的范畴 *cup*——但这意味着两种钳制情形走不同的代码路径，且有限 $\rho$ 的路径随 $\rho$ 增大时，始终不会连续接近无穷精度的路径。有限路径只是不断变硬，最终变得病态。

### 5.5 `samples = 1` 是论文的设置且噪声很大

算法 1 每步抽取一个 $(t,\varepsilon)$。在真实图像上运行几千步时可行；对于这里的小问题，则需要将 `samples` 设为几十，才能在几百步内得到稳定答案。默认值为 1，与论文一致；测试会把它调高。

相关：[[schedule]]、[[predictor]]、[[factor]]、[[RED-Diff as a Statistical Game]]、[[ProxDM and Proximal Alternatives]]、[[ImplicitREDDiff]]

## LP-018 校准测量（2026-10-29）

时间在 `[tmin,1]` 上均匀分布；上面的收缩和 `I(s)` 都包含 `1/(1-tmin)`。
`examples/lp018_calibration.jl` 复现该表（采用独立的 20,000 点中点求积），并给出默认校准值 `1.379825576009811`（之前为 `1.3812067827926036`）以及六个种子的
Gaussian 后验测量。在钳制精度为 1 和 2 时，最大相对误差分别为 2.1833% 和 1.4030%；六个种子均值的误差分别为 0.9147% 和 0.5028%。设置与现有的 Gaussian 后验回归一致：1,500 步，64 个样本，学习率 0.1，不使用 Adam。单位 λ 对应的终端权重为 `152.16697028394637`。

### 跨任务的随机流

直接调用 RED-Diff 时接受任务拥有的 `rng`。配置的显式流属于 `REDDiff`
实例，并在其锁保护下按每个时间/噪声对推进，模型求值则在锁外。默认使用 Julia 的任务局部 RNG。见 [[Thread Safety]]。锁不是配置值的一部分：`==`、`isequal` 和
`hash` 比较八个数值及标志字段，流则按同一性比较（LP-111）。

初始迭代在第一次噪声抽取之前转换为浮点数。硬钳制使用掩码广播，掩码和值与迭代一起置于设备上。
