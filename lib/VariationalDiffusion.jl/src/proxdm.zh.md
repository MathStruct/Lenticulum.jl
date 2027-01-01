#implementation

> 近端扩散模型：一个经其**近端算子**而非其得分查询的扩散先验。这里实现
> 接口、一个精确 oracle、ProxDM 的采样器、隐式学习器的近端推断及其伴随、
> ProxDM 作为因子的求逆、以及训练损失。

> 来源：Fang, Díaz, Buchanan & Sulam, *Beyond Scores: Proximal Diffusion Models*, [arXiv:2507.08956](https://arxiv.org/abs/2507.08956)（Algorithm 1、Eq. 9）；Zhu et al., *Denoising Diffusion Models for Plug-and-Play Image Restoration*, CVPR 2023（DiffPIR、半二次分裂）；代码：`proxdm.jl`
>
> 文献：[[Bibliography#^fang2025proxdm|Fang et al. 2025]] · [[Bibliography#^zhu2023diffpir|Zhu et al. 2023]]
>
> 理论：[[ProxDM and Proximal Alternatives]] · [[Deterministic Relaxation]] · [[Inference Signatures]]

**记号。**与本 vault 各处相同：$z \in Z$ 是联合状态、先验是 $Z$ 上的
$p_t$。论文对同一物写 $x$。

## 1. 对象

$$
\operatorname{prox}_{-\lambda\log p_t}(v) \;=\; \arg\min_u\ \tfrac12\lVert u - v\rVert^2 - \lambda\log p_t(u),
\qquad u - v = \lambda\,\nabla\log p_t(u).
$$

最优性条件是在**新**点处求值的梯度步：一个反向（隐式）Euler 步，而得分是
正向的。这就是 ProxDM 的全部想法：向后离散反向 SDE，你需要的网络是
prox、不是得分。

| type | what it is |
|---|---|
| `AbstractProximalPredictor` | 任何有 `proximal(p, v, t, λ, ps, st) -> (u, st)` 的东西 |
| `ProxNetwork(model, schedule; input, ad)` | ProxDM 参数化 $f_\theta(v; t, \lambda) = v - \sqrt\lambda\,\varepsilon_\theta(v; t, \lambda)$ 的 Lux 模型；以**两个**标量为条件 |
| `MixtureProx(::GaussianMixtureEps)` | Gaussian 混合的精确 prox，带回溯的 Newton；完全训练的 `ProxNetwork` 会匹配的 oracle |

`MixtureProx` 直接从混合用 $\nabla\log p_t$ 及其 Hessian，而非
$-\varepsilon/\sigma_t$，所以它在 $t = 0$ 有效——采样器最后一步需要它。

## 2. 采样器（Algorithm 1）

均匀网格 $0 = t_0 < \dots < t_N = T$、$\gamma_k = \int_{t_{k-1}}^{t_k}\beta$：

- **PDA**（`hybrid = false`）：
  $z_{k-1} = \operatorname{prox}_{-\frac{2\gamma_k}{2-\gamma_k}\log p_{t_{k-1}}}\bigl(\tfrac{2}{2-\gamma_k}(z_k + \sqrt{\gamma_k}\,\xi_k)\bigr)$，
  要求 $\gamma_k < 2$；否则 `proxdm_sample` 抛出。
- **PDA-hybrid**（`scheme = :hybrid` 或 `hybrid = true`）：
  $z_{k-1} = \operatorname{prox}_{-\gamma_k\log p_{t_{k-1}}}\bigl((1+\tfrac12\gamma_k)z_k + \sqrt{\gamma_k}\,\xi_k\bigr)$：
  线性漂移显式、得分隐式；无步长限制。
- **梯形**（`scheme = :trapezoidal`）：漂移取步两端的平均
  （Crank–Nicolson），

  $$
  z_{k-1} = z_k + \tfrac{\gamma_k}{2}\bigl[(\tfrac12 z_k + s_k) + (\tfrac12 z_{k-1} + s_{k-1})\bigr] + \sqrt{\gamma_k}\,\xi_k,
  $$

  这又是一个 prox：
  $z_{k-1} = \operatorname{prox}_{-\lambda\log p_{t_{k-1}}}(v)$，其中
  $\lambda = \frac{2\gamma_k}{4-\gamma_k}$、
  $v = \frac{(1+\gamma_k/4)z_k + (\gamma_k/2)s_k + \sqrt{\gamma_k}\,\xi_k}{1-\gamma_k/4}$；
  要求 $\gamma_k < 4$。显式得分
  $s_k = \nabla\log p_{t_k}(z_k)$ 是免费的：前一步返回了
  $z_k = \operatorname{prox}_\lambda(v)$，prox 的最优性条件给
  $s_k = (z_k - v)/\lambda$。第一步是 hybrid 步，它提供第一个得分。

最后一步在 $t_0 = 0$ 处求值 prox，所以输出已经去噪；没有单独的最终去噪
步。

**验证**（单个 Gaussian，均值 $(0.5, -1)$、标准差 0.3、精确 prox、1,500 个
样本）：

| steps | 20 | 40 | 100 | 400 |
|---|---|---|---|---|
| sample std（真 0.30） | 0.248 | 0.268 | 0.286 | 0.293 |

每个步数下均值都对；散布一阶收敛，如同反向 Euler 格式应有的。梯形格式是二
阶的。其散布误差、对照 PDA 与 hybrid（同一 Gaussian、20,000 个样本、共同随
机数；Monte Carlo 下限约 0.001）：

| steps | 10 | 20 | 40 | 80 | 160 |
|---|---|---|---|---|---|
| PDA | −0.097 | −0.054 | −0.028 | −0.015 | −0.007 |
| hybrid | −0.099 | −0.056 | −0.030 | −0.016 | −0.007 |
| trapezoidal | −0.023 | −0.007 | −0.001 | (下限) | (下限) |

步长减半使一阶误差减半、梯形的除以 3 到 6，到下限为止。对常系数线性漂移加
性噪声，梯形步精确保持平稳方差（因子 $1 \pm \gamma/4$ 在其中相消），所以散
布——反向 Euler 的难处——是对的。

在圆混合上（径向宽 0.050、3,000 个样本），半径的散布：

| steps | 20 | 50 | 100 |
|---|---|---|---|
| PDA | 0.015 | 0.029 | 0.038 |
| hybrid | 0.016 | 0.030 | 0.038 |
| trapezoidal | 0.027 | 0.044 | 0.048 |

三者都把平均半径放在 1.001 到 1.002。五十个梯形步胜过一百个 PDA 步；剩下
的误差在小 $t$ 处，环的细结构所在、$t$ 的均匀网格粗糙（[[sampler]] 的带钳
采样器为此用 log-SNR 网格）。

免费的得分只在 prox 精确的范围内成立。学得的 `ProxNetwork` 是近似 prox；
$(u - v)/\lambda$ 于是是其隐含得分，与其自己的隐式步一致、但其训练误差也
带进显式的一半。

## 3. 隐式学习器的近端推断

`prox_infer(p, z₀, ρ, t, ps, st; λ)` 是带近端先验的隐式学习器查询。它拆分
松弛问题

$$
\min_{u, w}\ -\log p_t(u) + \tfrac1{2\lambda}\lVert u - w\rVert^2 + \tfrac12\lVert P(w - z_0)\rVert^2,
\qquad P = \operatorname{diag}(\rho),
$$

并交替两个近端映射（半二次分裂，如 DiffPIR）：

$$\nu \leftarrow \operatorname{prox}_{-\lambda\log p_t}(w), \qquad
w_i \leftarrow \frac{u_i/\lambda + \rho_i^2 z_{0,i}}{1/\lambda + \rho_i^2}\ (\rho_i < \infty), \qquad
w_i \leftarrow z_{0,i}\ (\rho_i = \infty).
$$

硬钳精确；自由坐标（$\rho_i = 0$）取 $w_i = u_i$。$\lambda \to 0$ 时耦合变
成 $u = w$、问题变成隐式学习器的（[[Deterministic Relaxation]]）。它返回带
`z = w`（满足钳）的 `ImplicitSolution` 与 `residual` 中的原始分裂间隙
$\lVert u - w\rVert$。

取 $T(w)$ 为先验 prox 接钳 prox。单位阻尼的共享 Picard 解
$F(w) = w - T(w) = 0$。`Tolerance` 的两个系数都等于 `tol`，所以界是
$\text{tol}(1 + \lVert w\rVert)$、施加在返回迭代处的 $\lVert F(w)\rVert$
上。旧循环对 $\text{tol}(1 + \lVert T(w)\rVert)$ 测同一变化范数并返回后继
$T(w)$。Picard 可以接受初始迭代，并在迭代极限处求值残差。近端预测器的状态
穿过那些求值，分裂间隙用最后一次先验 prox 求值。

圆混合上，查询"$x = 0.6$，哪个 $y$？"从 $y_0 = \pm 0.5$ 返回
$y = \pm 0.7936$。W3 伴随比较中的环情形取 19 个 Picard 步。

## 4. 训练：proximal matching

`proximal_matching_loss` 是论文 Eq. 9 的一个样本：

$$
\ell_{PM}\bigl(\varepsilon_\theta(z_t + \sqrt\lambda\,\xi;\ t, \lambda),\ \xi;\ \zeta\bigr),
\qquad \ell_{PM}(a, b; \zeta) = 1 - \exp\bigl(-\lVert a - b\rVert^2/(d\zeta^2)\bigr).
$$

平方损失会训练 MMSE 去噪器 $\mathbb E[z \mid v]$；这个有界损失在
$\zeta \to 0$ 时训练 **MAP** 去噪器，即 prox。训练中收缩 $\zeta$。损失是
`ps` 的普通函数，所以任何 Lux 训练循环与任何 AD 后端都能训练它。

## 5. 近端推断的伴随

`prox_infer` 返回分裂的不动点。取 $a_i = 1/(1 + \lambda\rho_i^2)$，它在非
硬钳坐标（$F$）上满足

$$
w_F = a \odot \operatorname{prox}(w)_F + (1 - a)\odot z_{0,F}, \qquad w_C = z_{0,C},
$$

即 $r(w_F) = w_F - a\odot\operatorname{prox}(w)_F - (1-a)\odot z_{0,F}$ 的
根，所以隐函数定理像对 `implicit_infer` 那样适用（[[Backpropagation
through Implicit Inference]]）。取 $D$ 为 prox 在 $w$ 处的输入 Jacobian、
$u = \operatorname{prox}(w)$，一次线性求解

$$
(I - \operatorname{diag}(a)\,D_{FF})^\top \mu = \bar z_F, \qquad y = a\odot\mu \text{ 在 } F,\ 0 \text{ 在 } C,
$$

给出全部余切：

| w.r.t. | cotangent |
|---|---|
| prox 的参数 $\theta$ | $(\partial_\theta\operatorname{prox})^\top y$ |
| 硬钳输入 $z_{0,C}$ | $\bar z_C + (D^\top y)_C$ |
| 软与自由目标 $z_{0,F}$ | $(1 - a)\odot\mu$ |
| 精度 $\rho_F$ | $-2\lambda\rho_F\odot a^2\odot(u_F - z_{0,F})\odot\mu$ |

`prox_pullback(p, sol, z₀, ρ, t, z̄, ps, st; λ, linsolve)` 计算它们；它也是
`prox_infer` 的 `ChainRulesCore.rrule`，所以 Zygote 穿过近端推断求导而不展
开它。矩阵是 $I - \operatorname{diag}(a)D_{FF}$，不是场的 Jacobian：prox 已经是解
好的问题，其导数正是伴随需要的。稠密分支为共享稠密求解组装转置系统。
`KrylovSolve()` 把分裂映射的 VJP 供给
`ImplicitSolvers.fixed_point_adjoint` 配 GMRES。分裂映射的残差 Jacobian 一
般非对称，所以 `method = :minres` 抛错。

prox 的导数来自三处：

| prox | input VJP / Jacobian | parameter VJP |
|---|---|---|
| `MixtureProx` | 精确：$D = (I - \lambda\nabla^2\log p_t(u))^{-1}$，对 prox 自己的最优性条件用隐函数定理 | 精确：$\lambda(\partial_\mu\nabla\log p_t)^\top D^\top y$，$t = 0$ 处有效 |
| `ProxNetwork(…; ad)` | 经 DifferentiationInterface 的 $y - \sqrt\lambda(\partial_v\varepsilon_\theta)^\top y$ | 经 DifferentiationInterface 的 $-\sqrt\lambda(\partial_\theta\varepsilon_\theta)^\top y$ |
| 其他、或无 `ad` | `proximal` 的中心差分，公共步 $10^{-6}(1+\lVert v\rVert_\infty)$ | `ArgumentError` |

有限差分回退为自定义预测器与无 AD 后端的网络提供生产伴随。它保留既有步长
（P14 W3）。

**验证**（`RING`、$t = 0.005$、$\lambda = 0.01$）。对照整个求解的中心差
分，对硬钳、软目标、带自由坐标的软钳、全部坐标软，每个余切（钳、目标、精
度、混合均值）相对一致到 1e-8 与 1e-5 之间，受限于有限差分而非伴随；测试
套件对更便宜的参考断言相对 1e-4（见下）。GMRES 与稠密求解一致到 1e-12；
穿过 `rrule` 的 Zygote 恰等于拉回。带 `AutoZygote()` 的 `ProxNetwork`（两层
MLP）：输入 VJP 与 Jacobian 等于有限差分到 1e-8，穿过整个求解的一个权的余
切相对 3e-6。

有限差分在这里要小心。答案能沿关系滑动时（软钳、或未训练的网络：350 次迭
代）分裂收缩慢，其停止规则留下约
$\text{tol}/(1-\kappa)$ 的误差，$\kappa$ 是收缩因子。1e-6 的差分步把它除以
1e-6、与伴随差 1e-3；1e-4 到 1e-3 的步一致。即便如此参考仍脆弱：同一检查
单独通过、在完整套件内 1.5e-4 失败，所以测试允许至多 1000 次扫掠配
`tol = 0`、在精确不动点处早停。伴随有自己的线性求解容差。

## 6. 作为因子的求逆

`DiffusionFactor(blocks, pred; prox = ProxDM(prox; t, λ, tol, maxiters, linsolve))`
使 ProxDM 在因子图中可用，与 `REDDiff` 与 `ImplicitProx` 并列。`invert` 与
`factor_message` 在因子的状态空间上带极性的精度跑 `prox_infer`、以进入的
点热启动（`implicit_solution` 为 `ImplicitProx` 构建的同一问题），返回目标
上的 `DiracBelief`。`implicit_solution` 返回报告、`implicit_factor_pullback`
经 `prox_pullback` 返回反向传播。

**两棵参数树。**它是项目里第一个有两个模型的因子：`NoisePredictor`（先
验；自由能的得分项需要它）与 prox（求逆）。其参数与状态是
`(predictor = …, prox = …)`，由 `LuxCore.setup(rng, f)` 建立；
`MixtureProx` 得到 `(μ = …,)`。这正是 [[ProxDM and Proximal
Alternatives]] §4 预见的结构：求逆是一个单独学得的对象、不是先验参数的函
数，所以因子不能是一棵树上的一个 Lux 层。因子级拉回返回
`ps = (predictor = 0, prox = ps̄)`，测试检查移动先验的均值不改变求逆、而改
变得分项。

得分加项用固定节点（`nodes`，默认来自 `Xoshiro(0)` 的 8 个）、权
$\lambda = 1$，因为 `ProxDM` 自己的 `λ` 是分裂的耦合、没有得分含义。

**验证**（`RING`、`MixtureProx`）：因子的答案恰等于裸 `prox_infer`；从相
反热启动出发的两分支对称到 1e-8；拉回的输入与精度余切匹配 `invert` 的有限
差分；带 `ProxNetwork` 时 `prox` 树中一个权的余切匹配因子答案的有限差分到
1e-3。

**一个分发陷阱。**ProxDM 因子的方法在
`DiffusionFactor{N,D,P,<:ProxDM} where {N, D<:Tuple, P<:NoisePredictor}`
上分发。用无界 `D` 与 `P` 写时该签名不是普通 `DiffusionFactor` 签名的子类
型（struct 的界是其一部分），所以 Julia 从不偏向它、静默调用通用方法。

## 7. 实现困难与开放端

- **非凸先验使 prox 多值。**对混合，$-\log p_t$ 不凸，$\operatorname{prox}$
  可以有多个最小化子。$K = I - \lambda\nabla^2\log p_t$ 正定时 `MixtureProx`
  用 Newton，否则用修正 Newton 步（$K$ 的特征值换成其绝对值），并返回从
  $v$ 到达的局部最小化子（下面 P35 节）。学得的 `ProxNetwork` 隐式地做同
  样选择，在训练放它的地方。
- **PDA 步长限制。**默认 VP 调度下 $t = T$ 附近的粗网格违反
  $\gamma_k < 2$。hybrid 格式去掉它；PDA 抛出并说明，而非返回垃圾。
- **在不同噪声水平反向传播**给出代理而非梯度（§8）。在迄今唯一的实验里它
  训练得不比精确伴随好。
- **无对 `t` 或 `λ` 的导数。**两者都当超参数。
- **`stable` 不被分裂评估**；收敛时报告 `true`。伴随的矩阵
  $I - \operatorname{diag}(a)D_{FF}$ 在分裂收缩处非奇异，即它收敛之处。
- **`proxdm_sample` 的 log-SNR 时间网格**会把步移向小 $t$；有了它 $T$ 附近
  的前几步变大，PDA 的 $\gamma_k < 2$ 与梯形的 $\gamma_k < 4$ 会撞上
  （hybrid 第一步无限制）。
- **只有点消息。**近端推断的 Laplace Gaussian 需要松弛问题的 Hessian，prox
  只经其 Jacobian 给出它（prox 输出处
  $\nabla^2(-\log p_t) = (D^{-1} - I)/\lambda$）；未建。
- **两棵树即便可共享也是分开的。**对因子自己混合的 `MixtureProx`，两棵树持
  有同一均值；训练一棵不动另一棵。

## 8. 实验：在更高噪声水平反向传播

[[Backpropagation through Implicit Inference]] §9 问伴随是否应在前向的
$t_f$ 之上的噪声水平 $t_b$ 处取：更平滑问题在同一答案处的 Jacobian，有偏
但条件更好，指望渐进平滑带来好处。`prox_pullback` 把噪声水平当自己的参数，
所以代理就是一次 `t = t_b` 的调用。离开 $t_f$ 后不动点方程在 $w$ 处不再成
立，所以结果不是任何东西的梯度。

**设置**（`examples/proxdm_backprop_noise.jl`）。那里 §7 的任务：单位圆上
64 个混合分量（宽 0.05），Adam 训练均值使近端推断"$x \mapsto y$"（$x$ 被
钳）在 9 个训练输入上复现 $y = x^2 - 0.5$，梯度只来自伴随。
`MixtureProx`、$t_f = 0.005$（$\sigma = 0.027$）、$\lambda = 0.01$、150 个
epoch；$t_b \in \{0.005, 0.01, 0.02, 0.05, 0.1\}$，即 $\sigma(t_b)$ 从
0.027 到 0.32。

**代理的方向。**对精确梯度的余弦、及其范数相对精确的，在 9 个训练点上：

| $t_b$ | 0.01 | 0.02 | 0.05 | 0.1 |
|---|---|---|---|---|
| 出发时 | 0.98 (0.77) | 0.89 (0.53) | 0.39 (0.30) | 0.28 (0.26) |
| 精确训练后 | 0.98 (0.82) | 0.80 (0.66) | 0.47 (0.79) | 0.34 (0.43) |

到 $\sigma(t_b) \approx 3\sigma(t_f)$ 它同向且更短（更平滑）；再往上方向
去相关。

数字在 2026-11-19 于 P35 之后重新生成（该例之前跑不了完整尺寸；余弦、精确
与 $t_b = 0.01$ 行不变，其余在求解器现在到达另一个局部最小化子处移动；日
志 `~/.cache/lenticulum/p35/example-full-final.log`）。

**训练**（学习率 0.01、五个训练集：网格与四次 9 输入的随机抽取；中位数与
范围）：

| $t_b$ | final loss | loss spikes (+10%) | test RMSE, warm start | test RMSE, cold start |
|---|---|---|---|---|
| 0.005（精确） | 1.3e-4 [4e-7, 6e-4] | 3 [0, 11] | 0.14 [0.08, 0.30] | 0.30 [0.28, 0.34] |
| 0.01 | 7.5e-5 [5e-6, 3e-4] | 5 [1, 13] | 0.14 [0.07, 0.28] | 0.29 [0.26, 0.30] |
| 0.02 | 1.1e-4 [3e-7, 3e-4] | 2 [0, 8] | 0.14 [0.09, 0.27] | 0.20 [0.15, 0.33] |
| 0.05 | 3.2e-4 [2.5e-4, 8.7e-3] | 4 [0, 8] | 0.12 [0.07, 0.31] | 0.26 [0.17, 0.32] |
| 0.1 | 6.6e-4 [3e-4, 2.5e-2] | 2 [0, 3] | 0.16 [0.12, 0.26] | 0.24 [0.10, 0.25] |

学习率 0.03（仅网格）时精确伴随最快到达损失 1e-3（36 个 epoch，对
$t_b$ 到 0.05 的 45–54），$t_b = 0.1$ 从未到达。

**读法。**假设在此不被支持。到 $t_b = 0.02$ 的代理训练得与精确梯度差不
多、没有一个稳定更好；$t_b = 0.05$ 在网格集上停在损失 1e-3 之上（150 个
epoch 后 8.7e-3）、$t_b = 0.1$ 在五次运行中一次（2.5e-2）：偏得太厉害。仅
在网格训练集上，$t_b = 0.05$ 有第二低的热启动测试 RMSE（0.067 对精确的
0.079）、$t_b = 0.02$ 没有损失尖峰（对十一次）且冷启动 RMSE 0.15 对
0.31；都没能挺过另外四个集合——这正是表格报告五个的原因。

**为什么这不是定论。**动机是条件数，而这个问题没有可修的：一个自由坐标、
精确 prox、作为标量除法的伴随求解。高 $t_b$ 伴随可能赢的情形是学得的
prox（其小 $t$ 处的 Jacobian 带着其误差）、很多自由坐标、以及非常小的
$t_f$ 处的前向——那正是刚性论证适用的地方。9 点任务还过拟合（训练损失
1e-4 处测试 RMSE 0.14），所以这个尺寸的泛化差异是噪声。

相关：[[implicit]]、[[reddiff]]、[[backends]]、[[analytic]]、
[[ProxDM and Proximal Alternatives]]、[[Inference Signatures]]、[[Deterministic Relaxation]]

## LP-018 平稳混合最大值（2026-10-29）

非凸混合中小的最优性残差不够。接受之前，`MixtureProx` 检查曲率；负特征值给
出带同一目标回溯的逃离方向。迭代或线搜索耗尽则抛出，而非宣称局部最小化
子。全局最优性仍在契约之外。最小值附近，舍入能在残差达到容差之前藏掉
Newton 步的目标下降。目标舍入内的一步只有在重算的残差减小时才被接受；这保
留既有的采样器与紧容差伴随情形。证据：`test/lp018.jl`，"LP-018.6 symmetric
mixture prox escapes a maximum"，对照独立的二正态密度及其局部曲率；既有的
"ProxDM: the exact prox, the sampler, proximal inference, the loss" 测试覆
盖之前的情形。

## P35 不定曲率（2026-11-19）

$K = I - \lambda\nabla^2\log p_t(u)$ 不定处，Newton 步不是下降方向。
`MixtureProx` 曾在那里取最速下降步 $-r$。在刚性非凸谷上它折返：完整尺寸
的 `examples/proxdm_backprop_noise.jl`（64 个均值、$s = 0.05$、
$t = 0.005$、$\lambda = 0.01$）中路径上 $K$ 有特征值 $-0.02$ 与 4.07、残
差逐步增长、求解撞上 `maxiters = 100`（本需要几百次迭代）。步现在是
$d = -V\,|\mathrm K|^{-1}V^\top r$，$K = V\mathrm KV^\top$、绝对值下限
$\sqrt{\varepsilon}\max(1, \max_i|\kappa_i|)$（Nocedal and Wright,
*Numerical Optimization*, §3.4），所以对每个 $r \ne 0$ 有 $r^\top d < 0$；
随后同一目标上回溯。$K$ 正定处无变化。该情形现在 15 次迭代收敛，到旧求解器
几百次之后才到达的最小化子。

沿负曲率方向的步很长（残差除以小 $|\kappa|$），所以求解能跨进最速下降
够不着的相邻盆。在 3000 个随机混合上（维数 1–3、2–40 个均值，会话的
scratch 比较、不在仓库中），新旧求解器在 59 例中到达不同的局部最小化子；
新的在 50 例中更低、29 例中在全局最小（按多起点）、旧的 7 例。那些实例上两
个求解器都不需要超过 100 次迭代；慢情形罕见。

证据：`test/p35_mixture_prox.jl`（该例的情形，之前抛出；确定与不定矩阵上
的方向；200 个随机混合，每个答案都是低于起始目标的局部最小化子）。

## Q24 采样器的元素类型（2026-11-29）

`proxdm_sample` 曾把时间网格建为 `range(0.0, float(T))`，所以 Float32 的
`x` 在第一个近端步变成 Float64，无论调度与模型的类型（Julia 1.13.1 上 27
个 JET 报告、`test/jet.jl` 的预算）。现在的规则由维护者定：采样器工作在
调用方请求的浮点类型 `F`（`proxdm_sample(Float32, p, s, x, ps, st)`）中，
默认为输入的 `float(eltype(x))`。网格、`γ_k`、噪声与 `x` 在 `F` 中；
Float64 调度的 `γ_k` 在 Float64 中算好、舍入一次。理由是设备：GPU 上的批
以 Float32 采样，而 Float64 不是仓库的默认类型。

prox 是模型的、保留 Q4 的规则（其参数与模型类型的提升），其迭代从该类型出
发，所以当 `v` 比模型窄时循环中不改类型；采样器把结果转成 `F`
（`_sample_proximal`）。Float64 模型的 Float32 样本因此是 Float32，但其算
术是 Float64。要全程 Float32，请把调度与模型建在 Float32 中：`VPSDE` 的默
认 `tmin` 现在取 `βmin`、`βmax` 的类型，`GaussianMixtureEps` 的默认权重取
均值的类型。`MixtureProx` 的常数（线搜索的 `η`、其 `1e-4` 与 `1e-10`、曲
率）在残差的类型中。其残差测试下限在该类型的 `64 eps`，因为默认
`tol = 1e-10` 低于 Float32 残差能到达的；Float64 的下限（1.4e-14）低于默认
值、无变化。

证据：`test/runtests.jl` 的 "ProxDM" testset（Float32 模型配 Float32 调度
在全部三个格式中用 Float32 样本恢复矩；请求的类型；请求
`Float64` 与默认逐位相等）；`test/jet.jl`（Float32 与 Float64 下带与不带
请求类型的 `proxdm_sample` 过 `@test_opt`）。Float64 结果在 60 个样本、60
次 prox 调用上与之前逐位相同（随机混合、三个格式；scratch 脚本、不在仓
库）。

未做：噪声 `randn(rng, F, size(x))` 在宿主上抽，所以采样器不在设备数组上
跑；`MixtureProx` 本身是宿主代码（`Matrix`、`eigen`）。

## Q23 Picard 闭包

`prox_infer` 把最后的近端迭代与预测器状态存在与 Picard 残差共享的单元
里。对稠密宿主 Float32 与 Float64 迭代，残差保持求解器的迭代类型。对应的
近端结果保持单元初始类型时，推断可以选择类型化单元。`Ref{Any}` 保留可改类
型的状态或迭代值。`test/jet.jl` 的两个混合情形在 Julia 1.12.7 与 1.13.1
上从各 13 个 JET 报告到零。Float32 与 Float64 的查询结果与改状态类型的预
测器在 Q23 比较中与之前的实现逐位一致。优化分析覆盖宿主数组上的混合预测
器。同情形的 Q23 计时探针（Julia 1.13.1、单 BLAS 线程）三次运行的中位数：
Float64 43.08 → 39.86 μs、Float32 42.75 → 39.59 μs。

## LP-113 评审修复

`ProxDM` 的关键字构造器曾把浮点设置分开传递、类型不同时失败。它现在提升所
给设置、把省略的默认转换到该类型。`LP-113 VD-H4` 覆盖单独的 Float32 关键
字、混合精度与默认设置。

## LP-114 分支局部导数

负曲率的平稳点处，逃离用最低原始特征空间。第一个在其中投影非零的坐标固定
方向与符号（到下降所需的变号）。逃离方向的切量为零，求导跟随被选的局部分
支。

`prox_infer` 拒绝负精度。零使坐标不被锚定。稠密近端伴随用隐式伴随的阈值测
自由块条件数，系统奇异或近奇异时抛 `ArgumentError`。

近端伴随在提升中保留种子类型。

近端 Jacobian 的有限差分回退与得分预测器用同一个类型化中心差分步。

除非正则化尺度 `λ` 有限且严格为正，`prox_infer` 抛 `ArgumentError`。

ChainRules 拉回对近端查询的目标、有限精度与参数求导。预测器、噪声水平、模
型状态与求解器选项固定。

稠密伴随在原始自由块上检查条件数，包括余切带 ForwardDiff 切量时。求解本
身用原系统，所以切量从奇异性处传开。一般的有限差分 Jacobian 用第一个差分
决定矩阵的元素类型。
