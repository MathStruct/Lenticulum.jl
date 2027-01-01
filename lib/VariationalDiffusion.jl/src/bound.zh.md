#implementation #derivation

> 一个归一化有限 VP 扩散链的单独类型的负 ELBO。解析 Gaussian 期望给出上
> 界；采样期望返回一个显式不同的估计类型。图的去噪代理不变。

> 来源：原始有限 Gaussian 链推导，在 `../test/bound.jl` 中检查；代码：`bound.jl`、`factor.jl`。
>
> 理论（CT-ML wiki）：[Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 归一化模型与变分布律（2026-10-27，LP-009）

调用方提供 $(0,1]$ 中严格递增的 `times`。设
$a_i=\alpha_i/\alpha_{i-1}$、$\beta_i=1-a_i^2$、$\alpha_0=1$ 与
$\sigma_i^2=1-\alpha_i^2$。这些定义一个有限模型，包括其解码器：

$$
q(x_i\mid x_{i-1})=N(a_i x_{i-1},\beta_i I),\quad
p(x_T)=N(0,I),\quad
p_\theta(x_{i-1}\mid x_i)=N(m_i(x_i),\beta_i I),
$$

$$
m_i(z)=\frac{z-\beta_i\varepsilon_\theta(z,t_i)/\sigma_i}{a_i}.
$$

对完整联合证据 $x=x_0$，变分布律是 $q(x_{1:T}\mid x)$。负 ELBO 含终局
KL、每个反向转移的 KL 与 Gaussian 解码器的负对数似然，含全部常数。Jensen 给
出

$$
B(x)=-\mathrm{ELBO}(x)=-\log p_\theta(x)
 +\mathrm{KL}(q(x_{1:T}\mid x)\Vert p_\theta(x_{1:T}\mid x))
 \ge -\log p_\theta(x).
$$

对 $i>1$，前向后验有均值
$\alpha_{i-1}\beta_i x/\sigma_i^2+a_i\sigma_{i-1}^2z/\sigma_i^2$ 与方差
$\beta_i\sigma_{i-1}^2/\sigma_i^2$。其 Gaussian KL 只留下对
$z\sim N(\alpha_i x,\sigma_i^2 I)$ 的期望。对单分量
`GaussianMixtureEps`，$m_i$ 仿射，所以其平方残差期望恰是其平方均值加一个
协方差迹。不称任何数值求积为精确。

`free_energy_upper_bound(f,x,ps,st;times)` 返回
`FreeEnergyUpperBound(value)`。它支持该解析单 Gaussian 预测器，用默认输入
适配器、共享时间、匹配的模型/预测器调度、且无设备传输。
`estimate_free_energy_upper_bound` 用每个时刻独立的 Gaussian 边际抽取支持
其他预测器并返回
`FreeEnergyBoundEstimate(value,standard_error,nsamples)`。其期望是界；单个
估计可能低于精确的负对数证据。两个 API 都要求推断模式的状态并保留所给的状
态树，包括 ProxDM 的独立预测器树。两个包装器都不是 `Real`、也不被
`scalarise` 接受。

## 检查过的范围与困难

`../test/bound.jl` 检查平稳 $N(0,I)$ 情形：其解析得分是 $-z$，全部反向转移保
持该 Gaussian，界等于其闭式负对数密度。把解析得分的 Gaussian 均值位移给出
一个仿射反向链，其边际被独立计算；界保持在该模型的精确负对数密度之上，且
间隙随位移消失而减小。Monte Carlo 估计用其标准误与解析期望比较；不支持的
调度、时间、维度与精确期望被拒绝。

该 API 只求值完整联合点证据。它不提供部分通道证据、连续时间似然、
`(clamp,score)` 上的界、或 prox 后验的熵。DiffusionFactor 上的
`free_energy` 与 `entropy` 仍以这些理由抛出。公共因子检查器仍只适用于既
有的代理消息路径；其博弈豁免仍然成立。有限 Gaussian 解码器与终局分布是必
要的：仅去噪损失漏掉归一化因子、不是 ELBO。`times` 同时改变模型与变分布
律。

Monte Carlo 抽取用证据与调度系数的浮点类型。当预测器的算术类型加宽该类型
时，重复约简保留之。
