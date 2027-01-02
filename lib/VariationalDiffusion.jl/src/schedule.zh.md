#implementation

> [Song et al. 2021](https://arxiv.org/abs/2011.13456) 的 VP-SDE，经由其扰动核而非其 SDE 来呈现。

> 来源：代码：`schedule.jl`

## 1. 实现的是什么

$$
dx = -\tfrac12\beta(t)x\,dt + \sqrt{\beta(t)}\,dw,
\qquad
\beta(t) = \beta_{\min} + t(\beta_{\max}-\beta_{\min}),\qquad
t\in[0,1]
$$

带闭式边际

$$
p_{0t}(x_t\mid x_0) = \mathcal{N}(x_t;\ \alpha_t x_0,\ \sigma_t^2 I),
\qquad
\alpha_t = e^{-B(t)/2},\qquad
\sigma_t^2 = 1-e^{-B(t)},\qquad
B(t)=\int_0^t\beta
$$

由于 $\beta$ 仿射，$B(t) = \beta_{\min}t + \tfrac12(\beta_{\max}-\beta_{\min})t^2$
具有闭式。**这是 VP-SDE 在这里方便的唯一原因**：需要对 $B$ 进行数值积分的调度会把数值积分引入每条消息。

定义恒等式为 $\alpha_t^2 + \sigma_t^2 = 1$，即*保持方差*：单位方差的数据在每个 $t$ 下仍具有单位方差。测试套件在八个 $t$ 值上断言它，因为这是整个文件所要保证的唯一性质。

## 2. 接口是核，不是 SDE

`AbstractNoiseSchedule` 只要求 `alpha(s,t)` 与 `sigma(s,t)`。`drift` 与
`diffusion` 也会提供，但**本包没有任何代码调用它们**——RED-Diff 用优化代替采样，因此从不对 SDE 积分。

这是刻意的收窄，且有代价：边际不是 Gaussian 的调度不适用。冷扩散、离散/类别扩散以及具有非 Gaussian 路径的流匹配都不适用。能够直接适用的是 sub-VP 和 VE——二者都只是另一对 $(\alpha_t,\sigma_t)$ 公式——但两者均未实现。

## 3. 时间测度与似然加权

本笔记通篇使用幂次约定 $\mathrm{SNR}_t=\alpha_t^2/\sigma_t^2$。历史的
`snr(s,t)` 函数返回幅度比 $\alpha_t/\sigma_t$，即
$\sqrt{\mathrm{SNR}_t}$；其 API 不变。

对于一个小的 VP 步，设 $a=\alpha_t/\alpha_{t-dt}$，且
$b=1-a^2=\beta(t)dt+o(dt)$。预测噪声的单位变化会使反向均值改变
$b/(a\sigma_t)$。因此，具有反向方差 $b$ 的 Gaussian KL 的二次项为
$b/(2a^2\sigma_t^2)$ 乘以平方噪声误差。除以 $dt$ 得到

$$
\omega_{\mathrm{ELBO}}(t)=-\tfrac12\frac{d}{dt}\log\mathrm{SNR}_t
=\beta(t)/(2\sigma_t^2).
$$

事实上，$d\log\alpha_t^2/dt=-\beta(t)$，且
$d\log\sigma_t^2/dt=\beta(t)\alpha_t^2/\sigma_t^2$，二者之差为
$-\beta(t)/\sigma_t^2$。这是连续似然界积分
$\int_{t_{\min}}^1\omega_{\mathrm{ELBO}}(t)\,\mathbb E\|\hat\varepsilon-\varepsilon\|^2dt$
中的系数；要得到界，还必须包含端点/重建项和终局项。写成 $t\sim U[t_{\min},1]$
下的期望时，系数要乘以 $1-t_{\min}$。`test/lp018.jl` 的
"LP-018.10 ELBO epsilon weight from Gaussian KL" 用独立的有限步 Gaussian
KL 检查这一极限。

| 量 | 含义 |
|---|---|
| $\omega_{\mathrm{ELBO}}(t)$ | $dt$ 下平方噪声误差的系数 |
| $1$ | 无权平方噪声误差，DDPM 的简单训练损失 |
| $\lambda_t=\lambda\sigma_t/\alpha_t=\lambda/\sqrt{\mathrm{SNR}_t}$ | RED-Diff 的停止梯度残差场权重，在均匀时间采样下 |

最后一行加权的是一个场，而不是平方误差似然的被积函数。缺少的去噪器 Jacobian
和不同的时间测度使它既不能与 ELBO 系数等同，也不能通过平方权重来比较；见
[[reddiff]] §3。

## 4. 实现困难

### 4.1 `tmin` 是人人都有而无人记载的下限

$t=0$ 处 $\sigma_t = 0$：得分 $-\varepsilon_\theta/\sigma_t$ 除以零，而
RED-Diff 的权重 $\lambda\sigma_t/\alpha_t$ 消失。所以 `VPSDE` 带
`tmin = 1e-3`，`sample_time` 从 $[t_{\min},1]$ 抽取。

这是**作为数值守卫偷偷引入的建模选择**。它会改变包中每个积分的值——包括
`calibrate_lambda`，其答案通过下限依赖 `tmin`。两个下限不同的实现会计算出不同的后验，但两者都没有错。这里记录它，因为这个常数在数学中不可见，却在代码中起关键作用。

### 4.2 `sigma` 不能是 `sqrt(1 - alpha^2)`

$t=0$ 附近，$\alpha_t = 1-\varepsilon$，`sqrt(1 - alpha^2)` 的计算为
$\sqrt{1-(1-\varepsilon)^2}$，因抵消而损失约一半有效数字。代码改用
`sqrt(-expm1(-B(t)))`，可达到全精度。测试套件在 $t = 10^{-8}$ 处对照小
$B$ 渐近式 $\sigma \approx \sqrt{B}$ 断言。

### 4.3 时间是标量，所以批不是批

`alpha(s, t)` 接受标量 `t`，`perturb` 将其在 `x` 上广播。真正的训练循环会为每个批元素抽取*不同*的 $t$。这里没有禁止这样做——`t` 可以是数组，广播也能工作——但同样没有测试，而且 `sample_time` 返回一个标量。本包是为推断时的内循环编写的，在那里，每步一个 $t$ 正是 RED-Diff 的 Algorithm 1 所要求的。

### 4.4 没有离散化，所以没有采样器

没有祖先采样器、Euler–Maruyama 或概率流 ODE，因此**无法从先验抽样**。这与 RED-Diff 从不采样相一致，但这意味着包不能通过从模型生成来做
健全性检查，只能依靠测试套件中的解析 oracle。

相关：[[The VP-SDE]]、[[predictor]]、[[reddiff]]

## LP-018 约定修正（2026-10-29）

§3 的似然系数和时间测度取代了错误的逆 SNR 说法。`snr` 保留其历史的幅度比返回值；现在只有文档将其与幂次 SNR 区分开。`test/lp018.jl` 的有限步 Gaussian
KL 回归检查该推导，而不把 RED-Diff 的场视为该界。

`sample_time` 使用 VP 调度的元素类型抽取一个均匀变量。对于 Float64，标量抽取保留标准的 `rand(rng)` 分发，包括实现了该入口的包装 RNG。
