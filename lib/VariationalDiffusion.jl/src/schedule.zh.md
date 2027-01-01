#implementation

> [Song et al. 2021](https://arxiv.org/abs/2011.13456) 的 VP-SDE，经由其扰动
> 核而非其 SDE 来呈现。

> 来源：代码：`schedule.jl`

## 1. 实现的是什么

$$
\dx = -\tfrac12\beta(t)x\,dt + \sqrt{\beta(t)}\,dw,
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

因为 $\\beta$ 仿射，$B(t) = \beta_{\min}t + \tfrac12(\beta_{\max}-\beta_{\min})t^2$
有闭式。**这就是 VP-SDE 在这里方便的唯一原因**：一个需要对 $B$ 求数值积
分的调度会把一个数值积分放进每条消息里。

定义恒等式是 $\alpha_t^2 + \sigma_t^2 = 1$——*保方差*：单位方差的数据在每
个 $t$ 都有单位方差。测试套件在八个 $t$ 值上断言它，因为它是整个文件存在的
唯一理由。

## 2. 接口是核，不是 SDE

`AbstractNoiseSchedule` 只要求 `alpha(s,t)` 与 `sigma(s,t)`。`drift` 与
`diffusion` 被提供而**本包没有东西调用它们**——RED-Diff 用优化替代采样，
所以 SDE 从不被积分。

这是刻意的收窄且有代价：边际不是 Gaussian 的调度不合适。冷扩散、离散/类别
扩散与非 Gaussian 路径的流匹配都在外面。*平凡*合适的是 sub-VP 与 VE——两者
都是另一对 $(\alpha_t,\sigma_t)$ 公式——而两者都未实现。

## 3. 时间测度与似然加权

本笔记通篇用幂约定 $\mathrm{SNR}_t=\alpha_t^2/\sigma_t^2$。历史的
`snr(s,t)` 函数返回幅度比 $\alpha_t/\sigma_t$，即
$\sqrt{\mathrm{SNR}_t}$；其 API 不变。

对一个小 VP 步，设 $a=\alpha_t/\alpha_{t-dt}$ 与
$b=1-a^2=\beta(t)dt+o(dt)$。预测噪声的单位变化把反向均值改变
$b/(a\sigma_t)$。带反向方差 $b$ 的 Gaussian KL 的二次项于是是
$b/(2a^2\sigma_t^2)$ 乘平方噪声误差。除以 $dt$ 给出

$$
\omega_{\mathrm{ELBO}}(t)=-\tfrac12\frac{d}{dt}\log\mathrm{SNR}_t
=\beta(t)/(2\sigma_t^2).
$$

确实 $d\log\alpha_t^2/dt=-\beta(t)$ 与
$d\log\sigma_t^2/dt=\beta(t)\alpha_t^2/\sigma_t^2$，其差是
$-\beta(t)/\sigma_t^2$。这是连续似然界积分
$\int_{t_{\min}}^1\omega_{\mathrm{ELBO}}(t)\,\mathbb E\|\hat\varepsilon-\varepsilon\|^2dt$
中的系数；要成为界还必须含端点/重建项与终局项。写成 $t\sim U[t_{\min},1]$
下的期望时，系数乘以 $1-t_{\min}$。`test/lp018.jl` 的
"LP-018.10 ELBO epsilon weight from Gaussian KL" 用独立的有限步 Gaussian
KL 检查该极限。

| quantity | meaning |
|---|---|
| $\omega_{\mathrm{ELBO}}(t)$ | $dt$ 下平方噪声误差的系数 |
| $1$ | 无权平方噪声误差，DDPM 的简单训练损失 |
| $\lambda_t=\lambda\sigma_t/\alpha_t=\lambda/\sqrt{\mathrm{SNR}_t}$ | RED-Diff 的 stop-gradient 残差场权重，在均匀时间采样下 |

最后一行加权的是一个场，不是平方误差似然被积函数。缺失的去噪器 Jacobian
与不同的时间测度使它不能与 ELBO 系数等同、也不能通过把权重平方来比较；见
[[reddiff]] §3。

## 4. 实现困难

### 4.1 `tmin` 是人人都有而无人记载的下限

$t=0$ 处 $\sigma_t = 0$：得分 $-\varepsilon_\theta/\sigma_t$ 除以零，而
RED-Diff 的权重 $\lambda\sigma_t/\alpha_t$ 消失。所以 `VPSDE` 带
`tmin = 1e-3`，`sample_time` 从 $[t_{\min},1]$ 抽取。

这是**当作数值守卫偷运进来的建模选择**。它改变包中每个积分的值——包括
`calibrate_lambda`，其答案经下限依赖 `tmin`。两个下限不同的实现算出不同
的后验，而两者都没有错。记录它，因为这个常数在数学里不可见、在代码里承
重。

### 4.2 `sigma` 不能是 `sqrt(1 - alpha^2)`

$t=0$ 附近 $\alpha_t = 1-\varepsilon$，`sqrt(1 - alpha^2)` 求值
$\sqrt{1-(1-\varepsilon)^2}$，抵消掉约一半的有效数字。代码改用
`sqrt(-expm1(-B(t)))`，精确到全精度。测试套件在 $t = 10^{-8}$ 处对照小
$B$ 渐近 $\sigma \approx \sqrt{B}$ 断言之。

### 4.3 时间是标量，所以批不是批

`alpha(s, t)` 取标量 `t`，`perturb` 把它对 `x` 广播。真正的训练循环对每
个批元素抽*不同的* $t$。这里没有禁止——`t` 可以是数组、广播能工作——但也
没有测试它，而 `sample_time` 返回一个标量。本包是为推断时的内循环写的，那
里每步一个 $t$ 正是 RED-Diff 的 Algorithm 1 所要求的。

### 4.4 没有离散化，所以没有采样器

没有祖先采样器、没有 Euler–Maruyama、没有概率流 ODE，于是**无法从先验抽
样**。这是自洽的——RED-Diff 从不采样——但这意味着包不能靠从模型生成来做
sanity check，只能靠测试套件里的解析 oracle。

相关：[[The VP-SDE]]、[[predictor]]、[[reddiff]]

## LP-018 约定修正（2026-10-29）

§3 的似然系数与时间测度取代了错误的逆 SNR 陈述。`snr` 保留其历史的幅度比
返回值；只有文档现在把它与幂 SNR 区分。`test/lp018.jl` 的有限步 Gaussian
KL 回归检查该推导，而不把 RED-Diff 的场当作那个界。

`sample_time` 用 VP 调度的元素类型抽一个均匀变量。Float64 的标量抽取保留
标准的 `rand(rng)` 分发，包括实现了该入口的包装 RNG。
