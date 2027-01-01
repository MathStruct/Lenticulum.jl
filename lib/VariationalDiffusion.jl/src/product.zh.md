#implementation

> 关系的乘积。若干隐式学习器池化：乘积的场是其场的加权和，所以其稳定根是
> 全部关系同时成立处，例如学得的圆与学得的直线的两个交点。因子可以看不同
> 的变量，带防重复计数的分离项。`ProductRelation` 又是一个
> `AbstractImplicitRelation`，所以每个查询函数原样可用、梯度流回每个因子、
> 且可以采样，带校正步与重加权。

> 来源：代码：`product.jl`、`sampler.jl`、`implicit.jl`（`AbstractImplicitRelation`、`_params_cotangent`）、`answers.jl`、`examples/product_sampling.jl`；Hinton, *Training Products of Experts by Minimizing Contrastive Divergence*, Neural Computation 2002；Du et al., *Reduce, Reuse, Recycle: Compositional Generation with Energy-Based Diffusion Models and MCMC*, ICML 2023（加得分，以及为何 $t > 0$ 处不精确）；Roberts & Tweedie, *Exponential Convergence of Langevin Distributions and Their Discrete Approximations*, Bernoulli 1996（MALA）；Del Moral, Doucet & Jasra, *Sequential Monte Carlo Samplers*, JRSS B 2006；Skreta et al., *Feynman-Kac Correctors in Diffusion*, ICML 2025（重加权专家乘积）
>
> 文献：[[Bibliography#^hinton2002poe|Hinton 2002]] · [[Bibliography#^du2023reduce|Du et al. 2023]] · [[Bibliography#^roberts1996mala|Roberts & Tweedie 1996]] · [[Bibliography#^delmoral2006smc|Del Moral et al. 2006]] · [[Bibliography#^skreta2025fkc|Skreta et al. 2025]]
>
> 理论：[[Composing Diffusion Factors]] · [[Implicit Diffusion Learners]] · [[Open Problems in Implicit Diffusion Learning]]

## 1. 构造

隐式学习器的场
$g(z) = \sum_k w_k\lambda_k\,(\varepsilon_\theta(\alpha_k z + \sigma_k\varepsilon_k, t_k) - \varepsilon_k)$
对理想预测器是被平滑的负对数密度的梯度。这样的场的加权和因此是密度乘积的
场：

$$g_\Pi(z) = \sum_i \beta_i\, g_i(z) \quad\longleftrightarrow\quad p_\Pi \propto \prod_i p_i^{\beta_i}.$$

`ProductRelation(m₁, m₂, …; weights = β)` 恰好实现求解器用的三个函数：

| function | product |
|---|---|
| `prior_field` | $\sum_i \beta_i g_i$ |
| `prior_jacobian` | $\sum_i \beta_i J_i$ |
| `_params_cotangent` | 一个元组：因子 $i$ 得伴随 $\beta_i\lambda$ |

参数与状态是元组、每因子一项：`ps = (ps₁, ps₂)`。传单个参数集抛
`ArgumentError`。乘积可嵌套，因为乘积本身就是
`AbstractImplicitRelation`。

## 2. 什么原样可用

- `implicit_infer`：一个答案，带钳（`ρ = Inf`）与软锚如常；
- `implicit_roots`：多起点找全部答案，如交点；
- `implicit_laplace`：每个答案一个协方差；
- `implicit_pullback`：IFT 伴随。参数的余切是元组，所以交点上的损失训练每
  个因子；
- `implicit_energy` 与按能量排序根，当每个因子是 `EnergyNetwork` 或闭式混
  合（乘积的能量是 $\sum_i\beta_i U_i$）时，因而 `implicit_mixture` 带
  Laplace 质量权；
- `implicit_sample`，当全部因子共享噪声调度时（§5）。

使之成为可能的重构很小。`implicit.jl` 现在用抽象超类型给其函数定型，并把
拉回的参数循环移进 `_params_cotangent`——乘积唯一不同的地方。

## 3. 精度：平滑偏置

池化只在零噪声处精确。场的噪声水平处，被平滑密度的乘积不是乘积的平滑，
$q_t * (p_1p_2) \ne (q_t * p_1)(q_t * p_2)$（[[Open Problems in Implicit
Diffusion Learning]] T9）。对根查找这产生与单个关系已有的一样的小偏置（其
脊略坐在弯内侧），不是失败。闭式混合（`GaussianMixtureEps`，$s = 0.05$）、
默认 `field_nodes`：

| product | answers found | exact | largest distance to exact |
|---|---|---|---|
| circle ∩ line $y = x$ | 2 | 2 | 0.022 |
| circle ∩ ellipse (1.5, 0.6) | 4 | 4 | 0.029 |

伴随对实际所解的场精确。圆 ∩ 椭圆上钳 $x = 0.95$，$\partial y/\partial x$ 伴
随给 −0.65669290204、有限差分给 −0.65669290206。椭圆的一个参数两边都给
0.0220369733。

## 4. 不同的变量：分离项

因子可以只看联合坐标的子集：`relation => coords`。其场在 `z[coords]` 上求
值、加回那些位置，Jacobian 块、JVP 与 VJP、参数余切与能量同理。重叠变量上
的关系像在 junction tree 中那样复合，

$$p(x, y, z) = \frac{p_A(x, y)\,p_B(y, z)}{p_S(y)},$$

在 $x \perp z \mid y$ 且两因子都有 $y$ 上的边际 $p_S$ 时精确。分离项是共享坐
标上权重 $-1$ 的关系：

```julia
ProductRelation(mA => [1, 2], mB => [2, 3], mS => [2]; weights = [1, 1, -1])
```

没有它共享边际被每因子各数一次，$p_S^2$ 而非 $p_S$：被锐化、模式被重加权。
构造器要求每个坐标被某关系看到、看到一坐标的各关系的权重和为正数，所以分
离项压不过其因子。

**实测。**$(-1,-1,-2)$ 与 $(1,1,2)$ 处两个 blob 的链、权重 0.8 与 0.2（宽
0.05 的闭式混合、`density_lambda`）、`implicit_mixture` 无坐标被钳：

| | main blob | second blob | sd of $y$ | other stable roots |
|---|---|---|---|---|
| 带分离项 | 0.800 | 0.200 | 0.133 | 一个，权 $< 10^{-3}$ |
| 无 | 0.941 | 0.059 | 0.094 | 两个，权 $< 10^{-3}$ |

$0.941 = 0.8^2/(0.8^2+0.2^2)$：没有分离项时权重是 $p_S^2$ 的，$y$ 窄
$\sqrt2$。额外的根是 $A$ 与 $B$ 在 $y$ 上不一致的折中如 $(-1, 0, 2)$。它们
稳定但不带质量。间隙中除以分离项的小密度使其稳定，这对采样要紧（§5）。

穿过这种链的伴随（曲线 $y = x/2$ 与 $z = y^2$ 带分离项、$x$ 被钳）对钳与
$B$ 的一个参数与中心差分一致到 $10^{-5}$。

**更长的链**（`examples/chain.jl`）。$K$ 个关系 $p_k(x_{k-1}, x_k)$ 带内部
变量上的分离项，

$$p(x_0, \dots, x_K) = \frac{\prod_{k=1}^K p_k(x_{k-1}, x_k)}{\prod_{k=1}^{K-1} p(x_k)},$$

于是 $K \ge 3$ 时外层关系不共享变量，$x_0$ 上的钳只能经内部的关系到达
$x_K$。两个有已知答案的问题，$K = 3, 4, 5$：

*电话链。*一个比特经 $K$ 个链接传递，每链以概率 0.2（从 $+1$）或 0.3（从
$-1$）翻转。关系 $k$ 是 $(\pm1, \pm1)$ 处按
$\pi_{k-1}(a)\,T(a, b)$ 加权的 blob 混合；分离项是边际 $\pi_k$。持有
$x_0 = +1$，`implicit_mixture`（40·2^K 个起点）把比特的每条路径作为答案返
回：

| $K$ | paths found | $P(x_K = +1)$ with separators | exact $(T^K)_{11}$ | largest path-weight error | without separators | time |
|---|---|---|---|---|---|---|
| 3 | 8 of 8 | 0.6500 | 0.6500 | $<10^{-5}$ | 0.6863（误差 0.062） | 8 s |
| 4 | 16 of 16 | 0.6250 | 0.6250 | $<10^{-5}$ | 0.6785（误差 0.097） | 6 s |
| 5 | 32 of 32 | 0.6125 | 0.6125 | $<10^{-5}$ | 0.6776（误差 0.123） | 13 s |

每条路径的 Laplace 权是其概率 $\prod_k T(x_{k-1}, x_k)$。没有分离项时每个内
部边际数两次，误差随内部变量数增长。

*曲线链。*关系 $k$ 是曲线 $x_k = f(x_{k-1})$、$f(u) = 1.3\sin u$，用 65 个
点；$x_0 = 0.6$ 被持有。答案近似 $f^K(x_0)$，伴随的
$\mathrm dx_K/\mathrm dx_0$ 与求解的中心差分及真导数
$(f^K)'(x_0) = \prod_k f'(x_{k-1})$ 比较：

| $K$ | levels | largest bias $\lvert x_k - f^k(x_0)\rvert$ | adjoint | central differences | $(f^K)'(x_0)$ |
|---|---|---|---|---|---|
| 3 | 0.002–0.05 | 0.044 | 0.8174 | 0.8174 | 0.8673 |
| 4 | 0.002–0.05 | 0.088 | 0.6763 | 0.6763 | 0.6145 |
| 5 | 0.002–0.05 | 0.134 | 0.6022 | 0.6022 | 0.3696 |
| 3 | 0.0005–0.005 | 0.006 | 0.8455 | 0.8455 | 0.8673 |
| 4 | 0.0005–0.005 | 0.017 | 0.5917 | 0.5917 | 0.6145 |
| 5 | 0.0005–0.005 | 0.032 | 0.3607 | 0.3607 | 0.3696 |

伴随对每个长度上被平滑的关系精确。平滑偏置（[[Implicit Diffusion
Learners]] §5）沿链、约线性于 $K$ 地累积，导数的误差亦然。噪声水平低十倍
时两者都缩小（$K = 3$ 处偏置约 8 倍），$K = 5$ 处导数到真值的 3% 内。

## 5. 采样乘积

`implicit_sample` 用求和的噪声预测
$\hat\varepsilon_\Pi = \sum_i\beta_i\hat\varepsilon_i$、即求和的得分跑反向
扩散。$t > 0$ 处那是 $\prod_i p_{i,t}^{\beta_i}$ 的得分，不是被噪化的乘积
（T9）。对根查找误差是小偏置（§3）。对采样它是错的分布：反向过程不在乘积
处结束。三个补救，都是 `implicit_sample` 的选项：

- **校正步**（`corrector = :langevin` 或 `:mala`，Du et al.）：每个反向步后
  做 `corrector_steps` 步 Langevin
  $x \leftarrow x + \eta s(x) + \sqrt{2\eta}\xi$，$\eta = c\,\sigma_u^2$，把
  链移向当前水平的 $\pi_u \propto \prod_i p_{i,u}^{\beta_i}$。`:mala` 加
  Metropolis–Hastings 检验，它需要对数密度。
- **重加权**（`smc = true`）：序列 $\pi_u$ 的序贯 Monte Carlo 采样器。祖先
  步是提议 $r(x_u\mid x_t)$、前向加噪 $q(x_t\mid x_u)$ 是反向核，每链的权
  乘 $\pi_u(x_u)\,q(x_t\mid x_u)/(\pi_t(x_t)\,r(x_u\mid x_t))$。有效样本量
  掉到一半以下及最后时（系统性地）重采样。重加权之间的移动必须保持
  $\pi_u$ 不变，所以它与 `:mala` 组合、不与 `:langevin`。这是 Skreta et
  al. 的 Feynman–Kac 校正子的离散时间形式。

- **twisted 采样器**（`twisted = true`，F56）：无能量的重加权，带软证据。
  得分自己给出权必须增长的速率。取 $\ell=\log(\alpha/\sigma)$，
  $$d\log w=\Big(\lVert\hat\varepsilon_\Pi\rVert^2-\sum_i\beta_i\lVert\hat\varepsilon_i\rVert^2\Big)\,d\ell .$$
  这来自每个 $p_{i,t}$ 的 Fokker–Planck 方程：对 $i$ 求和时其他项相消或对
  全部链相同（Skreta et al.）。它假设每个得分属于同一个前向扩散。见下。

**实测**（`examples/product_sampling.jl`）。两个有精确答案的乘积：§4 的
链、以及共享变量上的圆（上半重三倍）∩ 直线 $y = x$，其精确乘积在上交点放
0.751。100 步、2000 链、六个种子的均值 ± 标准差；"off" 是不在任何模式附近
的样本份额、"spread" 主模式内的标准差（精确 0.050）、每次运行时间秒：

| sampler | chain: main (0.800) | off | circle: main (0.751) | off (0.008) | spread | time |
|---|---|---|---|---|---|---|
| plain | 0.736 ± 0.014 | 0.146 | 0.655 ± 0.011 | 0.081 | 0.087 | 0.5 |
| Langevin ×3, $c = 0.1$ | 0.766 ± 0.009 | 0.095 | 0.662 ± 0.007 | 0.006 | 0.050 | 2.2 |
| Langevin ×10, $c = 0.5$ | 0.788 ± 0.008 | 0.003 | 0.694 ± 0.005 | 0.006 | 0.049 | 5.3 |
| MALA ×10, $c = 0.5$ | 0.780 ± 0.003 | 0.041 | 0.695 ± 0.012 | 0.007 | 0.049 | 10.7 |
| SMC | 0.813 ± 0.035 | 0.000 | 0.760 ± 0.019 | 0.005 | 0.049 | 0.9 |
| SMC + MALA ×3, $c = 0.5$ | 0.798 ± 0.013 | 0.000 | 0.744 ± 0.019 | 0.006 | 0.050 | 4.0 |
| twisted (F56) | 0.790 ± 0.007 | 0.000 | 0.739 ± 0.009 | 0.009 | 0.051 | 2.5 × SMC |
| twisted, 200 steps | 0.806 ± 0.013 | 0.000 | 0.753 ± 0.013 | 0.010 | 0.051 | 5 × SMC |

这说明：

- **只有求和的得分两头都错。**圆上 8% 的样本落在两个交点之外、散布
  0.087。链上 15% 落进 §4 的折中态。
- **校正步修形状、不修质量。**几步 Langevin 把散布带到 0.050、杂点带到精确
  水平。模式之间的分割仍错（0.69 对 0.75）：模式分开后局部移动带不动质量
  跨越。
- **重加权修质量。**仅 SMC 在其种子间散布内把两个分割都搞对，代价是朴素采
  样器的两倍，并消除折中态。重加权之间的 MALA 移动通过刷新被重采样的重复
  链降低链上的方差（0.013 对 0.035）。
- Langevin 与 MALA 作校正器表现相当。MALA 的检验消除模式内的离散化偏置，
  这里很小。

`:mala` 与 `smc` 需要朴素采样不需要的对数密度：混合、核估计与能量网络有，
直接的 ε 网络没有。SMC 的权在提议差时退化；这里只有 2000 链、两个模式，
其在高维的代价未测。

**乘积上的 twisted 采样器**（`twisted.jl`，F56）。它从 $\prod_i
p_i^{\beta_i}$ 乘软证据的似然抽取，任意坐标、任何留下可归一化律的权重，
含分离项与嵌套乘积。与单个关系（[[sampler]] §6）不同在三处：

- **估计 $\hat x_0$。**一个坐标看到的 $B=\sum_i\beta_i$ 个噪声核相乘给出方
  差 $\sigma^2/B$ 的一个。所以估计是
  $(x-\sigma\hat\varepsilon_\Pi/B)/\alpha$，各关系估计的平均。用求和预测的
  Tweedie 公式在高噪声处差约 $1/\alpha$ 因子，采样器发散。
- **更强的噪声。**噪声乘 $\sqrt\gamma$、沿得分漂移乘 $(1+\gamma)/2$ 时权
  不变。$\gamma=1$ 时链在 $B>1$ 处比乘积窄、权散布。代码用 $\gamma=4$，或
  步长分不开漂移处更小：$\gamma B\,\Delta\ell\le0.4$。若那使
  $\gamma<1$ 它拒绝并指名步数。步是对称的（噪声、漂移、再噪声各半），所以
  其误差是二阶。
- **权的上限。**两个答案的边缘处速率到 50 到 100，但得分在一小步内就把链
  带离那里。按整步收费时少数链接管：上面的链上、无上限、8000 链 200 步
  （8 次运行）主模式得 0.67 ± 0.25。所以一步内权的增长不得超过链上均值的
  0.3。带上限是 0.795 ± 0.007。上限在多步极限下无影响。

各 3 与 2 分量的两个混合的乘积、一半坐标带证据、2000 链、200 步、6 个问题
的均值（`examples/twisted_products.jl`）：

| $d$ | error of the shares (TV) | error of the mean, in standard deviations | variance / exact |
|---|---|---|---|
| 2 | 0.014 | 0.024 | 1.03 |
| 8 | 0.020 | 0.042 | 1.03 |
| 32 | 0.033 | 0.048 | 1.04 |

步数：三个混合乘积上方差偏大 2 到 11%，100 步与 200 步一样（8000 链）。
$\mathcal N(0,1)$ 的十个拷贝、4000 链（12 种子）方差偏大 11%（400 步）、
4%（1600 步），Float64，Float32 下 400 步偏大 15%。单次运行散布约
10%、最多偏大 37%。固定 $\gamma=4$ 时 $k=10$ 的方差是 0.288 而非 0.1
（200 步）。上限也作用于模式的份额；只测了这里列出的情形。

**它假设什么、拒绝什么**（F56 的评审发现，2026-12-26）：

- **起点。**链从 $\mathcal N(0,1/B)$ 出发，不修正在 $T$ 处的律。若 $T$ 处
  噪声盖不住数据，多少步都修不好：$\mathcal N(3,1)$ 的两个拷贝用常数
  $\beta=0.1$ 的调度给出均值 1.0。两个得分之差度量该移位。从 0.1 个标准
  差起、任一坐标上，采样器抛错。它只看到链在哪里开始。
- **终点。**`tmin` 处链跟随*被噪*关系的乘积，抽取是它们的去噪估计。只有
  当每个关系都比 $\sigma(\texttt{tmin})$（默认 0.01）宽——包括权重很小的
  ——两者才都对。$\mathcal N(0,0.001^2)$ 的两个拷贝保留了 0.9% 的方差；
  权重 0.01 的 $\mathcal N(0,10^{-8})$ 乘 $\mathcal N(0,1)$ 给出方差 0.01 而
  非 $10^{-6}$（Codex）。取 $l_i$ 为关系的斜率
  $\sigma\,\partial_x\hat\varepsilon_i$，干净乘积的局部精度是
  $\frac{\alpha^2}{\sigma^2}\sum_i\beta_i\frac{l_i}{1-l_i}$，抽取有
  $\frac{\alpha^2}{\sigma^2}\sum_i\beta_il_i\,/\,(1-\frac1B\sum_i\beta_il_i)^2$，
  各加证据的。采样器对链平均斜率、若两者之差对抽取的散布要紧则抛错；更小
  的 `tmin` 修复它。*不拒绝*：在全部链的平均中窄片相距很远的关系，以及只在
  斜方向窄的律。`smc = true` 以同一估计结束、有同一误差、无检查。
- **可归一化的律。**分离项的权可以过大：$\mathcal N(0,1)$ 除以
  $\mathcal N(0,\frac14)$ 的根的精度是 $1-2$。在可归一化律上平均，
  $-\log p$ 的曲率是其 Fisher 信息、为正。若它在最后一些链上为负、某坐标
  上超过三个标准误，采样器抛错。它只看到链在哪里，所以只在尾部失败的律
  *不被拒绝*。
- **少链、小误差。**末尾的检查需要 30 条链，之下跳过，默认 `n = 1` 也一
  样。起点偏差小于 0.1 标准差的通过、误差留下：常数 $\beta=10^{-4}$ 的
  $\mathcal N(0.06,1)$ 两个拷贝给出均值 $-0.013$（Codex）。
- **极端权重。**它们意在量级为一。几乎相消的大权在求和前被舍入（Float32
  拒绝 $10^8$ 与 $-99999999$），接近 0 的和宽到抽取无意义（两次
  $10^{-20}$）。
- **得分。**每个关系的预测必须是*同一个*律在前向扩散下的得分。场在每个水
  平是梯度不够。用 $\mathcal N(\alpha(1-\alpha^2),1)$ 的精确得分、权重
  1/2 与 1/2，均值是 0.27 而非 0（Codex）。这无法从预测检查，所以*不被拒
  绝*。训练的网络只近似满足它。该误差的大小未测。
- **嵌套权重。**$B$ 在嵌套乘积内部与总共都必须为正；否则报错。

- **作为函数给的似然**（F60，[[sampler]] §6）在两个检查中都按软证据计
  数。其精度是 $-\partial_i^2\log g$ 在抽取上的平均，来自 `tmin` 的
  $\sigma/\alpha$ 距离处的二阶差分。这每自由坐标多花两次求值，每次至多
  10000 个抽取除以坐标数（至少 100）。该平均可能错过比该距离窄的 $g$ 的
  峰、或没有抽取靠近的墙（$g=0$），于是对合法律为负。所以对函数，没有精度
  的律*不被拒绝*。若仅关系与软证据撑不住它、且没看到墙，则发出警告。测得
  精度为正且关系的误差——$\lvert\text{drawn}-\text{clean}\rvert$ 乘抽取
  的方差——超过 0.1 时，错误的宽度被拒绝。否则宽度无害或无法判断。
- **压过关系的分离项。**$\mathcal N(0,1)$ 除以 $\mathcal N(0,0.06^2)$ 的根
  的精度是 $1-139$。$\rho=20$ 的证据使其为 $262$，但抽取只有精确方差的
  82 到 83%，1000 链与 12000 链一样、200 步与 800 步一样、无上限也一样
  （各 24 次运行）。经 `ρ` 与作为函数一样。它*不被拒绝*
  （`f60_likelihood.jl` 的 `@test_broken`）。#263 第二次评审（Gemini）的诊
  断——其推导未在此核对：链的总权有无穷二阶矩，所以有限 $n$ 下尾部缺失、
  有效样本量显示不出、误差随 $n$ 收缩很慢。约 4% 来自 `tmin` $=10^{-3}$。
  更尖的证据有帮助与此吻合：$\rho=20$、30、40、60 时抽取有方差的 82、
  94、97、98%（24 次运行、1000 链、标准误 1%）。Backlog F61。
  $\mathcal N(0,\frac14)$ 或权重减半（$-0.25$）时方差在 3% 内。

未测：训练的网络。

## 6. 限制

- **分离项是提供的、不是导出的。**它是用户在共享边际上训练的关系（或其
  核估计）。从因子导出它需要因子的边际得分，联合扩散模型没有闭式给出。
- **切交点**病态：和的 Jacobian 近奇异，Laplace 协方差沿公切线爆炸。这是
  正确答案，但收敛慢。
- **空交。**若关系不相交，稳定根是按 β 加权的折中。它们仍被返回；还没有
  东西标志它们。
- **`smc` 下带钳采样**把被钳坐标无噪地保持在 $\alpha_u z_{0,C}$，所以目标
  是每水平的条件；不与 RePaint 的 `resample` 组合。

## 7. 测试

`test/runtests.jl`，"products of relations: intersections"：

- 场等于加权和；
- 非元组 `ps` 被拒绝；
- 精确交点 0.05 内的两个与四个根；
- 钳与一个椭圆参数的伴随与中心差分一致（rtol 1e-6）；
- 参数余切是元组。

"products over different variables: separators"：链的场、Jacobian 块、
JVP 与 VJP 对照中心差分；带与不带分离项的 Laplace 权；穿过曲线链的伴随；
三个关系的电话链（全部 8 条路径、其权与 $P(x_3 = +1)$ 在精确值的
$10^{-3}$ 内）；能量；构造器的检查。

"sampling a product: corrector steps and reweighting"：圆 ∩ 直线、朴素
（杂点高于 5%）、Langevin（杂点低于 1%、散布 0.05）、SMC + MALA（上份额
在 0.75 的 0.04 内）；单钳模型上的 SMC；被拒绝的组合。

显式坐标映射在维度推断之前检查是否为空。
