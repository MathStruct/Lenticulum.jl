#implementation

> 关系的乘积。它把若干隐式学习器组合起来：乘积的场是各自场的加权和，因此稳定根就是所有关系同时成立之处，例如学得的圆与学得的直线的两个交点。因子可以看不同的变量，并带有防止重复计数的分离项。`ProductRelation` 又是一个
> `AbstractImplicitRelation`，因此每个查询函数都可原样使用，梯度会流回每个因子，还可以进行带校正步与重加权的采样。

> 来源：代码：`product.jl`、`sampler.jl`、`implicit.jl`（`AbstractImplicitRelation`、`_params_cotangent`）、`answers.jl`、`examples/product_sampling.jl`；Hinton, *Training Products of Experts by Minimizing Contrastive Divergence*, Neural Computation 2002；Du et al., *Reduce, Reuse, Recycle: Compositional Generation with Energy-Based Diffusion Models and MCMC*, ICML 2023（加得分，以及为何 $t > 0$ 处不精确）；Roberts & Tweedie, *Exponential Convergence of Langevin Distributions and Their Discrete Approximations*, Bernoulli 1996（MALA）；Del Moral, Doucet & Jasra, *Sequential Monte Carlo Samplers*, JRSS B 2006；Skreta et al., *Feynman-Kac Correctors in Diffusion*, ICML 2025（重加权专家乘积）
>
> 文献：[[Bibliography#^hinton2002poe|Hinton 2002]] · [[Bibliography#^du2023reduce|Du et al. 2023]] · [[Bibliography#^roberts1996mala|Roberts & Tweedie 1996]] · [[Bibliography#^delmoral2006smc|Del Moral et al. 2006]] · [[Bibliography#^skreta2025fkc|Skreta et al. 2025]]
>
> 理论：[[Composing Diffusion Factors]] · [[Implicit Diffusion Learners]] · [[Open Problems in Implicit Diffusion Learning]]

## 1. 构造

隐式学习器的场
$g(z) = \sum_k w_k\lambda_k\,(\varepsilon_\theta(\alpha_k z + \sigma_k\varepsilon_k, t_k) - \varepsilon_k)$
对理想预测器是被平滑的负对数密度的梯度。因此，这类场的加权和就是密度乘积的场：

$$g_\Pi(z) = \sum_i \beta_i\, g_i(z) \quad\longleftrightarrow\quad p_\Pi \propto \prod_i p_i^{\beta_i}.$$

`ProductRelation(m₁, m₂, …; weights = β)` 恰好实现求解器用的三个函数：

| 函数 | 乘积 |
|---|---|
| `prior_field` | $\sum_i \beta_i g_i$ |
| `prior_jacobian` | $\sum_i \beta_i J_i$ |
| `_params_cotangent` | 一个元组：因子 $i$ 得伴随 $\beta_i\lambda$ |

参数和状态都是元组，每个因子一项：`ps = (ps₁, ps₂)`。传入单个参数集会抛出
`ArgumentError`。乘积可以嵌套，因为乘积本身也是
`AbstractImplicitRelation`。

## 2. 什么原样可用

- `implicit_infer`：一个答案，带钳（`ρ = Inf`）与软锚如常；
- `implicit_roots`：多起点找全部答案，如交点；
- `implicit_laplace`：每个答案一个协方差；
- `implicit_pullback`：IFT 伴随。参数的余切是元组，所以交点上的损失训练每个因子；
- `implicit_energy` 与按能量排序根，当每个因子是 `EnergyNetwork` 或闭式混合（乘积的能量是 $\sum_i\beta_i U_i$）时，因而 `implicit_mixture` 带
  Laplace 质量权；
- `implicit_sample`，当全部因子共享噪声调度时（§5）。

使之成为可能的重构很小。`implicit.jl` 现在使用抽象超类型为其函数定型，并把拉回的参数循环移入 `_params_cotangent`——这是乘积唯一不同的地方。

## 3. 精度：平滑偏置

池化只在零噪声处精确。在场的噪声水平上，被平滑密度的乘积不是乘积的平滑，
$q_t * (p_1p_2) \ne (q_t * p_1)(q_t * p_2)$（[[Open Problems in Implicit Diffusion Learning]] T9）。对根查找，这会产生与单个关系已有的相同类型的小偏置（其脊略微位于弯曲内侧），而不是失败。闭式混合（`GaussianMixtureEps`，$s = 0.05$）、默认 `field_nodes`：

| product | answers found | exact | largest distance to exact |
|---|---|---|---|
| circle ∩ line $y = x$ | 2 | 2 | 0.022 |
| circle ∩ ellipse (1.5, 0.6) | 4 | 4 | 0.029 |

伴随对实际求解的场是精确的。在圆 ∩ 椭圆上钳制 $x = 0.95$ 时，$\partial y/\partial x$ 的伴随结果为 −0.65669290204，有限差分为 −0.65669290206。椭圆的一个参数在两种方法下都得到
0.0220369733。

## 4. 不同的变量：分离项

因子可以只看联合坐标的子集：`relation => coords`。其场在 `z[coords]` 上求值，并加回这些位置，Jacobian 块、JVP 与 VJP、参数余切与能量同理。重叠变量上的关系像在汇接树中那样复合，

$$p(x, y, z) = \frac{p_A(x, y)\,p_B(y, z)}{p_S(y)},$$

当 $x \perp z \mid y$ 且两因子都有 $y$ 上的边际 $p_S$ 时精确。分离项是共享坐标上权重 $-1$ 的关系：

```julia
ProductRelation(mA => [1, 2], mB => [2, 3], mS => [2]; weights = [1, 1, -1])
```

没有它，共享边际会被每个因子各计算一次，即 $p_S^2$ 而非 $p_S$：它会被锐化，模式也会被重新加权。构造器要求每个坐标都被某个关系看到，且看到同一坐标的各关系的权重之和为正数，因此分离项压不过其因子。

**实测。**$(-1,-1,-2)$ 与 $(1,1,2)$ 处两个 blob 的链、权重 0.8 与 0.2（宽
0.05 的闭式混合、`density_lambda`）、`implicit_mixture` 无坐标被钳：

| | main blob | second blob | sd of $y$ | other stable roots |
|---|---|---|---|---|
| 带分离项 | 0.800 | 0.200 | 0.133 | 一个，权 $< 10^{-3}$ |
| 无 | 0.941 | 0.059 | 0.094 | 两个，权 $< 10^{-3}$ |

$0.941 = 0.8^2/(0.8^2+0.2^2)$：没有分离项时，权重对应于 $p_S^2$，$y$ 的宽度变为原来的
$\sqrt2$ 分之一。额外的根是 $A$ 与 $B$ 在 $y$ 上不一致时的折中，例如 $(-1, 0, 2)$。它们稳定，但不携带质量。在间隙中除以分离项的小密度使它们稳定，这对采样要紧（§5）。

穿过这种链的伴随（曲线 $y = x/2$ 与 $z = y^2$ 带分离项，$x$ 被钳）在钳和
$B$ 的一个参数上与中心差分在 $10^{-5}$ 内一致。

**更长的链**（`examples/chain.jl`）。$K$ 个关系 $p_k(x_{k-1}, x_k)$ 带内部变量上的分离项，

$$p(x_0, \dots, x_K) = \frac{\prod_{k=1}^K p_k(x_{k-1}, x_k)}{\prod_{k=1}^{K-1} p(x_k)},$$

因此，当 $K \ge 3$ 时，外层关系不共享变量，$x_0$ 上的钳只能经内部的关系到达
$x_K$。两个具有已知答案的问题为 $K = 3, 4, 5$：

*电话链。*一个比特经 $K$ 个链接传递，每一环都以概率 0.2（从 $+1$）或 0.3（从
$-1$）翻转。关系 $k$ 是 $(\pm1, \pm1)$ 处按
$\pi_{k-1}(a)\,T(a, b)$ 加权的 blob 混合；分离项是边际 $\pi_k$。固定
$x_0 = +1$，`implicit_mixture`（40·2^K 个起点）将比特的每条路径都作为答案返回：

| $K$ | paths found | $P(x_K = +1)$ with separators | exact $(T^K)_{11}$ | largest path-weight error | without separators | time |
|---|---|---|---|---|---|---|
| 3 | 8 of 8 | 0.6500 | 0.6500 | $<10^{-5}$ | 0.6863（误差 0.062） | 8 s |
| 4 | 16 of 16 | 0.6250 | 0.6250 | $<10^{-5}$ | 0.6785（误差 0.097） | 6 s |
| 5 | 32 of 32 | 0.6125 | 0.6125 | $<10^{-5}$ | 0.6776（误差 0.123） | 13 s |

每条路径的 Laplace 权是其概率 $\prod_k T(x_{k-1}, x_k)$。没有分离项时，每个内部边际都会被计算两次，误差随内部变量数增长。

*曲线链。*关系 $k$ 是曲线 $x_k = f(x_{k-1})$、$f(u) = 1.3\sin u$，由 65 个点表示；固定 $x_0 = 0.6$。答案近似 $f^K(x_0)$，并将伴随的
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

伴随对每个长度上被平滑的关系都是精确的。平滑偏置（[[Implicit Diffusion Learners]] §5）沿链累积，约与 $K$ 成线性关系，导数误差也如此。噪声水平降到十分之一时，两者都会缩小（$K = 3$ 处的偏置的缩小倍数约为 8）；$K = 5$ 处，导数与真值相差在 3% 内。

## 5. 采样乘积

`implicit_sample` 使用求和的噪声预测
$\hat\varepsilon_\Pi = \sum_i\beta_i\hat\varepsilon_i$，即使用求和的得分运行反向扩散。$t > 0$ 处那是 $\prod_i p_{i,t}^{\beta_i}$ 的得分，不是被噪化的乘积（T9）。对根查找，误差是小偏置（§3）。对采样，得到的是错误分布：反向过程不在乘积处结束。三个补救，都是 `implicit_sample` 的选项：

- **校正步**（`corrector = :langevin` 或 `:mala`，Du et al.）：每次反向步后执行 `corrector_steps` 步 Langevin
  $x \leftarrow x + \eta s(x) + \sqrt{2\eta}\xi$，$\eta = c\,\sigma_u^2$，将链移向当前水平的 $\pi_u \propto \prod_i p_{i,u}^{\beta_i}$。`:mala` 添加
  Metropolis–Hastings 检验，该检验需要对数密度。
- **重加权**（`smc = true`）：序列 $\pi_u$ 的序贯 Monte Carlo 采样器。祖先步是提议 $r(x_u\mid x_t)$，而前向加噪 $q(x_t\mid x_u)$ 是反向核，每链的权乘 $\pi_u(x_u)\,q(x_t\mid x_u)/(\pi_t(x_t)\,r(x_u\mid x_t))$。当有效样本量降到一半以下及结束时（系统性地）重采样。重加权之间的移动必须保持
  $\pi_u$ 不变，因此它与 `:mala` 组合，而不与 `:langevin` 组合。这是 Skreta et
  al. 的 Feynman–Kac 校正子的离散时间形式。

- **twisted 采样器**（`twisted = true`，F56）：无能量的重加权，带软证据。仅凭得分就能给出权重必须增长的速率。取 $\ell=\log(\alpha/\sigma)$，
  $$d\log w=\Big(\lVert\hat\varepsilon_\Pi\rVert^2-\sum_i\beta_i\lVert\hat\varepsilon_i\rVert^2\Big)\,d\ell .$$
  这来自每个 $p_{i,t}$ 的 Fokker–Planck 方程：对 $i$ 求和时，其他项要么相消，要么对所有链相同（Skreta et al.）。它假设每个得分都来自同一个前向扩散。见下。

**实测**（`examples/product_sampling.jl`）。两个有精确答案的乘积：§4 的链、以及共享变量上的圆（上半部分权重为三倍）∩ 直线 $y = x$，其精确乘积在上交点赋予
0.751 的质量。100 步、2000 条链，报告六个种子的均值 ± 标准差；"off" 是不在任何模式附近的样本份额，"spread" 是主模式内的标准差（精确 0.050），每次运行时间以秒计：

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

- **仅求和得分在两方面都会出错。**圆上 8% 的样本落在两个交点之外，散布为
  0.087。链上 15% 落进 §4 的折中态。
- **校正步修形状、不修质量。**几步 Langevin 把散布降到 0.050，把杂点降到精确水平。模式之间的分割仍错（0.69 对 0.75）：模式分开后，局部移动无法把质量带到另一侧。
- **重加权修质量。**仅 SMC 在其种子间散布范围内使两个分割都正确，成本是朴素采样器的两倍，并消除折中态。重加权之间的 MALA 移动通过刷新被重采样的重复链，降低链上的方差（0.013 对 0.035）。
- Langevin 与 MALA 作校正器表现相当。MALA 的检验消除模式内的离散化偏置，这里很小。

`:mala` 与 `smc` 需要朴素采样不需要的对数密度：混合、核估计和能量网络具有，直接的 ε 网络没有。SMC 的权重在提议较差时会退化；这里只有 2000 条链和两个模式，其高维成本尚未测量。

**乘积上的 twisted 采样器**（`twisted.jl`，F56）。它从 $\prod_i p_i^{\beta_i}$ 与软证据似然的乘积中抽取，支持任意坐标以及所有能保持律可归一化的权重，包括分离项和嵌套乘积。与单个关系（[[sampler]] §6）相比，有三处不同：

- **估计 $\hat x_0$。**一个坐标所见的 $B=\sum_i\beta_i$ 个噪声核相乘后，得到方差为 $\sigma^2/B$ 的核。因此估计为
  $(x-\sigma\hat\varepsilon_\Pi/B)/\alpha$，即各关系估计的平均。对求和预测使用
  Tweedie 公式会在高噪声处相差约 $1/\alpha$ 倍，并使采样器发散。
- **更强的噪声。**噪声乘 $\sqrt\gamma$、沿得分漂移乘 $(1+\gamma)/2$ 时，权重不变。$\gamma=1$ 时，链在 $B>1$ 处比乘积窄，权重会散开。代码使用 $\gamma=4$，或在步长无法分辨漂移的地方取更小的值：$\gamma B\,\Delta\ell\le0.4$。如果这会使
  $\gamma<1$，它会拒绝并指出所需步数。每一步都是对称的（一半噪声、漂移、另一半噪声），因此其误差是二阶的。
- **权的上限。**两个答案的边缘处速率达到 50 到 100，但得分会在一小步内把链带离那里。若按整步计算权重增长，少数链会占据主导：在上述链上，不设上限时，8000 条链、200 步（8 次运行）下主模式得到 0.67 ± 0.25。因此，一步内权重的增长量最多只能比各链的均值高
  0.3。带上限时为 0.795 ± 0.007。在多步极限下，上限没有影响。

两个分别具有 3 个和 2 个分量的混合之乘积，一半坐标带证据，2000 条链、200 步，6 个问题的均值如下（`examples/twisted_products.jl`）：

| $d$ | error of the shares (TV) | error of the mean, in standard deviations | variance / exact |
|---|---|---|---|
| 2 | 0.014 | 0.024 | 1.03 |
| 8 | 0.020 | 0.042 | 1.03 |
| 32 | 0.033 | 0.048 | 1.04 |

步数：三个混合乘积上的方差偏大 2 到 11%，100 步和 200 步的结果相同（8000 条链）。
$\mathcal N(0,1)$ 的十个拷贝、4000 条链（12 个种子）在 Float64 下，方差在 400 步时偏大 11%，在
1600 步时偏大 4%；在 Float32 下，400 步时偏大 15%。单次运行的散布约
10%，最多偏大 37%。固定 $\gamma=4$ 时，$k=10$ 的方差是 0.288 而非 0.1
（200 步）。上限也会影响各模式的份额；只测量了这里列出的情形。

**它假设什么、拒绝什么**（F56 的评审发现，2026-12-26）：

- **起点。**链从 $\mathcal N(0,1/B)$ 出发，不对 $T$ 处的律进行修正。若 $T$ 处噪声盖不住数据，无论多少步都无法修复：$\mathcal N(3,1)$ 的两个拷贝使用常数
  $\beta=0.1$ 的调度时给出均值 1.0。两个得分之差用于度量这一移位。当任一坐标上的起点偏差达到 0.1 个标准差时，采样器会抛出错误。它只能看到链的起点。
- **终点。**`tmin` 处，链跟随*被噪*关系的乘积，抽取是它们的去噪估计。只有当每个关系都比 $\sigma(\texttt{tmin})$（默认 0.01）宽——包括权重很小的关系——两者才都正确。$\mathcal N(0,0.001^2)$ 的两个拷贝保留了 0.9% 的方差；权重为 0.01 的 $\mathcal N(0,10^{-8})$ 乘 $\mathcal N(0,1)$ 时给出方差 0.01 而非 $10^{-6}$（Codex）。取 $l_i$ 为关系的斜率
  $\sigma\,\partial_x\hat\varepsilon_i$，干净乘积的局部精度是
  $\frac{\alpha^2}{\sigma^2}\sum_i\beta_i\frac{l_i}{1-l_i}$，抽取有
  $\frac{\alpha^2}{\sigma^2}\sum_i\beta_il_i\,/\,(1-\frac1B\sum_i\beta_il_i)^2$，两者还分别加上证据的贡献。采样器会对各链的斜率求平均；如果两者之差对抽取的散布很重要，则抛出错误；更小的 `tmin` 可以修复它。*不拒绝*：各链平均值中相距很远的窄片所在的关系，以及仅在倾斜方向上较窄的律。`smc = true` 以同一估计结束，具有相同误差，且没有检查。
- **可归一化的律。**分离项的权可以过大：$\mathcal N(0,1)$ 除以
  $\mathcal N(0,\frac14)$ 的平方根时，精度是 $1-2$。在可归一化律上平均，
  $-\log p$ 的曲率是其 Fisher 信息，且为正。如果它在最后几条链上为负，且在某个坐标上超过三个标准误，采样器会抛出错误。它只能看到链所在的位置，因此只在尾部失败的律
  *不被拒绝*。
- **少链、小误差。**末尾的检查需要 30 条链，少于 30 条时跳过，默认 `n = 1` 也一样。起点偏差小于 0.1 个标准差的会通过，误差仍然留下：常数 $\beta=10^{-4}$ 的
  $\mathcal N(0.06,1)$ 两个拷贝给出均值 $-0.013$（Codex）。
- **极端权重。**它们的量级应为一。几乎相消的大权会在求和前被舍入（Float32
  拒绝 $10^8$ 与 $-99999999$），接近 0 的和会使起点过宽，以致抽取无意义（两次
  $10^{-20}$）。
- **得分。**每个关系的预测必须是*同一个*律在前向扩散下的得分。场在每个水平上是梯度还不够。使用 $\mathcal N(\alpha(1-\alpha^2),1)$ 的精确得分，权重为
  1/2 与 1/2 时，均值是 0.27 而非 0（Codex）。这无法从预测中检查，因此*不被拒绝*。训练的网络只能近似满足它，该误差的大小尚未测量。
- **嵌套权重。**$B$ 在嵌套乘积内部和总共都必须为正；否则报错。

- **作为函数给的似然**（F60，[[sampler]] §6）在两项检查中都按软证据计入。其精度是 $-\partial_i^2\log g$ 在抽取上的平均，由 `tmin` 的
  $\sigma/\alpha$ 距离处的二阶差分计算。这会使每个自由坐标多两次求值，每次使用至多
  10000 个抽取除以坐标数得到的样本（至少 100 个）。该平均可能错过宽度小于该距离的 $g$ 的峰，或没有抽取靠近的墙（$g=0$），此时对有效律也会得到负值。因此，对函数而言，没有正精度的律*不被拒绝*。如果仅靠关系和软证据无法维持它，且没有看到墙，则发出警告。当测得精度为正，且关系的误差（$\lvert\text{drawn}-\text{clean}\rvert$ 乘抽取的方差）超过 0.1 时，会拒绝错误的宽度。否则宽度无害或无法判断。
- **压过关系的分离项。**$\mathcal N(0,1)$ 除以 $\mathcal N(0,0.06^2)$ 的平方根时，精度是 $1-139$。$\rho=20$ 的证据使其为 $262$，但抽取只有精确方差的
  82 到 83%，1000 条链与 12000 条链相同，200 步与 800 步相同，不设上限也相同（各 24 次运行）。通过 `ρ` 和作为函数传入时结果相同。它*不被拒绝*
  （`f60_likelihood.jl` 的 `@test_broken`）。#263 第二次评审（Gemini）的诊断——其推导此处未核对：链的总权有无穷二阶矩，因此在有限 $n$ 下尾部缺失，有效样本量无法显示，且误差随 $n$ 收缩很慢。约 4% 来自 `tmin` $=10^{-3}$。更尖的证据确实有帮助，这与上述诊断吻合：$\rho=20$、30、40、60 时，抽取的方差分别为精确值的 82%、
  94%、97% 和 98%（24 次运行、1000 条链、标准误 1%）。Backlog F61。
  使用 $\mathcal N(0,\frac14)$ 或将权重减半（$-0.25$）时，方差在 3% 内。

未测：训练的网络。

## 6. 限制

- **分离项是提供的，不是导出的。**它是用户在共享边际上训练的关系（或其核估计）。从因子导出它需要因子的边际得分，联合扩散模型无法闭式给出。
- **切交点**是病态的：和的 Jacobian 近奇异，Laplace 协方差沿公切线爆炸。这是正确答案，但收敛较慢。
- **空交。**若关系不相交，稳定根是按 β 加权的折中。它们仍会被返回；还没有东西标记它们。
- **`smc` 下带钳采样**将被钳坐标保持在 $\alpha_u z_{0,C}$，不添加噪声，因此目标是每个水平上的条件分布；不与 RePaint 的 `resample` 组合。

## 7. 测试

`test/runtests.jl`，"products of relations: intersections"：

- 场等于加权和；
- 非元组 `ps` 被拒绝；
- 精确交点 0.05 内的两个与四个根；
- 钳与一个椭圆参数的伴随与中心差分一致（rtol 1e-6）；
- 参数余切是元组。

"products over different variables: separators"：链的场、Jacobian 块、
JVP 与 VJP 对照中心差分；带与不带分离项的 Laplace 权；穿过曲线链的伴随；三个关系的电话链（全部 8 条路径、其权与 $P(x_3 = +1)$ 在精确值的
$10^{-3}$ 内）；能量；构造器的检查。

"sampling a product: corrector steps and reweighting"：圆 ∩ 直线、朴素（杂点高于 5%）、Langevin（杂点低于 1%、散布 0.05）、SMC + MALA（上份额在 0.75 的 0.04 内）；单钳模型上的 SMC；被拒绝的组合。

显式坐标映射在维度推断之前检查是否为空。
