#implementation

> `HardConstraintFactor(dims, m; noise = 0)`（`hard_constraint.jl`）：线性关系
> $\sum_i A_i x_i = c$ 被精确施加，带
> [[extended_gaussian|扩展 Gaussian]] 消息。也就是
> `LinearConstraintFactor(…; noise = 1e-8)` 所近似的。其自由能是带噪关系
> 的项随噪声消失的有限极限。

> 来源：Stein & Samuelson, *A Category for unifying Gaussian Probability and Nondeterminism*, CALCO 2023（Gaussian 关系：与 Gaussian 噪声复合的线性关系）。代码：`hard_constraint.jl`；信念代数在 `lib/LenticulumCore.jl/src/extended_gaussian.jl`。测试：`test/hard_constraint.jl`、`test/hard_plates.jl`（盘子与平均场节点，P6）。
>
> 文献：[[Bibliography#^stein2023gaussian|Stein & Samuelson 2023]]
>
> 理论（CT-ML wiki）：[Gaussian Relations](https://mathstruct.org/CategoryTheory-ML-Wiki/Gaussian-Relations)

## 理论

因子是关系 $R = \{x : \sum_i A_i x_i = c\}$、可选地被残差上的噪声
$\varepsilon \sim \mathcal N(0, Q)$ 模糊。给定其他通道的消息 $\mu_i$、它
到通道 $t$ 的消息是 $x_t$ 的似然：

$$
\mu_{f \to t}(x_t) \;=\; \int \mathbb 1\Bigl[A_t x_t = c - \textstyle\sum_{i \ne t} A_i x_i + \varepsilon\Bigr] \prod_{i \ne t} \mu_i(x_i)\, \mathcal N(\varepsilon; 0, Q)\; dx\, d\varepsilon .
$$

用扩展 Gaussian 写它是两次精确操作。输入的联合（独立、所以块对角）被推前
到残差
$r = c - \sum_{i \ne t} A_i x_i + \varepsilon$——$\mathbb R^m$ 上的扩展
Gaussian。消息然后是 $r$ 在 $A_t$ 下的**原像**：似然
$x_t \mapsto p_r(A_t x_t)$，

$$
\mu_{f \to t} \;=\; \operatorname{preimage}\Bigl(\operatorname{pushforward}\bigl(\textstyle\bigotimes_{i \ne t}\mu_i,\; -[A_i]_{i\ne t},\; c,\; Q\bigr),\; A_t\Bigr).
$$

两者对平坦、硬与 Gaussian 方向都精确（`extended_gaussian.md`），所以输入
不需要任何特例。无信息的输入使 $r$ 沿其 $A_i$ 的值域平坦——
`constraint.md` §4.1 的 $\tau \to \infty$ 极限。钳住的输入使 $r$ 在那里
硬。$\operatorname{null}(A_t)$ 在消息中平、残差看不见的也一样。
$Q \succ 0$ 时消息是 `LinearConstraintFactor` 算的那个；$Q = 0$ 且点输入
时它就是硬关系本身。

## 自由能（2026-11-11）

无噪声时因子是 $f(x) = \delta(Gx - c)$、即 Gaussian 关系
$\mathcal N(Gx;\, c,\, \varepsilon I)$ 当 $\varepsilon \to 0$ 的极限；
$G = [A_i]_i$ 堆叠通道系数。其 Bethe 项
$F_f = \mathbb E_{b_f}[-\log f] - H(b_f)$ 发散——能量与熵一起——但带噪关
系的项有有限极限，用的就是该极限。

先把输入约化。点 $x_j = v_j$ 移进常数、$c \mapsto c - A_j v_j$，如
`LinearConstraintFactor`。带硬方向 $H_j$ 的扩展 Gaussian 输入沿其余写成
$x_j = x_{0j} + U_j s_j$（$U_j$ 是 $H_j^\perp$ 的正交基）、把
$A_j x_{0j}$ 移进常数、留块 $A_j U_j$。这给 $k$ 个坐标上的
$\tilde G s = \tilde c$。$s$ 中的因子信念是
$b_\varepsilon \propto \mathcal N(\tilde G s; \tilde c, \varepsilon I)\,\prod_j \mathcal N^{-1}(s_j; \eta_j, \Lambda_j)$。
若 $\tilde G$ 满行秩 $m$，则当 $\varepsilon \to 0$：

- 残差协方差趋于 $\varepsilon I$，所以
  $\mathbb E[\tfrac1{2\varepsilon} r^\top r] \to \tfrac m2$；
- 项 $\tfrac12\log\det(2\pi\varepsilon I) = \tfrac m2 \log 2\pi\varepsilon$
  无界增长；
- 在沿解集 $R = \{\tilde G s = \tilde c\}$（正交、$z$）与跨它的坐标中、熵拆
  成
  $H_R(b_f) + \tfrac m2 \log(2\pi e \varepsilon) - \tfrac12\log\det(\tilde G\tilde G^\top)$。
  跨 $R$ 处信念有协方差
  $\varepsilon\,(\tilde G V)^{-1}(\tilde G V)^{-\top}$、$V$ 是 $\tilde G$
  行空间的正交基、
  $|\det \tilde G V| = \det(\tilde G\tilde G^\top)^{1/2}$。

发散部分相消
（$\tfrac m2 + \tfrac m2 \log 2\pi\varepsilon - \tfrac m2\log 2\pi e\varepsilon = 0$）：

$$
F_f \;=\; \tfrac12 \log\det\bigl(\tilde G \tilde G^\top\bigr) \;-\; H_R(b_f),
\qquad H_R(b_f) = \tfrac{k-m}{2}(1 + \log 2\pi) - \tfrac12 \log\det\bigl(N^\top \Lambda N\bigr),
$$

$N$ 是 $\operatorname{null}(\tilde G)$ 的正交基、$\Lambda$ 是输入的块对角精度。
$H_R$ 是相对 $R$ 上 Lebesgue 测度的熵、点有 $H_R = 0$。

要让图上的和在树上等于 $-\log Z$，其他项必须以同样方式量熵：相对每个信念
自己的支撑上的 Lebesgue 测度。被关系在某些方向上固定的变量其
`variable_entropy` 是其扩展 Gaussian 的 `support_entropy`（LenticulumCore，
`extended_gaussian.md` 的 "Entropy"）。收到硬消息的 `GaussianFactor` 或
`GaussianPrior` 把其硬方向替换出去，如上（`lib/Lenticulum.jl/src/gaussian.md`
的 "Free energy with hard inputs"）。被钳的变量保持 $H(\delta) = 0$、即每个
方向都硬的情形。

两个或更多硬消息沿非正交子空间在一个变量相遇处这还不够：每个因子的
$\tfrac12\log\det(\tilde G\tilde G^\top)$ 取在已被其他消息切过的腔上、和漏掉
$-\tfrac12[(p-1)\log\det G - \sum_i \log\det G_{-i}]$（$G$ 是消息硬基的
Gram 矩阵；两个标量投影时是 $-\log\sin\theta$）。变量项加上它（I26；
Mycelium `free_energy.md` 的 "Exact messages that meet at a variable"）。

该项在两种情形无穷、被拒绝：

- $\tilde G$ 秩低于 $m$：冗余方程、或对某输入已精确固定的方向上的方程
  （$\delta(0)$、一个方向上两个硬约束）；
- $N^\top\Lambda N$ 奇异：因子信念沿 $R$ 平、非正常后验。

带正定噪声时该项是 `LinearConstraintFactor` 的。

## 带奇异噪声的自由能（P5，2026-11-17）

秩 $0 < r < m$ 的噪声 $Q \succeq 0$ 写成 $Q = Q_s D Q_s^\top$、$Q_s$
（$m \times r$）是其值域的正交基、$D$ 其正特征值、$Q_h$
（$m \times (m - r)$）是其零空间的正交基；低于 LenticulumCore 的
`_eig_tol`（消息用的容差）的特征值算零（`isposdef` 会接受秩亏的
$BB^\top$、其零特征值算出来是 $10^{-16}$）。关系是噪声
$Q_\varepsilon = Q + \varepsilon Q_h Q_h^\top$ 的极限，且 $[Q_s\ Q_h]$
正交、其密度精确分解：

$$
\mathcal N(\tilde G s;\, \tilde c,\, Q_\varepsilon) \;=\; \mathcal N(G_s s;\, c_s,\, D)\;\mathcal N(G_h s;\, c_h,\, \varepsilon I),
\qquad G_s = Q_s^\top \tilde G,\ c_s = Q_s^\top \tilde c,\ G_h = Q_h^\top \tilde G,\ c_h = Q_h^\top \tilde c .
$$

软因子不依赖 $\varepsilon$、所以并入输入：精度
$\Lambda' = \Lambda + G_s^\top D^{-1} G_s$、信息
$\eta' = \eta + G_s^\top D^{-1} c_s$。精确因子是上面无噪声的情形、配
$(G_h, c_h)$ 替 $(\tilde G, \tilde c)$、$\Lambda'$ 替 $\Lambda$，软因子加
其在 $R = \{G_h s = c_h\}$ 上因子信念下的平均能量：

$$
F_f \;=\; \tfrac12\log\det(G_h G_h^\top) \;-\; H_R(b_f) \;+\; \tfrac12\,\mathbb E_{b_f}\bigl[r^\top D^{-1} r\bigr] \;+\; \tfrac12\log\det(2\pi D),
\qquad r = G_s s - c_s,
$$

$H_R$ 来自 $N^\top \Lambda' N$（$N$ 是 $\operatorname{null}(G_h)$ 的基）。
$b_f$ 下 $s = s_0 + N z$、$s_0$ 是 $G_h s_0 = c_h$ 的任一解、
$z \sim \mathcal N\bigl((N^\top\Lambda'N)^{-1}N^\top(\eta' - \Lambda' s_0),\ (N^\top\Lambda'N)^{-1}\bigr)$；
$s$ 的均值不依赖 $s_0$ 的选择。软方程 $r = 0$ 时这是无噪声项、$r = m$ 时是
`LinearConstraintFactor` 的。秩条件只在 $G_h$ 上：软方程可以多于自由坐
标。

分级为 `fit` $= \tfrac12\mathbb E[r^\top D^{-1} r]$、
`complexity` $= \tfrac12\log\det G_hG_h^\top + \tfrac12\log\det 2\pi D$、
`negentropy` $= -H_R$。

**导数。**$Q$ 是因子的常数（`Float64`），所以其拆分一次取好、只对值、不带切
量。$G_h = Q_h^\top \tilde G$ 携带输入的切量、其 SVD 像之前一样取 P4 的常
秩项；$s_0 = G_h^\top (G_h G_h^\top)^{-1} c_h$ 与软部是普通算术、
ForwardDiff 与 Zygote 穿过。`islearnable` 保持 `false`，所以本行的"可学"
指其他因子参数穿过该项的导数（`test/hard_gradient.jl`）。

## 实现

- 参数与极性是 `LinearConstraintFactor` 的：`(A, c)`、任一通道
  `Unobserved()`、其余 `Observed()` 或 `Latent()`。`noise` 默认 $0$、可
  以是任意半正定 `m × m` 矩阵（其值域上软、其余硬）。
- 输入经 `LenticulumCore.extended` 变成扩展 Gaussian：`GaussianBelief`（也
  非正常）、`DiracBelief`、`ExtendedGaussian`、或无（`TrivialBelief()`、
  无消息：平）。（Gaussian 或扩展 Gaussian 的）混合被塌缩到其总矩
  （`moment_match`），如 `LinearConstraintFactor` 塌缩一个：对被塌缩的输入
  精确、对混合是假设密度近似（P27，2026-11-17；之前被拒绝）。
- 消息永远是 `ExtendedGaussian`、即便可以是 `GaussianBelief`，所以其类型
  不依赖数据。Mycelium 的 `combine`、`belief_distance` 与 `damp` 接受它
  （`lib/Mycelium.jl/src/gaussian.md` 的 "Extended Gaussians"），所以因子
  在任意调度下运行。
- `islearnable` 为 `false`。`local_free_energy` 是上面的项（`fit` 0、
  `complexity` $\tfrac12\log\det\tilde G\tilde G^\top$、`negentropy`
  $-H_R$），来自腔消息（`uses_cavity`）。约化是 `constraint.jl` 的
  `_reduced_relation`、与 `LinearConstraintFactor` 共享。

## 实测

`test/hard_constraint.jl`：

| check | instances | agreement |
|---|---|---|
| 带正定噪声时 `LinearConstraintFactor` 的消息，输入为点、正常与非正常 Gaussian 或无信息、每个目标 | 60 个随机因子（2–3 通道、维数 1–3、1–3 个方程）、149 条消息 | $\mu$、$\Sigma$ 与平坦投影 $10^{-7}$ |
| 无噪声时先验 × 消息对照按等式条件化的 Gaussian、$\mu - \Sigma A^\top (A\Sigma A^\top)^+(A\mu - c)$ | 60 个方程少于未知量的随机因子 | $10^{-8}$ |
| 先验与一个硬因子的图、`infer!` 配树调度与阻尼 flooding（阻尼 0.5）、对照同一条件化 Gaussian | 15 张随机图 | $10^{-7}$；每次运行收敛到 `tol = 1e-8` |
| 因子契约（`check_factor_conformance`、直接消息、自由能；逐点与博弈能量有豁口） | $x + y = 1$、$x$ 被钳 | 位与后验恰 $y = 0.75$；与先验无关；目标上的输入被排除；自由能 0（点、$\tilde G = [1]$） |

`test/hard_free_energy.jl`：

| check | instances | agreement |
|---|---|---|
| 树的 Bethe 自由能（`infer!` 后 `scalar_free_energy`）对照稠密模型的 $-\log Z = -\log \mathcal N(c;\, C\mu,\, C\Sigma C^\top)$；边际对照条件化 Gaussian | 40 棵随机树：先验 → `GaussianFactor` → $u$ → `GaussianFactor` → $w$、$v$ 上先验、$(u, v)$ 上带至多 $\dim u + \dim v$ 个方程的硬关系；其中 25 棵 $u$ 以硬方向结束、19 棵 $v$（所以硬消息到达两个 `GaussianFactor` 与 $v$ 上的先验） | 测试的 $10^{-7}(1 + \lvert\log Z\rvert)$ 内 |
| 无噪声的项对照带噪关系在 $\varepsilon = 10^{-30}$ 的项、按其公式在 512 位算术中、同一约化关系上 | 80 次抽取的 2–3 通道（点、正常 Gaussian、带硬方向的扩展 Gaussian）；有自由坐标的 64 个 | 最大相对差 $1.3 \cdot 10^{-15}$（测试要求 $10^{-9}$） |
| 拒绝：被钳输入上的冗余方程、沿 $R$ 平的信念、奇异噪声的冗余精确方程；带正定噪声时 `LinearConstraintFactor` 的值 | 4 | 精确 |
| P5、奇异噪声：上面的树配秩 $0 < r < m$ 的噪声（至多 $\dim u + \dim v + 1$ 个方程）：边际对照 $C\Sigma C^\top + Q$ 的条件化 Gaussian、Bethe 自由能对照 $-\log Z$ | 40 棵随机树、17 棵 $u$ 带硬方向 | $10^{-7}$ 内（边际）与 $10^{-7}(1 + \lvert\log Z\rvert)$ 内 |
| P5：该项对照带噪关系在噪声 $Q_sDQ_s^\top + \varepsilon Q_hQ_h^\top$、$\varepsilon = 10^{-30}$、512 位 | 如上 80 次抽取、有自由坐标的 70 个 | 最大相对差 $3.8 \cdot 10^{-15}$（测试要求 $10^{-9}$） |
| P5 手算：$x \sim \mathcal N(0, I_2)$、$x = \varepsilon$、$\varepsilon \sim \mathcal N(0, \operatorname{diag}(1, 0))$ | 1 | 边际 $\operatorname{diag}(0.5, 0)$；$F = \tfrac12\log 4\pi + \tfrac12\log 2\pi$ |

`test/hard_gradient.jl`，P5：穿过带奇异噪声的关系的耦合重放对照稠密
$-\log Z$ 的 ForwardDiff、12 棵随机树上：参考差分在 $10^{-5}$ 内、
ForwardDiff 与 Zygote 相对在 $10^{-7}$ 内。

## 盘子（P6）

绑定硬关系的盘子（`factor_messages`、一次调用处理全部副本）在副本共享一个
噪声与一套维数、且每通道的输入跨副本共享协方差与平坦方向时共享工作：点、
无消息、`TrivialBelief()`、一个精度的 Gaussian（也非正常、沿其零空间平）、
一个 `Σ` 与 `D` 的扩展 Gaussian。那是共享先验下数据的情形。
`factor_message` 中的每个分解（推前 $r$ 的硬与平坦方向、其伪逆精度
$\Lambda_r$、$C = H^\top A_t$ 的 SVD、其零空间上的精度）于是只依赖协方
差，所以副本 1 算它们、每个副本的消息带副本 1 的 $\Sigma$ 与 $D$、均值是

$$
\mu_i \;=\; \Pi_o\Bigl[\,P H^\top + G\bigl(A_t^\top \Lambda_r - \Lambda_p P H^\top\bigr)\Bigr]\,\Pi_r\Bigl(c - \textstyle\sum_{n \ne t} A_n m_{n,i}\Bigr),
$$

$m_{n,i}$ 是副本 $i$ 在通道 $n$ 上的输入均值、$\Pi_r$ 投影到推前平坦方向
的补、$H$ 是其硬方向、$P = C^+$、$N$ 是 $\operatorname{null}(C)$ 的基、
$\Lambda_p = A_t^\top\Lambda_r A_t$、
$G = N (N^\top \Lambda_p N)^+ N^\top$、$\Pi_o$ 投影到消息平坦方向的补。
这是 `_from_potential` 的
$x = x_0 + N S_z N^\top(\eta - \Lambda_p x_0)$、配
$x_0 = P H^\top \mu_r$、$\eta = A_t^\top \Lambda_r \mu_r$、写成全部副本的
一个矩阵。副本的硬约束是否有公共解依赖其均值、所以逐副本检查、用
`_from_potential` 的残差与容差：副本 $i$ 中的矛盾像它单独时那样抛出。消息
用受信任的 `ExtendedGaussian` 构造器构建（各部分已是归一化的代表），所以
一个副本只花几个矩阵-向量乘积、无分解。

其余情况逐副本走 `factor_message`：结构不同的输入、任何非 `Float64` 的数
（ForwardDiff 对偶）、以及 Zygote 反向（那里经 `rrule` 有
`_within_gradient()` 为 `true`），因为共享路径对值取分解、没有
LenticulumCore 的常秩导数项。逐副本循环是推导式，因为 Zygote 不能对写进
向量的操作求导（Mycelium 默认循环写；P6 发现穿过它的 Zygote 失败）。

从消息块出发结果是 `VectorBlock`：扩展 Gaussian 没有块类型，所以变量侧逐
副本合并。

显式的 `nothing` 块输入给出与省略通道或 `TrivialBlock` 相同的平坦通道部
分。副本回退把它作为 `nothing` 转发。

**实测**（`test/hard_plates.jl`，300 个随机实例：2 或 3 通道、维数 1 到
3、每种输入、零/正定/奇异噪声、2 到 5 个副本；278 个走共享路径、22 个被逐
副本路径与批同样拒绝）：对 `factor_message` 在均值、协方差与平坦投影上的最
大相对偏差 $9.5 \cdot 10^{-12}$。图级 oracle 是
`test/extended_plates.jl`（硬关系下 `GaussianFactor` 的盘子对照稠密条件化
Gaussian），现在走该方法：用插桩副本数过一次、其 261 个组步走共享路径、
20 个走逐副本。计时（一台机器、2026-11-17、$(u, v, t)$ 上维数
$(3, 2, 3)$ 的关系、$m = 3$、一个精度的 Gaussian $u$、点 $v$、到 $t$ 的消
息；scratch 脚本、不在仓库，粗数）：10 副本 0.045 ms 对 0.27 ms、100 副本
0.081 对 2.7 ms、1000 副本 0.44 对 27 ms。

评审：[[LP-044 Findings of the review of P6]]（Zygote 下的块回退、已修：它
曾用 `belief_block` 建块、Zygote 不接受；现在检查参数长度）。

## 平均场节点

带正定噪声时因子是带该噪声的 `LinearConstraintFactor`、其平均场消息与平均
能量是该因子的（LP-044；随机因子上测得相等）。零噪声或奇异噪声（其零空间
上精确）时带理由拒绝。关系的平均场消息
$\exp \mathbb E_q[\log f]$ 是
`LinearConstraintFactor` 带噪声 $\varepsilon I$ 当 $\varepsilon \to 0$ 的极
限：
$\mathcal N^{-1}(A_t^\top \bar d/\varepsilon, A_t^\top A_t/\varepsilon)$、
$\bar d = c - \sum_{i \ne t} A_i \mathbb E_q[x_i]$、沿
$\operatorname{range}(A_t^\top)$ 在 $A_t x_t = \bar d$ 处硬。边际
$q(x_t) \propto p(x_t)\,\mu_{f\to t}(x_t)$ 于是恰好坐在那里、无论先验在那
些方向上说什么。两个标量变量 $u - v = 0$、先验 $\mathcal N(0, 1)$、
$\mathcal N(2, 1)$：更新是 $\mathbb E u \leftarrow \mathbb E v$、
$\mathbb E v \leftarrow \mathbb E u$，所以每个 $u = v$ 都是不动点、迭代停在
出发处、而后验均值是 1。带噪声 $\varepsilon$ 时更新是
$\mathbb E u \leftarrow \mathbb E v/(1 + \varepsilon)$（对偶同理）、每扫掠
收缩 $(1 + \varepsilon)^{-2}$、随 $\varepsilon \to 0$ 消失。平均能量
$\mathbb E_q[-\log f]$ 除非每个 $A_i x_i$ 在 $q$ 下确定否则无穷；其有限部
也不是 Bethe 的，因为发散项（因子的 $\tfrac m2\log\varepsilon$、变量的
$\tfrac{\operatorname{rank} A_i}{2}\log\varepsilon$）除非
$\sum_i \operatorname{rank} A_i = m$ 不相消。树上精确的信念传播是精确关
系的规则；`MeanField()` 节点要正定噪声。

## 它做不到什么

- **学习**：`islearnable` 为 `false`：自己的 `A` 与 `c` 没有梯度。图中其
  他因子有：耦合重放（`free_energy_gradient(...; schedule, ad)`）经其消
  息与自由能走 ForwardDiff 与 Zygote（P4：其项的 SVD 对值、
  $\tfrac12\log\det GG^\top = \sum\log\sigma_i + \operatorname{tr}(G^+\Delta)$
  与 $N = N_0 - G^+\Delta N_0$ 在常秩处，LenticulumCore
  `extended_gaussian.md` 的 "Derivatives"）；`test/hard_gradient.jl` 在随
  机树上对照稠密 $-\log Z$ 的梯度检查它。带该因子的 `fit_em` 未测试。
- **近奇异噪声**（高于 `_eig_tol` 但极小、比如相对 $10^{-11}$ 的特征值）
  算正定、走 `LinearConstraintFactor` 的公式——包括对其求逆的消息：20 棵
  带这种噪声的随机树中 6 棵在 $F$ 上偏至 $1.6\cdot10^{-6}$、边际偏
  $4\cdot10^{-5}$（[[LP-047 Findings of the review of P5]]，发现 4；评审
  脚本、非测试）。残差空间中的表述可以避免该逆。
- **输入结构不同的盘子**、对偶数与 Zygote 走逐副本路径（"Plates"）；扩展
  Gaussian 没有块类型。
- **精确关系的平均场消息**（`MeanField()` 节点）：拒绝（"Mean-field
  nodes"）。
- **精确的混合输入**：塌缩到其矩（P27）、不逐分量展开成消息。

## 困难

与 `LinearConstraintFactor` 的第一次比较在 149 条消息中的 23 条失败、全部
带其他输入都无信息的情形。推前那时在每个方向平、用 $I - DD^\top$ 投影
$\Sigma$ 留下 $10^{-30}$ 的残余、相对容差把它当真方差：消息在应平处变
硬。扩展 Gaussian 现在经 $D$ 的补的正交基投影、该情形补为空、$\Sigma$
恰为零。

一个实例（病态 $A$）的阻尼 flooding 运行停在残差 $3.8 \cdot 10^{-10}$、
绝对收敛界的舍入底（LP-024 的开放行），所以测试要 $10^{-8}$；其边际一致到
$10^{-7}$。

P5 的第一棵树测试在一个实例失败：秩 1 的噪声 $BB^\top$ 的零特征值算出约
$10^{-16}$、`isposdef` 接受、自由能走了 `LinearConstraintFactor` 的路
径、而消息（在 `_eig_tol` 处拆分）已把该方向当精确。自由能现在按同一容差
判正定性。512 位 oracle 反方向遇到同样舍入：
$\varepsilon = 10^{-30}$ 处的 $Q + \varepsilon Q_hQ_h^\top$ 不定、因为
`Float64` 中 $Q$ 的零特征值是 $\pm 10^{-17}$；oracle 从其拆分重建噪
声。

## 自由能检查的秩容差（GH-17，2026-11-17）

自由能的满行秩测试曾在 `G` 的奇异值上用 `eps(Float64)`；现在用
`_eps_eltype(eltype(S0))`，所以 Float32 系数矩阵按 Float32 舍入判。

## 元素类型（P30）

`Q` 是类型参数、不是 Float64 拷贝；归一化因子、零熵（`false`）与共享核的
缓冲取其输入的类型、缺席输入是
`extended(TrivialBelief(), n, T)`、`T` 是 `c` 的类型。P31 也允许 Float32
副本进共享盘子核。测试：`gaussian.md` 的 "Element type"。

## 元素类型

计算跟随它所读的参数、噪声、进入消息与数据的 Julia 提升；不转换数据与参数
以强求结果类型。常数与数值超参数在使用处转换。

共享盘子核本就用类型化数组；其资格检查现在同时接受 Float32 与 Float64 的输
入与参数。P31 把共享结果与每个副本比较、并对照稠密 Gaussian 条件化检查一
个盘子。对偶输入继续走逐副本路径。这不对共享核扩展设备数组或新标量类型。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现不主张覆盖每一
种混合精度、导数或设备配置。

## 元素类型（Q4）

单条消息与共享盘子核把存储的噪声转换到活动输入与参数的类型。零噪声构造器
可以不经谱求解验证精确零。自由能用提升后的约化系统、按原始精度选秩。硬方
向分解对 BigFloat 仍需 LAPACK。布尔盘子缓冲描述完全无类型的平凡输入。默认
偏置初始化器在数据供给类型之前运行、保留 Float64 默认。

## 设备数组（Q7）

Adapt 把关系系数与任何协方差随因子保留。消息用 core 的扩展 Gaussian 代
数。自由能用宿主谱辅助器做解空间与精度秩测试、随后那些子空间上的设备代
数。

共享盘子路径对缺席通道用布尔占位。它构造扩展 Gaussian 输入前把那些占位转
换到工作协方差类型。`test/eltypes.jl` 的向量与块测试覆盖全隐 Float32 的盘
子。

目标腔可以参与标量消息选型。腔改变其工作类型时盘子回退到该标量路径、所以
不同副本可以保留不同类型。混合的全隐表项用 Float64 腔配 Float32 因子参数
练习这一点。

## Q20 设备消息路径

正噪声的特征拆分经宿主谱钩子运行、把零基、值域基与值域特征值返回到设备。
带噪硬约束自由能夹具覆盖该路径。

直接构造器验证半正定性、把对称化的噪声保留在原设备上。

CUDA 上发现（JLArrays 0.4 接受它，LP-095）：共享盘子核曾收到缺席通道的宿
主占位（`zeros(Bool, …)`）与宿主拷贝（`Matrix(b.X)`、`Matrix(b.η)`、
`Matrix(At)`）、在 BLAS 乘积中与设备数组相遇。块部分现在保留块的存储、
`_hard_shared_messages` 在核之前把每个通道的部分移到 `Q` 的设备；核的恒
等零基是 `_eye`。`_noisy_twin`（平均场能量）在设备上用
`_precision_isproper` 检查噪声。

LP-114 LT-L3 以协方差自身的尺度分解它、把维数乘 `log(2π)` 加进其对数行
列式。协方差乘 `2π` 会溢出处归一化因子保持有限。

LP-114 LT-M11b 把共享硬块系数与偏置放到输入块部分的位置。块信念先于参数
供给设备。

LP-114 LT-M14 把全平分量的混合当全平。其扩展表示把整个通道作平坦子空
间、所以没有可匹配的矩。
