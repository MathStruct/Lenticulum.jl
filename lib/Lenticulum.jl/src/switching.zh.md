#implementation

> `SwitchingConstraintFactor`：右端被一个离散结果选择的线性约束，
> $0 = \sum_i A_i x_i - b_k + \varepsilon$、$P(k) = w_k$。它是离开 Gaussian
> 类的最小因子，每条消息与局部自由能都是闭式。理论在 [[Switching
> Constraint Factors]]；导致它的实验（E1–E7、分支 `experiment-qm`）总结在
> [[Composing Stochastic Factors]]。

> 来源：Riegler, Kirkelund, Manchon, Badiu & Fleury, IEEE Trans. Inf. Theory 59(1), 2013（§4b 的混合 BP/平均场方案）。代码：`switching.jl`、`constraint.jl`、`gaussian.jl`；测试：`test/switching_constraint.jl`；实验：[`examples/switching_blocks_graph.jl`](https://github.com/MathStruct/Lenticulum.jl/blob/experiment-qm/examples/switching_blocks_graph.jl)（分支 `experiment-qm`）
>
> 文献：[[Bibliography#^riegler2013merging|Riegler et al. 2013]]
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 1. 因子

$$
f(x_1, \dots, x_n, k) = w_k\, \mathcal N\Bigl(\sum_i A_i x_i - b_k;\ 0,\ Q\Bigr), \qquad k \in \{1, \dots, K\}.
$$

参数是 `(A, b, logw)`：按通道为键的 `NamedTuple` 系数 `A`、`m × K` 的右
端矩阵 `b`、非归一化对数权、$w = \operatorname{softmax}(\texttt{logw})$。
`Q` 是固定超参数、如 `LinearConstraintFactor`。结果是它自己的通道
（`switch`、默认 `:k`）、有 `K` 个状态。

`A` 与 `Q` 被各结果共享——设计笔记 §11 的"位置平移"情形。正是这保持因
子小：每个结果诱导一个**同一精度**的 Gaussian、所以结果只差一个均值。

## 2. 消息

取进入的 $\mathcal N(m_i, S_i)$、
$d_k = b_k - \sum_{i \ne t} A_i m_i$、
$R = Q + \sum_{i \ne t} A_i S_i A_i^\top$：

- **到结果**：$P(k) \propto w_k\, \mathcal N(d_k; 0, R)$、一个
  `CategoricalBelief`；
- **到连续通道 $t$**、取 $\pi_k$ 为进入的结果信念（隐或缺席时平）：

$$
\mu_{c \to t}(x_t) \;\propto\; \sum_k \pi_k w_k\, \mathcal N(A_t x_t; d_k, R),
$$

典范 Gaussian
$\mathcal N^{-1}(A_t^\top R^{-1} d_k,\ A_t^\top R^{-1} A_t)$ 的
`MixtureBelief`。被观测的结果（带索引的 `DiracBelief`）给一个
`GaussianBelief`、即 `LinearConstraintFactor` 配 $c = b_k$ 的消息。

逐结果常数进入混合权、且取决于分量是否正常：

- $A_t$ 满列秩时分是归一化 Gaussian、结果 $k$ 的权是
  $\log \pi_k w_k - \tfrac12 d_k^\top R^{-1} d_k + \tfrac12 \eta_k^\top \Lambda^{-1} \eta_k$；
- 否则分非正常、Mycelium 的混合乘积（`messages.jl` 的
  `_mixture_product`）把每个当非归一化指数
  $\exp(\eta^\top x - \tfrac12 x^\top \Lambda x)$，权是
  $\log \pi_k w_k - \tfrac12 d_k^\top R^{-1} d_k$。

测试把两种与 Gaussian 先验池化、把结果、权与分量逐结果对照朴素 Gaussian
条件化。

## 3. 局部自由能

因子信念
$b_c(x, k) \propto f(x, k)\, \mu_k(k) \prod_i \mu_i(x_i)$、对每个结果是自
由通道上的 Gaussian、且全部共享精度
$\Lambda = G^\top Q^{-1} G + \operatorname{blockdiag}(\Lambda_i)$。所以其熵
闭式：

$$
H(b_c) = H(q) + H(x \mid k), \qquad q_k \propto \mu_k(k)\, w_k \exp\Bigl(-\tfrac12 c_k^\top Q^{-1} c_k + \tfrac12 \eta_k^\top \Lambda^{-1} \eta_k\Bigr),
$$

$c_k = b_k$ 减被钳通道的贡献、$\eta_k = G^\top Q^{-1} c_k + \sum_i \eta_i$。
局部自由能 $F_c = \mathbb E_{b_c}[-\log f] - H(b_c)$ 分级为
`(fit, complexity, negentropy)`：

| part | value |
|---|---|
| `fit` | $\sum_k q_k\, \tfrac12 \bigl(\bar r_k^\top Q^{-1} \bar r_k + \operatorname{tr} Q^{-1} \operatorname{Cov} r\bigr)$ |
| `complexity` | $\tfrac12 \log\det 2\pi Q - \sum_k q_k \log w_k$ |
| `negentropy` | $-H(q) - H(x \mid k)$ |

测试三种方式检查：$K = 1$ 时对照 `LinearConstraintFactor`（全部三部
分）；对照恒等式
$F_c = \mathbb E_{b_c}[\log \pi + \log \rho] - \log Z$（隐通道上 Gaussian
消息 $\pi$、结果上类别消息 $\rho$）；以及 Mycelium 图中（结果先验、因
子、被钳数据）Bethe 自由能等于 Gaussian 混合的 $-\log p(z)$。

## 4. 极性与博弈接口

带一个通道未观测（含结果）、其余观测或隐的任何指派：
`supported_polarities` 列出全部 $n \cdot 2^{n-1}$ 个——集合
`supports_polarity` 接受的（L-SPEC-001）——任意键序。隐结果在因子自己的
权下边际化；隐连续通道在平先验下积分掉（§5）。两者都是被消息求和或积分
的图变量、不是开模型的隐空间。开模型纯、其求逆精确，如
`LinearConstraintModel`。逐点能量是 $-\log f(x, k)$、标量。因子在每个极性
下通过 `check_factor_conformance`。

## 4b. 平均场消息

`MeanField()` 节点上（Mycelium `passing.md` 的 "Mean-field nodes"）因子对
其他通道的当前边际发 $\exp \mathbb E_q[\log f]$。对每个结果 $\log f$ 在
连续通道中二次、所以只有均值进入。取
$\bar s = \sum_{i \ne t} A_i \mathbb E_q[x_i]$、$q$ 为结果的边际、到连续
通道的消息是
$\mathcal N^{-1}(A_t^\top Q^{-1}(\bar b - \bar s), A_t^\top Q^{-1} A_t)$、
$\bar b = \sum_k q_k b_k$。到结果的消息是
$P(k) \propto w_k \exp(-\tfrac12 (b_k - \bar s)^\top Q^{-1}(b_k - \bar s))$。
测试对照公式检查两者、并对照 Monte Carlo 检查 $\mathbb E_q[\log f]$ 的斜
率与曲率。`LinearConstraintFactor` 单结果时有同一规则
（`constraint.jl`）。

**平均场能量（2026-11-02）。**节点在混合自由能中的项是
$\sum_k q_k(\tfrac12\mathbb E\lVert r_k\rVert^2_{Q^{-1}} - \log w_k)$ 加归
一化因子，在连续通道与结果的独立边际下（$q$ 来自类别或点边际）、无熵
（[[L-SPEC-005 The Hybrid Free Energy]]）。它复用带乘积信念（每结果一列均
值）的 `belief_free_energy` 并丢掉 negentropy——否则它会包含 $H(q)$。在
`test/mean_field_free_energy.jl` 中对照 Monte Carlo 检查。

## 5. 它做不到什么

- **逐结果系数或噪声。**$A_k$ 或 $Q_k$ 依赖结果时各结果 Gaussian 精度不
  同：到连续通道的消息仍是混合、但分量不再共享精度、不同精度的非正常分
  量无法一致加权。实验 E1 的两条交叉线需要它（不同 $A_k$）。不在此因子；
  自 2026-11-04 起 `RegimeFactor`（`regime.md`）就是那个因子——聚类节点内
  精确、节点外单因子聚类。
- **混合输入**使用前塌缩到其矩、消息与自由能中都是、如
  `LinearConstraintFactor`（`gaussian.md` 的 "Mixture inputs"）。所以信念传
  播上的一串切换因子按假设密度滤波跑、实验 E6 量了开关重叠时这造成的偏
  置。把和节点放到 `MeanField()` 上消除到*先验*矩的塌缩：它然后读其他输入
  的当前均值（[[Composing Stochastic Factors]]，E7）。自 2026-11-03 起在
  `MixtureReduction(M)` 上的节点改为精确展开混合输入、并把出向消息约到
  `M` 个分量（§9）。
- **带混合边际的 Bethe 自由能。**Mycelium 对 Gaussian 混合变量信念没有
  熵，所以图的 Bethe 自由能只在每个混合边际的连续变量度为一或被钳时可
  用。因子自己的熵精确。
- **设计笔记 §8 的有向变体**（被 $Z_t(z_t)$ 归一、门依赖状态的切换核）是
  另一个因子、不在此。
- **平坦与非正常输入被精确处理**（这条为历史保留）。无信息连续输入（无消
  息、`TrivialBelief()`、`Latent()`）在平先验下积分掉：$R^{-1}$ 变成去掉
  那些通道的 $A$ 值域的投影（`constraint.md` §4.1、同一辅助器）。只有
  $d_k$ 中它们够不到的部分分离结果。直到 2026-11-01、除非该通道的 `A`
  满行秩、因子在这里返回 `TrivialBelief()`、且只看第一个这样的通道。自
  2026-11-02 起只在部分方向非正常的 Gaussian 输入也被拆：其正常部进
  $d_k$ 与 $R$、其零空间并入平坦方向。

## 6. 遇到的困难

- **秩亏精度舍入成正定。**一个方程配二维目标时 $A_t^\top R^{-1} A_t$ 秩
  一、却常常过了 `isposdef`。Mycelium 然后把分量当巨大方差的归一化
  Gaussian、按 $\tfrac12 \eta^\top \Lambda^{-1} \eta$ 加权——那是舍入噪
  声。测试抓住它：池化权差一个数量级。直到 2026-11-02、因子把秩亏精度的
  零空间特征值置零、再从 $-\epsilon\,\lambda_{\max}$ 起推到零下直到结果
  不再分解。那使精度在舍入层面不定、2026-11-01 的评审标出它。现在因子按
  投影后的 $A_t$ 的秩判正常性并声明它
  （`GaussianBelief(η, Λ, true)`，LenticulumCore `gaussian_belief.md` 的
  "Declared improper"）；$\Lambda = (TA_t)^\top (TA_t)$ 按算出的传递、是
  Gram 矩阵、无修复。平均场消息与 `LinearConstraintFactor` 的平输入消息
  同样声明。评审的案例——零方向上精度低于 $\epsilon\,\lambda_{\max}$ 的
  正常邻居——结果需要池化精度中高于 $1/\epsilon$ 的条件数：没有稠密
  Float64 表示能装下它、标不标都一样。测试（"rank-deficient components
  are declared improper"）用条件数约 $2 \cdot 10^9$ 的先验池化、逐结果匹
  配 Gaussian 条件化。

## 7. 参数梯度保持信念固定（LP-020，2026-11-01）

`Mycelium.factor_belief` 冻结整个信念 $b_c(x, k)$：结果后验 $q$、每结果一
个均值、共享协方差。`belief_free_energy` 在当前 $A$、$b$ 与对数权处重算
$\sum_k q_k\bigl(\tfrac12 \mathbb E\|r_k\|^2_{Q^{-1}} - \log w_k\bigr) + \tfrac12\log\det 2\pi Q$、
熵 $H(q) + H(x \mid k)$ 常数。所以对数权的梯度是 $-(q - w)$、EM 的 M 步
方向、$A$ 与 $b$ 在固定责任下取各自的。`test/lp020.jl` 中匹配收敛 Bethe
自由能的有限差分。构造：`gaussian.md` 的 "The factor belief, held
fixed"。

## 8. 2026-11-01 的评审

ChatGPT、Gemini 与 Mistral 评审了 `master`（601b08d9）上的 `switching.jl`。
每条主张对照代码检查；修复测试在 `test/switching_constraint.jl`（最后三
个 testset）。

| claim | verdict | what changed |
|---|---|---|
| 平坦输入配秩亏 `A` 丢信息（ChatGPT 1、Gemini C、Mistral 2） | 对；ChatGPT 的例子给 $P(k{=}2) = 0.000335$、非无信息。答案不依赖平先验怎么正则、与 Mistral 的旁注相反 | 平坦通道一起投影掉（§5）；也在 `LinearConstraintFactor` |
| 检查只看第一个平坦通道（Gemini C、Mistral 2） | 对 | 全部平坦通道堆叠 |
| 平坦输入在无效结果信念被检查前返回（Gemini C） | 对 | 结果信念先读 |
| 极性列表漏隐指派（ChatGPT 3） | 对、`LinearConstraintFactor` 也是 | 两者都列 $n \cdot 2^{n-1}$、六通道封顶；键按集合比较 |
| `_singular_precision` 使精度不定（ChatGPT 2） | 对、舍入层面；但受它害的情形需要高于 $1/\epsilon$ 的条件数、超出任何稠密 Float64 精度 | 2026-11-02：被 `GaussianBelief` 上的声明非正常标志替代（§6） |
| `_singular_precision` 仍可能留正定（Mistral 5） | 原则上对 | 移位增长直到不正定；2026-11-02 随标志消失 |
| 平均场消息缺修复（三个都有） | 否：它是一个 Gaussian、没有权依赖正常性 | 注释说明 |
| 隐通道与 `ispure`（ChatGPT 4） | 文档缺口：它们是图变量、不是模型的隐空间 | 文档串说明 |
| `entropy` 在 `negentropy` 下存 $+H$（Gemini B） | 否：`LenticulumCore.entropy` 的文档化约定、每个 Gaussian 因子共享 | 无 |
| 因子没有测试（Mistral 1） | 否：`test/switching_constraint.jl` 在 `runtests.jl` 里 | 无 |
| 全零结果信念在 `switch_statistics` 给 NaN（Mistral 4、Gemini 2.2） | 对 | 它抛出、如消息那样；自由能检查 `q` 有限 |
| 非整数结果抛 `InexactError`（Mistral） | 对 | 带有效范围的 `ArgumentError` |
- | $2\pi Q$ 的第二次 Cholesky、和内的迹项、两个 SVD、`C \ D` 解两次（Gemini） | 对 | 一次分解、迹移出、一个秩、一次求解；两个自由能共享 `_switch_free_energy` |
| `all` 遮蔽 `Base.all`；`Ηs` 是希腊大写 eta（Mistral） | 对 | 改名（`etas`） |
| `factor_belief` 重算 `switch_statistics` 已有的（Gemini 3） | 对、只是代价 | 未改 |
| `K` 与 `m` 是相邻的位置 `Int`（Mistral 7） | 公平的 API 点 | 未改：会破坏调用方 |
| 逐点能量是带归一化因子的标量、与同族不同（Mistral 6） | 对、§4 已说 | 无 |
| 矩匹配使"精确"有条件（ChatGPT 5） | §5 已说 | 无 |

## 9. 混合输入展开（2026-11-03）

`Mycelium.mixture_message(f, target, ...)` 是输入为 Gaussian 混合时的精确
消息、给 `MixtureReduction(M)` 节点（Extending Mycelium §4、
[[L-SPEC-008 Expectation Propagation and Mixture Reduction]]）。每个混合
输入 $\sum_j v_{ij} \mathcal N(m_{ij}, S_{ij})$ 是隐索引；分量组合 $c$ 给
$R_c = Q + \sum_{i \ne t} A_i S_{i c_i} A_i^\top$、
$d_{kc} = b_k - \sum_{i \ne t} A_i m_{i c_i}$、并携带证据
$\prod_i v_{i c_i}\, \mathcal N(d_{kc}; 0, R_c)$。与 `factor_message` 的分
量不同、它们在 $R_c$ 上不同、所以权保留 $-\tfrac12 \log\det R_c$、正常分
量归一化后还加
$\tfrac12 \eta^\top \Lambda_c^{-1} \eta - \tfrac12 \log\det \Lambda_c + \tfrac d2 \log 2\pi$。
非正常分量保持非归一化指数、如 `factor_message`。

非混合输入的平坦方向如那里一样被积分掉（`_residual_metric`）、权于是需要
发散归一化因子的有限部分。对平坦系数 $G$ 上的先验
$\mathcal N(0, \tau \Sigma_0)$、
$\log\det(R + \tau G \Sigma_0 G^\top) = \log\det R + \rho \log \tau + 2\sum_{i \le \rho} \log s_i + \log\det(V_\rho^\top \Sigma_0 V_\rho) + o(1)$、
$s_i$ 与 $V_\rho$ 是 $L^{-1} G$（$R = LL^\top$）的非零奇异值与右奇异向量。
$V_\rho$ 的张成是 $G$ 的行空间、与 $L$ 无关、所以最后一项对每个组合相
同、`_residual_metric_logdet` 返回
$\log\det R_c + 2 \sum_i \log s_i$。混合分量自身必须正常；其中的平坦方向
会使 $G$ 在组合间变化。

`LinearConstraintFactor` 是 $K = 1$、$b_1 = c$ 的情形（`constraint.jl` 调同
一核）。测试（`test/mixture_rules.jl`）：消息的对数密度差对照分量与结果的
逐点求和到 $10^{-12}$、到连续通道与到结果、两个因子都测；混合旁带平坦输
入、对照方差 $10^8$ 到 $10^{-6}$ 的先验；无混合输入时等于
`factor_message`。切换线性链上约化预算于是在假设密度滤波与精确后验之间插
值（`passing.md`）。

## 10. 切换因子的盘子（2026-11-03）

绑定切换因子盘子的两个批方法（L-ADR-0010、`blocks.md`）：

- 块上的 `factor_messages`、**到结果**，当连续输入是点、平凡、或共享一个
  精度的正常 Gaussian 时：一个度量 $T$、然后
  $\log P_i(k) = \log w_k - \tfrac12 \lVert T(b_k - s_i)\rVert^2$ 逐列归
  一、作为 `CategoricalBlock`。平方范数取差、不展开成
  $\lVert Tb_k\rVert^2 - 2\,(Tb_k)^\top Ts_i + \lVert Ts_i\rVert^2$——那对
  远离原点的数据会抵消。到连续通道的消息是混合、逐副本走。
- 经 `FrozenSwitchingBeliefs` 的 `factor_beliefs`、`belief_free_energies`
  与 `local_free_energies`：连续消息为点块或共享精度 Gaussian 块、结果的
  为类别或平凡块时、信念精度、协方差与 $H(x \mid k)$ 一次算好；逐副本算
  每个结果的均值与后验 $q_i$、如 `switch_statistics` 逐个算的那样。
  `belief_free_energies` 对 Zygote 无改动地写。

`test/plates.jl`（"Plates of switching factors on message blocks"）逐边对
照同样的消息检查两者：观测点上的混合（40 个副本）、期望传播节点上的隐混
合（结果与 $z$ 隐、$x = z + \delta$ 观测）：消息到顺序调度的在 $10^{-10}$
内、自由能相对 $10^{-12}$、每个分级项到 $10^{-12}$、梯度 ForwardDiff 与
Zygote 到 $10^{-10}$、参考差分 $10^{-6}$。计时
（`bench/mixture_plates.jl`、`blocks.md`）：$N = 1000$ 处 E 步在块上
0.10 ms 对逐边 9.7 ms、手写 0.044 ms、$F$ 1.1 ms 对 5.1 ms、$\nabla F$
2.9 ms 对 29 ms。

第一版用 `foldl(...; init)` 折点通道；Zygote 对它的拉回在空列表上失败
（连续通道全隐的盘子）、所以改为空检查后的 `reduce`。

## 11. 2026-11-03 的评审（Gemini、`agy`）

Gemini 4 Argon 只从 diff 评审了 703850a5（§4 规则与 §9–§10）。每条主张对
照代码检查：

- **成立、已修。**批信念持有 `Float64` 字段、所以块上的标量自由能不能用
  ForwardDiff 对 `ps` 求导
  （`MethodError: no method matching Float64(::Dual)`）、而逐边的同样消息可
  以。`FrozenSwitchingBeliefs` 与 Lenticulum 的 `FrozenGaussianBeliefs` 现
  在是参数化的。第二个随 L-ADR-0010 来：因子分析盘在已提交的 `gaussian.jl`
  上以同样方式失败。`free_energy_gradient` 不受影响（它在 AD 外建信
  念）。`test/plates.jl` 现在比较两个盘的块上与逐边的自由能 ForwardDiff
  梯度。
- **成立、已修。**`_expanded_message` 在因子够不到目标且每个结果不可能时返
  回 `TrivialBelief()` 而非拒绝、如 `factor_message`。随之发现：全
  `-Inf` 的 `_logsumexp` 是 `NaN`、所以零权结果在到结果的消息中给
  `NaN`；现在是 `-Inf`（已测）。
- **成立、已修**（Mycelium）：`_indefinite` 对 ForwardDiff 对偶调
  `eigvals`；符号测试现在对值跑。`ep_project` 复用其正定性测试的
  Cholesky 因子做精度。
- **非缺陷。**所宣称的平坦方向归一化因子对组合的依赖（系数 $G$ 只来自非混
  合输入、每个组合相同、且 $\operatorname{rank} L^{-1}G = \operatorname{rank}
  G$）；"批自由能漏进入消息项"（它是逐副本的 `local_free_energy`、逐项
  相同、测试比较到 $10^{-12}$）；`_improper_overlap` 中的重定中心移位（
  只有另一侧是单分量时才用参考点、移位是一个常数）；非正常第一操作数配
  正常第二操作数仍抛出（已文档化；`_mixture_product` 把正常的放前）；结
  果块丢结果标签（逐副本消息也丢）。

Mistral（`vibe`）在提交前评审同一代码、找到结果块方法中缺失的 `switch`
检查、在 703850a5 修复；其余各点非缺陷（`passing.md`）。

## 12. 混合消息作为一个块（2026-11-03）

`_switch_mixture_block`、由连续目标的块方法 `factor_messages` 调用：其他连
续输入如结果方法那样（点、平凡、或一个精度的正常 Gaussian）、结果的输入
平凡、缺席或 `CategoricalBlock`、且 $K > 1$ 时、全部副本的消息是一个
`MixtureBlock`：一个度量 $T$、一个精度 $(TA_t)^\top(TA_t)$、
$\eta_{ki} = (TA_t)^\top T(b_k - s_i)$、及 `_switch_message` 的权
（$\log \pi_{ki} + \log w_k - \tfrac12\lVert T(b_k - s_i)\rVert^2$、正常分
量加 $\tfrac12 \eta^\top \Lambda^{-1} \eta$）。某副本中不可能的结果把组送
回逐副本路径、因为 `_switch_message` 丢它、各副本会在 $K$ 上不同；因子够
不到的目标给 `TrivialBlock`。在 `test/plates.jl`（"Mixture blocks"）中
对照顺序调度测试；计时在 `blocks.md`。

显式的 `nothing` 块输入表示缺席通道。结果与连续混合核接受它、回退把它原
样传给副本计算。

## 13. 聚类形式（2026-11-03）

`Mycelium.cluster_form` 与 `cluster_switch` 为
`SwitchingConstraintFactor`（残差 $\sum_i A_i x_i - b_k$、噪声 $Q$、归一化
对数权、switch 通道）、`LinearConstraintFactor`（$K = 1$、$b_1 = c$）与
无可学噪声的 `GaussianPrior`（$x - \mu$、噪声 $\Sigma$）定义在此、所以
这些因子可以放进聚类节点（`lib/Mycelium.jl/src/cluster.md`、[[L-SPEC-009
Cluster Nodes]]）。一个聚类中的三个开关发出 E7 手工建的 8 结果块因子的消
息（`test/cluster.jl`）。

## 13b. 输出通道（2026-11-04）

`output = :y` 固定数据通道的系数、如 `LinearConstraintFactor`
（`constraint.md` 的 "Output channels"；LP-022）：没有它、学每个系数偏爱
$A = 0$。`partial_sums` 保留和因子的输出、拒绝把输出通道移进部分和（未测
试）。

## 14. 作为编辑的部分和（2026-11-03）

`partial_sums(g, ps, sum, switches, groups; noise)` 在建好的图上做 E7 的块
接线：对每组喂给线性因子 `sum` 的两个或更多开关、把它们的通道移到带残差
$\sum_{l \in b} A_l u_l - s_b$、噪声 $\nu I$ 的新 `LinearConstraintFactor`、
`sum` 以系数 $I$ 读 $s_b$。它返回编辑后的图、参数（系数 $A_l$ 拷贝、
`sum` 的表项重写）与传给 `Mycelium.cluster` 的组、所以按重叠分组
（`switch_overlaps`、`overlap_groups`）现在是三次调用。编辑经
`GraphBuilder(g)` 与 `replace_factor!`（[[L-SPEC-010 Structure Edits]]）。

模型被部分和的噪声改变：`test/cluster.jl` 的五开关模型上精确自由能（全部
在一个聚类中）移动一个线性于 $\nu$ 的量（$\nu = 10^{-6}$ 与 $10^{-8}$ 之
间比率 100、$10^{-8}$ 处低于 $10^{-5}$）。`bench/cluster_overlap.jl` 中
编辑给出与它替代的手工接线相同的后验（一点上差 0.0、scratch 脚本检查、不
在仓库）。

限制：参数绑定到其他节点的 `sum` 被拒绝（其系数会为所有它们改变）、拷贝
的系数之后是独立参数、所以经编辑图学习和的系数是逐块学的；固定系数、如
E7、是预期情形。

## 15. 类别标签（2026-11-04，LP-023）

进入类别消息的结果概率按位置读、所以非按序的 `1:K` 标签被拒绝
（`Mycelium._check_positional`、聚类节点与 `TableFactor` 也用）。之前、
标签 `[2, 1]` 被读作状态 `[1, 2]`。测试：
`test/switching_constraint.jl`。

## 16. Gaussian 因子的聚类形式（2026-11-05）

`cluster_form` 现在覆盖 `GaussianFactor`（残差 $y - Ax - b$、$y$ 系数为恒
等）与带学得噪声的 `GaussianPrior`、经 `noise_covariance`；噪声先验是唯一
结果的对数权。M 步在 `m_steps.md` §3。

## 穿过腔自由能的 Zygote（P23，2026-11-16）

`switch_statistics` 曾用 `push!` 收集自由通道、用原地的 `_blockdiag` 建联
合精度、混合消息经 `inv(::Cholesky)` 塌缩，所以 Zygote 不能对 `ps` 取
`local_free_energy`、挡住 Zygote 穿过带隐输入（EP 位）的盘的自由能。自
由通道曾来自不可微分的 `_free_channels`（哪些通道是点是结构）；自 P2 起
它们来自建元组而非 push 的 `_reduced_relation`、共享修复就是
`constraint.md` 的（"Zygote through the cavity free energy"）。测试：
`test/zygote_cavity.jl`（随机因子、正常/点/混合消息、switch 上类别或无消
息；Zygote 对 ForwardDiff 到 $10^{-8}$）与 `test/plates.jl` 的隐切换盘
（块上与逐边、到 $10^{-10}$；原为 `@test_broken`）。

## 自由能中的硬输入（P2，2026-11-17）

来自 `HardConstraintFactor` 的消息可以沿某些方向精确固定一个通道（带硬方
向的扩展 Gaussian）。`switch_statistics` 曾只替换点、把其余送进拒绝硬方向
的 `_canon`（"no canonical form"）。它现在建在
`_reduced_relation`（`constraint.md`）上、如 `LinearConstraintFactor` 的
`residual_statistics`：点移进常数、硬输入变成 $x = x_0 + U s$、$U$ 沿其其
余方向正交、所以 $c_k = b_k - \sum_j A_j x_{0,j}$、剩下的坐标是 $s$。结
果后验、逐结果残差均值与共享协方差如前；$H(x \mid k)$ 在 $s$ 中取、相对
信念支撑上的 Lebesgue 测度、`hard_constraint.md`（"Free energy"）的约定。
$h$ 个硬方向时该项是沿它们方差 $\varepsilon$ 的项的极限、加
$\tfrac h2 \log 2\pi e\varepsilon$；$K = 1$ 时它是
`LinearConstraintFactor` 的。§7 的冻结信念经 `_affine_gaussian_belief`
取硬输入（`gaussian.md` 的 "Free energy with hard inputs"）。测试：
`test/hard_inputs.jl`。

硬关系到达的变量上未观测的结果：因子到该变量的消息是混合、直到 P27
（2026-11-17，Mycelium `gaussian.md` 的 "Mixtures meeting extended
Gaussians"）Mycelium 的乘积没有混合乘扩展 Gaussian 的规则。推断在
`BeliefPropagation()` 与 `ExpectationPropagationRule()` 下运行、在
`test/mixture_extended.jl` 中对照结果的枚举检查。离开变量的消息塌缩混
合（假设密度滤波）、所以切换因子非叶的图上边际是近似的。带该隐结果与硬输
入的因子自由能未对照 oracle 检查；Bethe 总和在 `BeliefPropagation()` 下拒
绝混合边际（无 `variable_entropy`）。盘方法 `factor_beliefs` 对扩展块返回
`nothing`、所以盘子走逐副本路径。

## 元素类型

计算跟随它所读的参数、噪声、进入消息与数据的 Julia 提升；不转换数据与参数
以强求结果类型。常数与数值超参数在使用处转换。

固定输出系数、冻结盘点、混合展开存储与盘工作空间保留其标量类型。Gaussian
归一化因子用 `LenticulumCore._log2π`；缺席结果消息用精确的中性零、被观测
结果用噪声类型做其对数指示。聚类形式与重叠/部分和工具保留矩阵元素类型。
Mycelium 聚类推断曾用 Float64 提升其联合（`cluster.jl` 的 `_numtype` 与
`_joint_numtype`）、Gaussian 混合乘积曾加宽其权重（`gaussian.jl` 的
`_overlap`）；P32 移除两者（Mycelium `cluster.md`、`gaussian.md`）、所以
regime 图端到端 Float32。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现不主张覆盖每一
种混合精度、导数或设备配置。

## 元素类型（Q4）

单条与盘路径用连续与类别数值输入及参数树转换固定噪声。Bool 元素的空数据
与无开关数组是精确的结构零权。连续平坦方向仍用 LAPACK 残差度量、BigFloat
限制记录在 `test/eltypes.jl`。

## 设备数组（Q7）

Adapt 移动存储的噪声与系数、通道与结果索引留在宿主。仿射计算用输入后端
跑、漫射残差度量用共享谱辅助器。结果支撑与分量权在宿主侧结构循环中经约简
读取。

## LP-094 part 2（2026-11-27，Q19 评审的元素类型）

**发现 5。**`_logweights(ps)` 曾算 `float.(ps.logw)`、所以整数的 `logw`
把每次调用加宽到 Float64。现在是 `_logweights(ps, inputs...)`：
`_compute_eltype(Float64, ps, inputs...)` 中的归一化对数权、每个调用点传
已携带调用工作类型的东西（消息、信念、或协方差 `Q`；`cluster_form` 传
`_covariance_at(f.Q, ps)`）。Float32 调用中的整数 `logw` 现在给 Float32。
测试：`test/lp094.jl`，发现 5。

## Q20 设备消息路径

展开的混合消息把分量信息与协方差留在设备上、每次向量一次传输取得宿主枚举
用的权。冻结切换盘信念把其堆叠均值、协方差、点值与后验概率留在设备上。其
逐副本分级能量在宿主上组装。

直接构造器保留设备噪声存储、经存储钩子验证正定性。

CUDA 上发现（LP-095）：到结果的盘消息与混合块曾从缺席通道的
`_block_parts` 取宿主占位、混合块还取宿主 `zeros(Bool, K, n)` 结果块；
`_parts_on_device` 与 `_on_device` 先把它们移到 `Q` 的设备。宿主上两者是
恒等。

LP-114 LT-M13 把单结果的开关表示为零列的方向矩阵。重叠对角是一、对其他开
关重叠为零。

LP-114 LT-M11d 与 LT-M11i 在给类别副本打分前对齐共享系数、偏置与块部
分。平方范数沿差的残差轴约简、所以 Zygote 无需对结果行赋值即可对得分求
导。

LP-114 LT-L7 每残差一次合并存储与固定的输出系数。
