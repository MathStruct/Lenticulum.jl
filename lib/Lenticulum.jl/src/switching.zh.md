#implementation

> `SwitchingConstraintFactor`：右端被一个离散结果选择的线性约束，
> $0 = \sum_i A_i x_i - b_k + \varepsilon$、$P(k) = w_k$。它是会超出 Gaussian
> 类的最小因子，每条消息与局部自由能均为闭式表达。理论在 [[Switching Constraint Factors]]；导致它的实验（E1–E7、分支 `experiment-qm`）总结在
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

参数是 `(A, b, logw)`：按通道为键的 `NamedTuple` 系数 `A`、`m × K` 的右端矩阵 `b`、非归一化对数权、$w = \operatorname{softmax}(\texttt{logw})$。
`Q` 是固定超参数，如 `LinearConstraintFactor`。结果是它自己的通道（`switch`、默认 `:k`）、有 `K` 个状态。

`A` 与 `Q` 由各结果共享——设计笔记 §11 的“位置平移”情形。这正是因子保持紧凑的原因：每个结果都诱导一个**精度相同**的 Gaussian，因此结果只差一个均值。

## 2. 消息

取进入的 $\mathcal N(m_i, S_i)$、
$d_k = b_k - \sum_{i \ne t} A_i m_i$、
$R = Q + \sum_{i \ne t} A_i S_i A_i^\top$：

- **到结果**：$P(k) \propto w_k\, \mathcal N(d_k; 0, R)$、一个
  `CategoricalBelief`；
- **到连续通道 $t$**，其中 $\pi_k$ 是进入的结果信念（隐或缺席时为平坦）：

$$
\mu_{c \to t}(x_t) \;\propto\; \sum_k \pi_k w_k\, \mathcal N(A_t x_t; d_k, R),
$$

典范 Gaussian
$\mathcal N^{-1}(A_t^\top R^{-1} d_k,\ A_t^\top R^{-1} A_t)$ 的
`MixtureBelief`。被观测的结果（带索引的 `DiracBelief`）得到一个
`GaussianBelief`，即 `LinearConstraintFactor` 在 $c = b_k$ 时的消息。

逐结果常数进入混合权，其方式取决于分量是否正常：

- $A_t$ 满列秩时分量是归一化 Gaussian，结果 $k$ 的权为
  $\log \pi_k w_k - \tfrac12 d_k^\top R^{-1} d_k + \tfrac12 \eta_k^\top \Lambda^{-1} \eta_k$；
- 否则分量为非正常，Mycelium 的混合乘积（`messages.jl` 的
  `_mixture_product`）将每个分量视为非归一化指数
  $\exp(\eta^\top x - \tfrac12 x^\top \Lambda x)$，权为
  $\log \pi_k w_k - \tfrac12 d_k^\top R^{-1} d_k$。

测试将两类分量与 Gaussian 先验池化，并逐结果对照直接的 Gaussian
条件化，比较结果、权重与分量。

## 3. 局部自由能

因子信念
$b_c(x, k) \propto f(x, k)\, \mu_k(k) \prod_i \mu_i(x_i)$ 在每个结果下都是自由通道上的 Gaussian，且全部共享精度
$\Lambda = G^\top Q^{-1} G + \operatorname{blockdiag}(\Lambda_i)$，因此其熵有闭式：

$$
H(b_c) = H(q) + H(x \mid k), \qquad q_k \propto \mu_k(k)\, w_k \exp\Bigl(-\tfrac12 c_k^\top Q^{-1} c_k + \tfrac12 \eta_k^\top \Lambda^{-1} \eta_k\Bigr),
$$

$c_k = b_k$ 减去被钳通道的贡献，且 $\eta_k = G^\top Q^{-1} c_k + \sum_i \eta_i$。局部自由能 $F_c = \mathbb E_{b_c}[-\log f] - H(b_c)$ 分级为
`(fit, complexity, negentropy)`：

| 部分 | 值 |
|---|---|
| `fit` | $\sum_k q_k\, \tfrac12 \bigl(\bar r_k^\top Q^{-1} \bar r_k + \operatorname{tr} Q^{-1} \operatorname{Cov} r\bigr)$ |
| `complexity` | $\tfrac12 \log\det 2\pi Q - \sum_k q_k \log w_k$ |
| `negentropy` | $-H(q) - H(x \mid k)$ |

测试从三种方式检查：$K = 1$ 时对照 `LinearConstraintFactor`（全部三部分）；对照恒等式
$F_c = \mathbb E_{b_c}[\log \pi + \log \rho] - \log Z$（隐通道上为 Gaussian
消息 $\pi$，结果上为类别消息 $\rho$）；以及 Mycelium 图中（结果先验、因子、被钳数据）Bethe 自由能等于 Gaussian 混合的 $-\log p(z)$。

## 4. 极性与博弈接口

对于任何一个通道未观测（包括结果）、其余通道观测或隐的指派：
`supported_polarities` 按任意键序列出
`supports_polarity` 接受的全部 $n \cdot 2^{n-1}$ 个指派（L-SPEC-001）。隐结果在因子自己的权下边际化；隐连续通道在平先验下积分掉（§5）。两者都是被消息求和或积分的图变量，而不是开模型的隐空间。开模型是纯的，其求逆也精确，如
`LinearConstraintModel`。逐点能量是 $-\log f(x, k)$，为标量。因子在每个极性下通过 `check_factor_conformance`。

## 4b. 平均场消息

`MeanField()` 节点上（Mycelium `passing.md` 的“平均场节点”）因子向其他通道的当前边际发送 $\exp \mathbb E_q[\log f]$。对每个结果，$\log f$ 在连续通道中是二次的，因此只有均值进入。取
$\bar s = \sum_{i \ne t} A_i \mathbb E_q[x_i]$，$q$ 为结果的边际，到连续通道的消息是
$\mathcal N^{-1}(A_t^\top Q^{-1}(\bar b - \bar s), A_t^\top Q^{-1} A_t)$，其中
$\bar b = \sum_k q_k b_k$。到结果的消息是
$P(k) \propto w_k \exp(-\tfrac12 (b_k - \bar s)^\top Q^{-1}(b_k - \bar s))$。测试对照公式检查两者，并对照 Monte Carlo 检查 $\mathbb E_q[\log f]$ 的斜率与曲率。`LinearConstraintFactor` 单结果时有同一规则（`constraint.jl`）。

**平均场能量（2026-11-02）。**节点在混合自由能中的项是
$\sum_k q_k(\tfrac12\mathbb E\lVert r_k\rVert^2_{Q^{-1}} - \log w_k)$ 加归一化因子，在连续通道与结果的独立边际下（$q$ 来自类别或点边际），且无熵（[[L-SPEC-005 The Hybrid Free Energy]]）。它复用带乘积信念（每结果一列均值）的 `belief_free_energy` 并丢掉 negentropy——否则它会包含 $H(q)$。在
`test/mean_field_free_energy.jl` 中对照 Monte Carlo 检查。

## 5. 它做不到什么

- **逐结果系数或噪声。**当 $A_k$ 或 $Q_k$ 依赖结果时，各结果 Gaussian 的精度不同：到连续通道的消息仍是混合，但分量不再共享精度，不同精度的非正常分量无法一致加权。实验 E1 的两条交叉线需要此能力（不同的 $A_k$）。本因子不支持；自 2026-11-04 起，`RegimeFactor`（`regime.md`）就是支持此能力的因子——在聚类节点内精确，在节点外则形成单因子聚类。
- **混合输入**使用前都会塌缩到其矩，消息和自由能中均如此，如
  `LinearConstraintFactor`（`gaussian.md` 的“混合输入”）。因此，信念传播上的一串切换因子按假设密度滤波运行，实验 E6 测量了开关重叠时由此造成的偏置。把和节点放到 `MeanField()` 上可消除向*先验*矩的塌缩：随后它读取其他输入的当前均值（[[Composing Stochastic Factors]]，E7）。自 2026-11-03 起，
  `MixtureReduction(M)` 上的节点改为精确展开混合输入，并把出向消息约化为
  `M` 个分量（§9）。
- **带混合边际的 Bethe 自由能。**Mycelium 没有 Gaussian 混合变量信念的熵，因此图的 Bethe 自由能仅在每个边际为混合的连续变量度为一或被钳时可用。因子自身的熵是精确的。
- **设计笔记 §8 的有向变体**（被 $Z_t(z_t)$ 归一，且门依赖状态的切换核）是另一个因子，但不在此。
- **平坦与非正常输入被精确处理**（此条为保留历史而留存）。无信息连续输入（无消息、`TrivialBelief()`、`Latent()`）在平先验下积分掉：$R^{-1}$ 变成去除这些通道的 $A$ 值域的投影（`constraint.md` §4.1，同一辅助器）。随后只有
  $d_k$ 中它们无法涉及的部分用于区分结果。直到 2026-11-01，若该通道的 `A`
  不是满行秩，因子在这里返回 `TrivialBelief()`，而且只检查第一个这样的通道。自
  2026-11-02 起，仅在部分方向上非正常的 Gaussian 输入也会被拆分：其正常部分进入
  $d_k$ 和 $R$，其零空间并入平坦方向。

## 6. 遇到的困难

- **秩亏精度舍入成正定。**在一个方程和二维目标的情况下，$A_t^\top R^{-1} A_t$ 的秩为一，却常常能通过 `isposdef` 检查。Mycelium 然后把分量当作具有巨大方差的归一化
  Gaussian，并按 $\tfrac12 \eta^\top \Lambda^{-1} \eta$ 加权——那是舍入噪声。测试发现了这个问题：池化权重相差一个数量级。直到 2026-11-02，因子还会把秩亏精度的零空间特征值置零，再从 $-\epsilon\,\lambda_{\max}$ 起将它们推到零以下，直到结果不再分解。这使精度在舍入层面变为不定，并被 2026-11-01 的评审指出。现在因子按投影后的 $A_t$ 的秩判定正常性并声明这一性质（`GaussianBelief(η, Λ, true)`，LenticulumCore `gaussian_belief.md` 的
  “声明为非正常”）；$\Lambda = (TA_t)^\top (TA_t)$ 按计算得到的形式传入，它是
  Gram 矩阵，不作修复。平均场消息与 `LinearConstraintFactor` 的平输入消息同样声明。评审的案例——零方向上精度低于 $\epsilon\,\lambda_{\max}$ 的正常邻居——实际上需要池化精度中高于 $1/\epsilon$ 的条件数：没有稠密
  Float64 表示能容纳它，无论是否添加标记都一样。测试（"rank-deficient components
  are declared improper"）使用条件数约为 $2 \cdot 10^9$ 的先验进行池化，并逐结果与 Gaussian 条件化匹配。

## 7. 参数梯度保持信念固定（LP-020，2026-11-01）

`Mycelium.factor_belief` 冻结整个信念 $b_c(x, k)$：结果后验 $q$、每结果一个均值、共享协方差。`belief_free_energy` 在当前 $A$、$b$ 与对数权处重算
$\sum_k q_k\bigl(\tfrac12 \mathbb E\|r_k\|^2_{Q^{-1}} - \log w_k\bigr) + \tfrac12\log\det 2\pi Q$，并保持熵 $H(q) + H(x \mid k)$ 为常数。因此对数权的梯度是 $-(q - w)$，即 EM 的 M 步方向；$A$ 和 $b$ 则在固定责任下取得各自的梯度。`test/lp020.jl` 中与收敛 Bethe
自由能的有限差分匹配。构造方式见：`gaussian.md` 的“因子信念保持
固定”。

## 8. 2026-11-01 的评审

ChatGPT、Gemini 与 Mistral 评审了 `master`（601b08d9）上的 `switching.jl`。每条主张都对照代码检查；修复由 `test/switching_constraint.jl` 中的测试验证（最后三个测试集）。

| 主张 | 判定 | 改动 |
|---|---|---|
| 平坦输入配秩亏 `A` 会丢失信息（ChatGPT 1、Gemini C、Mistral 2） | 对；ChatGPT 的例子给出 $P(k{=}2) = 0.000335$，并非无信息。答案不依赖平先验如何正则，与 Mistral 的旁注相反 | 平坦通道一起被投影掉（§5）；`LinearConstraintFactor` 中也有此修复 |
| 检查只看第一个平坦通道（Gemini C、Mistral 2） | 对 | 所有平坦通道均堆叠 |
| 平坦输入在无效结果信念被检查前返回（Gemini C） | 对 | 先读取结果信念 |
| 极性列表漏隐指派（ChatGPT 3） | 对，`LinearConstraintFactor` 也如此 | 两者都列 $n \cdot 2^{n-1}$，六通道封顶；键按集合比较 |
| `_singular_precision` 使精度不定（ChatGPT 2） | 对，舍入层面属实；不过受它影响的情形所需条件数高于 $1/\epsilon$，超出任何稠密 Float64 的精度 | 2026-11-02：改为 `GaussianBelief` 上的声明非正常标志（§6） |
| `_singular_precision` 仍可能留正定（Mistral 5） | 原则上对 | 移位不断增大，直到矩阵不再正定；2026-11-02 起随标志消失 |
| 平均场消息缺修复（三个都有） | 否：它是一个 Gaussian，没有权重依赖正常性 | 注释说明 |
| 隐通道与 `ispure`（ChatGPT 4） | 文档缺口：它们是图变量，而不是模型的隐空间 | 文档串说明 |
| `entropy` 在 `negentropy` 下存 $+H$（Gemini B） | 否：这是 `LenticulumCore.entropy` 的文档化约定，为每个 Gaussian 因子共享 | 无 |
| 因子没有测试（Mistral 1） | 否：`test/switching_constraint.jl` 位于 `runtests.jl` 中 | 无 |
| 全零结果信念在 `switch_statistics` 给 NaN（Mistral 4、Gemini 2.2） | 对 | 它会抛出，与消息相同；自由能检查 `q` 是否有限 |
| 非整数结果抛 `InexactError`（Mistral） | 对 | 抛出带有效范围的 `ArgumentError` |
| $2\pi Q$ 的第二次 Cholesky、和内的迹项、两个 SVD、`C \ D` 解两次（Gemini） | 对 | 改为一次分解、迹移出、一次秩计算和一次求解；两个自由能共享 `_switch_free_energy` |
| `all` 遮蔽 `Base.all`；`Ηs` 是希腊大写 eta（Mistral） | 对 | 改名（`etas`） |
| `factor_belief` 重算 `switch_statistics` 已有的（Gemini 3） | 对，只是代价问题 | 未改 |
| `K` 与 `m` 是相邻的位置 `Int`（Mistral 7） | 合理的 API 改进点 | 未改：会破坏调用方代码 |
| 逐点能量是带归一化因子的标量，与同族不同（Mistral 6） | 对，§4 已说明 | 无 |
| 矩匹配使“精确”具有条件（ChatGPT 5） | §5 已说明 | 无 |

## 9. 混合输入展开（2026-11-03）

`Mycelium.mixture_message(f, target, ...)` 是输入为 Gaussian 混合时的精确消息，用于 `MixtureReduction(M)` 节点（Mycelium 扩展 §4、
[[L-SPEC-008 Expectation Propagation and Mixture Reduction]]）。每个混合输入 $\sum_j v_{ij} \mathcal N(m_{ij}, S_{ij})$ 都引入一个隐索引；分量组合 $c$ 给出
$R_c = Q + \sum_{i \ne t} A_i S_{i c_i} A_i^\top$ 和
$d_{kc} = b_k - \sum_{i \ne t} A_i m_{i c_i}$，并携带证据
$\prod_i v_{i c_i}\, \mathcal N(d_{kc}; 0, R_c)$。与 `factor_message` 的分量不同，这些分量在 $R_c$ 上也不同，因此权保留 $-\tfrac12 \log\det R_c$；正常分量归一化后还加
$\tfrac12 \eta^\top \Lambda_c^{-1} \eta - \tfrac12 \log\det \Lambda_c + \tfrac d2 \log 2\pi$。非正常分量保持非归一化指数，如 `factor_message`。

非混合输入的平坦方向如那里一样被积分掉（`_residual_metric`），因此权需要发散归一化因子的有限部分。对于沿平坦系数 $G$ 方向的先验
$\mathcal N(0, \tau \Sigma_0)$，
$\log\det(R + \tau G \Sigma_0 G^\top) = \log\det R + \rho \log \tau + 2\sum_{i \le \rho} \log s_i + \log\det(V_\rho^\top \Sigma_0 V_\rho) + o(1)$，其中
$s_i$ 和 $V_\rho$ 是 $L^{-1} G$（$R = LL^\top$）的非零奇异值与右奇异向量。
$V_\rho$ 的张成是 $G$ 的行空间，与 $L$ 无关，因此最后一项对每个组合都相同，`_residual_metric_logdet` 返回
$\log\det R_c + 2 \sum_i \log s_i$。混合分量自身必须正常；若其中存在平坦方向，$G$ 就会随组合变化。

`LinearConstraintFactor` 对应 $K = 1$、$b_1 = c$ 的情形（`constraint.jl` 调用同一核）。测试（`test/mixture_rules.jl`）将消息的对数密度差与分量和结果的逐点求和对照，误差到 $10^{-12}$，连续通道和结果两个方向、两个因子都测；混合旁带平坦输入时，对照方差从 $10^8$ 到 $10^{-6}$ 的先验；无混合输入时等于
`factor_message`。因此，切换线性链上的约化预算在假设密度滤波与精确后验之间插值（`passing.md`）。

## 10. 切换因子的盘子（2026-11-03）

为绑定切换因子的盘子提供的两个批方法（L-ADR-0010、`blocks.md`）：

- 块上的 `factor_messages`、**到结果**，当连续输入是点、平凡，或共享一个精度的正常 Gaussian 时：先取一个度量 $T$，然后
  将 $\log P_i(k) = \log w_k - \tfrac12 \lVert T(b_k - s_i)\rVert^2$ 按列归一化，并作为 `CategoricalBlock`。平方范数直接取差的范数，不展开为
  $\lVert Tb_k\rVert^2 - 2\,(Tb_k)^\top Ts_i + \lVert Ts_i\rVert^2$——那对远离原点的数据会抵消。到连续通道的消息是混合，逐副本计算。
- 经 `FrozenSwitchingBeliefs` 的 `factor_beliefs`、`belief_free_energies`
  与 `local_free_energies`：连续消息为点块或共享精度 Gaussian 块，且结果消息为类别或平凡块时，信念精度、协方差和 $H(x \mid k)$ 一次算好；逐副本计算每个结果的均值与后验 $q_i$，如 `switch_statistics` 逐个计算的那样。
  `belief_free_energies` 的实现不使用变异，以支持 Zygote。

`test/plates.jl`（"Plates of switching factors on message blocks"）逐边对照相同消息检查两者：观测点上的混合（40 个副本），以及期望传播节点上的隐混合（结果与 $z$ 隐，$x = z + \delta$ 观测）：消息与顺序调度的结果在 $10^{-10}$
内一致，自由能相对误差到 $10^{-12}$，每个分级项到 $10^{-12}$，梯度使用 ForwardDiff 和
Zygote 时到 $10^{-10}$，参考差分到 $10^{-6}$。计时（`bench/mixture_plates.jl`、`blocks.md`）：$N = 1000$ 处 E 步在块上
为 0.10 ms，逐边为 9.7 ms，手写为 0.044 ms；$F$ 为 1.1 ms，逐边为 5.1 ms；$\nabla F$
为 2.9 ms，逐边为 29 ms。

第一版用 `foldl(...; init)` 折叠点通道；Zygote 对它的拉回在空列表上失败（连续通道全隐的盘子），因此改用带空检查的 `reduce`。

## 11. 2026-11-03 的评审（Gemini、`agy`）

Gemini 4 Argon 仅根据 diff 评审了 703850a5（§4 规则与 §9–§10）。每条主张都对照代码检查：

- **成立、已修。**批信念持有 `Float64` 字段，因此块上的标量自由能不能用
  ForwardDiff 对 `ps` 求导（`MethodError: no method matching Float64(::Dual)`），而逐边的同样消息可以。`FrozenSwitchingBeliefs` 与 Lenticulum 的 `FrozenGaussianBeliefs` 现在都是参数化类型。第二个问题随 L-ADR-0010 一起出现：因子分析盘在已提交的 `gaussian.jl`
  上以同样方式失败。`free_energy_gradient` 不受影响（它在 AD 外构建信念）。`test/plates.jl` 现在比较两个盘上块方式与逐边方式的自由能 ForwardDiff
  梯度。
- **成立、已修。**`_expanded_message` 在因子够不到目标且每个结果不可能时返回 `TrivialBelief()` 而非拒绝，与 `factor_message` 相同。随之发现：全
  `-Inf` 的 `_logsumexp` 是 `NaN`，因此零权结果在到结果的消息中得到
  `NaN`；现在是 `-Inf`（已测）。
- **成立、已修**（Mycelium）：`_indefinite` 对 ForwardDiff 对偶调用
  `eigvals`；符号测试现在对值运行。`ep_project` 复用其正定性测试的
  Cholesky 因子来计算精度。
- **非缺陷。**所宣称的平坦方向归一化因子对组合的依赖（系数 $G$ 只来自非混合输入，在每个组合中都相同，且 $\operatorname{rank} L^{-1}G = \operatorname{rank} G$）；“批自由能漏进入消息项”（它是逐副本的 `local_free_energy`，逐项相同，测试比较到 $10^{-12}$）；`_improper_overlap` 中的重定中心移位（只有另一侧是单分量时才使用参考点，因此移位是一个常数）；非正常的第一操作数与正常的第二操作数搭配时仍抛出异常（已文档化；`_mixture_product` 把正常的放前）；结果块丢失结果标签（逐副本消息也丢）。

Mistral（`vibe`）在提交前评审同一代码，发现结果块方法中缺失的 `switch`
检查，并在 703850a5 中修复；其余各点非缺陷（`passing.md`）。

## 12. 混合消息作为一个块（2026-11-03）

`_switch_mixture_block` 由连续目标的块方法 `factor_messages` 调用：其他连续输入与结果方法相同（点、平凡，或具有相同精度的正常 Gaussian），结果输入为平凡、缺席或 `CategoricalBlock`，且 $K > 1$ 时，全部副本的消息合成一个
`MixtureBlock`：一个度量 $T$、一个精度 $(TA_t)^\top(TA_t)$、
$\eta_{ki} = (TA_t)^\top T(b_k - s_i)$，以及 `_switch_message` 的权（$\log \pi_{ki} + \log w_k - \tfrac12\lVert T(b_k - s_i)\rVert^2$，正常分量再加 $\tfrac12 \eta^\top \Lambda^{-1} \eta$）。某副本中不可能的结果会把组送回逐副本路径，因为 `_switch_message` 会丢弃它，各副本会在 $K$ 上不同；因子够不到的目标得到 `TrivialBlock`。在 `test/plates.jl`（"Mixture blocks"）中对照顺序调度测试；计时见 `blocks.md`。

显式的 `nothing` 块输入表示缺席通道。结果与连续混合核接受它，回退路径则将它原样传给副本计算。

## 13. 聚类形式（2026-11-03）

`Mycelium.cluster_form` 与 `cluster_switch` 为
`SwitchingConstraintFactor`（残差 $\sum_i A_i x_i - b_k$、噪声 $Q$、归一化对数权、switch 通道）、`LinearConstraintFactor`（$K = 1$、$b_1 = c$）与无可学噪声的 `GaussianPrior`（$x - \mu$、噪声 $\Sigma$）定义在此，因此这些因子可以放进聚类节点（`lib/Mycelium.jl/src/cluster.md`、[[L-SPEC-009 Cluster Nodes]]）。一个聚类中的三个开关发出 E7 手工构建的 8 结果块因子的消息（`test/cluster.jl`）。

## 13b. 输出通道（2026-11-04）

`output = :y` 固定数据通道的系数，与 `LinearConstraintFactor`
（`constraint.md` 的“输出通道”；LP-022）相同：没有它，学习每个系数时都会偏向
$A = 0$。`partial_sums` 保留和因子的输出，并拒绝把输出通道移进部分和（未测试）。

## 14. 作为编辑的部分和（2026-11-03）

`partial_sums(g, ps, sum, switches, groups; noise)` 在建好的图上完成 E7 的块接线：对每组喂给线性因子 `sum` 的两个或更多开关，将它们的通道移到带残差
$\sum_{l \in b} A_l u_l - s_b$、噪声 $\nu I$ 的新 `LinearConstraintFactor`，并让
`sum` 以系数 $I$ 读取 $s_b$。它返回编辑后的图、参数（系数 $A_l$ 拷贝、
`sum` 的表项重写）以及传给 `Mycelium.cluster` 的组，因此按重叠分组（`switch_overlaps`、`overlap_groups`）现在需要三次调用。编辑经
`GraphBuilder(g)` 与 `replace_factor!`（[[L-SPEC-010 Structure Edits]]）。

模型被部分和的噪声改变：`test/cluster.jl` 的五开关模型上，精确自由能（全部在一个聚类中）产生一个随 $\nu$ 线性变化的改变量（$\nu = 10^{-6}$ 与 $10^{-8}$ 之间比率 100，在 $10^{-8}$ 处低于 $10^{-5}$）。`bench/cluster_overlap.jl` 中，编辑给出与它替代的手工接线相同的后验（在一点上差 0.0，由临时脚本检查，不在仓库）。

限制：参数绑定到其他节点的 `sum` 被拒绝（其系数会为所有这些节点改变），而拷贝的系数之后成为独立参数，因此经编辑图学习和的系数是逐块学习的；固定系数，如
E7 中的情形，是预期情况。

## 15. 类别标签（2026-11-04，LP-023）

进入类别消息的结果概率按位置读取，因此非按序的 `1:K` 标签会被拒绝（`Mycelium._check_positional`，聚类节点与 `TableFactor` 也使用）。此前，标签 `[2, 1]` 被读作状态 `[1, 2]`。测试：
`test/switching_constraint.jl`。

## 16. Gaussian 因子的聚类形式（2026-11-05）

`cluster_form` 现在覆盖 `GaussianFactor`（残差 $y - Ax - b$，$y$ 系数为恒等）与带学得噪声的 `GaussianPrior`，并通过 `noise_covariance`；噪声先验是唯一结果的对数权。M 步在 `m_steps.md` §3。

## 穿过腔自由能的 Zygote（P23，2026-11-16）

`switch_statistics` 曾使用 `push!` 收集自由通道，使用原地的 `_blockdiag` 构建联合精度，并经 `inv(::Cholesky)` 塌缩混合消息，因此 Zygote 不能对 `ps` 取
`local_free_energy`，也就挡住了 Zygote 穿过带隐输入（EP 位）的盘的自由能。自由通道曾来自不可微分的 `_free_channels`（哪些通道是点属于结构）；自 P2 起，它们来自构建元组而非 push 的 `_reduced_relation`，共享修复见
`constraint.md`（“穿过腔自由能的 Zygote”）。测试：
`test/zygote_cavity.jl`（随机因子、正常/点/混合消息、switch 上类别或无消息；Zygote 对 ForwardDiff 到 $10^{-8}$）与 `test/plates.jl` 的隐切换盘（块上与逐边、到 $10^{-10}$；原为 `@test_broken`）。

## 自由能中的硬输入（P2，2026-11-17）

来自 `HardConstraintFactor` 的消息可以沿某些方向精确固定一个通道（带硬方向的扩展 Gaussian）。`switch_statistics` 曾只替换点，把其余送进拒绝硬方向的 `_canon`（"no canonical form"）。它现在建在
`_reduced_relation`（`constraint.md`）上，与 `LinearConstraintFactor` 的
`residual_statistics` 相同：点移入常数，硬输入变成 $x = x_0 + U s$，$U$ 沿其其余方向正交，因此 $c_k = b_k - \sum_j A_j x_{0,j}$，剩下的坐标是 $s$。结果后验、逐结果残差均值与共享协方差如前；$H(x \mid k)$ 在 $s$ 中取值，相对信念支撑上的 Lebesgue 测度，采用 `hard_constraint.md`（“自由能”）的约定。
$h$ 个硬方向时，该项是沿它们方差 $\varepsilon$ 的项的极限，再加
$\tfrac h2 \log 2\pi e\varepsilon$；$K = 1$ 时它是
`LinearConstraintFactor` 的。§7 的冻结信念经 `_affine_gaussian_belief`
处理硬输入（`gaussian.md` 的“含硬输入的自由能”）。测试：
`test/hard_inputs.jl`。

硬关系到达的变量上未观测的结果：因子到该变量的消息是混合，而直到 P27
（2026-11-17，Mycelium `gaussian.md` 的“混合与扩展
Gaussian 相遇”）Mycelium 的乘积都没有混合乘扩展 Gaussian 的规则。推断在
`BeliefPropagation()` 与 `ExpectationPropagationRule()` 下运行，并在
`test/mixture_extended.jl` 中对照结果的枚举检查。离开变量的消息塌缩混合（假设密度滤波），因此切换因子非叶的图上边际是近似的。带该隐结果与硬输入的因子自由能未对照 oracle 检查；Bethe 总和在 `BeliefPropagation()` 下拒绝混合边际（无 `variable_entropy`）。盘方法 `factor_beliefs` 对扩展块返回
`nothing`，因此盘子走逐副本路径。

## 元素类型

计算遵循其所读取的参数、噪声、进入消息与数据的 Julia 类型提升；不会转换数据和参数来强行指定结果类型。常数与数值超参数在使用处转换。

固定输出系数、冻结盘点、混合展开存储与盘工作空间保留其标量类型。Gaussian
归一化因子使用 `LenticulumCore._log2π`；缺席结果消息使用精确的中性零，而被观测结果使用噪声类型做其对数指示。聚类形式与重叠/部分和工具保留矩阵元素类型。
Mycelium 聚类推断曾用 Float64 提升其联合（`cluster.jl` 的 `_numtype` 与
`_joint_numtype`），而 Gaussian 混合乘积曾加宽其权重（`gaussian.jl` 的
`_overlap`）；P32 移除两者（Mycelium `cluster.md`、`gaussian.md`），因此
regime 图端到端为 Float32。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现并不声称覆盖每一种混合精度、导数或设备配置。

## 元素类型（Q4）

单条与盘路径使用连续和类别数值输入及参数树来转换固定噪声。Bool 元素的空数据与无开关数组是精确的结构零权。连续平坦方向仍使用 LAPACK 残差度量，BigFloat
限制则记录在 `test/eltypes.jl`。

## 设备数组（Q7）

Adapt 移动存储的噪声与系数，而通道与结果索引留在宿主。仿射计算使用输入后端运行，漫射残差度量使用共享谱辅助器。结果支撑与分量权在宿主侧结构循环中经约简读取。

## LP-094 part 2（2026-11-27，Q19 评审的元素类型）

**发现 5。**`_logweights(ps)` 曾计算 `float.(ps.logw)`，因此整数的 `logw`
会使每次调用加宽到 Float64。现在改为 `_logweights(ps, inputs...)`：
在 `_compute_eltype(Float64, ps, inputs...)` 中计算归一化对数权，每个调用点都传入已携带调用工作类型的值（消息、信念或协方差 `Q`；`cluster_form` 传
`_covariance_at(f.Q, ps)`）。Float32 调用中的整数 `logw` 现在得到 Float32。测试：`test/lp094.jl`，发现 5。

## Q20 设备消息路径

展开的混合消息把分量信息与协方差留在设备上，并通过每次向量一次传输取得供宿主枚举使用的权重。冻结切换盘信念把其堆叠均值、协方差、点值与后验概率留在设备上。其逐副本分级能量在宿主上组装。

直接构造器保留设备噪声存储，并经存储钩子验证正定性。

CUDA 上发现（LP-095）：到结果的盘消息与混合块曾从缺席通道的
`_block_parts` 获取宿主占位，混合块还从宿主获取 `zeros(Bool, K, n)` 结果块；
`_parts_on_device` 与 `_on_device` 先把它们移到 `Q` 的设备。宿主上两者都是恒等映射。

LP-114 LT-M13 把单结果的开关表示为零列的方向矩阵。重叠对角为一，而与其他开关的重叠为零。

LP-114 LT-M11d 与 LT-M11i 在给类别副本打分前对齐共享系数、偏置与块部分。平方范数沿差的残差轴约简，因此 Zygote 无需对结果行赋值即可对得分求导。

LP-114 LT-L7 每个残差只合并一次存储的与固定的输出系数。
