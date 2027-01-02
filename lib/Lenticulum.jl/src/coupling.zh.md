#implementation

> `coupling_weights(g, ps)`：每个因子一个权重，表示它在两个变量之间引入的最强耦合，供 `spanning_tree_schedule(g; weights = coupling_weights(g, ps))`
> 使用（I25）。线性 Gaussian 因子报告其通道上的精度（`coupling_precision`）；权重是其中最大的非对角块，并按变量的总精度度量，因此位于 $[0, 1]$，且不依赖变量的单位。

> 来源：Wainwright, Jaakkola & Willsky (2003)，基于树的重新参数化（`wainwright2003trp`）；Malioutov, Johnson & Willsky (2006)，walk-sums（`malioutov2006walksums`），对应归一化耦合 $|J_{uv}| / \sqrt{J_{uu} J_{vv}}$；只用于说明动机，没有使用其中的定理。代码：`coupling.jl`；Mycelium `lib/Mycelium.jl/src/schedules.jl`（`spanning_tree_schedule`）；测试：`test/i25_coupling_weights.jl`；基准：`bench/bp_trees.jl`
>
> 文献：[[Bibliography#^wainwright2003trp|Wainwright et al. 2003]] · [[Bibliography#^malioutov2006walksums|Malioutov et al. 2006]]
>
> 理论（CT-ML wiki）：[[Composing Optimisers]]

## 1. 它计算什么

线性 Gaussian 形式的因子向图的联合精度添加其通道上的矩阵
$J^f = C^\top Q^{-1} C$，$C = [C_1 \cdots C_n]$ 是堆叠系数，$Q$ 是其噪声。
`coupling_precision(f, ps)` 返回 `(dims, J)`：

| factor | $J^f$ |
|---|---|
| `GaussianFactor`（$y = Ax + b + \varepsilon$） | $[-A\ \ I]^\top Q^{-1} [-A\ \ I]$，$Q$ = `noise_covariance(f, ps)` |
| `GaussianPrior` | $\Sigma^{-1}$（单通道） |
| `LinearConstraintFactor`、`SwitchingConstraintFactor` | 连续通道上的 $A^\top Q^{-1} A$；开关只移动常数 |
| `RegimeFactor` | $\sum_k w_k A_k^\top Q_k^{-1} A_k$，$w = \operatorname{softmax}(\text{logw})$ |
| `HardConstraintFactor` | `:hard`（沿其固定的方向为无穷） |
| 其他（`NonlinearFactor`、`LikelihoodFactor`、其他包） | `nothing` |

设 $D_v = \sum_{(f, c) \to v} J^f_{cc}$ 为每个线性 Gaussian 因子加在变量
$v$ 上的对角块之和，因子 $f$ 的权重为

$$
w_f = \max_{a \ne b,\ u(a) \ne v(b)} \bigl\lVert D_u^{-1/2} J^f_{ab} D_v^{-1/2} \bigr\rVert_2
$$

（`normalize = true`，$D^{-1/2}$ 是伪逆平方根）或
$\lVert J^f_{ab} \rVert_2$（`normalize = false`）。由于
$J^f \succeq 0$ 且 $D_u \succeq J^f_{aa}$，归一化权重至多为 1。对于标量约束
$x_a - x_b = \varepsilon$ 和 $\varepsilon \sim \mathcal N(0, q)$，原始权重为
$1/q$，即 I3 中测量的权重。

硬因子得到权重 `hard`：归一化时为 1（最大值），否则比最大有限权重多一。没有形式的因子得到 `default`（0）。二者都不计入 $D$；硬因子的无穷精度会使其变量上的其他权重全为零。

## 2. 为什么是这个权重

树启发式（I3，`schedules.md` "Choice of tree"）把强耦合放在树内。对于
Gaussian 图，$u$ 和 $v$ 的耦合强度取决于联合精度按各变量自身精度归一化后的结果：
$|J_{uv}| / \sqrt{J_{uu} J_{vv}}$ 是 Gaussian BP 的 walk-sum 分析中的边权，并在变量重缩放后保持不变。原始 $\lVert J_{ab} \rVert$ 会随 $u$ 和 $v$ 的单位变化：重缩放 $x_2 \mapsto 10 x_2$ 会把 $x_2$ 上的每个原始权重除以 10，却不改变任何消息。归一化需要整张图（$D_v$），所以权重按图计算，而不是按因子计算。

这只是启发式。按这些权重得到的最大权树不会最小化 BP 扫描的谱半径，只是把最强的归一化耦合留在树内。

## 3. 实测

`julia --project=bench bench/bp_trees.jl`（2026-11-18），I3 网格（10 × 10、先验方差 100；设置见 `lib/Mycelium.jl/src/schedules.md` §"Choice of
tree"），行 "coupling"（归一化）与 "coupling raw"：

达到残差 `1e-11` 所需的消息求值次数（扫描）；输出位于
`~/.cache/lenticulum/i25/bp_trees.log`。"precision" 是 I3 手工制作的 `1/q`。

| | isotropic | horizontal | vertical | random |
|---|---:|---:|---:|---:|
| BFS | 1 017 520 (1 106) | 5 882 480 (6 394) | 2 186 840 (2 377) | 4 063 640 (4 417) |
| precision = coupling raw | 1 017 520 (1 106) | 2 139 000 (2 325) | 2 186 840 (2 377) | 2 369 920 (2 576) |
| coupling（归一化） | 1 181 280 (1 284) | 2 139 000 (2 325) | 2 186 840 (2 377) | 2 571 400 (2 795) |
| BFS + A(3) | 107 640 (117) | 792 120 (861) | 161 920 (176) | 196 880 (214) |
| precision + A(3) = coupling raw + A(3) | 107 640 (117) | 147 200 (160) | 161 920 (176) | 67 160 (73) |
| coupling + A(3) | 110 400 (120) | 147 200 (160) | 161 920 (176) | 65 320 (71) |

每次运行都收敛，与稠密求解比较的平均误差低于 `3e-10`。原始权重完整复现手工的 `1/q` 行（同一片森林；测试会检查掩码）。归一化权重在各向异性均匀时选择同一棵树，在其他情况下选择不同的树：在各向同性网格上（所有原始权重相等，因此 Kruskal 的平局处理得到 BFS；归一化后边界边的权重更大），朴素求值多 16%，使用 Anderson 时多 3%；在随机网格上，朴素求值多 8%，使用 Anderson 时少 3%。因此，在这些变量共享同一尺度的网格上，
**归一化不划算**；它适用于变量具有不同单位或尺度的图，在那里原始权重会按单位对耦合排序（下一节测量）。

### 归一化还是原始：混合尺度的变量

`julia --project=bench bench/bp_trees_scale.jl`（2026-11-18；日志
`~/.cache/lenticulum/i25b/bp_trees_scale.log`）以混合单位表示同样的网格，
$y_v = x_v / s_v$："blocks" 将网格右半部分的单位设为 $10^{-3}$（数值变为原来的 1000
倍），"random" 则抽取 $s_v = 10^{U(-3,3)}$。模型不变，约束的原始权重变为
$s_u s_v / q$。停止判据是相对的（`tol = 0` 和 `rtol = 1e-10`），因此也不依赖单位。每次运行都收敛，按原单位计的误差至多 `6e-9`。

Gaussian BP 在这种重缩放下具有等变性，朴素运行证实了这一点：使用固定树（BFS、`1/q`）的调度在每个尺度下所需的扫描次数相同。消息求值次数为朴素运行的结果（括号内为
Anderson(3)）；"1/q" 是物理精度对应的树，即目标：

| noise, scale | 1/q | coupling (normalised) | coupling raw |
|---|---:|---:|---:|
| isotropic, none | 959 560 (103 040) | 1 120 560 (101 200) | 959 560 (103 040) |
| isotropic, blocks | 959 560 (101 200) | 1 104 920 (115 920) | 959 560 (101 200) |
| isotropic, random | 959 560 (92 000) | 990 840 (83 720) | 1 043 280 (92 920) |
| horizontal, none | 1 758 120 (122 360) | 1 758 120 (122 360) | 1 758 120 (122 360) |
| horizontal, blocks | 1 758 120 (47 840) | 1 758 120 (47 840) | 2 241 120 (115 920) |
| horizontal, random | 1 758 120 (54 280) | 1 753 520 (57 960) | 2 655 120 (143 520) |
| random, none | 1 901 640 (61 640) | 2 068 160 (59 800) | 1 901 640 (61 640) |
| random, blocks | 1 901 640 (44 160) | 2 068 160 (62 560) | 2 088 400 (71 760) |
| random, random | 1 901 640 (48 760) | 2 068 160 (54 280) | 2 530 000 (92 000) |

- 在耦合程度不同的地方（horizontal 和 random 噪声），归一化权重在每个尺度下选择同一棵树（在每一行中，分别与 `1/q` 树的 379 条边中的 379 条和 369 条相同）。在各向同性网格上，许多归一化权重在精确算术中相等，而舍入在每个尺度下以不同方式打破平局（共享边为 357、351、339 条），所以那里的树确实会变化，但不是因为单位。"horizontal, random" 中的
  378 与 379 属于同类平局。
- 原始权重跟随单位。噪声使强边突出时（horizontal 和 random 噪声），在混合尺度下，它们所需的朴素求值次数比归一化多 1 到 51%（horizontal/blocks：原始 2.24 M，归一化
  1.76 M；horizontal/random：原始 2.66 M，归一化 1.75 M），使用 Anderson 时，求值次数是归一化的 1.15 到
  2.5 倍。在带 blocks 的各向同性网格上，原始权重恰好等于 `1/q`：其三个权重类（左半内部、跨左右两半、右半内部）内部各自并列，Kruskal 按边索引打破平局后得到 BFS 树，即这里的
  `1/q` 树。
- 在混合尺度下，归一化相对于 `1/q` 目标：朴素求值多 0 到 15%；使用 Anderson 时，从少 9% 到多 42%（random/blocks 为 62 560，而目标为 44 160）。
- 在单一共享尺度（"none" 各行）时，原始权重等于 `1/q`，归一化的朴素求值至多多 17%
  （isotropic），使用 Anderson 时至多多 2%。
- Anderson 加速不具有等变性：树固定时，其计数仍随尺度变化（horizontal 网格上的
  BFS + A(3)：616 400、879 520、882 280），因为其最小二乘混合权重依赖消息参数的单位。

**默认：`normalize = true`**（2026-11-18 按此测量保留）。它在这十八个设置中的最大损失是朴素求值比原始权重多 17%（isotropic，单一尺度）；原始权重相对它的最大损失是朴素求值多 51%，以及使用 Anderson 时求值次数变为它的 2.5 倍（混合尺度）。已知变量共享一个尺度时传
`normalize = false`。仅测量了 10 × 10 标量网格。

## 4. 它不支持什么

- 非线性和非 Gaussian 因子得到常数（`default`）；它们的耦合取决于线性化位置，而推断前构建的调度无法知道这一位置。
- 无论系数如何，硬约束都排在所有软约束之上。
- 每个因子只有一个权重：具有三个或更多通道的因子会把最强一对通道的权重赋给它的所有边。
- 参数会转换为 `Float64`：不支持对偶或设备参数（权重用于选择调度，不对其求导）。未测试：盘子、跨节点绑定的参数、`MeanField()` 节点（权重只根据参数计算，与规则无关）。

测试（`test/i25_coupling_weights.jl`）：在维数为 1–3 的变量的随机带环图上，将权重与独立组装的稠密联合精度比较；检验重缩放一个变量时归一化权重的不变性和原始权重的伸缩；将各因子类型的 `coupling_precision` 与其公式比较；覆盖硬、非线性和退化因子；在各向异性网格上，检验原始权重给出 `1/q` 森林、归一化权重保留每条强边，以及 `infer!` 达到稠密解。

## 元素类型

计算遵循所读取的参数、噪声、输入消息和数据之间的 Julia 类型提升；不会转换数据或参数来强行指定结果类型。常数和数值超参数在使用时转换。

精度块和权重保留其提升后的标量类型。默认权重和硬权重在使用时转换，伪逆中的零值采用特征值类型。P31 比较 Float32 和 Float64 权重在归一化和不归一化两种情况下的结果。完全无法识别或
只含硬因子的图会回退到 `default` 的浮点类型，因为没有可用于选择类型的有限精度。其他排序和求导支持保持不变。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现并不声称覆盖所有混合精度、导数或设备配置。

## LP-094 第 2 部分（2026-11-27）

**发现 5。**`coupling_precision(::RegimeFactor, ps)` 现在通过
`_logweights(ps, Q)` 和 regime 协方差读取权重，因此整数 `logw` 不会在 Float32 参数集中把耦合精度加宽到 Float64。
