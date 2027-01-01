#implementation

> `coupling_weights(g, ps)`：每因子一个权重——它在自己的两个变量之间加上的最
> 强耦合——供 `spanning_tree_schedule(g; weights = coupling_weights(g, ps))`
> 使用（I25）。线性-Gaussian 因子报告其通道上的精度
> （`coupling_precision`）；权重是其中最大的非对角块、以变量的总精度度
> 量，所以它落在 $[0, 1]$ 且不依赖变量的单位。

> 来源：Wainwright, Jaakkola & Willsky (2003)，基于树的重新参数化（`wainwright2003trp`）；Malioutov, Johnson & Willsky (2006)，walk-sums（`malioutov2006walksums`），对应归一化耦合 $|J_{uv}| / \sqrt{J_{uu} J_{vv}}$；仅作动机，未用定理。代码：`coupling.jl`；Mycelium `lib/Mycelium.jl/src/schedules.jl`（`spanning_tree_schedule`）；测试：`test/i25_coupling_weights.jl`；基准：`bench/bp_trees.jl`
>
> 文献：[[Bibliography#^wainwright2003trp|Wainwright et al. 2003]] · [[Bibliography#^malioutov2006walksums|Malioutov et al. 2006]]
>
> 理论（CT-ML wiki）：[[Composing Optimisers]]

## 1. 它算什么

线性-Gaussian 形式的因子给图的联合精度加上其通道上的矩阵
$J^f = C^\top Q^{-1} C$，$C = [C_1 \cdots C_n]$ 是堆叠系数、$Q$ 是其噪声。
`coupling_precision(f, ps)` 返回 `(dims, J)`：

| factor | $J^f$ |
|---|---|
| `GaussianFactor`（$y = Ax + b + \varepsilon$） | $[-A\ \ I]^\top Q^{-1} [-A\ \ I]$，$Q$ = `noise_covariance(f, ps)` |
| `GaussianPrior` | $\Sigma^{-1}$（单通道） |
| `LinearConstraintFactor`、`SwitchingConstraintFactor` | 连续通道上的 $A^\top Q^{-1} A$；开关只移动常数 |
| `RegimeFactor` | $\sum_k w_k A_k^\top Q_k^{-1} A_k$，$w = \operatorname{softmax}(\text{logw})$ |
| `HardConstraintFactor` | `:hard`（沿其固定的方向为无穷） |
| 其他（`NonlinearFactor`、`LikelihoodFactor`、其他包） | `nothing` |

取 $D_v = \sum_{(f, c) \to v} J^f_{cc}$ 为各线性-Gaussian 因子放到变量
$v$ 上的对角块，因子 $f$ 的权重是

$$
w_f = \max_{a \ne b,\ u(a) \ne v(b)} \bigl\lVert D_u^{-1/2} J^f_{ab} D_v^{-1/2} \bigr\rVert_2
$$

（`normalize = true`，$D^{-1/2}$ 是伪逆平方根）或
$\lVert J^f_{ab} \rVert_2$（`normalize = false`）。因为
$J^f \succeq 0$ 且 $D_u \succeq J^f_{aa}$，归一化权重至多 1。对标量约束
$x_a - x_b = \varepsilon$、$\varepsilon \sim \mathcal N(0, q)$，原始权重是
$1/q$，即 I3 中量的权重。

硬因子得权重 `hard`：归一化时为 1（最大可能），否则比最大有限权重大一。
无形式的因子得 `default`（0）。两者都不加进 $D$；硬因子的无穷精度会使其变
量上的其他权重全为零。

## 2. 为什么是这个权重

树启发式（I3，`schedules.md` "Choice of tree"）把强耦合放进树里。对
Gaussian 图，$u$ 与 $v$ 绑得多强是联合精度经各变量自身精度归一化的性质：
$|J_{uv}| / \sqrt{J_{uu} J_{vv}}$ 是 Gaussian BP 的 walk-sum 分析的边权，
且在变量重缩放下不变。原始 $\lVert J_{ab} \rVert$ 随 $u$ 与 $v$ 的单位变
化：重缩放 $x_2 \mapsto 10 x_2$ 把 $x_2$ 上的每个原始权重除以 10、不改任
何消息。归一化需要整张图（$D_v$），这就是权重按图而非按因子算的原因。

这是启发式。这些权重下的最大权树不最小化 BP 扫掠的谱半径；它只是把最强的
归一化耦合保持在树内。

## 3. 实测

`julia --project=bench bench/bp_trees.jl`（2026-11-18），I3 网格（10 × 10、
先验方差 100；设置见 `lib/Mycelium.jl/src/schedules.md` §"Choice of
tree"），行 "coupling"（归一化）与 "coupling raw"：

到残差 `1e-11` 的消息求值数（扫掠）；输出在
`~/.cache/lenticulum/i25/bp_trees.log`。"precision" 是 I3 手工的 `1/q`。

| | isotropic | horizontal | vertical | random |
|---|---:|---:|---:|---:|
| BFS | 1 017 520 (1 106) | 5 882 480 (6 394) | 2 186 840 (2 377) | 4 063 640 (4 417) |
| precision = coupling raw | 1 017 520 (1 106) | 2 139 000 (2 325) | 2 186 840 (2 377) | 2 369 920 (2 576) |
| coupling（归一化） | 1 181 280 (1 284) | 2 139 000 (2 325) | 2 186 840 (2 377) | 2 571 400 (2 795) |
| BFS + A(3) | 107 640 (117) | 792 120 (861) | 161 920 (176) | 196 880 (214) |
| precision + A(3) = coupling raw + A(3) | 107 640 (117) | 147 200 (160) | 161 920 (176) | 67 160 (73) |
| coupling + A(3) | 110 400 (120) | 147 200 (160) | 161 920 (176) | 65 320 (71) |

每次运行都收敛，对稠密求解的平均误差低于 `3e-10`。原始权重逐字复现手工
的 `1/q` 行（同一片森林；测试检查掩码）。归一化权重在各向异性均匀处选同
一棵树、其余处选不同的：各向同性网格上（全部原始权重相等，Kruskal 的平局
裁决给 BFS；归一化下边界边更重）朴素多 16%、配 Anderson 多 3%；随机网格
上朴素多 8%、配 Anderson 少 3%。所以在这些共享一个尺度的变量网格上，
**归一化不划算**；它的用武之地是变量有不同单位或尺度的图，那里原始权重按
单位排耦合（下测）。

### 归一化还是原始：混合尺度的变量

`julia --project=bench bench/bp_trees_scale.jl`（2026-11-18；日志
`~/.cache/lenticulum/i25b/bp_trees_scale.log`）把同样的网格写成混合单位，
$y_v = x_v / s_v$："blocks" 把网格右半放进 $10^{-3}$ 的单位（数字大 1000
倍），"random" 抽 $s_v = 10^{U(-3,3)}$。模型不变；约束的原始权重变成
$s_u s_v / q$。停止是相对的（`tol = 0`、`rtol = 1e-10`），所以同样不依赖单
位。每次运行都收敛、原单位下误差至多 `6e-9`。

Gaussian BP 在这样的重缩放下等变，朴素运行证实了：固定树（BFS、`1/q`）
的调度在每个尺度下取同样的扫掠数。消息求值数、朴素（括号内为
Anderson(3)）；"1/q" 是物理精度的树、即目标：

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

- 耦合有差别的地方（horizontal 与 random 噪声），归一化权重在每个尺度选
  同一棵树（`1/q` 树 379 条边中的 379 与 369，每行）。各向同性网格上许多归
  一化权重在精确算术下相等、舍入在每个尺度下不同地破平局（357、351、339 条
  共享边），所以树在那里也变，但不是因为单位。"horizontal, random" 的
  378 对 379 是同类平局。
- 原始权重跟随单位。噪声使强边突出时（horizontal 与 random 噪声），混合尺
  度下它们比归一化多要 1 到 51% 的朴素求值（horizontal/blocks 2.24 M 对
  1.76 M、horizontal/random 2.66 M 对 1.75 M），配 Anderson 是 1.15 到
  2.5 倍。带 blocks 的各向同性网格上原始恰等于 `1/q`：其三个权重类（左半
  内、跨、右半内）各自平局，Kruskal 按边索引破平局给 BFS 树、正是这里的
  `1/q` 树。
- 混合尺度下归一化对 `1/q` 目标：朴素多 0 到 15%；配 Anderson 从少 9% 到
  多 42%（random/blocks 62 560 对 44 160）。
- 单一共享尺度（"none" 各行）时原始等于 `1/q`、归一化朴素至多多 17%
  （isotropic）、配 Anderson 至多多 2%。
- Anderson 加速不等变：树固定时其计数随尺度变（horizontal 网格上的
  BFS + A(3)：616 400、879 520、882 280），因为其最小二乘混合权重依赖消息
  参数的单位。

**默认：`normalize = true`**（2026-11-18 按此测量保留）。它在这十八个设置
中最大损失是比原始朴素多 17%（isotropic、单一尺度）；原始对它的最大损失是
朴素 51%、配 Anderson 2.5 倍（混合尺度）。已知变量共享一个尺度时传
`normalize = false`。只测了 10 × 10 标量网格。

## 4. 它做不到什么

- 非线性与非 Gaussian 因子得常数（`default`）；它们的耦合依赖其线性化
  处，而推断前建的调度不知道。
- 硬约束排在每个软约束之上，无论其系数。
- 每因子一个权重：三个及以上通道的因子把它最强对的权重给它的全部边。
- 参数被转成 `Float64`：不支持对偶或设备参数（权重选调度；不对它求导）。
  未测：盘子、跨节点绑定的参数、`MeanField()` 节点（权重只从参数算，与规则
  无关）。

测试（`test/i25_coupling_weights.jl`）：权重对照独立组装的稠密联合精度，
在维数 1–3 变量的随机带环图上；重缩放一个变量下归一化权重的不变性与原始权
重的伸缩；各因子类型的 `coupling_precision` 对照其公式；硬、非线性与退化因
子；各向异性网格上原始权重给 `1/q` 森林、归一化的保留每条强边、`infer!` 到
达稠密解。

## 元素类型

计算跟随它所读的参数、噪声、进入消息与数据的 Julia 提升；不转换数据与参数
以强求结果类型。常数与数值超参数在使用处转换。

精度块与权重保留其提升后的标量类型。默认与硬权重在使用处转换、伪逆零用特
征值类型。P31 比较带与不带归一化的 Float32 与 Float64 权重。完全未识别/
仅硬的图回退到 `default` 的浮点类型，因为没有可从中选型的有限精度。排序与
求导支持不变。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现不主张覆盖每一种
混合精度、导数或设备配置。

## LP-094 part 2（2026-11-27）

**发现 5。**`coupling_precision(::RegimeFactor, ps)` 现在经
`_logweights(ps, Q)` 读权重，所以整数的 `logw` 不在 Float32 参数集中把耦
合精度加宽到 Float64。
