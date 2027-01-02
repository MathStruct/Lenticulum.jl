#implementation

> `LinearConstraintFactor`：任意数量通道上的一个方程
> $0 = \sum_i A_i x_i - c + \varepsilon$，其中没有任何通道被区分。它对应带噪声项的
> ModelingToolkit `0 ~ ...`，也是本项目第一个**完全没有偏好方向**的因子。

> 来源：代码：`constraint.jl`、`beliefs.jl`、`gaussian.jl`
>
> 理论（CT-ML wiki）：[Hypergraph Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Hypergraph-Category) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 图自由能的边方向

`LinearConstraintFactor` 声明 `Mycelium.uses_cavity == true`：其局部自由能使用残差统计与由进入消息形成的信念的熵。图自由能求值以
`ArgumentError` 拒绝附着的 `Emitting()` 边；若该通道还须发送消息，应使用
`Bidirectional()`。允许边上缺失消息时，保留其现有的局部行为。见
[[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. 这个因子为何存在

原始表格（[[The Table Revisited]]）承诺*"对称性处理：对称，且不区分输入/输出"*。`GaussianFactor` 没有兑现。它同时具有 `in_channel` 和 `out_channel`，写作
$y = Ax + b$，而且无论怎样构造，都只允许恰好两个极性。它是*双向的*，这是比*非因果*更弱的性质：它可以反向运行，但仍知道哪边是正向。

这个因子兑现了这一承诺。共有 $n$ 个通道，方程对所有通道求和；给定其余通道时，每个通道都可以是要求解的对象：共有 $n$ 个极性，每通道一个，因子本身不偏好其中任何一个。数目就是关键：**"非因果"意味着方向数等于通道数**，而不是由因子的构造器固定为二。（自 2026-11-01 起，`supported_polarities` 列出
$n \cdot 2^{n-1}$ 个：每个其他通道也都可以是隐变量，且列表必须匹配
`supports_polarity`，见 L-SPEC-001。）

其来源见 [[ModelingToolkit as an Acausal Relation]]；非正常
`GaussianBelief` 为什么能让它成立，见
[[Acausal Composition is a Hypergraph Category]]。

## 2. 它包含 `GaussianFactor`

$y = Ax + b + \varepsilon$ 即 $0 = (-A)x + Iy - b + \varepsilon$，所以

| `GaussianFactor` | `LinearConstraintFactor` |
|---|---|
| `ps.A` | `ps.A.x = -A` |
| — | `ps.A.y = I` |
| `ps.b` | `ps.c = b` |

两者在**双向消息、逐点残差以及分级自由能的全部三个分量**上一致。该相等性在测试套件中断言，而不是在此论证；它是信任 n 元代码的主要理由，因为后者可归约为已经对照闭式解检查过的代码。

覆盖所有方向的一个公式是

$$
d = c - \sum_{i \ne t} A_i m_i,
\qquad
R = Q + \sum_{i \ne t} A_i S_i A_i^\top,
\qquad
\mu_{c\to t} = \mathcal{N}^{-1}\bigl(A_t^\top R^{-1} d,\ A_t^\top R^{-1} A_t\bigr)
$$

目标通道*只*作为"哪个 $A_i$ 叫 $A_t$"进入。没有正向情形也没有反向情形；
`gaussian.jl` 的两个分支是把两个通道命名为 `in` 与 `out` 的人为产物。

> [!note] 该消息通常非正常，但这不是缺陷
> $A_t^\top R^{-1} A_t$ 的秩至多是方程数 $m$。方程少于 $x_t$ 未知数的因子——连接器方程的常态——产生奇异精度。只有 `beliefs.jl` 的典范形式能写下它；矩形式根本无法表示。见 §5。

## 3. `energy` 签名有因果偏置

`LenticulumCore.energy(factor, x, a, y, ps, st)` 按 AutoBayes 的
$X \times \llbracket c \rrbracket \times Y$ 的划分接收参数。非因果因子没有这样的划分，因此这里的主 API 是

```julia
residual(f, vals::NamedTuple, ps)     # 全部通道、不划分
```

`energy` 合并传给它的任意 `NamedTuple`；如果给定位置数组，则抛出特定错误。这是一个有真实原因的小瑕疵：

> 核心接口自己的 `energy` 签名预设了因果因子。它是按照定义 20 编写的，其中 $X$ 与
> $Y$ 作为开模型的一部分给定；而非因果因子只有选定极性后才得到 $X$/$Y$
> 划分——这一步比调用 `energy` 晚。

诚实的修复是在接口上增加 `energy(factor, vals::NamedTuple, ps, st)` 方法，并将四参数形式作为因果场景下的便利形式。这需要改动 `LenticulumCore`，但此处不做，因为接口还被
`Mycelium` 和 `VariationalDiffusion.jl` 使用，为一个因子修改它并不划算。这里只记录，不修复。

## 4. 实现困难

### 4.1 隐通道在平先验下被积分掉（2026-11-01 修复）

在 2026-11-01 之前，只要任一非目标通道不携带信息，`_message` 就返回
`TrivialBelief()`。当时的理由是：若 $x_j$ 使用平先验，残差的方向
$\operatorname{range}(A_j)$ 就不受约束，因此方程什么也没有说明。

**那太粗糙了。**严谨的做法是正确取 $S_j \to \infty$ 的极限。对于平通道，取先验
$\mathcal N(0, \tau \Sigma_0)$，并用 $G$ 堆叠它们的 $A$；此时
$(R + \tau G \Sigma_0 G^\top)^{-1}$ 趋于移除 $\operatorname{range}(G)$ 的
$R^{-1}$-正交投影，而且对每个 $\Sigma_0 \succ 0$ 都得到同一极限：

$$
\mu_{c\to t} \;=\; \mathcal{N}^{-1}\bigl(A_t^\top \Pi\, d,\ A_t^\top \Pi\, A_t\bigr),\qquad
\Pi = R^{-1} - R^{-1}G (G^\top R^{-1} G)^{+} G^\top R^{-1}
$$

除非 $G$ 满行秩，否则结果不是零。例如，取两个方程和一个只出现在其中一个方程中的自由变量，另一个方程仍会保留。随 $\tau$ 发散的归一化因子不依赖 $x_t$，因此该极限能够对消息作出有意义的陈述。

代码通过一个分解计算 $\Pi$：`_residual_metric` 返回
$T = U_\perp^\top L^{-1}$，其中 $R = LL^\top$，而 $U_\perp$ 是
$\operatorname{range}(L^{-1}G)$ 的补空间的一组标准正交基，因此
$T^\top T = \Pi$。当 $G$ 满行秩时，$T$ 没有行，消息仍为 `TrivialBelief()`。
`_projected_rank` 判断 $A_t$ 是否仍有剩余成分：投影中的舍入会留下
$\epsilon \lVert L^{-1}A_t \rVert$ 阶的奇异值，这些值按零处理。没有平通道时代码不变。平均场消息按照同一规则读取其他通道的均值。多个平通道一起投影掉，因此它们的顺序无关紧要。

测试（`test/switching_constraint.jl`，"flat inputs are integrated
out"）把平坦消息与方差为 $10^7$ 的正常输入所对应的消息进行比较，误差在 $10^{-5}$ 以内。同一辅助函数也用于切换因子（`switching.md` §5）。

这里实现了知识库中一直推迟的"边缘化隐通道"操作（[[Open Models and Latent Channels]] §"marginalisation is the expensive one"），并特化为线性
Gaussian 情形；此时该操作是伪逆，而不是积分。

**部分非正常输入（2026-11-02）。**具有奇异 $\Lambda_i$ 的 Gaussian 输入
$\mathcal N^{-1}(\eta_i, \Lambda_i)$ 只在某些方向上对应同一个极限。
`_split_moments`（`gaussian.jl`）按 $\Lambda_i$ 的特征分解拆分：在其值域上，正常部分的均值为 $\Lambda_i^{+}\eta_i$，协方差为 $\Lambda_i^{+}$，仍按之前方式进入 $d$ 和 $R$；沿其零空间 $N_i$ 则是平坦部分，其系数 $A_i N_i$ 并入
$G$。低于 $16 n \epsilon\, \lambda_{\max}$ 的特征值按零处理，这也能捕捉声明为非正常的位置所产生的舍入。两种输入会被拒绝，因为它们都不是 Gaussians 的极限：精度矩阵具有超出该容差的负特征值，以及沿 $N_i$ 的分量超出相对阈值 $\sqrt\epsilon$ 的 $\eta_i$
（平坦方向上的 $\exp(\eta^\top x)$）。平均场消息读取正常部分的均值，并同样处理 $N_i$。测试（"a partially improper input is split"）在轴对齐和旋转后的基中，与沿 $N_i$ 方差为 $10^7$ 的正常输入比较。

（投影后）$A_t$ 秩亏的消息会被声明为非正常（`GaussianBelief(η, Λ, true)`），无论是否存在平坦方向；秩根据值计算（`stop_gradient`），因此消息的导数不变。存在平坦方向时，投影需要 SVD，
而 ForwardDiff 无法求导：此时会以 `MethodError` 失败，而不是给出一个忽略平坦方向如何移动的导数。目前没有调用方对这样的消息求导（全部测试套件通过）；如需导数，必须用 $G$ 的满列秩基来写出投影。

### 4.2 环状非因果图无法自启动

每条消息都需要其他每个通道提供信息。在没有先验的环上，第一轮会在所有位置产生
`TrivialBelief`，之后每一轮也一样。图因此死锁——并不是报错，而是停在一个看似已收敛，但实际不携带任何信息的不动点。

测试套件采用实践者常用的变通办法：给每个变量加一个弱正则化先验，既足以启动迭代，联合参考解也使用同一先验，以保持比较公平。但这终究是变通办法，而且暴露了与 ModelingToolkit 的真正区别：**MTK 从不传播消息，而是组装整个系统并求解。**线性非因果系统只需一次线性求解；信念传播则是不动点迭代，在这类问题上严格更差。见
[[ModelingToolkit as an Acausal Relation]] §6。

### 4.3 环上即使均值精确方差也是错的

测试套件在电阻分压器上断言：Gaussian 环状 BP 能以机器精度复现精确均值，但每个方差都错同一个公共因子（弱先验下方差约为精确值的 $5\times$）。这是 Weiss &
Freeman 定理，误差方向取决于模型——负环增益会放大方差，而不是缩小方差。

对非因果库而言，实际后果很严重，值得明确说明：

> [!warning] 点估计能穿过环保留下来，不确定性则不能
> 若用这个因子构建电路并读取电流，数值是正确的。若读取误差条，则数值是错误的，而 API 不会告诉你这一点。`ConvergenceReport` 报告的是*消息*停止了变化，这与边际分布正确是不同的论断。

见 [[Loopy Message Passing]]。

### 4.4 Dirac 通道被替换而非表示

`residual_statistics` 将被钳制的通道移入常数 $c \mapsto c - A_j v_j$，并从联合中移除。这样既能保持联合精度为有限值（Dirac 为 $\Lambda = \infty$），也能让全钳制情形自然由同一段代码处理，无需单独分支——`gaussian.jl` 却对这里本可统一为一个循环的情形写了三个手工分支。代价是代码路径依赖每条输入消息的*运行时类型*，因此在不同信念类型之间不是类型稳定的。

在某个方向上平坦的因子信念（输入留下一个自由坐标，而 $A$ 无法触及该坐标）没有自由能，因此 `residual_statistics` 会抛出异常。它根据信念精度上的相对容差 `_eig_tol` 判定平坦，`HardConstraintFactor` 也如此（2026-11-17，[[LP-047 Findings of the review of P5]]）：以前它依赖 `GaussianBelief`，后者会把 $10^{-16}$ 的特征值（舍入后秩亏的精度）当作正常精度，熵于是变成由舍入凑出的有限数；在两个无信息输入时，这种情况在 400 次随机抽取中发生了 25 次（`test/hard_free_energy.jl`，“Review of P5, F1”）。检查函数是
`_check_not_flat`；自 LP-113（LT-H8）起，切换因子的 `switch_statistics`、其块 `factor_beliefs` 以及 `gaussian.jl` 的冻结信念也使用它：
`switch_statistics` 曾在 3000 次随机抽取中的 148 次对秩亏精度返回约 40 的熵（`test/lp113.jl`）。容差是相对的（$16\,n\,\varepsilon\,\lambda_{\max}$），所以在 Float32 中，条件数超过约 $2.6\cdot10^5$（$n = 2$）的正常精度也会被判为平坦：噪声为 $10^{-7}$，输入为单位输入时，`switch_statistics` 在 Float32 中抛出异常，
在 Float64 中通过（Q31 的评审，通过探针发现；保留该行为，因为这是线性关系的规则）。

### 4.5 `Q` 是超参数，而硬关系无法达到

$Q \to 0$ 可恢复硬关系 $\{x : \sum_i A_i x_i = c\}$，这才是 ModelingToolkit
说方程时真正指的含义。但代码无法到达那里：`Q` 必须正定（在构造器中检查），而测试仅把
$10^{-3}$ 或 $10^{-4}$ 当作"硬"。学习 `Q` 也有与 `gaussian.jl` 相同的障碍——需要正定参数化。

极限处确实存在一个真实对象，但它不是分布：它是由子空间表示的*线性关系*。
Gaussian 关系文献同时处理两者（[[Acausal Composition is a Hypergraph Category]] §4）；本文件只处理内部情形。

### 4.6 `ps.A` 是矩阵的 `NamedTuple`，优化器方面尚无经验

`initialparameters` 返回 `(A = (x = ..., y = ...), c = ...)`，比
`GaussianFactor` 的 `(A = ..., b = ...)` 多一层嵌套。`LuxCore.parameterlength`
可以处理它，但 `Mycelium` 的 `OptimiserFactor` 只见过扁平参数树。目前没有已知的损坏，也没有做过测试。

## 5. 为什么典范形式在这里不可或缺

`beliefs.jl` 从两方面论证典范形式：池化会变成加法，且秩亏精度的似然也能表示。第二点正是本文件所依赖的。

连接器方程——Kirchhoff、质量平衡、界面约束——是含 $n$ 个变量的一个标量方程。它发往其中任意变量的消息，其精度在 $\dim x_t$ 维空间中的秩为 1。在矩形式下，这要求协方差具有无穷特征值，也就是无法用协方差表示。每条非因果消息都属于这种情形，因此非因果因子在矩形式库中*不可能实现*，而在典范形式库中不需要额外成本。

这并不是关于 Julia 的观察；这是 Gaussian 关系定理的内容——非正常先验恰好能把
Gaussian 映射补全为超图范畴。见
[[Acausal Composition is a Hypergraph Category]]。

## 6. 本页不包含的内容

- **没有导数。**MTK 方程可以包含 `D(x)`，但此因子不可以，因此既没有 DAE，也没有指标或 `mtkcompile`。[[Differential Algebra and DAE Factors]] 讨论了实现这些功能需要付出什么。
- **没有非线性。**$A_i$ 是矩阵。一般残差 $r_\theta$ 是 [[Implicit Learners]] 的主题，但会失去精确求逆。
- **没有结构分析。**MTK 的关联图*就是*因子图（[[ModelingToolkit as an Acausal Relation]] §4），因此别名消去和撕裂在这里有直接含义，但两者都尚未实现。
- **没有单位、连接器或域。**MTK 的 `@connector` 会生成此因子所表示的方程；这里没有替你生成这些方程的语法糖。

相关：[[ModelingToolkit as an Acausal Relation]]、
[[Acausal Composition is a Hypergraph Category]]、
[[Loopy Message Passing]]、
[[Channels and Polarity]]、[[Implicit Learners]]、
[[lib/Lenticulum.jl/src/gaussian|gaussian]]、[[beliefs]]

## LP-018 协方差验证（2026-10-29）

噪声的维数必须与残差完全一致，并在检查正定性之前保证对称。把未经检查的矩阵包进
`Symmetric` 会静默丢弃一个三角；过短的方差向量也会静默改变残差度量的尺寸。形状无效或矩阵不对称时，现在会抛出说明所需性质的 `ArgumentError`。证据：
`test/lp018.jl`，“LP-018.7 residual covariance validation”，包括报告中的非对称矩阵和单元素噪声向量，以及一个矩形矩阵和有效的 SPD 噪声。

## LP-020：参数梯度保持信念固定（2026-11-01）

`Mycelium.factor_belief` 和 `belief_free_energy` 在这里使用块 $A_i$ 和偏移
$-c$ 实现（`gaussian.md`，“The factor belief, held fixed”）。固定信念的能量使用 `inv(Symmetric(Q))`，而不是 Zygote 没有规则的 Cholesky 因子的 `inv`。在
[[LP-020 The fixed-message parameter gradient is not the free-energy gradient]] 的双变量示例中，梯度现在是精确的，交替训练能够达到最大似然（`test/lp020.jl`）。

## 平均场能量（2026-11-02）

`MeanField()` 节点在图自由能（[[L-SPEC-005 The Hybrid Free Energy]]）中的项是 `Mycelium.mean_field_energy`：在边际乘积处计算因子自由能，但略去熵。`_product_belief` 将该乘积构建为 `FrozenGaussianBelief`（替换点，堆叠均值，协方差取块对角，熵为零），因此再次使用 `belief_free_energy` 方法，固定边际处的梯度也复用 LP-020 的代码。Gaussian 混合边际通过其矩进入计算，这对二次能量是精确的。没有平坦方向的扩展 Gaussian，即紧邻精确消息且带硬方向的边际，通过其均值和协方差进入计算，并在硬方向上奇异（I28）：能量读取 $A\Sigma A^\top$，从不求逆 $\Sigma$，正如 `_affine_gaussian_belief` 的冻结因子信念已经保存该协方差那样。非正常、平凡或平坦的边际会被拒绝，因为平坦方向上没有均值。测试：`test/hard_overlap.jl`，
"I27, I28: review of I26"（紧邻两个精确投影的一元平均场似然在每个后端下都给出稠密的 $-\log Z$ 及其梯度）。另外在 `test/mean_field_free_energy.jl` 中对照 Monte Carlo 和闭式朴素平均场进行了检查。

## 盘子的批消息（2026-11-02）

*更新（2026-11-03）。*有了消息块（`lib/Mycelium.jl/src/blocks.md`）后，块的 `NamedTuple` 上有了第二个方法：输入为点块、平凡块，或共享同一精度的正常
Gaussian 块时，走下面的共享路径。公共精度和
``H = Kc\,\mathbf 1^\top - \sum_n (K A_n) M_n`` 会为满秩目标生成
`GaussianBlock`。秩亏的浮点目标共享一次精度拆分，并返回由 `ExtendedGaussian`
消息组成的 `VectorBlock`（用不指定元素类型的推导式构造，使 Zygote 能穿过它们求导）。平坦输入移除所有目标方向时，投影核返回 `TrivialBlock`。共享的秩亏对偶值消息保留其声明为非正常的 `GaussianBlock`。每副本有一个精度且目标秩亏时，块方法改用逐副本消息计算（与 `factor_message` 一致，包括其对混合 Float32/Float64 输入的范围检查；其中 `_shared_block_message` 按设计跳过逐副本检查）。显式的 `nothing` 输入在两条路径中都表示缺失通道。盘中一行的自由能通过块上的
`factor_beliefs`/`belief_free_energies`/`local_free_energies`，经由
`FrozenGaussianBeliefs`（`gaussian.md`）计算；测试：`test/plates.jl`。

`Mycelium.factor_messages(fs, target, polarity, inputs, priors, ps, st)`
计算绑定副本的消息（`lib/Mycelium.jl/src/plates.md`）。当所有副本具有相同的噪声协方差和维数，且每个副本的输入具有相同的协方差和平坦方向时，度量 $R$、其分解或残差度量 $T$ 以及秩测试都只依赖参数，因此只计算一次；副本 $i$ 的消息于是使用共享的 $K$ 和精度，为 $K(c - \sum_n A_n m_{n,i})$。这是数据（点）和共享先验的情形。所有副本的输入均值被堆叠，因此消息来自一个乘积
$K(c\,\mathbf 1^\top - \sum_n A_n M_n)$，并共享一个精度矩阵（消息从不原地修改）。否则，每个副本都走 `_linear_message`。`test/plates.jl` 对照
`factor_message` 检查了两条路径。非正常消息（观测无法固定的目标）在两条路径上都属于 `ExtendedGaussian`；共享路径只拆分一次精度（得到其伪逆和零空间），并据此检查每个副本的信息向量（LP-113，LT-H9：共享路径曾返回声明为非正常的
`GaussianBelief`；`test/lp113.jl`）。"一个关系"指噪声协方差、通道、固定输出通道和系数都相同（`_same_relation`）：盘模板每个副本调用一次，因此副本的 `output_coeff` 可以不同，同时仍共享参数。每个批方法（用于信念向量、块或 `factor_beliefs`）在使用第一个副本的系数前都会检查这一点；逐副本回退则合并每个副本自己的固定系数（`_coeffs(fs[i], ps)`）。切换因子的 `_same_switching` 也包含同一检查。以前，每条批路径都把第一个副本的系数给所有副本，得到错误值却不报错（LP-114，
LT-M10，Q39；`test/lp114.jl` 用随机系数对照单副本方法）。噪声和系数先按类型再按值比较（`_same_value`）：在 Float32 和 Float64 中相等的值舍入后可能不同，而宿主数组与设备数组的 `isequal` 会索引设备数组。`belief_free_energies` 在传入的行不属于同一个关系时抛出异常，因为其冻结信念是为一个关系构建的。若一行中只有一个系数不同，整行会逐副本处理；尚未实现将一致的副本分组（这是性能代价，不是错误值）。

## 混合输入（2026-11-03）

- `Mycelium.mixture_message(f::LinearConstraintFactor, ...)`，用于
  `MixtureReduction(M)` 节点：展开混合输入后的精确消息，每个输入分量组合对应一个分量，各分量按其证据 $\prod_i v_{i c_i}\, \mathcal N(d_c; 0, R_c)$ 加权。它就是取 $K = 1$ 和 $b_1 = c$ 时的切换因子核（`switching.md` §9，那里推导了权重和平坦方向）。
- `residual_statistics` 现在与 `factor_message` 一样，将 Gaussian 混合消息塌缩到其矩。
  以前，混合腔会传到 `_canon`，但后者没有对应方法，因此紧邻隐混合的线性因子有消息却没有局部自由能。塌缩后的信念就是计算因子消息所依据的信念（假设密度滤波）；它不是精确的混合信念，这种图的自由能也是按塌缩后的信念计算的。这个问题是在带隐混合的盘子沿逐边路径求值时发现的（`test/plates.jl`）。

## 输出通道（2026-11-04，LP-022）

该因子是其残差上的 Gaussian，在 $r \in \mathbb R^m$ 上归一化，而不是任何通道的密度。每个系数都可学习时，数据上的自由能会在 $A = 0$ 且 $c = 0$（关系上的每个点）处最小化；而切换或 regime 因子中的噪声也可学习时，自由能下无界（一起缩放 $A$ 和噪声）。[[LP-022 Constraint factors are normalised in their residual, not their channels]] 测量了这两种情形。`output = :y` 将 `y` 的系数（`dims[:y] == m`）固定为 `output_coeff`（默认为恒等），并从参数中移除。此时，因子是给定其他通道时 `y` 的归一化条件密度，最多相差 $|\det A_y|$ 这个因子。
GaussianFactor 就是 $A_y = I$ 的情形（§2）。

实现方式是一个访问器 `_coeffs(f, ps)`，它返回并入固定系数后的 `ps.A`；三个约束因子的每个方法都通过它读取系数（消息、盘块、平均场和混合消息、信念与自由能、聚类形式、`switch_overlaps`、`partial_sums`）。`ps.A` 中持有输出系数会触发
`ArgumentError`，而不是被静默覆盖。合并会重排 `NamedTuple` 的键；没有任何代码按位置读取 `A`。测试：`test/lp022.jl`。

`free_energy_gradient` 在没有 `output` 的此类因子于数据上学习其系数时发出一次警告（`Mycelium.learns_unnormalised`，LP-022）。

## 穿过腔自由能的 Zygote（P23，2026-11-16）

在固定消息下，腔能量的 `local_free_energy` 对 `ps` 求 `Zygote.gradient`（不同于 LP-020 中固定信念的 `belief_free_energy`）会对每种消息都失败；图的
`scalar_free_energy` 的 `Zygote.gradient` 也一样，无论逐边还是在盘块上（P20 将其留为
`@test_broken`）。当时有四个障碍，逐一解决：

1. `_blockdiag`（消息精度的 n 元块对角）会在 `sum(...; init = 0)` 之后写入零矩阵。现在改为 `cat(blocks...; dims = (1, 2))`，它也采用块的元素类型，而不是
   `Float64`。
2. `inv(_chol(Q, ...))`：Zygote 没有 `inv(::Cholesky)` 的规则。包中每个
   `inv(_chol(M, what))` 现在都改为 `LenticulumCore._spd_inv(M, what)`，这是同一个函数，但带有 rrule
   （$dM = \operatorname{sym}(-P^\top \bar P P^\top)$，取对称部分，因为
   `_chol` 分解的是 $(M + M^\top)/2$）。
3. `_reduced_relation` 原来用 `push!` 收集块和典范消息，现在改为重新绑定元组。
4. 消息的预处理：混合由 `moment_match` 塌缩，后者调用 `Gaussian`，于是再次调用
   `inv(::Cholesky)`（现在改用 LenticulumCore 的 `_spd_inv`）；带硬方向的扩展 Gaussian 则通过 `_complement` 约化，这是一个 `full = true` 的 SVD，没有 Zygote
   规则。`_complement` 不可微：子空间的基没有唯一导数，而且消息是 `ps` 中自由能的常数。对硬子空间会移动的消息求导会丢掉这一运动；目前没有 AD
   路径这样做（ForwardDiff 也不能，P21）。

测试：Lenticulum 的 `test/zygote_cavity.jl` 使用具有每种随机消息（正常、点、带硬方向的扩展、混合）的随机因子，让 Zygote 与 ForwardDiff 比较到 $10^{-8}$，并让
`_spd_inv` 的 rrule 与带非对称余切的 ForwardDiff 比较；`test/plates.jl` 中的因子分析盘在块上和逐边路径上比较到 $10^{-10}$（原为 `@test_broken`）。未覆盖：本测试中带平坦方向的扩展 Gaussian（除非其他消息固定这些方向，它们会使因子信念非正常）。

## 秩容差与批量逐副本核（GH-17，GH-20，2026-11-17）

`_range_svd` 和 `_projected_rank` 过去硬编码 `eps(Float64)`；两者现在都使用分解的元素类型（`_eps_eltype`），投影容差则使用 `Ta` 和 `LiAt` 的提升类型（GH-17）。批量逐副本核
`_linear_block_each`/`_block_moments_each`/`_linear_block_loop` 过去会将系数和累加器具体化为
`Matrix{Float64}`，因此只要活动系数携带导数，就会抛出 `Float64(::Dual)`；现在仅当它接触的每个数组都是普通主机浮点数组时才走批处理（`_plain_batch_arrays`），对偶或设备输入改走逐副本路径，以保持其标量类型（GH-20）。测试：Lenticulum 的 `test/plate_block_duals.jl` ——通过批调用将
ForwardDiff 与有限差分比较，将批处理结果与逐副本消息逐项比较，测试对偶下的共享精度批路径，以及 Float32
块。

## 元素类型（P30）

消息和能量采用系数、常数、噪声和输入的提升类型；平坦缓冲、点缓冲及逐副本批工作空间也取该类型，固定输出系数是 `LinearConstraintFactor` 的类型参数（其默认恒等矩阵取噪声的浮点类型）。P31 将同一选择规则扩展到
`SwitchingConstraintFactor` 和 `RegimeFactor`，并移除四参数辅助器。细节和
P30 测试见 `gaussian.md`，“Element type”。

**固定输出系数（P34）。**默认恒等矩阵采用噪声的浮点类型，这一做法的代价由 `bench/float32_cluster_plates.jl` 发现：在默认
`noise = 0.1` 下，恒等矩阵是 Float64 矩阵，因此 Float32 参数和数据会得到 Float64
图；`learn_noise = true` 的 `RegimeFactor` 也一样，其噪声是参数 `L`。现在，构造器按原样存储 Boolean 系数（`I` 是 `Matrix{Bool}`；`_output_eltype`），
`_coeffs(f, ps)` 在使用时将其转换为参数系数和偏移的浮点提升类型（`_fixed_at`、`_param_eltype`：先看 `ps.A`，再看 `ps.b` 或 `ps.c`；都没有时为
Float64）。只对 Boolean 如此：0 和 1 在每种数值类型中都能精确表示，因此存储时相等的两个系数——绑定因子的 M 步签名会比较它们——在使用时也相等。第一版会保持每个整数精确，
但 Float32 中的整数系数 16777217 会变成 16777216，而持有 16777217.0 的绑定因子却保持其值（P34 的评审，[[LP-064 Findings of the review of P34]]）。其他整数沿用之前的规则（`2I` 采用噪声的浮点类型，整数矩阵则采用 Float64）。浮点系数（`fill(2.0, 1, 1)`、`0.5f0 * I`）保留自己的类型，提升规则与其他位置相同：
Float32 参数下，Float64 系数仍会加宽结果。固定系数是常数，因此 `_fixed_at`
标记为 `@non_differentiable`；使用 ForwardDiff 参数时，它会变成带零偏导的对偶矩阵。
Float64 结果逐位不变（转换后的恒等矩阵就是构造器以前存储的矩阵）。三个构造器共享此规则（`regime.jl`、`switching.jl`）。它不处理的情况是：固定噪声 `Q` 仍采用构造器的类型，因此使用默认噪声的 `LinearConstraintFactor` 和
`SwitchingConstraintFactor`（以及 `learn_noise = false` 的 `RegimeFactor`）仍会把 Float32 参数加宽到 Float64；这是提升规则使然，因为噪声是调用方选择的常数。测试：`lib/Lenticulum.jl/test/p34_output_coeff.jl`。

## 元素类型

计算遵循所读取的参数、噪声、输入消息和数据之间的 Julia 类型提升；不会转换数据或参数来强行指定结果类型。常数和数值超参数在使用时转换。

声明输出的辅助器现在总是接收显式标量类型；切换和 regime 构造器采用与
`LinearConstraintFactor` 相同的选择规则。会选择 Float64 的旧辅助器已移除。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现并不声称覆盖所有混合精度、导数或设备配置。

## 元素类型（Q4）

对于单条消息、共享消息与逐副本消息以及自由能求值，固定噪声都会转换为提升后的输入类型。残差缓冲以当前协方差或残差作为数组锚。Boolean 零数组表示空坐标或缺失块。默认常数初始化器在任何数值输入存在之前构造 Float64 参数。BigFloat 适用于标量秩路径，而完整平坦度量 SVD 和联合精度秩测试在矩阵测试夹具中仍需要 LAPACK。

## 设备数组（Q7）

残差协方差和累积贡献使用输入后端。平坦残差度量通过核心主机谱辅助器计算完整
SVD，所得基和奇异值则在设备上使用。联合精度检查对其特征值使用同一传输边界。

只要通用完整 SVD 可用，平坦残差度量就接受 BigFloat 矩阵，并适用相同的秩阈值和值域补计算。`test/eltypes.jl` 中的 BigFloat 消息测试夹具会加载
GenericLinearAlgebra。

## LP-094 第 2 部分（2026-11-27，Q19 评审中的元素类型）

- **发现 2。**`_range_complement` 加宽后的 `Union{BlasFloat,BigFloat}` 签名跳过了 `ArgumentError` 回退，因此没有 GenericLinearAlgebra 的 BigFloat 会从
  `svd!` 直接暴露一个裸 `MethodError`。加宽后的方法现在先对非 BLAS 的 `T` 检查
  `hasmethod(LinearAlgebra.svd!, Tuple{Matrix{T}})`，并抛出回退错误，且附加 "load GenericLinearAlgebra.jl for BigFloat"。测试：
  `test/lp094.jl`，发现 2（在未加载 GenericLinearAlgebra 的进程中运行）。
- **发现 3。**在盘方法 `Mycelium.factor_messages` 中，逐副本分支使用根据副本 1
  的协方差计算的一个偏移 `c = _offset_at(ps.c, Q)`，因此元素类型更宽的副本，其偏移会被舍入（2^24 + 1 在 Float32 中变成 2^24）。现在每个副本都取
  `_offset_at(ps.c, covariances[i])`，其消息也等于它自己的
  `factor_message`。
- **发现 6。**`_param_eltype` 会把全整数参数集加宽到 Float64
  （`float(promote_type(Bool, Int…))`），因此存储的 Boolean
  `output_coeff` 会转成 Float64，并加宽 Float32 调用。
  `_param_eltype(f, ps)` 现在改为
  `_compute_eltype(float(eltype(f.Q)), ps)`：给出参数的浮点提升；参数中没有浮点数时，默认为存储噪声的浮点类型。`_fixed_at` 接收因子（`regime.jl` 和 ChainRules
  扩展随之跟进）。

## Q20 设备消息路径

冻结仿射盘能量在设备上计算列拟合，并把这些标量值批量传给宿主上分级能量的集合。

直接构造器保留协方差的设备存储和显式提供的输出系数，并通过主机谱钩子检查系数的秩。

CUDA 上发现（LP-095）：平均场乘积信念（`_product_belief`）过去用 `Matrix`
把每个边际的协方差拷到主机；现在则保留边际的存储（`_matrix`）。

## 块核前的函数屏障（T3，2026-11-28）

块上的 `factor_messages` 方法现在先检查目标，再以其他通道（`_other_channels(Val(names), Val(target))`）和系数（`_coeffs`）调用
`_block_messages`；两者只有在运行时才能知道，因为 `target` 和 `output` 是值。函数体按这些具体类型编译；JET 在入口处计数 50 个报告，而不是 85 个，64 副本的 Gaussian
块上的核在 d = 2 时耗时 5.3 μs，而不是 5.75 μs（`lib/Lenticulum.jl/src/gaussian.md`，
"Type stability"，其中也说明了剩下什么：各部分与 `nothing` 的联合、
`_linear_block_each` 的 `Any[]` 累加器，以及经副本方法的回退）。测试为
`lib/Lenticulum.jl/test/jet.jl`。

## 输入部分与逐消息的秩检查（Q27，2026-11-29）

`bench/gibbs_profile.jl` 切换链上的 Gibbs 扫描（I38）把大部分时间花在
`LinearConstraintFactor` 和 `SwitchingConstraintFactor` 每条消息的两项开销上，但两者都并不构成实际工作：

- **输入部分**过去是按运行时的 `target` 过滤 `names` 后得到的推导式。Julia 将其收集到向量中，并在运行时加宽元素类型（`grow_to!`，内部的静态参数也在运行时计算）：$T = 200$ 的增量扫描样本的 31.5 %。
  `_input_parts(split, Val(names), target, inputs, dims, T)` 改为在所有通道上构建元组，目标项为 `(target, nothing)`，由 `_accumulate` 跳过；两个因子的 BP 和平均场规则都使用它（`_split_moments`、`_mf_split`）。第一版在
  `_other_channels(Val(names), Val(target))` 上取元组：其长度依赖
  `target`，因此需要动态调用；JET 在类型化输入上计入了这一调用（`test/jet.jl`，“linear-constraint message” 中预算为 2，却有 4 个报告），
  并使 Gibbs 扫描耗时 5.02 ms，而另一版本为 4.54 ms。
- **秩检查**——在没有平坦输入时，每条消息都会对系数执行
  `_projected_rank(At, At)`——需要对参数做两次 SVD。`_column_deficient(At)`
  作出相同判断：$A_t$ 行少于列时直接判为列亏，无需 SVD；对于普通主机 `Float32` 或 `Float64` 矩阵，则使用 `_rank_deficient` 的逐数组缓存（`gaussian.md`，“What the checks
  cost”，I18），其阈值对这种矩阵相同。对偶和设备数组仍使用
  `_projected_rank(At, At)`：Float32 对偶的阈值取提升类型的机器精度，而不是
  Float32 的机器精度；修改它会改变判定。`_projected_rank(Ta, LiAt)` 在
  `LiAt === Ta` 时复用那一次 SVD；没有平坦方向时，切换因子的四个调用点会传入它（`T === Li`）。

两者都不改变逐位结果：本次会话的探针（随评审保存在仓库外，见 [[LP-108 Findings of the review of Q27|LP-108]] 及其文件夹中的
`session/bitwise.jl`）比较了前后的 3052 条记录，覆盖每个目标、BP 和平均场规则；比较对象是
1 到 3 通道的 300 个随机因子，其输入包括点、正常 Gaussian、非正常 Gaussian、混合 Gaussian、平凡输入和缺失输入，系数为秩一。此外，还比较了两种更新模式下 $T = 5$ 和 30 时的 Gibbs 链抽取；
`lib/Lenticulum.jl/test/q27_message_costs.jl` 则对照旧形式检查秩判定和输入部分。对扫描的影响见 `lib/Mycelium.jl/src/sampling.md`，“Where a Gibbs sweep
spends its time”；在 `bench/sweep_profile.jl` 的 Kalman 链（`GaussianFactor`，不走这些路径）上，扫描耗时保持在 7.6–7.8 ms。

LP-114 LT-L3 按协方差自身的尺度分解协方差，并把维数乘 `log(2π)` 加到其对数行列式上。即使按 `2π` 缩放协方差会溢出，归一化因子仍保持有限。

LP-114 LT-M11a 在残差计算前，将共享块系数和输入部分对齐到工作协方差。块信念先于系数确定设备后端，主机上的平坦占位则与其余部分一起移动。

LP-114 LT-L7 每次残差计算只合并一次存储的输出系数和固定的输出系数。
