#implementation

> 基于传入腔消息计算 Bethe 自由能，为读取这些消息的因子提供边方向守卫，并按变量修正熵计数。

> 来源：代码 `free_energy.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

实现：
[Theorem 23](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22)
的图推广——Bethe 自由能、其计数、与逐因子分级分解。理论：[[Bethe Free Energy]]。

## 公式

$$U = \sum_f U_f, \qquad H = \sum_f H_f - \sum_v (d_v - 1) H_v$$

**能量相加；熵需要计数修正。**这正是
[Proposition 18](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)
指出的不对称性在高一层再次出现——所以这里需要实现完整公式，而不是只用一行
`sum(local_free_energy, factors)`。那个单行求和只计算能量部分，而且算得对；熵部分才是朴素实现会算错的。

## 值得断言的不变量

$$\texttt{total\_counting\_number(g)} \;=\; \sum_f 1 + \sum_v (1-d_v) \;=\; |F|+|V|-|E| \;=\; \chi(g)$$

树为 `1`，有 `L` 个环时为 `1-L`。它用一个整数表示记账重复计算的程度。测试中断言它等于
[[graph|`euler_characteristic`]]，因为这是检查图与记账是否仍然一致的最廉价方法。

## 进入消息与允许的边方向

`messages_into` 返回变量到因子的腔消息，而不是完整变量边际。每个因子从其势与那些消息形成自己的信念：

$$
b_a \propto f_a \prod_{i\in a} \mu_{i\to a}.
$$

在这里改用边际会重复计入因子的出向证据。相反，变量计数修正使用完整变量边际。

`uses_cavity(factor)` 默认为 `false`。每个读取其传入消息的
`local_free_energy` 实现都必须将其覆盖为 `true`，即使某条消息缺席时它返回零。
在 `factor_free_energies` 中，这种因子的边会在其局部求值前用
`absorbs(edge.direction)` 检查。`Emitting()` 会抛出 `ArgumentError`，指明因子、通道和变量，并建议使用 `Bidirectional()`。`Absorbing()` 与
`Bidirectional()` 这两种边方向都允许，即使其存储消息为 `nothing`。不读消息而返回常量零的因子保持默认值。检查直接扫描现有边索引，不构造集合；错误文本仅在失败时构造。消息传递与调度不变。

`bethe_free_energy` 与图 `scalar_free_energy` 都调用
`factor_free_energies`，所以这三个图入口强制执行同一要求。直接
`local_free_energy` 调用没有图方向可检查。`chain_free_energy` 组合已经求值的项。

Mycelium 测试集 "LP-014: cavity messages and edge directions" 检查这三个入口和诊断信息，也检查允许边上的消息缺失，并验证有向
DataFactor/RelayFactor/LossFactor 图保持不变。AlgebraicFactors 的 "LP-014: a
prior on an Emitting edge" 检查任一先验边方向下精确枚举的边际、
对 Emitting 先验自由能的拒绝，以及将 Bidirectional 结果与 $-\log Z$ 比较。见
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 两种分解

| | `bethe_free_energy` | `chain_free_energy` |
|---|---|---|
| 形状 | 因子加计数修正 | 定理 23 按指定次序折叠 |
| 依赖次序？ | 否 | **是** |
| 树上 | 精确 | 精确 |

每个信念都是 `DiracBelief` 时它们一致——所有期望都退化为求值，所有变量熵都消失。这正是测试套件用手算结果 4.5 检查的情形。

## 实现困难

### 1. 定理 23 需要"下游"、而图没有

这是将论文移植到图时确实存在的缺口，而不是实现上的捷径。定理 23 在*下游*求逆下对上游损失求平均；在链上这没有歧义，但在图中，“下游”取决于**消息调度**，而不是接线。两个调度给出同一总量的两种分解。

Bethe 是绕过它的标准方式——其中完全没有次序。`chain_free_energy` 用于推理一条具体消息路径，其文档字符串会给出报告时的推荐选择。

### 2. 变量熵需要显式信念表示

`DiracBelief` 与 `TrivialBelief` 贡献 `0.0`；类别信念与类别的混合使用精确
Shannon 熵。`gaussian.jl` 添加正确的 Gaussian 熵。不支持的表示会抛出异常。

Dirac 约定值得审视：点质量的微分熵是 $-\infty$，但它所贡献的*修正项*却取零，理由是被钳制的变量不携带自由比特。这是 BP 对观测节点使用的约定，而且这样做是对的；但它终究是约定，这里只是陈述，并没有推导。

缺少变量熵就无法计算计数修正；不支持的信念表示会抛出异常，而不是静默地近似。

### 3. `chain_free_energy` 用单例包装器折

`compose_free_energy([Fs[i]], acc)` 传入只含一个元素的样本向量，因此"下游求逆下的期望"就是单点求值。这对确定性（Dirac）推断是精确的，**否则会退化**——它静默地用单样本均值计算 $\sigma(\mathbb E[\cdot])$。

已有文档说明，但这是本文件中最弱的函数。忠实的实现需要下游求逆的实际样本，而这需要可采样的信念类型，也就遇到与其他地方相同的障碍。

### 4. `LenticulumCore.scalar_free_energy` 被*扩展*、非遮蔽

第一版定义了 `Mycelium.scalar_free_energy`，测试套件立即遇到
`UndefVarError … two or more modules export different bindings with this name`。图与因子的标量自由能是同一概念的两个尺度；两个导出绑定会迫使每个下游用户消歧。扩展是正确的做法，而多重分发使这一步毫不费力。

项目中第三次和第四次名字冲突（`Channel`、`precision` 是前两个），这正是现在例行对 `Base` 与 `LenticulumCore` 进行穷举式 `names()` 扫描的原因，而不是每次只通过一个测试发现。

### 5. 分级是嵌套的、算术假设它

`bethe_free_energy` 返回
`GradedEnergy((; factors = GradedEnergy(...), variables = ...))`——其叶子本身也是 `GradedEnergy` 的 `GradedEnergy`。`LenticulumCore` 为
`GradedEnergy` 定义的 `+`、`-`、`*` 能正确递归，所以这样可以工作；但这正是
[[energy]] §2 警告的嵌套分级别扭之处：名字来自折叠，而不是直接从图一次得到。

这里的名字*确实*直接来自图（因子名和变量名），所以 `E_G = ⊕_f E_f` 的分级构建是正确的。只有外层的二路拆分来自折叠。

相关：[[Bethe Free Energy]]、[[Scalar and Multivariate Energy]]、
[[energy]]、[[graph]]

> [!note] 梯度代码移走了（2026-11-10）
> 图的 `free_energy_gradient` 与 `parameter_step` 现在在
> `MyceliumLearning`（[[gradient]]）。下面的参数训练小节描述的就是这些代码；自由能本身、相关检查和信念钩子仍留在本文件中。

## 固定信念下的参数训练（LP-002、2026-10-26）

> [!note] 部分被 LP-020 取代（2026-11-01）
> 最初写法中，下面的导数保持*进入消息*固定；现在对于实现 `factor_belief` 的因子，它改为保持每个因子的**信念**固定。见下面的小节
> [固定信念、非固定消息](free_energy.md)。

`free_energy_gradient(store, g, ps, st; ad)` 对每个标量化的局部自由能求导，并组装匹配 `ps` 的树。不可学因子得到零子树。消息在 AD 之外保存快照。Bethe 变量修正在这个偏导数下是常数，因此，结果是各局部项之和与这些修正之和的参数梯度。与报告相同的腔边验证适用。在计算每个可学因子的局部导数之前，会用该因子的状态子树运行
`_check_factor_ad(ad, factor, factor_state)` 验证。它拒绝带非空 Lux 状态的 SciML AD，并在进入 AD 前报告缺失的
Enzyme Euler/RK4 runtime-activity 设置（见 [[neuralode]]）。
`parameter_step` 使用同一项图梯度检查。

`parameter_step(store, g, ps, st; ad, rule, optimiser_state)` 求值规则的
look-ahead 参数，取得该梯度，并对每个可学因子的展平向量应用
`rule_put`。它返回 `(ps_new, st_new, optimiser_state_new)`；Lux 状态在
look-ahead 参数处更新一次。对于 Momentum/Nesterov，下次调用时传入返回的优化器状态。现有的 `OptimiserFactor` 仍在外部给定的梯度下操作暴露的参数线；调度只负责推断。当时没有图 `train`/`learn` 驱动来提供这些梯度。

这是最简的训练驱动：根据模型适当地交错推断和参数步。它既不穿过推断调度求导，也不实现逐边耦合、参数共享、随机梯度估计器或冻结余切语义。
`ImplicitLayers/test/parameter_ad.jl` 学习离散标量 ODE 的系数，使其达到已知的生成值，并检查 Nesterov look-ahead 公式；检查使用 ForwardDiff、Zygote、Mooncake，以及
Reverse 和 Forward 模式的 runtime-activity Enzyme。

## 固定信念、非固定消息（LP-020、2026-11-01）

**缺陷。**局部自由能 $F_c(\theta; \mu)$ 从传入消息重算因子信念
$b_c \propto f_\theta \prod_i \mu_{i \to c}$。消息固定时，信念会随 $\theta$
改变，导数因此多出
$\partial_\theta\, \mathbb E_{b_c}[\log \prod_i \mu_i]$ 一项，而该项非零。
在 `test/lp020.jl` 的双变量树上，这个导数为 $(-0.146, -0.441)$，而真实值为
$(0.679, -1.383)$；使用该导数的交替推断停在 $a = 0.754$，而非最大似然估计
$1.179$。见 [[LP-020 The fixed-message parameter gradient is not the free-energy gradient]]。

**修复。**Bethe 自由能是信念与参数的函数，
$F(b, \theta) = \sum_c \bigl(\mathbb E_{b_c}[-\log f_{c,\theta}] - H(b_c)\bigr) + \sum_v (d_v - 1) H(b_v)$；信念传播的不动点是在归一化和边际一致性约束下，它关于 $b$ 的驻点（Yedidia–Freeman–Weiss）。约束不含 $\theta$，所以由包络定理，不动点处自由能的导数等于固定信念处的偏导数：

$$
\frac{\mathrm d}{\mathrm d\theta} F(b^*(\theta), \theta) = \sum_c \mathbb E_{b^*_c}\bigl[-\partial_\theta \log f_{c,\theta}\bigr].
$$

变量熵项随之消去。`factors.jl` 中的两个钩子表达了这一点：

- `factor_belief(factor, msgs, ps, st)` 以因子自行选择的某种形式返回该因子的信念。梯度计算在 AD 外对它求值一次。
- `belief_free_energy(factor, b, ps, st)` 表示该固定信念处的
  $F_c(b, \theta)$，与 `local_free_energy` 采用相同分级，并且在求值时所用的信念处与 `local_free_energy` 相等。

`free_energy_gradient` 在固定信念处对 `belief_free_energy` 求导。在树上的不动点处，这就是 $-\log p$ 的梯度。在环状图上，它是环状不动点处 Bethe 近似的梯度，而针对该近似训练也就意味着求这一梯度。

**实现。**Lenticulum 中（`src/gaussian.jl`、`FrozenGaussianBelief`）：
`GaussianFactor`（带可学噪声）、`GaussianPrior`（可学噪声）、
`LinearConstraintFactor`、`SwitchingConstraintFactor`（其冻结信念包含结果后验 $q$，因此 $A$、$b$ 与对数权重都得到包络梯度）、与塌缩 Gaussian 复合。每种因子都有仿射残差 $r = \sum_i R_i x_i + r_0$，因此可用一个函数构建非点通道的冻结联合 Gaussian。`belief_free_energy` 在当前参数下，在该冻结联合 Gaussian 之下重新计算残差的均值与协方差。

AlgebraicFactors 中（2026-11-02）：`ToricFactor`——其冻结信念是其状态上的联合表（`ToricBelief`）——与一阶 `PolynomialFactor`——其冻结信念是其自由坐标的联合 Gaussian（`PolynomialBelief`）；`toric.md` 与
`polynomial.md` 给出公式，检查位于
`lib/AlgebraicFactors.jl/test/lp020.jl`。

**它做不到什么。**
- 无 `factor_belief` 的因子保持固定消息导数。每条传入消息都是点时（信念也是点），两者相同；但一般情况下不同。对 `uses_cavity` 为真且消息不全是点的因子，系统会警告一次。仓库中没有钩子的可学因子是神经因子和扩散因子，它们在图中的使用场景采用点消息。
  `PriorFactor` 无钩子也不需要：其信念与 `nlogp` 都不读取参数，所以无论哪种方式，其参数导数都为零。
- 论证是关于**求和的**自由能。非线性的逐因子标量化会改变目标；信念传播并不最小化改变后的目标，因此固定信念导数也不是该目标的梯度。
- 不动点必须对应梯度求值时所用的参数。带 look-ahead 规则的 `parameter_step`
  与之前一样，在 look-ahead 参数和当前消息处求值。
- 非对角耦合与 `adjoint = :implicit` 会穿过推断求导（[[gradient_couplings]]、
  [[graph_adjoint]]），这些路径保持不变。`sample_gradient` 默认对每个样本使用这个梯度（[[sampling]]）。

在 `test/lp020.jl` **检查**。在四棵树上（上面的线性约束；带可学噪声的
Gaussian 因子与 Gaussian 先验；塌缩复合；切换约束），图梯度与收敛 Bethe
自由能的中心差分一致；每次参数扰动都重新运行推断。使用参考差分、ForwardDiff 和
Zygote 时，一致性均在 $10^{-6}$ 精度内。`belief_free_energy` 在冻结信念处与
`local_free_energy` 在 $10^{-12}$ 精度内一致。在线性约束上，带梯度步的交替推断现在收敛到最大似然估计 $a$。

**困难。**
1. 切换测试最初把 Gaussian 先验放在隐通道上。那个先验随后收到因子的
   Gaussian 混合消息，而任何 Gaussian 因子的自由能都不接受混合（其熵无闭式）。测试改用 1 阶隐变量。其信念是正常的，因为 $A_x$ 可逆。
2. 连 1 阶变量的边际熵都会求值，并乘以计数 0。若边际是混合，这一步就会抛出异常。现在会跳过 1 阶变量（`_variable_term`）。
3. Zygote 没有 `inv(::Cholesky)` 的规则。约束因子的固定信念能量使用
   `inv(Symmetric(Q))`，正如 Gaussian 因子已经做的那样。
4. Mistral（vibe）对改动的范围受限评审未发现正确性缺陷。它做了一处修改：平凡消息和缺失消息都不是点，因此会触发回退警告。

## 信念传播与平均场的合并自由能（2026-11-02）

[[L-SPEC-005 The Hybrid Free Energy]]。带 `MeanField()` 节点的图按
Riegler et al. (2013)、§III、式 (17) 评分，并已对照论文核查（arXiv:1112.0467v3）：

$$
F_{BP,MF} = \sum_{a \in A_{BP}} F_a(b_a) + \sum_{a \in A_{MF}} \mathbb E_{\prod_i b_i}[-\log f_a]
 + \sum_i \bigl(|N_{BP}(i)| - 1\bigr) H(b_i).
$$

- `factor_free_energies` 对平均场节点调用
  `mean_field_energy(factor, marginals_into(s, g, f), ps, st)`：这里传入的是边际——也就是其消息读取的内容——而不是腔消息。
- `counting_number(g, v) = 1 - bp_degree(g, v)`。若变量的邻居全是平均场节点，其计数为 1，并保留完整熵，与朴素平均场相同。因此，只有当每个节点都属于信念传播时，`total_counting_number` 才是 Euler 特征。
- 梯度在固定边际处对 `mean_field_energy` 求导。在混合消息的不动点处，即
  $F_{BP,MF}$ 的驻点（他们的定理 2），由与 LP-020 相同的包络论证，这就是收敛自由能的导数。
- `_check_energy_edges(g; mean_field = false)` 仍拒绝为信念传播编写的这些路径：会穿过推断求导的耦合与隐式伴随，以及从腔消息记录残差矩的样本缓冲。腔边方向检查（LP-014）会跳过读取边际的平均场节点。

**困难。**在被求导函数内构建边际乘积会使 Zygote 追踪 `push!`。Lenticulum 的
ChainRulesCore 扩展把构建器标为不可微：该构建器只依赖边际，而梯度会固定这些边际。

在 Lenticulum 的 `test/mean_field_free_energy.jl` **检查**；数字在
L-SPEC-005。

## LP-011 实现（2026-10-27）

全对角驱动最初保留固定腔导数（后来由 LP-020 的固定信念导数取代），现在会掩码冻结坐标。其他耦合使用显式重放实现。`parameter_step` 应用 look-ahead 并只更新活动坐标；完全钉住的因子没有优化器键。分数步的第四个返回条目是各自的
GradientEstimate。因子自由能求值使用函数式映射，并采用相同的逐因子状态穿线，因此反向 AD 不会改变值数组。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不支持的组合在
[[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。


## 设备参数驱动（2026-10-27）

GPUArraysCore 扩展实现活动坐标的收集、替换、掩码与钉住，且不读取宿主标量。默认对角梯度与耦合重放使用同一辅助器。CPU 辅助器保持原有算术。设备参数步把 GradientDescent/Momentum/Nesterov 系数转换为参数精度，因此即使默认学习率是
Float64，参数仍保持 Float32。优化器向量仍只含活动坐标。
`lib/ImplicitLayers.jl/test/device_arrays.jl` 中的测试检查闭式
Gaussian 和 Dirac 目标、切断与冻结行为、分数估计，以及实际的 DEQ/ODE 因子计分。支持的设备子集与其限制见 [[gradient_couplings]]。


## 批 C 图参数伴随（2026-10-28）

`free_energy_gradient` 与 `parameter_step` 转发 `damping` 并支持
`adjoint=:implicit`、`maxsweeps`、`tol`、`linear_solver=:dense` 或
`:gmres`（`:krylov` 是 GMRES 别名）、`linear_tol` 与 `linear_maxiter`。默认保留局部全对角训练（自 LP-020 起采用固定信念）与非对角图的有限重放。隐式选入从空消息开始参考推断，其伴随 RHS 同时包含局部损失与 Bethe 修正。得到的树梯度可用稠密 Gaussian 负对数划分作为基准；环状测试在每次扰动下使
Bethe 目标重新收敛。方程、代价、切断、CPU 或空消息状态的限制以及残差检查见
[[graph_adjoint]]。

Flooding、残差和阻尼下的有限导数及其实际调度语义在 [[gradient_couplings]]
中规定，并在 `test/graph_adjoint.jl` 与
`test/graph_adjoint_devices.jl` 中测试。原生 Enzyme/Mooncake 重放仍被拒绝；复现脚本与后端相关发现记录在 LP-002。

## 绑定参数（2026-11-02）

`free_energy_gradient` 每个参数键返回一个条目（`parameter_keys(g)`）。对于被多个节点读取的键，仍像以前一样在 AD 外求每个节点的项（其信念、其平均场边际，或无
`factor_belief` 因子的其消息），并在一次 AD 调用中对它们的标量和求导（`_gradient_item`、`_tied_scalar`）；单个节点仍按以前方式求导。
`parameter_step` 每个键保持一个优化器状态。`factor_free_energies` 仍按节点报告一个能量，以节点名为键，并按键穿状态。`scalar_free_energy` 把同样的项作为向量求和（`_factor_terms`），因此不必构建每个节点一个字段的类型；这种类型会针对每个盘尺寸重编译（`plates.md`）。在 `test/plates.jl` 中针对各分离图梯度之和进行检查。耦合驱动对整个 `ps` 求导，绑定条目无需改动即可求和。

## 盘上的批能量（2026-11-03）

带消息块（`blocks.md`、[[L-ADR-0010 Plates get batched message blocks]]）时，进入消息为块的盘因子行会在一次调用中求值：`_factor_terms` 与
`scalar_free_energy` 使用 `local_free_energies(factors, msgs, ps, st)`，
`free_energy_gradient` 则给每行生成一个条目，即 `factor_beliefs` 上的 `_beliefs_scalar`
（AD 外求值）与 `belief_free_energies`（被求导）。行由
`_energy_rows` 找出：同一键上的信念传播节点，边按一种通道次序排列在块行中，副本 $i$ 位于列 $i$，且没有 detach。变量行的 Bethe 项是其边际块的熵（`_variable_terms_rows`）。没有行的存储区（耦合驱动的重放，或由向量构建的）仍采用逐节点路径；这样也避免该路径出现影响 Zygote 的原地修改。行上的标量和是关于具体类型因子向量的函数，所以 `scalarisation` 不逐节点分发。在
`test/plates.jl` 中使用逐边保存的相同消息进行测试；计时在 `blocks.md`。

自 2026-11-15（I21）起，行连同找到它们时所属存储区的块布局一起保存在图中（`FactorGraph.energy_rows`）；只有块布局不同的存储区才需要重新查找。它们依赖图和布局，不依赖消息；查找它们占 3 000 个 regime 因子的盘上 `fit_em` 的 14 %（每次调用
1.3 ms，每次迭代调用几次）。图不原地编辑（编辑会构建新图）；布局先按同一性比较，再按值比较。测试：Lenticulum `test/regime_plate.jl`，"energy rows
kept per store layout"。


### 块行上的 Zygote（P20、2026-11-16）

在具有块行的存储区上，`scalar_free_energy` 对 `ps` 的 `Zygote.gradient` 会失败；逐边保存相同消息时却能工作。Mistral 2026-11-11 的评审在 `_row_scalar` 的
`sum(...; init = 0.0)` 处定位到它，因为 ChainRules 没有对应规则。修复后又依次暴露三个障碍：覆盖节点的掩码被原地写入（`covered[row.fids] .= true`），变量行的熵会构建类型化索引向量（`_variable_row_term`），每种因子类型的批
`local_free_energies` 都会填充数组（默认写进 `Vector{Any}`，Gaussian 先验的
`factor_beliefs` 会追加元素，`_blockdiag` 会填充零矩阵）。

- `_row_scalar` 是 `sum(map(...))`；一行至少包含一个因子。
- 掩码由 `_mark!` 写入，`_variable_terms_rows` 则标为 `@non_differentiable`：它只读取存储区中的块，这些块不依赖 `ps`；在 AD 内由消息向量构建的存储区没有块行。
- 行的标量能量经 `_row_scalar_energy` 处理，其 `rrule`
  （`MyceliumChainRulesCoreExt`）保持批量原始值，并让调用方的 AD 穿过
  `_columns_scalar`：对同一能量逐副本计算，各自通过其列上的 `local_free_energy`，
  并在 AD 外切断。每个副本都会获得传入状态，行上的状态为空（`_check_tied_state`）；未绑定行只有在每个键的状态都为空时才会获得状态。没有切向传到消息、因子或状态。

这是固定消息处的导数，也就是 ForwardDiff 所计算的导数。第一版改为采用
`free_energy_gradient` 的包络论证（`rrule` 对冻结 `factor_beliefs` 的
`belief_free_energies` 求导）。在因子分析盘上，它与
`free_energy_gradient` 在 2e-16 内一致，与 ForwardDiff 相差 0.78；无论在收敛消息处还是之外都是如此（临时脚本，未保留）。两个梯度是不同的量（LP-020），规则必须给出其所附加函数的导数，所以那版被丢弃。

它做不到什么。反向传递采用逐副本代码，因此其可微性最多与因子的
`local_free_energy` 相同。`LinearConstraintFactor` 与带 EP 位点的切换因子原先不可微（原地 `_blockdiag`、`push!` 与 `inv(::Cholesky)`）；自
P23 起则可以（见 Lenticulum `constraint.md` 的“穿过腔自由能的 Zygote”一节；`test/zygote_cavity.jl`，以及 `test/plates.jl` 中块上和逐边的两个盘）。该反向传递假设因子的批 `local_free_energies` 等于其逐副本能量之和，测试针对
Gaussian 先验与观测切换因子检查这一假设（以块上的 ForwardDiff 为基准）。在聚类
regime 盘上，值在 1e-14 内一致（临时探针），但没有梯度可比较：
Zygote（`push!`）与 ForwardDiff（`Float64(::Dual)`）都无法计算该自由能，无论逐边还是块上都如此（P24，Lenticulum `test/regime_plate.jl` 中的 `@test_broken`）；而 `free_energy_gradient` 可以通过固定信念能量计算它。反向传递针对每个副本各调用一次
`local_free_energy`，而不是对整批只调用一次。

测试：Lenticulum `test/plates.jl` 的 "Zygote through the free energy on
message blocks (P20)"（具有已学噪声的先验的随机盘，与块上的 ForwardDiff
和逐边的 Zygote 对照）以及 "Plates of switching factors on message blocks" 中观测切换因子的盘。改动前，切换测试集因 `_row_scalar` 的 `MethodError` 而终止。

## 期望传播与混合约化节点（2026-11-03）

`ExpectationPropagationRule()` 节点的计数方式与信念传播节点相同：在其传入消息处计算
`local_free_energy`，并将其边计入每个变量的计数（`bp_degree` 同时计数两种规则，即 `graph.jl` 中的 `_cavity_rule`）。在 EP 不动点处，因子信念的边际在矩上匹配变量的 Gaussian 边际，而非精确匹配；同一表达式所对应的自由能以这些不动点为驻点：
`test/mixture_rules.jl` 数值检查这一表达式，并将固定信念梯度与重新收敛自由能的导数比较（`passing.md`）。默认驱动接受 EP 节点；穿过推断求导的路径（非对角耦合、`adjoint = :implicit`）与残差矩记录器仍只接受信念传播。盘的能量行（`_energy_row`）也接受 EP 节点，前提是行中每个节点都使用同一规则。

`MixtureReduction(M)` 节点会被所有能量路径拒绝（`_check_energy_edges`）。其不动点并不是任何我们能够命名的自由能的驻点；而且
Lenticulum 的局部自由能会将混合输入坍缩为其矩，若仍计算，得到的数值所描述的信念会不同于该节点发送的信念。

边际是 Gaussian 混合的信念传播图也无法使用 Bethe 自由能：
`variable_entropy` 对 Gaussian 混合没有对应方法，而 Gaussian 混合没有闭式熵。普通 BP 图中的隐变量混合因此有消息而无自由能；在 EP 节点上，其边际是 Gaussian，因此两者都有。

## 非其数据密度的学得关系（2026-11-04、LP-022）

`free_energy_gradient` 每会话警告一次，条件是：可学节点的因子
满足 `learns_unnormalised`（这是一个钩子，默认为 `false`；例如无 `output` 的 Lenticulum 约束因子和 AlgebraicFactors 的非归一 `ToricFactor`），没有冻结 `A`，并在
`DataFactor` 所观测变量上具有通道；在聚类节点内，它会通过接线检查聚类中的因子。这种因子在其残差中归一化，因此数据上的自由能可能在没有拟合的情况下下降（LP-022）。这只是警告，不是拒绝：拟合过程可以在自己的循环中保持系数固定。检测只覆盖来自
`DataFactor` 的数据。测试：Lenticulum `test/lp022.jl`。

自 2026-11-05 起，钩子还增加了逐通道形式
`learns_unnormalised(factor, observed)`（`observed` 指定 `DataFactor` 观测的通道）；默认只要任一通道被观测，就采用只接受一个参数的形式。`DEQFactor` 覆盖它，使其仅在状态被观测时触发。

## 元素类型进、元素类型出（P8、2026-11-18）

图自由能采用其各项的数值类型：消息全为 Float32 的图返回 Float32 的
`scalar_free_energy`，`factor_free_energies` 与 `variable_corrections` 的每部分也是 Float32 或精确零。此前每个总量都从 `0.0` 开始，而且四个 Float64 常数进入求和：`DataFactor`、`OptimiserFactor` 与空 `RelayFactor` 的零能量；点或平凡边际的零熵（与 1 阶变量的计数项）；类别熵的 `0 log 0`；以及 Gaussian
熵中的 `log(2π)`（`variable_entropy`、LenticulumCore 的
`support_entropy` 与 `logpartition`）。

现在的规则是：恒为零的项使用 `false`，即 Julia 的强加性零（对每个数类型
都满足 `false + x === x`，含对偶数），因此它不贡献类型；求和从 `false` 开始；实数项求和内部的零使用这些项的 `zero`；`log(2π)` 则使用它所加入的对数行列式的类型
`T` 中的 `LenticulumCore._log2π(T)`。类型上的计算对反向 AD 而言是常数。对调用方而言，这种零是 `Bool`，它们的和是 `Int`；它与 `0.0` 满足 `==`，但不满足
`===`。`scalar_free_energy` 返回其总量的 `float`，所以只含精确零的图会返回
`0.0`（评审，[[LP-058 Findings of the review of P8]]）。类别混合的熵在其所有分量提升后的类型中累加。

测试：`test/element_type.jl`；图中具有 2 阶的 Gaussian、类别和点边际，分别在
Float32 与 Float64 中构建，既逐节点计算，也作为含 3 个副本的盘计算（批行中每个因子、行项中每个变量）；Float32 总量与 Float64 在 `rtol = 1e-5` 内一致；还有评审的案例（只有零的图、混合类型的混合分布），以及在
ForwardDiff 与 Zygote 下对精度求 Gaussian 熵和对数划分的导数。

聚类节点直到 P32 都在 Float64 中计算（`cluster.md` 的“元素类型”一节）。未覆盖：Overlay 因子能量与混合能量、`MyceliumLearning` 的梯度驱动。此外，Lenticulum
的线性 Gaussian 因子对 Float32 参数发送 Float64 消息；P30 修复了这一问题（Lenticulum `gaussian.md` 的“元素类型”一节）。P30 还发现
`variable_free_energy` 将点的熵 `false` 取负后得到 Int `0`，且
`c * false` 在 `c` 为 Int 计数时也得到 Int `0`：两者现在都返回 `false`
（`_negate`、`_variable_term`）。

## 在变量处相遇的精确消息（I26、2026-11-20）

带精确关系（无噪声的 `HardConstraintFactor`、`SplitFactor`、
`ScaleShiftFactor`）时，消息是带硬方向的扩展 Gaussian 分布，Bethe 自由能的每一项是其精确关系上带噪声 $\varepsilon$ 的图在 $\varepsilon \to 0$ 时对应项的有限部分：相对于信念自身支撑上 Lebesgue 测度的熵（`variable_entropy` 是
`support_entropy`；因子会消去其腔输入的硬方向，见
`lib/Lenticulum.jl/src/hard_constraint.md` 的“自由能”一节）。那个有限部分之和只有在它舍去的发散部分相消时，才是带噪自由能的极限。每个变量至多有一条传入硬消息时它们会相消，否则不会：LP-070 的发现 1 中，$z \in \mathbb R^3$ 经两个斜投影精确观测，有限部分得到 6.005，而 $-\log Z = 6.983$。

**发散部分。**当 $\varepsilon > 0$ 时，传入变量 $v$ 的硬消息 $i$ 的精度为
$B_i P_i B_i^\top/\varepsilon + O(1)$，其中 $B_i$ 是其硬方向的标准正交基，
$P_i \succ 0$。在 $w$ 维子空间上，精度为 $M/\varepsilon$ 的 Gaussian 具有熵
$H_{\text{supp}} + D$，其中
$D = \tfrac w2 \log 2\pi e\varepsilon - \tfrac12\log\det M$（行列式在该子空间上）。

- 变量项 $(d_v - 1)\,H(b_v)$ 会舍去 $(d_v - 1)\,D_v$，其中 $M = \sum_i B_i P_i B_i^\top$ 位于 $W = \operatorname{span}[B_1 \dots B_p]$ 上。当 $B = [B_1 \dots B_p]$ 满列秩且 $P = \operatorname{diag}(P_i)$ 时，
  $\det_W(BPB^\top) = \det P \cdot \det(B^\top B)$。
- 因子的项恰好舍去其**腔**输入硬部分的发散熵
  $\sum_{v \in f} D^{\text{cav}}_{f,v}$，无论因子是什么：对
  `HardConstraintFactor`，带噪项是
  $\tfrac m2 + \tfrac m2\log 2\pi\varepsilon - H(b_f^\varepsilon)$，
  $b_f^\varepsilon$ 的精度在其退化子空间上的行列式（Schur 补）分解为
  $\det(\tilde G\tilde G^\top)\prod_v \det P^{\text{cav}}_{v}$，所以它自己的 $\tfrac12\log\det\tilde G\tilde G^\top$ 是剩下的部分；软因子的信念只沿其腔退化。

发消息 $i$ 的因子的腔持有其他硬消息，所以 $D^{\text{cav}}_i$ 包含
$\det P_{-i}\cdot\det G_{-i}$，其中 $G_{-i}$ 是去掉 $B_i$ 后 $B$ 的 Gram 矩阵（软邻居的腔持有全部 $p$ 条硬消息）。对 $d_v$ 个邻居求和后，$\varepsilon$ 与
$\det P$ 部分同 $(d_v - 1)D_v$ 相消，Gram 部分留下

$$
F_{\text{true}} - F_{\text{finite parts}} \;=\; -\tfrac12\Bigl[(p - 1)\log\det G \;-\; \sum_{i=1}^{p} \log\det G_{-i}\Bigr], \qquad G = B^\top B,
$$

在每个有 $p \ge 2$ 条硬消息的变量处都如此（$p = 2$ 时 $G_{-i} = 1$，所以夹角为
$\theta$ 的两个标量投影得到 $-\log\sin\theta$；正交硬消息得到 0；$p \le 1$
得到 0）。修正只依赖子空间，不依赖 $P_i$，因此只根据传入 $v$ 的消息计算：
将 `_hard_overlap` 加进 `_variable_term` 中变量的项（因此
`scalar_free_energy`、`variable_corrections` 与梯度耦合都有它）。推导按变量逐一进行，不使用树结构；因此，在环状图上，同样的计算也给出带噪图 Bethe 自由能的极限。

**计什么。**只统计来自信念传播与期望传播节点的消息（`bp_degree` 所计数的节点）。点消息（`DiracBelief`、`DataFactor` 钳）是钳制，不是极限：它不带发散部分（被钳制变量的熵为 0，其因子中会代入该点），因此不计入。被钉住的变量会被跳过。奇异的 $G$（沿公共方向的两条精确消息）对应无穷自由能 $\delta(0)$，并抛出 `ArgumentError`；因子项通常会先在其秩检查处抛出异常。是否奇异根据值用 LenticulumCore 的 `_eig_tol` 判定，$\log\det G$ 是对基进行的普通算术，这些基带 `hard_directions` 的常数秩切向（P4）：其消息遇到另一条精确消息的可学 `ScaleShiftFactor` 会改变角度，梯度也随之变化（已用 `ad = nothing`、ForwardDiff 与 Zygote 对照稠密证据检查；
先进行 2026-11-20 的探针，随后加入 `test/hard_overlap.jl` 测试）。

**发精确消息的因子的契约。**推导假设每个因子的项都以同样方式成为其带噪版本的有限部分：它会消去其腔的硬方向，且本身沿某些方向精确的因子会在腔所留下的自由部分上加其 Jacobian，即 $\tfrac12\log\det(\tilde G\tilde G^\top)$，其中 $\tilde G$
是其精确方程限制到腔支撑上后的结果（`HardConstraintFactor`、经它带硬输入的
`SplitFactor` 与 `ScaleShiftFactor`；这些是库中硬消息的唯一来源）。若因子发送硬消息但略去该 Jacobian，每当其腔沿斜方向变硬时，结果就会与正确值相差这个 Jacobian。测试夹具
`LinePrior`（`lib/Lenticulum.jl/test/split.jl`、LP-069 F8）是沿
$(1, -1)/\sqrt2$ 精确成立的先验，此前略去了它；加入重叠项后，其树得到 $-\log Z + \tfrac12\log 2$，它现在加上 $\log\lVert U^\top u\rVert$（2026-11-20）。

**盘子。**`_variable_row_term` 将一行的消息按块组合，但没有硬基；若一行中有两个或更多块持有硬方向的扩展 Gaussian 分布（`VectorBlock`），该行返回 `nothing`，这些变量改由逐变量路径计算。

**未做。**带硬分量的混合不计入（混合的 `_hard_basis` 是 `nothing`）；代价（每条硬消息需要一次特征分解，因子侧已承担）尚未测量。

## AD 后端矩阵（Q5）

2026-11-24 用 `lib/Mycelium.jl/test/ad_matrix.jl` 测量。

| Entry point | Zygote | ForwardDiff | Enzyme | Mooncake |
|---|---|---|---|---|
| `factor_message/P36Affine` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `local_free_energy/P36Affine` | pass | pass | pass | pass |
| `factor_message/ExposedFactor` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `local_free_energy/ExposedFactor` | pass | pass | right value, but writes into its fixture (broken, LP-090) | pass |
| `factor_message/RelayFactor` | pass | pass | pass | pass |
| `local_free_energy/RelayFactor` | broken: other | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `local_free_energy/LossFactor` | pass | pass | pass | pass |
| `local_free_energy/PriorFactor` | pass | pass | pass | pass |
| `factor_message/PriorFactor` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `factor_message/DataFactor` | pass | pass | pass | pass |
| `factor_message/OptimiserFactor` | pass | pass | pass | pass |
| `factor_message/TableFactor` | pass | pass | pass | pass |
| `factor_message/ClusterFactor` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | pass |
| `local_free_energy/ClusterFactor` | pass | pass | broken: mutation/unsupported construct | pass |
| `factor_message/OverlayFactor` | broken: other | pass | broken: mutation/unsupported construct | pass |
| `local_free_energy/OverlayFactor` | broken: other | pass | broken: mutation/unsupported construct | pass |
| `free_energy` | pass | pass | broken: mutation/unsupported construct | pass |
| `infer!` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `factor_message/LossFactor` | skip | skip | skip | skip |
| `local_free_energy/DataFactor` | skip | skip | skip | skip |
| `local_free_energy/OptimiserFactor` | skip | skip | skip | skip |
| `local_free_energy/TableFactor` | skip | skip | skip | skip |

中继、先验、数据、优化器与表行在适用处使用连续信念、观测或状态输入。
LossFactor 只吸收。DataFactor 与 OptimiserFactor 贡献常量局部能量，
TableFactor 没有独立的局部能量。

在暴露因子行中，Enzyme 在修改捕获数据后抛出
`UndefVarError: vaEltypes`。同一参数处的原始损失从
0.9808867755210209 变为 4.893179545200324。测试辅助器为每个后端隔离
测试夹具。隔离后的慢速层重跑中，Mooncake 与原始有限差分参考的检查通过。

拆分后默认矩阵花 3m46s。慢矩阵花 10m09s。

LP-113 ML-H2。带 detach 边的变量行过去会组合原始消息块，从而让切向通过。它们现在使用逐变量路径及其停止梯度。类别熵将零质量约定映射到对数概率上，并在此支撑数组上对每列进行归约。两条路径均由 `LP-113 ML-H2` 测试覆盖。

LP-113 ML-H8。标量盘路径过去把可变的轮次缓冲区用作状态。未被覆盖的因子写入缺失键时，Zygote 会失败。标量路径现在通过函数式状态树写入，并保留返回的键与值。
`LP-113 ML-H8` 比较使用空初始状态和传播返回状态时的梯度。

类别混合熵在进行 Shannon 归约之前，会在各分量共同所在的设备上对加权后的分量概率求和。该归约也支持反向 AD。
