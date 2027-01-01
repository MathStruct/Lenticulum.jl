#implementation

> 从进入腔消息来的 Bethe 自由能、带读它们的因子的边方向守卫与逐变量熵计
> 数修正。

> 来源：代码：`free_energy.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

实现：
[Theorem 23](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22)
的图推广——Bethe 自由能、其计数、与逐因子分级分解。理论：[[Bethe Free
Energy]]。

## 公式

$$U = \sum_f U_f, \qquad H = \sum_f H_f - \sum_v (d_v - 1) H_v$$

**能量相加；熵需要计数修正。**那正是
[Proposition 18](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)
认出的不对称性、高一层再现——这就是本文件存在而非一行
`sum(local_free_energy, factors)` 的原因。单行是能量部分、它是对的；熵部
分是朴素实现弄错的东西。

## 值得断言的不变量

$$\texttt{total\_counting\_number(g)} \;=\; \sum_f 1 + \sum_v (1-d_v) \;=\; |F|+|V|-|E| \;=\; \chi(g)$$

树为 `1`、`L` 个环为 `1-L`。一个说记账多算了多少的整数。在测试中对
[[graph|`euler_characteristic`]] 断言、因为它是图与记账未漂移的最廉价检
查。

## 进入消息与允许的边方向

`messages_into` 返回变量到因子的腔消息、非完整变量边际。每个因子从其势与
那些消息形成自己的信念：

$$
b_a \propto f_a \prod_{i\in a} \mu_{i\to a}.
$$

在这里用边际会把因子的出向证据包括第二次。变量计数修正相反用完整变量边
际。

`uses_cavity(factor)` 默认 `false`。每个读其进入消息的
`local_free_energy` 实现必须以 `true` 覆盖、即使某消息缺席时它返回零。
`factor_free_energies` 中、这种因子的边在其局部求值前用
`absorbs(edge.direction)` 检查。`Emitting()` 抛出点名因子、通道与变量并
推荐 `Bidirectional()` 的 `ArgumentError`。`Absorbing()` 与
`Bidirectional()` 允许、包括其存储消息是 `nothing` 时。不读消息而返回常
量零的因子保持默认。检查不构造集合地扫既有边索引；错误文本只在失败时构
造。消息传递与调度不变。

`bethe_free_energy` 与图 `scalar_free_energy` 都调
`factor_free_energies`、所以全部三个图入口强制同一要求。直接
`local_free_energy` 调用没有图方向可检查。`chain_free_energy` 组合已求值
的项。

Mycelium testset "LP-014: cavity messages and edge directions" 检查三个
入口、诊断、允许边上缺失的消息、与不变的有向
DataFactor/RelayFactor/LossFactor 图。AlgebraicFactors 的 "LP-014: a
prior on an Emitting edge" 检查任一先验边方向的精确枚举边际、
Emitting-先验自由能的拒绝、与 Bidirectional 结果对 $-\log Z$。见
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 两种分解

| | `bethe_free_energy` | `chain_free_energy` |
|---|---|---|
| 形状 | 因子 + 计数修正 | 沿一个次序折的定理 23 |
| 依赖次序？ | 否 | **是** |
| 树上 | 精确 | 精确 |

每个信念是 `DiracBelief` 时它们一致——全部期望是求值、全部变量熵消失。
那是测试套件对手算 4.5 检查的区间。

## 实现困难

### 1. 定理 23 需要"下游"、而图没有

这是把论文搬到图上的真实缺口、非实现捷径。定理 23 在*下游*求逆下平均上
游损失；链上那无歧义、图上"下游"是**消息调度**的性质、非接线。两个调度
给同一总量的两个分解。

Bethe 是绕过它的标准方式——它里面没有次序。`chain_free_energy` 是为推理一
条具体消息路径提供的、docstring 说报告用哪个。

### 2. 变量熵需要显式信念表示

`DiracBelief` 与 `TrivialBelief` 贡献 `0.0`；类别信念与类别的混合用精确
Shannon 熵。`gaussian.jl` 加正常 Gaussian 熵。不支持的表示抛出。

Dirac 约定值得审视：点质量的微分熵是 $-\infty$、但它贡献的*修正项*取
零、理由是被钳的变量不携带自由位。那是 BP 对观测节点用的约定、它对、但
它是约定、被陈述而非推导。

没有变量熵不能算计数修正；不支持的信念表示抛出而非静默近似。

### 3. `chain_free_energy` 用单例包装器折

`compose_free_energy([Fs[i]], acc)` 传一个元素的样本向量、所以"下游求
逆下的期望"是单点求值。那对确定性（Dirac）推断精确、**否则退化**——它
静默算单样本均值的 $\sigma(\mathbb E[\cdot])$。

已记录、但这是文件里最弱的函数。忠实的实现需要下游求逆的实际样本、那
需要可采样的信念类型、与到处一样的障碍。

### 4. `LenticulumCore.scalar_free_energy` 被*扩展*、非遮蔽

第一版定义了 `Mycelium.scalar_free_energy`、测试套件立刻碰
`UndefVarError … two or more modules export different bindings with this name`。图与因子的标量自由能是同一概念的两个尺度；两个导出绑定会迫使每
个下游用户消歧。扩展是对的、多重分发使其免费。

项目中第三与第四次名字冲突（`Channel`、`precision` 是前两个）、这就是为
什么对 `Base` 与 `LenticulumCore` 的穷尽 `names()` 扫描现在是例程的一
部分、而非一次一个测试地发现。

### 5. 分级是嵌套的、算术假设它

`bethe_free_energy` 返回
`GradedEnergy((; factors = GradedEnergy(...), variables = ...))`——
叶子本身是 `GradedEnergy` 的 `GradedEnergy`。`LenticulumCore` 在
`GradedEnergy` 上的 `+`、`-`、`*` 正确递归、所以这工作、但它恰是
[[energy]] §2 警告的嵌套分级尴尬：名字来自折而非一步来自图。

这里名字*确实*一步来自图（因子名、变量名）、所以 `E_G = ⊕_f E_f` 分级
正确建。只有外层两向分裂是一个折。

相关：[[Bethe Free Energy]]、[[Scalar and Multivariate Energy]]、
[[energy]]、[[graph]]

> [!note] 梯度代码移走了（2026-11-10）
> 图的 `free_energy_gradient` 与 `parameter_step` 现在在
> `MyceliumLearning`（[[gradient]]）。下面关于参数训练的小节描述那段代
> 码；自由能本身、检查与信念钩子仍在此文件。

## 固定信念下的参数训练（LP-002、2026-10-26）

> [!note] 部分被 LP-020 取代（2026-11-01）
> 如最初写的、下面的导数保持*进入消息*固定。它现在保持每个因子的**信
> 念**固定、对实现 `factor_belief` 的因子；见下面的小节
> [Fixed beliefs, not fixed messages](#fixed-beliefs-not-fixed-messages-lp-020-2026-11-01)。

`free_energy_gradient(store, g, ps, st; ad)` 对每个标量化的局部自由能求
导并组装匹配 `ps` 的树。不可学因子得零子树。消息在 AD 外快照。Bethe 变
量修正在这个偏导数下是常数、所以结果是它们的和加那些修正的参数导数。与
报告相同的腔边验证适用。每个可学因子的
`_check_factor_ad(ad, factor, factor_state)` 验证在其局部导数前跑、用该
因子的状态子树。它拒绝带非空 Lux 状态的 SciML AD、并在进 AD 前报告缺失的
Enzyme Euler/RK4 runtime-activity 设置（见 [[neuralode]]）。
`parameter_step` 用同一图梯度检查。

`parameter_step(store, g, ps, st; ad, rule, optimiser_state)` 求值规则的
look-ahead 参数、取那个梯度、并对每个可学因子的展平向量应用
`rule_put`。它返回 `(ps_new, st_new, optimiser_state_new)`；Lux 状态在
look-ahead 参数处前进一次。Momentum/Nesterov 时把返回的优化器状态传下一
次调用。既有的 `OptimiserFactor` 仍在外部给定的梯度下操作暴露的参数线；
调度只做推断。没有给那些梯度的图 `train`/`learn` 驱动。

这是最小的训练驱动：按模型合适地交错推断与参数步。它既不穿过推断调度求
导、也不实现逐边耦合、参数共享、随机梯度估计器或冻结余切语义。
`ImplicitLayers/test/parameter_ad.jl` 学离散标量 ODE 的系数到其已知生成
值并检查 Nesterov look-ahead 公式、带 ForwardDiff、Zygote、Mooncake 与
Reverse 和 Forward 模式的 runtime-activity Enzyme。

## 固定信念、非固定消息（LP-020、2026-11-01）

**缺陷。**局部自由能 $F_c(\theta; \mu)$ 从进入消息重算因子信念
$b_c \propto f_\theta \prod_i \mu_{i \to c}$。消息固定时信念随 $\theta$
移动、导数捡起
$\partial_\theta\, \mathbb E_{b_c}[\log \prod_i \mu_i]$、它非零。
`test/lp020.jl` 的双变量树上那个导数是 $(-0.146, -0.441)$ 对真的
$(0.679, -1.383)$、带它的交替推断停在 $a = 0.754$ 而非最大似然的
$1.179$。见 [[LP-020 The fixed-message parameter gradient is not the
free-energy gradient]]。

**修复。**Bethe 自由能是信念与参数的函数、
$F(b, \theta) = \sum_c \bigl(\mathbb E_{b_c}[-\log f_{c,\theta}] - H(b_c)\bigr) + \sum_v (d_v - 1) H(b_v)$、
信念传播的不动点是它在归一与边际一致性约束下 $b$ 中的驻点
（Yedidia–Freeman–Weiss）。约束不含 $\theta$、所以由包络定理、不动点处
自由能的导数是固定信念处的偏导数：

$$
\frac{\mathrm d}{\mathrm d\theta} F(b^*(\theta), \theta) = \sum_c \mathbb E_{b^*_c}\bigl[-\partial_\theta \log f_{c,\theta}\bigr].
$$

变量熵消掉。`factors.jl` 中的两个钩子表达它：

- `factor_belief(factor, msgs, ps, st)` 以因子选择的某形式返回因子的信
  念。梯度在 AD 外求值它一次。
- `belief_free_energy(factor, b, ps, st)` 是那个固定信念处的
  $F_c(b, \theta)$、像 `local_free_energy` 一样分级、且在求值它的信念
  处与之相等。

`free_energy_gradient` 在固定信念处对 `belief_free_energy` 求导。不动点
的树上这是 $-\log p$ 的梯度。环状图上它是环状不动点处 Bethe 近似的梯
度、对着那个近似训练就是这个意思。

**实现。**Lenticulum 中（`src/gaussian.jl`、`FrozenGaussianBelief`）：
`GaussianFactor`（带可学噪声）、`GaussianPrior`（可学噪声）、
`LinearConstraintFactor`、`SwitchingConstraintFactor`（其冻结信念含结
果后验 $q$、所以 $A$、$b$ 与对数权都得到包络梯度）、与塌缩 Gaussian 复
合。每个都有仿射残差 $r = \sum_i R_i x_i + r_0$、所以一个函数建非点通
道的冻结联合 Gaussian。`belief_free_energy` 在当前参数下在其之下重算残
差的均值与协方差。

AlgebraicFactors 中（2026-11-02）：`ToricFactor`——其冻结信念是其状态
上的联合表（`ToricBelief`）——与一阶 `PolynomialFactor`——其冻结信念是
其自由坐标的联合 Gaussian（`PolynomialBelief`）；`toric.md` 与
`polynomial.md` 给公式、检查在
`lib/AlgebraicFactors.jl/test/lp020.jl`。

**它做不到什么。**
- 无 `factor_belief` 的因子保持固定消息导数。每条进入消息是点时（信念也
  是点）那是同一件事、一般不是。`uses_cavity` 且消息不全为点的因子警告
  一次。仓库中无钩子的可学因子是神经与扩散因子、其图用途是点消息。
  `PriorFactor` 无钩子也不需要：其信念与 `nlogp` 都不读参数、所以其参数
  导数两种方式都是零。
- 论证是关于**求和的**自由能。非线性的逐因子标量化改变信念传播不最小化
  的目标、固定信念导数于是不是它的梯度。
- 不动点必须在梯度求值的参数处。带 look-ahead 规则的 `parameter_step`
  如前在 look-ahead 参数与当前消息处求值。
- 非对角耦合与 `adjoint = :implicit` 穿过推断求导（[[gradient_couplings]]、
  [[graph_adjoint]]）且不变。`sample_gradient` 默认每样本用这个梯度
  （[[sampling]]）。

在 `test/lp020.jl` **检查**。四棵树上（上面的线性约束；带可学噪声的
Gaussian 因子与 Gaussian 先验；塌缩复合；切换约束）图梯度匹配收敛 Bethe
自由能的中心差分、每个扰动参数处重跑推断、带参考差分、ForwardDiff 与
Zygote 到 $10^{-6}$。`belief_free_energy` 等于冻结信念处的
`local_free_energy` 到 $10^{-12}$。线性约束上、带梯度步的交替推断现在收
敛到最大似然的 $a$。

**困难。**
1. 切换测试最初把 Gaussian 先验放在隐通道上。那个先验然后收到因子的
   Gaussian 混合消息、没有 Gaussian 因子的自由能接受混合（其熵无闭
   式）。测试改用 1 阶隐变量。其信念正常、因为 $A_x$ 可逆。
2. 连 1 阶变量的边际熵都被求值并乘计数 0。混合边际时那抛出。1 阶变量现
   在被跳过（`_variable_term`）。
3. Zygote 没有 `inv(::Cholesky)` 的规则。约束因子的固定信念能量用
   `inv(Symmetric(Q))`、如 Gaussian 因子已做的。
4. Mistral（vibe）对 diff 的有界评审未发现正确性缺陷。它做了一个改
   动：平凡与缺失的消息不是点、所以它们触发回退警告。

## 信念传播与平均场的合并自由能（2026-11-02）

[[L-SPEC-005 The Hybrid Free Energy]]。带 `MeanField()` 节点的图由
Riegler et al. (2013)、§III、式 (17) 评分、对论文检查
（arXiv:1112.0467v3）：

$$
F_{BP,MF} = \sum_{a \in A_{BP}} F_a(b_a) + \sum_{a \in A_{MF}} \mathbb E_{\prod_i b_i}[-\log f_a]
 + \sum_i \bigl(|N_{BP}(i)| - 1\bigr) H(b_i).
$$

- `factor_free_energies` 对平均场节点调
  `mean_field_energy(factor, marginals_into(s, g, f), ps, st)`：边际——其
  消息读的东西——而非腔。
- `counting_number(g, v) = 1 - bp_degree(g, v)`。邻居全是平均场节点的变量
  计 1、其完整熵、如朴素平均场。所以 `total_counting_number` 只在每
  个节点都在信念传播上时才是 Euler 特征。
- 梯度在固定边际处对 `mean_field_energy` 求导。混合消息的不动点处、
  $F_{BP,MF}$ 的驻点（他们的定理 2）、由与 LP-020 相同的包络论证这是收敛
  自由能的导数。
- `_check_energy_edges(g; mean_field = false)` 保持为信念传播写的路径上
  的拒绝：穿过推断求导的耦合与隐式伴随、与从腔消息记录残差矩的样本缓
  冲。腔边方向检查（LP-014）跳过读边际的平均场节点。

**困难。**在被求导函数内建边际乘积使 Zygote 追踪 `push!`。Lenticulum 的
ChainRulesCore 扩展把 builder 标为不可微：它只依赖梯度保持固定的边际。

在 Lenticulum 的 `test/mean_field_free_energy.jl` **检查**；数字在
L-SPEC-005。

## LP-011 实现（2026-10-27）

全对角驱动保留其固定腔导数（被固定信念的替代、LP-020）并现在掩码冻结坐
标。其他耦合用显式重放实现。`parameter_step` 应用 look-ahead 并只更新活
动坐标；全钉的因子没有优化器键。分数步作为第四条目返回其
GradientEstimate。因子自由能求值用带同样逐因子状态穿线的功能映射、所以
反向 AD 避免改变值数组。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不支持的组合在
[[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。


## 设备参数驱动（2026-10-27）

GPUArraysCore 扩展实现活动坐标的收集、替换、掩码与钉住、无宿主标量读
取。默认对角梯度与耦合重放用同一辅助器。CPU 辅助器保持原算术。设备参
数步把 GradientDescent/Momentum/Nesterov 系数转换到参数精度、即使默认
Float64 学习率也保持 Float32。优化器向量仍只含活动坐标。
`lib/ImplicitLayers.jl/test/device_arrays.jl` 中的测试检查闭式
Gaussian/Dirac 目标、切/冻行为、分数估计与实际 DEQ/ODE 因子计分。支持
的设备子集与其限制见 [[gradient_couplings]]。


## 批 C 图参数伴随（2026-10-28）

`free_energy_gradient` 与 `parameter_step` 转发 `damping` 并支持
`adjoint=:implicit`、`maxsweeps`、`tol`、`linear_solver=:dense` 或
`:gmres`（`:krylov` 是 GMRES 别名）、`linear_tol` 与 `linear_maxiter`。
默认保留局部全对角训练（自 LP-020 固定信念）与非对角图的有限重放。隐式
选入从空消息开始参考推断、其伴随 RHS 含局部损失与 Bethe 修正两者。得到
的树梯度有稠密 Gaussian 负对数划分 oracle；环状测试在每个扰动处重收敛
Bethe 目标。方程、代价、切、CPU/空消息状态限制与残差检查见
[[graph_adjoint]]。

Flooding/残差/阻尼的有限导数及其实现调度语义在 [[gradient_couplings]]
中规定、在 `test/graph_adjoint.jl` 与
`test/graph_adjoint_devices.jl` 中测试。原生 Enzyme/Mooncake 重放仍被拒
绝；复现器与后端发现记录在 LP-002。

## 绑定参数（2026-11-02）

`free_energy_gradient` 每参数键返回一个条目（`parameter_keys(g)`）。被多
个节点读的键如前在 AD 外求每个节点的项（其信念、其平均场边际、或无
`factor_belief` 因子的其消息）并在一次 AD 调用中对它们的标量和求导
（`_gradient_item`、`_tied_scalar`）；一个节点如前求导。
`parameter_step` 每键保持一个优化器状态。`factor_free_energies` 仍每节
点报告一个能量、以节点名为键、按键穿状态。`scalar_free_energy` 把同样
的项作为向量求和（`_factor_terms`）、所以它不建每节点一个字段的类型——
那对每个盘尺寸重编译（`plates.md`）。在 `test/plates.jl` 中对分开图梯度
的和检查。耦合驱动对整个 `ps` 求导、绑定条目无需改动地求和。

## 盘上的批能量（2026-11-03）

带消息块（`blocks.md`、[[L-ADR-0010 Plates get batched message
blocks]]）、进入消息为块的盘因子行一次调用求值：`_factor_terms` 与
`scalar_free_energy` 用 `local_free_energies(factors, msgs, ps, st)`、
`free_energy_gradient` 给行一项——`factor_beliefs` 上的 `_beliefs_scalar`
（AD 外求值）与 `belief_free_energies`（被求导）。行由
`_energy_rows` 找：一个键上的信念传播节点、以一种通道次序的块行中的
边、副本 $i$ 在列 $i$、无 detach。变量行的 Bethe 项是其边际块的熵
（`_variable_terms_rows`）。无行的 store（耦合驱动的重放、或从向量建
的）不变地走逐节点路径、这也保持该路径对 Zygote 无改变。行上的标量和
是具体类型因子向量的函数、所以 `scalarisation` 不逐节点分发。在
`test/plates.jl` 中对逐边相同消息测试；计时在 `blocks.md`。

自 2026-11-15（I21）行保持在图中（`FactorGraph.energy_rows`）连同为其找
到的 store 块布局、只对另一布局的 store 再找：它们依赖图与布局、不依赖
消息、找它们是 3 000 个 regime 因子的盘上 `fit_em` 的 14 %（一次调用
1.3 ms、每次迭代几次调用）。图不原地编辑（编辑建新图）、布局先按同一
性、再按值比较。测试：Lenticulum `test/regime_plate.jl`、"energy rows
kept per store layout"。


### 块行上的 Zygote（P20、2026-11-16）

块行 store 上 `scalar_free_energy` 对 `ps` 的 `Zygote.gradient` 失败、而
逐边持有相同消息时工作。Mistral 2026-11-11 的评审在 `_row_scalar` 的
`sum(...; init = 0.0)` 处找到它、ChainRules 对它无规则。修它又显出三个
障碍、逐个遇到：覆盖节点的掩码被原地写（`covered[row.fids] .= true`）、
变量行的熵建类型化索引向量（`_variable_row_term`）、与每个因子类型的批
`local_free_energies` 填数组（默认写进 `Vector{Any}`、Gaussian 先验的
`factor_beliefs` push、`_blockdiag` 填零矩阵）。

- `_row_scalar` 是 `sum(map(...))`；行至少一个因子。
- 掩码由 `_mark!` 写、`_variable_terms_rows` 是 `@non_differentiable`：
  它只读不依赖 `ps` 的 store 块、AD 内从消息向量建的 store 无块行。
- 行的标量能量经 `_row_scalar_energy`、其 `rrule`
  （`MyceliumChainRulesCoreExt`）保持批 primal 并让调用方的 AD 穿过
  `_columns_scalar`：同一能量逐副本、各在其列上穿过 `local_free_energy`、
  AD 外切。每个副本得到进入状态、行上为空（`_check_tied_state`；未绑定行
  只在每键状态为空时）。无切向到达消息、因子或状态。

那是固定消息处的导数、ForwardDiff 算的。第一版取了
`free_energy_gradient` 的包络论证（`rrule` 对冻结 `factor_beliefs` 的
`belief_free_energies` 求导）。因子分析盘上它与
`free_energy_gradient` 一致到 2e-16、与 ForwardDiff 差 0.78、在收敛消息
处与其外（scratch 脚本、未留）。两个梯度是不同的量（LP-020）、规则必须
给出它附着的函数的导数、所以那版被丢弃。

它做不到什么。反向 pass 是逐副本代码、所以它只与因子的
`local_free_energy` 一样可微。`LinearConstraintFactor` 与带 EP 位置的切
换因子原先不行（原地 `_blockdiag`、`push!` 与 `inv(::Cholesky)`）；自
P23 行了（Lenticulum `constraint.md`、"Zygote through the cavity free
energy"；`test/zygote_cavity.jl`、与 `test/plates.jl` 中块上与逐边的两个
盘）。它假设因子的批 `local_free_energies` 等于其逐副本能量之和、测试对
Gaussian 先验与观测切换因子检查（块上的 ForwardDiff 是 oracle）。聚类
regime 盘上值一致（到 1e-14、scratch 探针）、但没有梯度可比较：
Zygote（`push!`）与 ForwardDiff（`Float64(::Dual)`）都不取那个自由能、逐
边如块上（P24、Lenticulum `test/regime_plate.jl` 中的 `@test_broken`）、
而 `free_energy_gradient` 经固定信念能量取。反向 pass 每副本花一次
`local_free_energy`、非一次批调用。

测试：Lenticulum `test/plates.jl`、"Zygote through the free energy on
message blocks (P20)"（带学得噪声的先验的随机盘、对块上的 ForwardDiff
与逐边的 Zygote）与 "Plates of switching factors on message blocks" 的观
测切换盘。改动前切换 testset 以 `_row_scalar` 的 `MethodError` 停。

## 期望传播与混合约化节点（2026-11-03）

`ExpectationPropagationRule()` 节点像信念传播节点一样计数：其进入消息处的
`local_free_energy`、及其边在每个变量的计数中（`bp_degree` 数两种规
则、`graph.jl` 的 `_cavity_rule`）。EP 不动点处因子信念的边际在矩上而
非精确地匹配变量的 Gaussian 边际、同一表达式是不动点为其驻点的自由能：
`test/mixture_rules.jl` 数值检查它、固定信念梯度对重收敛自由能的导数
（`passing.md`）。默认驱动接受 EP 节点；穿过推断求导的路径（非对角耦
合、`adjoint = :implicit`）与残差矩记录器仍只接受信念传播。盘的能量行
（`_energy_row`）也接受 EP 节点、当行中每个节点有同一规则时。

`MixtureReduction(M)` 节点被每个能量路径拒绝
（`_check_energy_edges`）。其不动点不是我们能命名的自由能的驻点、且
Lenticulum 的局部自由能把混合输入塌缩到其矩、所以数字描述的是别的信念
而非节点发送的。

边际是 Gaussian 混合的信念传播图的 Bethe 自由能也不可用：
`variable_entropy` 对 Gaussian 混合没有方法、它无闭式熵。普通 BP 图上的
隐混合所以有消息而无自由能；EP 节点上其边际是 Gaussian、两者都有。

## 非其数据密度的学得关系（2026-11-04、LP-022）

`free_energy_gradient` 每会话警告一次：可学节点的因子
`learns_unnormalised`（钩子、默认 `false`；无 `output` 的 Lenticulum 约束
因子、AlgebraicFactors 的非归一 `ToricFactor`）且无冻结 `A`、并有
`DataFactor` 观测的变量上的通道；聚类节点内它经接线看聚类的因子。这种因
子在其残差中归一、所以数据上的自由能可以不拟合地下降（LP-022）。它是警
告、非拒绝：拟合可以自己的循环保持系数固定。检测只覆盖来自
`DataFactor` 的数据。测试：Lenticulum `test/lp022.jl`。

自 2026-11-05 钩子还有逐通道形式、
`learns_unnormalised(factor, observed)`（`DataFactor` 观测的通道）、默
认任一通道被观测时为一参数形式；`DEQFactor` 覆盖它只在状态被观测时触
发。

## 元素类型进、元素类型出（P8、2026-11-18）

图自由能在其项的数类型中：消息全为 Float32 的图给 Float32 的
`scalar_free_energy`、`factor_free_energies` 与 `variable_corrections` 的
每部分是 Float32 或精确零。之前每个总量从 `0.0` 开始、四个 Float64 常数
进入和：`DataFactor`、`OptimiserFactor` 与空 `RelayFactor` 的零能量；点
或平凡边际的零熵（与 1 阶变量的计数项）；类别熵的 `0 log 0`；与 Gaussian
熵中的 `log(2π)`（`variable_entropy`、LenticulumCore 的
`support_entropy` 与 `logpartition`）。

规则现在是：恒为零的项是 `false`、Julia 的强加性零（每个数类型
`false + x === x`、含对偶数）、所以它不贡献类型；和从 `false` 开始；实
项的和内部的零是那些项的 `zero`；`log(2π)` 是它加到的对数行列式的类型
`T` 中的 `LenticulumCore._log2π(T)`。类型上的计算对反向 AD 是常数。对调
用方的后果：这种零是 `Bool`、它们的和是 `Int`；它 `==` 于 `0.0` 但不
`===`。`scalar_free_energy` 返回其总量的 `float`、所以只有精确零的图给
`0.0`（评审、[[LP-058 Findings of the review of P8]]）。类别混合的熵
在其全部分量提升的类型中累加。

测试：`test/element_type.jl`、带 2 阶 Gaussian、类别与点边际的图、在
Float32 与 Float64 中建、逐节点与作 3 副本的盘（批行中每个因子、行项中
每个变量）；Float32 总量与 Float64 一致到 `rtol = 1e-5`；还有评审的案例
（只有零的图、混合类型混合）与精度下 Gaussian 熵与对数划分的导数在
ForwardDiff 与 Zygote 下。

聚类节点直到 P32 都在 Float64 中计算（`cluster.md`、"Element type"）。
未覆盖：overlay 与混合能量、`MyceliumLearning` 的梯度驱动。且 Lenticulum
的线性 Gaussian 因子对 Float32 参数发 Float64 消息；P30 修了那
（Lenticulum `gaussian.md`、"Element type"）。P30 还发现
`variable_free_energy` 把点的熵 `false` 取负成 Int `0`、且
`c * false` 带 Int 计数也是 Int `0`：两者现在返回 `false`
（`_negate`、`_variable_term`）。

## 在变量处相遇的精确消息（I26、2026-11-20）

带精确关系（无噪声的 `HardConstraintFactor`、`SplitFactor`、
`ScaleShiftFactor`）时消息是带硬方向的扩展 Gaussians、Bethe 自由能的每项
是其精确关系上带噪声 $\varepsilon$ 的图当 $\varepsilon \to 0$ 时该项的
有限部分：相对信念自己支撑上 Lebesgue 测度的熵（`variable_entropy` 是
`support_entropy`；因子替换掉其腔输入的硬方向、
`lib/Lenticulum.jl/src/hard_constraint.md`、"Free energy"）。那个有限部分
之和只在它丢掉的发散部分相消时是带噪自由能的极限。每条进变量的硬消息
至多一条时它们相消、否则不：LP-070、发现 1、发现 $z \in \mathbb R^3$ 经
两个斜投影精确观测给 6.005 而 $-\log Z = 6.983$。

**发散部分。**$\varepsilon > 0$ 处进变量 $v$ 的硬消息 $i$ 有精度
$B_i P_i B_i^\top/\varepsilon + O(1)$、$B_i$ 是其硬方向的正交归一基、
$P_i \succ 0$。$w$ 维子空间上精度 $M/\varepsilon$ 的 Gaussian 有熵
$H_{\text{supp}} + D$、
$D = \tfrac w2 \log 2\pi e\varepsilon - \tfrac12\log\det M$（行列式在该子
空间上）。

- 变量项 $(d_v - 1)\,H(b_v)$ 丢 $(d_v - 1)\,D_v$、$W =
  \operatorname{span}[B_1 \dots B_p]$ 上 $M = \sum_i B_i P_i B_i^\top$。
  满列秩的 $B = [B_1 \dots B_p]$ 与 $P = \operatorname{diag}(P_i)$ 时、
  $\det_W(BPB^\top) = \det P \cdot \det(B^\top B)$。
- 因子的项恰好丢其**腔**输入硬部分的发散熵
  $\sum_{v \in f} D^{\text{cav}}_{f,v}$、无论因子是什么：对
  `HardConstraintFactor` 带噪项是
  $\tfrac m2 + \tfrac m2\log 2\pi\varepsilon - H(b_f^\varepsilon)$、
  $b_f^\varepsilon$ 的精度在其退化子空间上的行列式（Schur 补）分解为
  $\det(\tilde G\tilde G^\top)\prod_v \det P^{\text{cav}}_{v}$、所以它自
  己的 $\tfrac12\log\det\tilde G\tilde G^\top$ 是剩下的；软因子的信念只沿
  其腔退化。

发消息 $i$ 的因子的腔持有其他硬消息、所以 $D^{\text{cav}}_i$ 有
$\det P_{-i}\cdot\det G_{-i}$、$G_{-i}$ 是无 $B_i$ 的 $B$ 的 Gram 矩阵
（软邻居的腔持有全部 $p$ 个）。对 $d_v$ 个邻居求和、$\varepsilon$ 与
$\det P$ 部分对 $(d_v - 1)D_v$ 相消、Gram 部分留下

$$
F_{\text{true}} - F_{\text{finite parts}} \;=\; -\tfrac12\Bigl[(p - 1)\log\det G \;-\; \sum_{i=1}^{p} \log\det G_{-i}\Bigr], \qquad G = B^\top B,
$$

在每个有 $p \ge 2$ 条硬消息的变量处（$p = 2$ 时 $G_{-i} = 1$、所以角
$\theta$ 处两个标量投影给 $-\log\sin\theta$；正交硬消息给 0；$p \le 1$
给 0）。修正只依赖子空间、不依赖 $P_i$、所以只从进 $v$ 的消息计算：
`_hard_overlap`、加进 `_variable_term` 中变量的项（所以
`scalar_free_energy`、`variable_corrections` 与梯度耦合都有它）。推导逐
变量、不用树结构：环状图上它也是带噪图 Bethe 自由能的极限。

**计什么。**只信念传播与期望传播节点的消息（`bp_degree` 数的节点）。点消
息（`DiracBelief`、`DataFactor` 钳）是钳、非极限：它不带发散部分（被钳
变量熵 0、其因子替换点）、不被计。被钉的变量被跳过。奇异的 $G$（沿公共
方向的两条精确消息）是无穷自由能、$\delta(0)$、抛 `ArgumentError`；因子
项通常在其秩检查上先抛。奇异性在值上以 LenticulumCore 的 `_eig_tol` 决
定、$\log\det G$ 是基上的普通算术、它们带 `hard_directions` 的常数秩切向
（P4）：其消息遇到另一条精确消息的可学 `ScaleShiftFactor` 移动角、梯度跟
随它（对稠密证据用 `ad = nothing`、ForwardDiff 与 Zygote 检查；
2026-11-20 的探针、然后 `test/hard_overlap.jl`）。

**发精确消息的因子的契约。**推导假设每个因子的项以同样方式是其带噪版本
的有限部分：它替换掉其腔的硬方向、且本身沿某些方向精确的因子在腔留自由
的上加其 Jacobian、$\tfrac12\log\det(\tilde G\tilde G^\top)$、$\tilde G$
是其精确方程限到腔支撑上的（`HardConstraintFactor`、经它带硬输入的
`SplitFactor` 与 `ScaleShiftFactor`；这些是库中硬消息的唯一来源）。发硬消
息而略去那个 Jacobian 的因子在其腔沿斜方向硬时偏它。测试 fixture
`LinePrior`（`lib/Lenticulum.jl/test/split.jl`、LP-069 F8）、沿
$(1, -1)/\sqrt2$ 精确的先验、曾略去它；带重叠项其树给 $-\log Z +
\tfrac12\log 2$、它现在加 $\log\lVert U^\top u\rVert$（2026-11-20）。

**盘子。**`_variable_row_term` 把一行的消息作为块组合、无硬基；两个或更
多块持硬扩展 Gaussians（`VectorBlock`）的行返回 `nothing`、逐变量路径算
那些变量。

**未做。**带硬分量的混合不被计（混合的 `_hard_basis` 是 `nothing`）；代
价（每硬消息一次特征分解、因子已付）未测。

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

中继、先验、数据、优化器与表行在适用处用连续信念、观测或状态输入。
LossFactor 只吸收。DataFactor 与 OptimiserFactor 贡献常量局部能量、
TableFactor 无独立局部能量。

暴露因子行中、Enzyme 在改捕获数据后抛
`UndefVarError: vaEltypes`。同一参数处的 primal 损失从
0.9808867755210209 变到 4.893179545200324。测试辅助器为每个后端隔离
fixture。隔离的慢档重跑通过了对原始有限差分参考的 Mooncake 检查。

拆分后默认矩阵花 3m46s。慢矩阵花 10m09s。

LP-113 ML-H2。带 detach 边的变量行曾组合原始消息块、那让切向通过。它们
现在用逐变量路径及其 stop-gradient。类别熵把零质量约定映射到对数概率上
并在其支撑数组上约简每列。两条路径由 `LP-113 ML-H2` 覆盖。

LP-113 ML-H8。标量盘路径曾把可变的轮缓冲用作状态。未覆盖因子写缺失键
时 Zygote 失败。标量路径现在用功能状态树写、并保留返回的键与值。
`LP-113 ML-H8` 比较空初始状态与传播返回状态的梯度。

类别混合熵在 Shannon 约简前在它们的公共设备上加权分量概率求和。该约简也
支持反向 AD。
