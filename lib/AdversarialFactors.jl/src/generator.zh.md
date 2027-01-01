#implementation

> `NoiseSource` 与 `GeneratorFactor`：GAN 中 $z \sim q(z),\ x = G_\theta(z)$ 的那一半。
> 两个小因子，合起来填上 `LenticulumCore` 声明过、却从未
> 有东西占据的**两个**空位。

> 来源：代码：`generator.jl`、`open_model.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 1. 第一个 `SampleBelief`

`LenticulumCore.SampleBelef` 从一开始就存在——*"$\\pi \in \mathcal{P}X$ 的一个粒子表示。只要没有共轭结构就退回的默认选择，而多数时候正是如此。"*从未有东西构造过它。项目里迄今的每个因子都返回 `DiracBelief` 或 `GaussianBelief`。

生成器正是这个类型为之而设的东西，而一旦有了它，后果立刻出现：

```julia
combine(SampleBelief(...), SampleBelief(...))   # 抛出异常
```

这就是 `messages.md` §1 记录的主要缺口，不再是假设性的。绕过它的路径见 [[ratio]] §4。

## 2. 第一个 `pushforward`

`open_model.jl` 声明了 `forward`、`logdensity` 与 `pushforward`。本文件第一次实现
第三个——`LenticulumCore.pushforward(f::GeneratorFactor, π, ps, st)`。

而它以有用的方式反驳了声明处所附的警告：

> *"这是两个昂贵的操作之一。计算 $c_*\\pi$ 是边缘化，代价与精确求逆相当。"*

对密度为真。**对样本为假**：把粒子集推过一个确定性映射就是
`map`，哪里都没有积分。这个不对称性就是隐式
生成模型的全部魅力，值得写成一条规则：

| 表示 | `pushforward` | `logdensity` |
|---|---|---|
| 密度 / 参数化 | 昂贵（边缘化） | 便宜 |
| **粒子** | **便宜（map）** | **没有** |

隐式生成模型就是下面那行。`isexact(::GeneratorModel) == true`，因为把
粒子搬过确定性映射不引入任何近似——近似早在粒子集里了。

## 3. 权重穿过生成器保留

`pushforward` 把带权 `SampleBelief` 的权重原样带过去。这不是
便利：确定性映射在粒子*索引*上是双射，所以重要性权重
挂在索引上、不受影响。这使 [[ratio]] 因子可以施加在生成器的
下游，测试套件对此有断言。

## 4. 实现中的困难

### 4.1 单一极性，且不是包装器的限制

`supported_polarities` 返回一个元素。对 $G_\theta$ 求逆是 GAN-inversion 问题；
隐通道上的 `factor_message` 抛出异常并点名它。

原因是结构性的而非实际的：**生成器没有残差。**
`DEQFactor` 有 $r(x,z) = z - g(z,x)$，可以对任一自变量求解
（[[DEQ as a Relation]]）；生成器有 $x = G(z)$，没有可解的
东西，只有一个可求值的函数。所以"隐式生成模型"与"隐式学习器"指不同的东西——[[Three Senses of Implicit]]。

### 4.2 生成器的能量为零，这正是论文的论点

`energy` 返回 `0.0`。函数没有残差，所以每对 $(z, G(z))$ 都精确满足它，没有可收费的东西。

这意味着生成器**不能从自己的自由能贡献训练**。全部
信号来自一个单独的比较因子——这恰是 Mohamed 与
Lakshminarayanan 的论题：隐式模型必须*靠比较*而非靠
似然学习（[[Implicit Generative Models]] §2）。这里的零不是桩；它是问题本身的陈述。

### 4.3 `GeneratorFactor` 不采样；关键字已弃用

`GeneratorFactor` 不带 `nsamples` 也不带 `rng`：粒子数就是传入
信念的粒子数，因为推前就是对到达的东西做 map，而流属于
持有先验粒子云的 `NoiseSource`。被要求在*没有*传入
隐变量信念时发射的生成器不能退回自己的先验——它不知道先验
（[[Everything is a Factor]] 说先验是单独的因子）。

Q44 之前这两个关键字被接受且其值被*存储*却从未被读。
字段已删除；两个关键字仍被接受并给出 `Base.depwarn`，
`nsamples` 保留其正值检查，所以既有构造器不会破坏。
`test/lp114.jl` 检查弃用、被删除的字段，以及三个
粒子的信念仍以三个粒子搬运。

### 4.4 `NoiseSource` 每次调用都重新抽取

每次 `factor_message` 都从 RNG 抽取新的粒子集。单次扫掠下这是
正确的；在迭代消息传递下它意味着**图的隐粒子云每次
扫掠都变**，什么都不收敛，两次抽取之间的 `belief_distance` 没有意义。

对一次性生成用途这是对的。对任何迭代的东西，样本必须
冻结在第一次抽取——即公共随机数技巧，未实现。

相关：[[ratio]]、[[AdversarialFactors]]、[[Implicit Generative Models]]、
[[Three Senses of Implicit]]、[[GANs as Two Factors]]

## 条件点博弈与一致性（2026-10-26）

`y` 是 Dirac 隐变量观测时，`GeneratorFactor.free_energy` 与
`entropy` 返回标量零。`NoiseSource` 接受固定的 Dirac 抽取作为 `π`，
不再次抽取即返回同一对零。它们与既有的恒零逐点
与局部能量一致。这是条件点记账，不是微分熵估计。
其他参数抛出 `ArgumentError`：粒子云没有给定的密度/熵。

`test/conformance.jl` 对每个因子唯一的极性运行共享的默认透镜
检查器。生成器 oracle 是 `x = 3z + 1`；噪声夹具注入确定性的
单粒子抽取，所以重复调用不需要重置 RNG。噪声求逆仍返回 `SampleBelief`，
而非 `DiracBelief`；测试不重标该 API。博弈/图一致性用固定的
Dirac 抽取。随机粒子云的熵与两个经验粒子云的汇聚仍在此检查之外。

NoiseSource 点博弈要求 `nsamples=1`；即使给了 Dirac 抽取参数，也拒绝
多粒子源。这防止对粒子云静默赋零熵。不受支持域的行为有回归测试。

## 界与精确情形（2026-10-27，LP-009）

[[transport]] 加入精确的仿射高斯律与显式的非线性熵估计。
这取代了早先"分布博弈熵缺席"的一揽子说法：配方可逆方阵的
`AffineGenerator` 与正常的隐变量高斯观测时，熵
是输出高斯的 Lebesgue 熵（含 `log|det A|`），自由能是其相反数。输出
先验必须缺席/平凡。逐点映射能量保持为零；新的
无条件熵可以依赖参数，所以"没有生成器目标能依赖自己的博弈贡献"这一早先断言只适用于条件
点记账。单独的熵最大化不是拟合的输出似然。

默认的标准正态 NoiseSource 有精确的无条件熵，与
`nsamples` 无关；自定义采样律未知。条件点博弈保持既有
含义。图局部的高斯/无条件源博弈用新的精确律；遗留的
粒子零贡献仍只是前向记账，不是粒子微分
熵。闭式检查见 `../test/transport.jl`，限制见 [[transport]]。

LP-113 ADV-H2 把标准正态 `NoiseSource` 上的 `TrivialBelief` 当作
缺席消息。局部自由能于是含无条件的负
熵。`test/lp113.jl` 对空消息元组、显式 `nothing` 与
`TrivialBelief` 比较结果。

## Neon 评审的发现，已修复（Q44，LP-114）

**ADV-M1——存储的 RNG 是共享状态。**四个任务从同一个种子
`Xoshiro` 抽取时复制了流的约 2/3 的抽取（证据测得 32 768 中的 10 917 个
互异）。`NoiseSource` 现在带一把 `ReentrantLock`，包住每次
`dist(rng, dim, nsamples)` 调用，沿用 LP-111 的 `REDDiff` 模式：默认的
`Random.default_rng()` 是任务局部的、不加锁；显式存储的 RNG 被
串行化，所以并发任务不丢抽取也不复制，代价是一条
交错的流。`==`、`isequal` 与 `hash` 不算锁，流按
同一性比较，照旧。`test/lp114.jl` 以 4 任务 × 32 批 ×
256 次抽取对串行参考运行，并检查相等/哈希契约。

**ADV-M2——`factor_message` 忽视了它的目标。**源只有 `f.channel` 一个
通道；在任何其他符号上请求消息现在在抽取
之前抛出 `ArgumentError`。该检查配一个会大声失败的 `dist` 测试，
所以到达抽取会抛错误的异常。

**ADV-M3——docstring 写错了默认值。**它说 `dist = randn`；实际
默认是 `_std_normal`（每次抽取一个 `dim` 向量，标准正态），恰是给出
精确熵律 `dim*(1+log(2π))/2` 的那个。docstring 现在
写明这一点，并写明自定义 `dist` 没有熵律，所以无条件博弈
量抛出异常。既有行为；`test/lp114.jl` 固定闭式与对
`dist = randn` 的拒绝。

**ADV-M4——粒子路径把原始样本传给只收向量的层，缓冲进
`Vector{Any}`，并改动缓冲区。**现在每个样本都像 Dirac 路径那样用 `_vec`
包装，所以标量样本以单坐标向量到达只收向量的网络；遍历是
一趟穿线 Lux 状态的 `accumulate` 扫描（即 [[ratio]] 中
`_particle_logits` 所用的形状，`test/lp113.jl` 已在 Zygote 下对它
求微分），不改任何东西，并推断粒子类型（对证据中的层，`@inferred` 给出
`SampleBelief{Vector{Vector{Float64}},Nothing}`）。对元组
累加器的递归同样类型稳定，但按粒子数编译：4000 个
粒子没跑完，而该扫描含编译共 0.3 s。输出收集进该类型
一直返回的 `Vector`。

**ADV-L1-unused-fields——见上文 §4.3。**

证据与决定：`scratch/q44-evidence/ANSWER.md`（ADV-*）；每个修复都在
`test/lp114.jl` 中有回归测试。
