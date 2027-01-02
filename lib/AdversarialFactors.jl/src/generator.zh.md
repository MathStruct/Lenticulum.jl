#implementation

> `NoiseSource` 与 `GeneratorFactor`：GAN 中 $z \sim q(z),\ x = G_\theta(z)$ 的那一半。两个小因子合起来填补了 `LenticulumCore` 声明过却一直空着的**两个**空位。

> 来源：代码：`generator.jl`、`open_model.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 1. 第一个 `SampleBelief`

`LenticulumCore.SampleBelief` 从一开始就存在——*"$\pi \in \mathcal{P}X$ 的一个粒子表示。只要没有共轭结构就退回的默认选择，而多数时候正是如此。"*但此前没有任何代码构造过它。项目中迄今的每个因子都返回 `DiracBelief` 或 `GaussianBelief`。

生成器正是为这种类型设计的用途，而一旦存在这种因子，后果立即显现：

```julia
combine(SampleBelief(...), SampleBelief(...))   # throws
```

这就是 `messages.md` §1 记录的主要缺口，不再是假设性的。绕过它的路径见 [[ratio]] §4。

## 2. 第一个 `pushforward`

`open_model.jl` 声明了 `forward`、`logdensity` 与 `pushforward`。本文件第一次实现第三个——`LenticulumCore.pushforward(f::GeneratorFactor, π, ps, st)`。

而它以有用的方式反驳了声明处所附的警告：

> *"这是两个昂贵的操作之一。计算 $c_*\pi$ 是边缘化，代价与精确求逆相当。"*

这对密度成立，但**对样本不成立**：将粒子集通过确定性映射推前只是 `map` 操作，其中没有任何积分。正是这种不对称性构成了隐式生成模型的全部吸引力，值得写成一条规则：

| 表示 | `pushforward` | `logdensity` |
|---|---|---|
| 密度 / 参数化 | 昂贵（边缘化） | 便宜 |
| **粒子** | **便宜（map）** | **不可用** |

隐式生成模型对应表中的最后一行。`isexact(::GeneratorModel) == true`，因为将粒子通过确定性映射传输不会引入任何近似——近似早已存在于粒子集中。

## 3. 权重穿过生成器保留

`pushforward` 保持带权 `SampleBelief` 的权重不变。这并不只是为了便利：确定性映射在粒子*索引*上是双射，所以重要性权重附着在索引上，且保持不变。这使得 [[ratio]] 因子可以应用在生成器下游，测试套件中有对应断言。

## 4. 实现中的困难

### 4.1 单一极性，且不是包装器的限制

`supported_polarities` 返回一个元素。对 $G_\theta$ 求逆就是 GAN 求逆问题；隐变量通道上的 `factor_message` 会抛出异常并指出该问题。

原因是结构性的而非实际的：**生成器没有残差。** `DEQFactor` 有 $r(x,z) = z - g(z,x)$，可以对任一变量求解（[[DEQ as a Relation]]）；生成器有 $x = G(z)$，没有需要求解的方程，只有一个需要计算的函数。所以“隐式生成模型”与“隐式学习器”指不同的东西——[[Three Senses of Implicit]]。

### 4.2 生成器的能量为零，这正是论文的论点

`energy` 返回 `0.0`。函数没有残差，所以每对 $(z, G(z))$ 都精确满足它，没有需要计入的惩罚。

这意味着生成器**不能从自己的自由能贡献训练**。全部信号来自一个单独的比较因子——这恰是 Mohamed 与 Lakshminarayanan 的论题：隐式模型必须*靠比较*而非靠似然学习（[[Implicit Generative Models]] §2）。这里的零不是占位实现；它是对问题本身的陈述。

### 4.3 `GeneratorFactor` 不采样；关键字已弃用

`GeneratorFactor` 不带 `nsamples` 也不带 `rng`：粒子数就是传入信念的粒子数，因为推前运算会对到达的粒子逐一应用映射，而随机流属于持有先验粒子云的 `NoiseSource`。若要求生成器在*没有*传入隐变量信念时发射样本，它不能退回使用自己的先验——它并不知道自己的先验是什么（[[Everything is a Factor]] 说先验是单独的因子）。

Q44 之前这两个关键字会被接受，其值也会被*存储*，却从未被读取。字段已删除；两个关键字仍会被接受并给出 `Base.depwarn`，`nsamples` 保留其正值检查，所以现有构造器不会因此失效。`test/lp114.jl` 检查弃用、被删除的字段，以及含三个粒子的信念经过传输后仍含三个粒子。

### 4.4 `NoiseSource` 每次调用都重新抽取

每次 `factor_message` 都从 RNG 抽取新的粒子集。单次扫掠下这是正确的；在迭代消息传递下，它意味着**图的隐粒子云每次扫掠都会改变**，所以什么都不会收敛，两次抽取之间的 `belief_distance` 没有意义。

对一次性生成用途这是对的。对任何迭代用途，样本必须冻结在第一次抽取——即采用公共随机数技巧，但目前尚未实现。

相关：[[ratio]]、[[AdversarialFactors]]、[[Implicit Generative Models]]、[[Three Senses of Implicit]]、[[GANs as Two Factors]]

## 条件点博弈与一致性（2026-10-26）

`y` 是 Dirac 隐变量观测时，`GeneratorFactor.free_energy` 与 `entropy` 返回标量零。`NoiseSource` 接受固定的 Dirac 抽取作为 `π`，不再次抽取即返回同一对零值。它们与既有的恒零逐点与局部能量一致。这是条件点记账，不是微分熵估计。其他参数取值会抛出 `ArgumentError`：粒子云没有提供密度/熵。

`test/conformance.jl` 对每个因子唯一的极性运行共享的默认透镜检查器。生成器的检验等式是 `x = 3z + 1`；噪声夹具注入确定性的单粒子抽取，所以重复调用不需要重置 RNG。噪声求逆仍返回 `SampleBelief`，而非 `DiracBelief`；测试并未因此重定义该 API。博弈/图一致性使用固定的 Dirac 抽取。随机粒子云的熵与两个经验粒子云的合并仍在此检查之外。

NoiseSource 点博弈要求 `nsamples=1`；即使给了 Dirac 抽取参数，也拒绝多粒子源。这防止对粒子云静默赋零熵。不支持的定义域上的行为有回归测试。

## 界与精确情形（2026-10-27，LP-009）

[[transport]] 加入精确的仿射高斯律与显式的非线性熵估计。这取代了早先“分布博弈熵缺席”的一揽子说法：当 `AffineGenerator` 是非奇异方阵，并且隐变量观测是非退化的高斯分布时，熵是输出高斯的 Lebesgue 熵（含 `log|det A|`），自由能是其相反数。输出先验必须缺席或是平凡的。逐点映射的能量保持为零；新的无条件熵可以依赖参数，所以“没有生成器目标能依赖自己的博弈贡献”这一早先断言只适用于条件点记账。仅最大化熵并不等于拟合输出似然。

默认的标准正态 NoiseSource 有精确的无条件熵，与 `nsamples` 无关；自定义采样器的分布律则未知。条件点博弈保持既有含义。图局部的高斯博弈和无条件源博弈使用新的精确律；遗留的粒子零贡献仍只表示前向记账，不是粒子微分熵。闭式检查见 `../test/transport.jl`，限制见 [[transport]]。

LP-113 ADV-H2 把标准正态 `NoiseSource` 上的 `TrivialBelief` 当作缺席消息。因此局部自由能包含无条件负熵。`test/lp113.jl` 分别比较空消息元组、显式 `nothing` 和 `TrivialBelief` 三种情况的结果。

## Neon 评审的发现，已修复（Q44，LP-114）

**ADV-M1——存储的 RNG 是共享状态。** 四个任务从同一个已设种子的 `Xoshiro` 抽取时，约 2/3 的抽取出现重复（证据测得 32 768 次抽取中有 10 917 次互异）。`NoiseSource` 现在带一把 `ReentrantLock`，包住每次 `dist(rng, dim, nsamples)` 调用，沿用 LP-111 的 `REDDiff` 模式：默认的 `Random.default_rng()` 是任务局部的、不加锁；显式存储的 RNG 改为串行访问，所以并发任务既不会丢失抽取，也不会重复抽取，代价是所有任务共享一条交错执行的随机流。`==`、`isequal` 与 `hash` 不把锁纳入考虑，流则按对象同一性比较，照旧。`test/lp114.jl` 让 4 个任务各执行 32 批、每批 256 次抽取，与串行参考结果比较，并检查相等/哈希契约。

**ADV-M2——`factor_message` 忽视了它的目标。** 源只有一个通道 `f.channel`；请求任何其他符号上的消息现在都会在抽取之前抛出 `ArgumentError`。该检查用一个一旦被调用就明确失败的 `dist` 测试，因此若执行到抽取，抛出的会是错误的异常。

**ADV-M3——文档字符串写错了默认值。** 它说 `dist = randn`；实际默认值是 `_std_normal`（每次抽取一个 `dim` 维向量，服从标准正态分布），它恰好给出精确熵律 `dim*(1+log(2π))/2`。文档字符串现在写明这一点，并写明自定义 `dist` 没有熵律，所以无条件博弈量会抛出异常。这是既有行为；`test/lp114.jl` 验证闭式结果与对 `dist = randn` 的拒绝。

**ADV-M4——粒子路径把原始样本传给只收向量的层，放入 `Vector{Any}` 缓冲区，并改动缓冲区。** 现在每个样本都像 Dirac 路径那样用 `_vec` 包装，所以标量样本会以单坐标向量到达只收向量的网络；遍历只需一次 `accumulate` 扫描来传递 Lux 状态（与 [[ratio]] 中 `_particle_logits` 使用的方式相同，`test/lp113.jl` 已在 Zygote 下对它求微分），不改动任何东西，并能推断粒子类型（对证据中的层，`@inferred` 给出 `SampleBelief{Vector{Vector{Float64}},Nothing}`）。对元组累加器使用递归同样类型稳定，但会按粒子数分别编译：处理 4000 个粒子时未能完成，而该扫描含编译共 0.3 s。输出收集到该类型一贯返回的 `Vector` 中。

**ADV-L1-unused-fields——见上文 §4.3。**

证据与决定：`scratch/q44-evidence/ANSWER.md`（ADV-*）；每个修复都在 `test/lp114.jl` 中有回归测试。
