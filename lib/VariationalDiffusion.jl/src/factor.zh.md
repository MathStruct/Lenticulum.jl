#implementation

> `DiffusionFactor`：[[ImplicitREDDiff]] 的选择矩阵不再是记号、而成为
> `LenticulumCore.Polarity` 的那个点。

> 来源：代码：`factor.jl`、`gaussian.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 图自由能的边方向

`DiffusionFactor` 对每个 prox 后端声明 `Mycelium.uses_cavity == true`：其局
部自由能读消息以选极性、组装证据并跑 prox。图自由能求值以 `ArgumentError`
拒绝附接的 `Emitting()` 边；若该通道也必须发消息请用 `Bidirectional()`。被
允许边上缺失的消息保留既有局部行为。见 [[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. P 从极性导出，不是配置

笔记要求对角选择矩阵满足
$P_{in}+P_{out}+P_{latent} = \mathrm{Id}$ 与
$P = \rho_{in}P_{in}+\rho_{out}P_{out}+\rho_{latent}P_{latent}$。这一切在
`LenticulumCore.channels` 里已经存在：

| `ImplicitREDDiff.md` | `LenticulumCore` |
|---|---|
| $P_{in}$ | 带 `Observed()` 的通道 |
| $P_{out}$ | 带 `Unobserved()` 的通道 |
| $P_{latent}$ | 带 `Latent()` 的通道 |
| $P_{in}+P_{out}+P_{latent}=\mathrm{Id}$ | `ispartition`，由 `NamedTuple` 保证 |
| $\rho_{in},\rho_{out},\rho_{latent}$ | `channel_precision(p, name)` |
| $\rho_{in}=\infty$ | `default_precision(Observed()) == Inf` |

所以 `precision_vector(f, p)` 是对极性的一次*读取*，因子自己没有相关配置。
通道按声明次序铺满一个 $\mathbb{R}^n$，`blockranges` 返回索引范围——对角
0/1 矩阵是写区间的浪费方式。

注意默认往哪边倒：**硬钳制是默认、软钳制要选入。**这是对的——观测就是证据，
除非你另说——且这是 `LenticulumCore` 的选择，免费继承。

## 2. 联合状态一个网络

`predictor` 是覆盖整个 $\mathbb{R}^n$ 的 `NoisePredictor`，不是每通道一
个。这才使它成为**关系**而非一捆条件分布：扩散模型知道全部通道的联合分布，
所以任意子集可从任意其余子集修补。每通道的模型做不到，且会是穿戏装的显式学
习器。

## 3. 完整列表与惰性遍历

`supports_polarity` 接受通道上每个至少含一个 `Unobserved()` 通道的
Observed/Unobserved/Latent 指派。$n$ 个通道有 $3^n - 2^n$ 个这样的指派：
减去只用 Observed 与 Latent 的。

`supported_polarities` 到四个通道为止列出全部（至多 65 项）。原来的单目标/
其余全观测项在最前，按通道次序。其余按 `polarities(f)`：角色循环
Observed、Unobserved、Latent，第一通道变得最快。四个通道以上该列表抛
指向 `supports_polarity` 与惰性 `polarities` 迭代器的 `ArgumentError`。后者
避免物化指数集，但完整遍历仍是指数时间、且因指派类型互异而类型不稳。

`hasnopolarity(f)` 永远为假；`isunidirectional(f)` 恰在元数一处为真。这些
谓词不枚举。其他因子保留 core 的基于列表的默认。需要完整急切列表的调用方
必须留在上限内。Mycelium 的 `resolve_polarity` 从可用消息构造逐目标指派、
`check_legal` 用谓词测试它；这些操作不需要列表。

`invert` 与 `likelihood_message` 返回所有未观测块上的联合信念，按通道次序
拼接。点消息从 prox 解中选那些坐标。Gaussian 与混合消息把同一全状态构造边
际化到那些坐标；隐块被省略。`factor_message(f, target, …)` 仍返回单个目标
块。联合先验点按同一次序拆分；较短的点在装得进每个目标时保留既有的共享块
约定。单通道上的进入点优先。

对隐式求解器，似然消息在所选目标坐标上除掉对角锚。扩散先验保留。Gaussian
可以是非正常的；除后变非正常的混合分量抛出，因为其归一化权将无定义。见
[[implicit_factor]] §5 与 §7。

## 4. `energy` 签名又不合适

`LenticulumCore.energy(factor, x, a, y, ps, st)` 取 AutoBayes 的
$X\times\llbracket c\rrbracket\times Y$ 拆分。本因子需要完整状态 `x`、参考
$x_0$、**以及极性**（因为 $P$ 依赖它），所以这里的方法把 `a` 读作极性——用
隐变量槽携带不是隐值的的东西。

这难看，且与 `constraint.md` §3 从非因果侧记录的是*同一个*不匹配：core 的
`energy` 签名假设因果因子、其 $X$/$Y$ 拆分先于 `energy` 调用固定。两个独立
的因子族现在都撞上它，这时它不再是怪癖而是接口缺陷。**记录、未修**——该
签名被 `Mycelium` 与 `Lenticulum` 使用，为两个调用方改它是
`LenticulumCore` 的决定。

## 5. 实现困难

### 5.1 消息是后验，不是似然

本项目其他每个因子都从 `factor_message` 返回除掉先验的*似然*，否则度 $d$
的变量会把先验数 $d$ 次（`gaussian.jl` 的 `invert` 文档串明说这一点）。

**扩散因子除不掉它的先验。**先验是神经网络；没有可用的减法。所以只要目标
变量度 > 1 该消息就重复计数。

> [!warning] 度 1 处正确，其余处近似
> 通常的反问题设置——一个扩散先验、一个量测——是度 1、没问题。把两个扩散
> 因子放到一个变量上，各自都会重新主张自己的先验。没有东西检测这一点。

### 5.2 Dirac 消息支配它遇到的一切

忠实于 RED-Diff 的 $\sigma\to0$ 族，`invert` 返回 `DiracBelief`。但
`Mycelium.combine` 给 Dirac 对任何其他信念**绝对优先**（它是
$\Lambda\to\infty$ 极限）。所以图中的扩散因子不与邻居协商——它覆盖它们，两
个在一个变量上不一致的扩散因子抛"contradictory hard clamps"错误而非取平
均。

修复是论文自己的推广情形：保持 $\sigma > 0$、返回有限精度的
`GaussianBelief`。RED-Diff 的 Section 3 推导了它；实验把它丢了。这里做它需
要内循环中的方差更新，是本文件最有价值的缺失件。

### 5.3 自由能代理

`local_free_energy` 重跑 prox 并在解处求值 `(clamp, score)`。

- RED-Diff 下结果是**随机的**，所以 `Mycelium` 中跨迭代比较会看到噪声。固
  定节点求解器求值确定性求积。
- `score` 加项扮演 Bethe 和中 $-H(b_c)$ 的角色，但它*不是* $b_c$ 的熵：$b_c$
  是 Dirac、其微分熵是 $-\infty$。该替换沿 vault 把得分匹配项读作熵的第
  一种读法（因为它依赖学得的分布而非数据点）；该读法在 [[The Implicit
  Diffusion Factor as a Statistical Game]] §2 中被修订（它是先验博弈的能
  量）。无论哪种读法它都**不是** Bethe 公式的 $H$。

所以 [[Bethe Free Energy]] 的计数修正不像适用于 `GaussianFactor` 那样适用
于本因子，且把两者混进一张图得到的不对任何东西是 $-\log p(y)$。

### 5.4 在 `local_free_energy` 里跑 prox 贵且重做工作

求逆通常刚被 `factor_message` 算过；`local_free_energy` 再跑一次，因为消息
存储保留信念而非 prox 收敛到的内部状态。把解缓存在 `st` 上是显然的修复，
未做。

### 5.5 缺失点用零参考

没有进入点或先验点的通道给 $x_0$ 贡献零。非零精度下这把通道锚到零，包括默
认的未观测/隐精度一。零精度下参考被忽略。不想要零锚时请给点或把精度设为
零。

相关：[[schedule]]、[[predictor]]、[[reddiff]]、[[The Diffusion Factor]]、
[[Channels and Polarity]]、[[Implicit Learners]]、[[Bethe Free Energy]]

## LP-008/009 范围（2026-10-26）

不加任何 Definition 20 博弈方法。选项 1 无法从当前的 `(clamp, score)`图目标
给出诚实的熵：`score` 是去噪代理，不是被推断信念的熵。图方法还从缺失通道重
构极性、以平凡先验运行，丢失显式请求的博弈的精度与先验拆分。固定求积使值可
复现；它不修复任一语义缺口。REDDiff 还在每次调用上重抽目标。

`test/conformance.jl` 含带显式 `game_gap` 的共享默认透镜检查器。它覆盖全部
五个被接受的二元指派与一元点极性。对各向同性单位 Gaussian，时间 `t` 处一个
零噪声节点给精确线性场 `g(z) = c z`，`c = λ σ(t)^2`。其势是
`c ||z||²/2`，所以该点有精度 `c I`。乘一个 `N(0,I)` 锚给联合后验
`N(0, I/(1+c))`。二元联合夹具检查两个坐标与完整协方差。原先的单目标夹具还
检查非零锚均值。单独的断言按初等公式检查钳与得分坐标。

"Diffusion polarity enumeration and cap (LP-017)" 检查元数二、三、四的完整
列表、与惰性遍历相等、确定性的前导项与上限以上的结构性答案。"Joint
diffusion messages (LP-017)" 检查点/Gaussian/混合消息的非邻接不等块、联合
先验余切、锚池化与相关 Gaussian 协方差。这些解决 [[LP-017 DiffusionFactor
omits supported polarities]]。它们不认证任意先验或随机的
REDDiff/学得的 ProxDM 路径。

## 一个单独的归一化界（2026-10-27，LP-009）

[[bound]] 为完全指定的有限 VP 反向链提供 `free_energy_upper_bound`，含终局
律、解码器方差与全部归一化因子。它返回一个独立的
`FreeEnergyUpperBound`；任意网络可用显式不同的 Monte Carlo
`FreeEnergyBoundEstimate`。这不把 `(clamp,score)` 变成负 ELBO。早先把
score 加项等同于熵的说法只是代理类比，不是 Definition 20 的熵律。精确博弈
的 `entropy` 与 `free_energy` 现在抛解释性错误、把调用方指向界 API。既有的
图代理行为与公共一致性豁免保留。解析 Gaussian 似然相等、上界与得分收敛检查
见 `../test/bound.jl`。

## LP-018 硬逐点钳制（2026-10-29）

`energy` 现在保留 `precision_vector` 的硬掩码：状态与参考相等时硬坐标贡献
零，违反时 `Inf`。有限精度保留既有的平方精度代价。这保持 L-SPEC-001 §3
要求的分级的 `(clamp,score)` 逐点空间，并用与其他因子相同的不可行性约定。
规范不要求不可行证据上的有限逐点值。`local_free_energy` 在投影解处求值，所
以一致的硬坐标在那里仍为零。证据：`test/lp018.jl`，"LP-018.5 hard clamp
pointwise energy"。一致性检查的有限点现在与硬观测一致；其单独的违反点检查
期望 `Inf`。此前该夹具断言的是被丢弃的钳代价，从而把缺陷写进了规范。

## 无运行偏移的块区间（Q25，2026-11-29）

`blockranges` 与 `_prior_ranges` 曾在对运行偏移做加法的闭包里建区间，使其
被装箱；JET 在 `blockranges`、`precision_vector` 与 `assemble_state` 上计
了 5、6、10 个报告。区间现在来自块尺寸的 `cumsum`（`cumsum(())` 是
`()`，所以无通道无目标仍工作），三个调用都是 `@test_opt`。与旧区间逐位相
同（会话的脚本与 Mistral 的探针，[[implicit]] "Boxed variables in the
query drivers"）。

## LP-113 评审修复

默认消息极性现在把没有点的信念当作缺席，除了混合以及带 `evidence =
:belief` 时只在某些方向平坦的 Gaussian：这些是证据（LP-124）。全部通道有
点时自由能 prox 给每通道一个软锚。输入不完整时它硬钳可用的点、给隐通道零精
度——之前它们可能被锚到零。`LP-113 VD-H2` 检查交换对称性并把平凡信念与
省略输入对消息与自由能比较。

精度向量用提升后的通道精度类型。点组装提升被指派点的类型，保留 ForwardDiff
对偶、以同类型零填充缺失块。

经位置构造器建的零通道因子，`precision_vector` 返回空 Float64 向量与空硬掩
码。
