#implementation

> `DiffusionFactor`：[[ImplicitREDDiff]] 的选择矩阵在这里不再只是记号，而成为 `LenticulumCore.Polarity`。

> 来源：代码：`factor.jl`、`gaussian.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 图自由能的边方向

`DiffusionFactor` 对每个 prox 后端都声明 `Mycelium.uses_cavity == true`：其局部自由能读取消息以选择极性、组装证据并运行 prox。图自由能求值会以 `ArgumentError` 拒绝附接的 `Emitting()` 边；如果该通道也必须发送消息，请使用 `Bidirectional()`。允许边上缺失的消息仍保留原有的局部行为。见 [[free_energy]] 和 [[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. P 从极性导出，不是配置

笔记要求对角选择矩阵满足 $P_{in}+P_{out}+P_{latent} = \mathrm{Id}$ 和 $P = \rho_{in}P_{in}+\rho_{out}P_{out}+\rho_{latent}P_{latent}$；这些内容已经全部存在于 `LenticulumCore.channels` 中：

| `ImplicitREDDiff.md` | `LenticulumCore` |
|---|---|
| $P_{in}$ | 带 `Observed()` 的通道 |
| $P_{out}$ | 带 `Unobserved()` 的通道 |
| $P_{latent}$ | 带 `Latent()` 的通道 |
| $P_{in}+P_{out}+P_{latent}=\mathrm{Id}$ | `ispartition`，由 `NamedTuple` 保证 |
| $\rho_{in},\rho_{out},\rho_{latent}$ | `channel_precision(p, name)` |
| $\rho_{in}=\infty$ | `default_precision(Observed()) == Inf` |

因此，`precision_vector(f, p)` 只是从极性读出的结果，因子自己没有相应的配置。通道按声明顺序铺满一个 $\mathbb{R}^n$，`blockranges` 返回索引范围——用对角 0/1 矩阵表示区间毫无必要。

注意默认值的方向：**默认是硬钳制，软钳制需要显式选择。**这样是合理的——除非另行说明，观测就是证据——这是 `LenticulumCore` 的选择，并可直接继承。

## 2. 联合状态一个网络

`predictor` 是作用于整个 $\mathbb{R}^n$ 的 `NoisePredictor`，而不是每个通道一个。这使它成为**关系**，而不是一组条件分布的集合：扩散模型知道所有通道的联合分布，因此可以从任意子集修补任意其他子集。逐通道模型做不到这一点，不过是换了件马甲的显式学习器。

## 3. 完整列表与惰性遍历

`supports_polarity` 接受通道上的所有 Observed/Unobserved/Latent 指派，但要求至少有一个 `Unobserved()` 通道。$n$ 个通道共有 $3^n - 2^n$ 个这样的指派，即减去只使用 Observed 和 Latent 的指派。

`supported_polarities` 列出最多四个通道的全部指派（至多 65 项）。原来的单目标、其余通道全为观测的项排在最前，并按通道顺序排列。其余项遵循 `polarities(f)`：角色按 Observed、Unobserved、Latent 循环，第一个通道变化最快。超过四个通道时，该列表会抛出 `ArgumentError`，并指向 `supports_polarity` 和惰性 `polarities` 迭代器。后者避免一次性构造这个指数级集合，但完整遍历仍需指数时间，而且由于各指派的类型不同，遍历是类型不稳定的。

`hasnopolarity(f)` 始终为假；`isunidirectional(f)` 只在元数为一时为真。这些谓词不枚举。其他因子保留核心库基于列表的默认值。需要完整预先构造列表的调用方必须保持在上限内。Mycelium 的 `resolve_polarity` 根据可用消息构造每个目标的指派，`check_legal` 用谓词检查它；这些操作都不需要列表。

`invert` 和 `likelihood_message` 返回所有未观测块上的联合信念，并按通道顺序拼接。点消息从 prox 解中选取这些坐标。Gaussian 和混合消息将同一全状态构造边际化到这些坐标，省略隐块。`factor_message(f, target, …)` 仍返回单个目标块。联合先验点按相同顺序拆分；较短的点在能够适配每个目标时，保留现有的共享块约定。单个通道上的传入点优先。

对于隐式求解器，似然消息会除去所选目标坐标上的对角锚，扩散先验则保留。Gaussian 可以是非正常的；如果除法使某个混合分量变成非正常的，就会抛出异常，因为其归一化权重将无定义。见 [[implicit_factor]] §5 和 §7。

## 4. `energy` 签名又不合适

`LenticulumCore.energy(factor, x, a, y, ps, st)` 采用 AutoBayes 的 $X\times\llbracket c\rrbracket\times Y$ 拆分。本因子需要完整状态 `x`、参考 $x_0$ 和**极性**（因为 $P$ 依赖极性），所以这里的方法把 `a` 当作极性，也就是用隐变量槽传递并非隐变量值的东西。

这很别扭，而且与 `constraint.md` §3 从非因果侧记录的是*同一个*不匹配：核心库的 `energy` 签名假定因子是因果的，其 $X$/$Y$ 拆分在调用 `energy` 之前就已固定。两个独立的因子族现在都遇到了这个问题；到这里，它已经不再是怪癖，而是接口缺陷。**已记录，未修复**——该签名由 `Mycelium` 和 `Lenticulum` 使用，为这两个调用方修改它需要由 `LenticulumCore` 决定。

## 5. 实现困难

### 5.1 消息是后验，不是似然

本项目中其他每个因子都从 `factor_message` 返回已除去先验的*似然*，否则度数为 $d$ 的变量会把先验计算 $d$ 次（`gaussian.jl` 的 `invert` 文档字符串已明确说明这一点）。

**扩散因子无法除去其先验。**先验是一个神经网络，没有可执行减法的对应运算。因此，只要目标变量的度数 > 1，该消息就会重复计数。

> [!warning] 度数为 1 时正确，否则近似
> 通常的反问题设置——一个扩散先验、一个量测——度数为 1，没有问题。若把两个扩散因子放在同一个变量上，二者都会重新声明自己的先验，而没有任何检查会发现这一点。

### 5.2 Dirac 消息支配它遇到的一切

`invert` 忠实于 RED-Diff 的 $\sigma\to0$ 族，返回 `DiracBelief`。但 `Mycelium.combine` 让 Dirac 对任何其他信念都具有**绝对优先级**（它是 $\Lambda\to\infty$ 极限）。因此，图中的扩散因子不会与邻居协商，而是覆盖它们；两个在同一变量上不一致的扩散因子会抛出"contradictory hard clamps"错误，而不是取平均。

修复方法就是论文本身的一般情形：保持 $\sigma > 0$，并返回具有有限精度的 `GaussianBelief`。RED-Diff 的第 3 节推导了它，但实验省略了它。在这里实现需要内循环中的方差更新，也是本文件最有价值的缺失部分。

### 5.3 自由能代理

`local_free_energy` 会重新运行 prox，并在解处计算 `(clamp, score)`。

- 使用 RED-Diff 时结果是**随机的**，因此跨迭代比较 `Mycelium` 中的结果会看到噪声。固定节点求解器计算的是确定性求积。
- `score` 加项在 Bethe 和中扮演 $-H(b_c)$ 的角色，但它*不是* $b_c$ 的熵：$b_c$ 是 Dirac，其微分熵为 $-\infty$。这种替换沿用了笔记库对得分匹配项的第一种读法，即把它读作熵（因为它依赖学得的分布，而非数据点）；该读法已在 [[The Implicit Diffusion Factor as a Statistical Game]] §2 中修正（它实际是先验博弈的能量）。无论哪种读法，它都**不是** Bethe 公式中的 $H$。

因此，[[Bethe Free Energy]] 的计数修正不能像适用于 `GaussianFactor` 那样适用于本因子；把两者混在同一张图中，得到的总量不是任何对象的 $-\log p(y)$。

### 5.4 在 `local_free_energy` 里跑 prox 贵且重做工作

求逆通常刚刚由 `factor_message` 计算过；`local_free_energy` 却会再次运行，因为消息存储只保留信念，不保留 prox 收敛得到的内部状态。把解缓存在 `st` 上是显而易见的修复，但尚未实现。

### 5.5 缺失点用零参考

既没有传入点，也没有先验点的通道会向 $x_0$ 提供零值。精度非零时，这会把通道锚到零，包括默认的未观测/隐变量精度为一时的情形。精度为零时参考值会被忽略。若不想要零锚，请提供点或把精度设为零。

相关：[[schedule]]、[[predictor]]、[[reddiff]]、[[The Diffusion Factor]]、[[Channels and Polarity]]、[[Implicit Learners]]、[[Bethe Free Energy]]

## LP-008/009 范围（2026-10-26）

不添加任何 Definition 20 博弈方法。选项 1 无法从当前的 `(clamp, score)` 图目标给出可靠的熵：`score` 是去噪代理，不是被推断信念的熵。图方法还会从缺失通道重构极性，并以平凡先验运行，从而丢失显式请求博弈的精度和先验拆分。固定求积能使值可复现，但不能修复任何一个语义缺口。REDDiff 还会在每次调用时重新采样目标函数。

`test/conformance.jl` 包含带显式 `game_gap` 的共享默认透镜检查器，覆盖全部五个接受的二元指派和一元点极性。对于各向同性单位 Gaussian，时间 `t` 处的一个零噪声节点给出精确线性场 `g(z) = c z`，其中 `c = λ σ(t)^2`。其势为 `c ||z||²/2`，因此该站点的精度为 `c I`。乘以 `N(0,I)` 锚后得到联合后验 `N(0, I/(1+c))`。二元联合测试夹具检查两个坐标和完整协方差，原来的单目标测试夹具还检查非零锚均值。单独的断言按初等公式检查钳制和得分坐标。

"Diffusion polarity enumeration and cap (LP-017)" 检查二、三、四元的完整列表、与惰性遍历的一致性、确定性的前导项，以及超过上限时的结构性回答。"Joint diffusion messages (LP-017)" 检查点、Gaussian 和混合消息的非邻接不等块、联合先验余切、锚的汇总和相关 Gaussian 协方差。这些解决了 [[LP-017 DiffusionFactor omits supported polarities]]，但不认证任意先验，也不认证随机 REDDiff 路径和学得的 ProxDM 路径。

## 一个单独的归一化界（2026-10-27，LP-009）

[[bound]] 为完全指定的有限 VP 反向链提供 `free_energy_upper_bound`，包括终端律、解码器方差和所有归一化因子。它返回独立的 `FreeEnergyUpperBound`；任意网络可以使用显式不同的 Monte Carlo `FreeEnergyBoundEstimate`。这不会把 `(clamp,score)` 变成负 ELBO。早先把得分项等同于熵的说法只是代理类比，不是 Definition 20 的熵律。精确博弈的 `entropy` 和 `free_energy` 现在会抛出解释性错误，引导调用方使用界接口。现有的图代理行为及其共同的一致性豁免仍保留。解析 Gaussian 似然相等、上界和得分收敛检查见 `../test/bound.jl`。

## LP-018 硬逐点钳制（2026-10-29）

`energy` 现在保留 `precision_vector` 的硬掩码：状态与参考相等时，硬坐标贡献零；违反时贡献 `Inf`。有限精度保留现有的平方精度代价。这保持了 L-SPEC-001 §3 要求的分级 `(clamp,score)` 逐点空间，并采用与其他因子相同的不可行情形约定。规范不要求不可行证据上具有有限的逐点值。`local_free_energy` 在投影解处求值，因此一致的硬坐标在那里仍为零。证据：`test/lp018.jl`，"LP-018.5 hard clamp pointwise energy"。一致性检查的有限点现在与硬观测一致；单独的违反点检查则期望 `Inf`。此前该测试夹具断言已弃用的钳制代价，因而把缺陷固化成了规范。

## 无运行偏移的块区间（Q25，2026-11-29）

`blockranges` 和 `_prior_ranges` 曾在会累加运行偏移的闭包中构造区间，导致该偏移被装箱；JET 在 `blockranges`、`precision_vector` 和 `assemble_state` 上分别计得 5、6、10 个报告。现在区间来自块尺寸的 `cumsum`（`cumsum(())` 为 `()`，所以在没有通道也没有目标时仍能工作），三个调用都是 `@test_opt`。结果与旧区间逐位一致（会话的脚本和 Mistral 的探针，[[implicit]] "Boxed variables in the query drivers"）。

## LP-113 评审修复

默认消息极性现在把没有点的信念视为缺席，但混合信念，以及 `evidence = :belief` 下仅在部分方向平坦的 Gaussian 仍视为证据（LP-124）。自由能 prox 在所有通道都有点时给每个通道一个软锚；输入不完整时，它硬钳制已有点的通道，并给隐通道零精度，此前这些通道可能被锚到零。`LP-113 VD-H2` 检查交换对称性，并比较消息与自由能下平凡信念和省略输入的结果。

精度向量使用提升后的通道精度类型。点组装会提升被指派点的类型，保留 ForwardDiff 对偶，并以相同类型的零填充缺失块。

通过位置构造器创建的零通道因子，`precision_vector` 返回空 Float64 向量和空硬掩码。
