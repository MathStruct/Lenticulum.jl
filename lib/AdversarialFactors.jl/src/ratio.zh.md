#implementation

> 判别器本质上就是**密度比估计器**。该文件对 Lenticulum 的重要性与生成图像无关。

> 来源：代码：`ratio.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 图自由能的边方向

`RatioFactor` 声明 `Mycelium.uses_cavity == true`：其局部自由能读取传入的点或粒子，构成因子信念 $b_f \propto r\mu$，并在该信念下计算对数比相反数的平均值。图自由能求值会对附着的 `Emitting()` 边抛出 `ArgumentError`；若该通道还必须发送消息，请使用 `Bidirectional()`。在允许的边上，缺失消息仍保留原有的局部行为。见 [[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. 恒等式

训练一个分类器，以相等的类先验把 $p$（标签 1）与 $q$（标签 0）分开。最优处

$$
D^\ast(x) = \frac{p(x)}{p(x)+q(x)}
\qquad\Longrightarrow\qquad
\operatorname{logit} D^\ast(x) = \log p(x) - \log q(x)
$$

**最优判别器的 logit 就是对数密度比。**这是 Mohamed &
Lakshminarayanan §3，也是 GAN 有效的原因；`logratio` 与 `discriminator` 是同一个数字的两种读法——测试套件对闭式的高斯对检查它们互为 logistic 变换。

## 2. 为什么能量是 $-\log r$

$\mathbb{E}_{q}[-\log r] = \mathrm{KL}(q\,\|\,p)$。因此，该因子的能量是 KL 散度的被积函数；对生成 $q$ 的对象最小化该能量，会把 $q$ 推向 $p$。这就是生成器的目标，只是写成因子能量，而不是训练循环。

## 3. `AmortisedInversion` 在这里是字面为真的

`lens.md` 把 `AmortisedInversion(net)` 描述为*"由学得网络实现的 $c'$——一个 VAE 编码器……一个因子有**两个独立参数化的两半**，这是因子不能是 Lux 层的结构性原因。"*

这是项目中第一个使该描述精确成立的因子。判别器与生成它所评分样本的对象分开训练；求逆确实是一个具有自己参数的网络。其他每个因子的"求逆"都只是对前向模型作算术运算。

## 4. 回报：绕过 `combine` 缺口的路

`RatioFactor` 发出对数势为 $\log r(x)$ 的 `LogPotentialBelief`。
`Mycelium.combine` 以

$$
w_i \propto w_i^{\text{cavity}} r(x_i).
$$

把它与粒子腔合并。`reweight` 是显式的后验操作，也会被 `invert` 使用。似然消息既不读取腔，也不读取目标通道的输入。两条 ratio 消息通过相加对数势合并；其乘积与粒子先验合并时，每个 ratio 恰好施加一次。
`test/conformance.jl` 在单变量图上检查两种因子插入顺序。

权重在对数空间中通过最大移位归一化。Mycelium 会在 ESS 严重塌缩时发出警告；
`reweight` 的调用者可以自行查看 `effective_sample_size`。同一个
ratio 施加两次等于取平方，正如重复乘入同一证据应当产生平方。这不违反乘积的结合律或交换律。早先的笔记把这些律与幂等性混为一谈，并错误地以此为由把 ratio 挡在 `combine` 之外。

`test/runtests.jl` 的高斯 oracle 从 $q = \mathcal{N}(0,4)$ 抽取 20 000 个样本，按其相对于 $p = \mathcal{N}(0.5,1)$ 的精确密度比加权，并检查所得的均值与方差。

## 5. 能量是估计出来的，而没有东西为此记账

项目里其他每个因子都计算其能量。这个因子*拟合*它：$\log r$ 来自在有限样本上训练的网络，所以能量带有符号与大小未知的估计误差。

`Bayesian Lens.md` 许可不精确的**求逆**——*"选择的质量正是自由能所度量的。"*但这是另一类问题：不精确的**能量**，而自由能没有为它设项，因为自由能*就是*被估计的那个东西。不能用同一把尺子测量它自身的误差。

这不仅是本文件的问题，也已记录为框架记账中的真实缺口。一种候选修正是把判别器自身的验证损失作为置信项，但目前没有代码计算它。

## 6. 实现中的困难

与 Mycelium 的信念代数一样，粒子矩阵每样本一列。重加权、矩、ESS 与生成器推前在向量的向量输入下共享该约定；测试比较两种表示。零先验权重在重要性重加权下保持为零：其对数权重是 `-Inf`，而不是某个正的 epsilon 下限。

### 6.1 似然消息与后验求逆

从前的粒子消息包含其腔（LP-016）。发出的消息现在只带对数势；`likelihood_message` 与 `factor_message` 不读腔，也不读任何目标通道的输入。`invert` 重加权其先验并保留 Dirac 钳制。

可调用对象捕获所提供的参数与网络状态。构造消息不会求值网络。每次密度求值都从该捕获状态开始，并丢弃返回的状态；确定性评分请使用推理模式的状态。消息使用期间不得改动被捕获的可变参数与状态。可调用对象的同一性仅用于保守的收敛检查，而不是比较势的数值。

### 6.2 参数化乘积需要更多结构

`invert` 支持 `SampleBelief`、Dirac 钳制与缺席/平凡的先验（后者保留一个无信息的后验占位）。参数化信念会抛出异常。Mycelium 同样拒绝高斯、分类与混合同任意对数势的乘积，而不是静默采样或投影。即使分类标签也需要显式解释为点；本实现不作这一假设。

`AbstractPotentialBelief` 为更丰富的似然类型留出空间：携带梯度、参数结构或批量求值，以及它们自己的精确乘积规则。

### 6.3 没有训练，所以 `logratio` 只和你交给它的东西一样好

这个包只负责评分，不负责拟合。未训练的 `net` 给出无意义的比值，下游所有结果都会自信地给出错误答案，且没有任何诊断。测试中设置高斯
oracle，正是因为只有*完美训练的*判别器的输出能够核对。

相关：[[generator]]、[[AdversarialFactors]]、[[Implicit Generative Models]]、
[[GANs as Two Factors]]、[[messages]]

## 图能量与博弈量（LP-016）

Mycelium 的 `messages_into` 提供传入的变量→因子消息 $\mu$，而不是变量边际分布。对一元 ratio 因子，因子信念为 $b_f \propto r\mu$，因此
`local_free_energy` 返回 $\mathbb{E}_{b_f}[-\log r]$。它在计算该期望前重加权传入的粒子。这只是 Bethe 的**能量贡献**：粒子云没有 Lebesgue 密度，因此不减去任何微分熵（LP-006）。它不是完整的连续 Bethe 自由能，通常也不是 $\mathrm{KL}(q\|p)$。缺席或平凡的腔保留零贡献；不支持的腔类型会抛出异常。

对 Dirac 先验，点保持固定。博弈方法保留能量 `-logratio` 和点熵为零的约定。粒子的博弈方法仍抛出 `ArgumentError`：尚未为其熵选定参考测度。

`test/conformance.jl` 检查 $p=N(0,1)$、$q=N(1,1)$，故 $\log r=1/2-x$。在等权粒子 $\{0,1\}$ 上，后验权重为 $\{e/(1+e),1/(1+e)\}$，能量贡献为 $1/(1+e)-1/2$。发出的势、目标排除、后验求逆以及带两个 ratio 因子的图边际分布分别接受测试。LP-016 原先失败的三条断言现在通过。

## 精确律审计（2026-10-27，LP-009）

非 Dirac 的博弈先验仍明确不受支持。任意判别器加正常高斯先验，无法给出重加权密度的解析归一化常数或熵。
SampleBelief 提供经验律而非 Lebesgue 密度；改用有限权重的
Shannon 熵会改变参考测度（LP-006）。即使测试中的解析高斯比值，对公开 API 而言也只是一个任意的 Lux 层，没有经过认证的二次对数势契约。不能从求值结果推断任何高斯律。既有的 Dirac 博弈与外部粒子图贡献仍在 `test/conformance.jl` 中检查；没有把任何新的近似呈现为精确结果。

## LP-018 溢出的有限粒子权重（2026-10-29）

ESS 与矩/能量权重在求和前除以最大的有限粒子权重。等权
`[1e308,1e308]` 在粒子 `{1,3}` 上因此给出均值 2、协方差 1、ESS 2。这也避免 ratio 能量计算中误报支集不相交。对数权重归一化本来就会减去最大值，无需改动。缩放使用非原地除法，因此元组权重也继续受支持。证据：`test/lp018.jl` 的 "LP-018.9 finite overflowing particle weights"，包括一个常数的独立对数比能量 -2。

LP-113 ADV-H1 把 Float64 的 logits 缓冲换成显式传递状态的扫描。每个粒子按顺序评分一次，最终的 Lux 状态来自最后一个粒子。logits 保留网络的标量类型。无权重重加权不需要添加对数先验。`test/lp113.jl` 将 ForwardDiff 与 Zygote
的结果和中心差分比较，并检查 Float32 的能量与权重。

## Neon 评审的发现，已修复（Q44，LP-114）

**ADV-M4-ratio-scalar——粒子路径对原始样本评分。**标量样本会传给只接受向量的网络并报错。`_particle_logits` 现在用 `_vec` 包装每个样本，即采用 Dirac 路径与对数势已经使用的同一归一化，因此 `a = 2` 下标量样本
1 与 2 的 logits 在 softmax 前为 `[2, 4]`（`test/lp114.jl`）。

**ADV-M6——单元素输出用 `only` 读取，它对设备数组做标量索引。**`_scalar` 现在通过 core 的 `_only_entry`（设备安全的单条目提取）读取，因此单元素 Float32 `JLArray` 的 logit 无需标量索引，结果为 `2f0`。

**ADV-L1-logweights——NaN 与 +Inf 的对数权重被报告为下溢。**两者与真正支集不相交的情形共用"全部重要性权重下溢"错误。
`_normalise_logweights` 现在会先抛出 `ArgumentError`，说明对数权重
*无效*（NaN 或 +Inf）；全 `-Inf` 仍表示下溢，有限值与 `-Inf` 的混合（零后验质量）仍受支持。公开的 `reweight` 路径也会报告这一错误。

**ADV-L1-ess-fallback——退化的 ESS 零被硬编码为 `0.0`。**该回退（调用者拥有、并在构造后被置零的权重向量）现在返回权重自身类型的 `zero`，因此 Float32 信念报告 `0f0`。证据中的 ADV-L1-ess-valid（有效权重丢失类型）未能复现：新构造的有效 Float32 权重本来就会得到 Float32 的 ESS。

**ADV-L1-point-y——Dirac 博弈方法忽略所给的 `y`。**该因子是一元的；观测参数指定了一个不存在的通道，且该参数会被静默丢弃。带 Dirac 先验的
`free_energy` 与 `entropy` 现在只接受缺席的 `y`（`nothing` 或
`TrivialBelief`，如调用者所传），否则抛出 `ArgumentError` 并在错误中指明该通道。改动通过方法行为反映在 docstring 中；错误消息会说明哪个参数失败。

证据：`scratch/q44-evidence/ANSWER.md`（ADV-M6、ADV-L1-*）；每个修复都在
`test/lp114.jl` 中有回归测试。
