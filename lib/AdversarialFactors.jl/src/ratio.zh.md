#implementation

> 判别器本质上就是**密度比估计器**。该文件对 Lenticulum 的重要性与生成图像无关。

> 来源：代码 `ratio.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 图自由能中边的方向

`RatioFactor` 声明 `Mycelium.uses_cavity == true`：其局部自由能读取传入的点或粒子，构成因子信念 $b_f \propto r\mu$，并在该信念下计算负对数比的平均值。图自由能求值会对附着的 `Emitting()` 边抛出 `ArgumentError`；若该通道还必须发送消息，请使用 `Bidirectional()`。在允许的边上，消息缺失时仍保留原有的局部行为。见 [[free_energy]] 与 [[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. 恒等式

在两个类别的先验相等的设置下，训练一个分类器，区分 $p$（标签 1）和 $q$（标签 0）。最优时

$$
D^\ast(x) = \frac{p(x)}{p(x)+q(x)}
\qquad\Longrightarrow\qquad
\operatorname{logit} D^\ast(x) = \log p(x) - \log q(x)
$$

**最优判别器的 logit 就是对数密度比。**这出自 Mohamed & Lakshminarayanan §3，也是 GAN 有效的原因；`logratio` 与 `discriminator` 是同一个数值的两种读法——测试套件用一对具有闭式解的高斯分布检查二者是否互为 logistic 变换。

## 2. 为什么能量是 $-\log r$

$\mathbb{E}_{q}[-\log r] = \mathrm{KL}(q\,\|\,p)$。因此，该因子的能量是 KL 散度的被积函数；只要通过调整生成 $q$ 的对象来最小化这一能量，就会把 $q$ 推向 $p$，无论该对象是什么。这也就是生成器的目标，只不过以因子能量的形式表达，而不是写成训练循环。

## 3. `AmortisedInversion` 在这里名副其实

`lens.md` 把 `AmortisedInversion(net)` 描述为*"由训练得到的网络实现的 $c'$——一个 VAE 编码器……因子具有**两个独立参数化的部分**，这在结构上决定了因子不能成为 Lux 层。"*

这是项目中第一个严格符合该描述的因子。判别器的训练独立于生成其评分样本的对象；求逆确实是一个具有自身参数的网络。其他因子的“求逆”都只是对前向模型作算术运算。

## 4. 收益：绕开 `combine` 的缺口

`RatioFactor` 输出对数势为 $\log r(x)$ 的 `LogPotentialBelief`。`Mycelium.combine` 按下式把它与粒子腔合并：

$$
w_i \propto w_i^{\text{cavity}} r(x_i).
$$

`reweight` 是显式的后验操作，也会被 `invert` 使用。似然消息既不读取腔，也不读取目标通道的输入。两条 ratio 消息通过相加对数势合并；将它们的乘积与粒子先验合并时，每个 ratio 恰好施加一次。`test/conformance.jl` 在单变量图上检查两种因子插入顺序。

权重在对数空间中通过减去最大值来归一化。Mycelium 会在 ESS 严重塌缩时发出警告；`reweight` 的调用者可以自行检查 `effective_sample_size`。同一个 ratio 使用两次，就等于对它取平方，这与重复乘入同一证据应有的效果一致。这不违反乘积的结合律或交换律。先前的笔记把这些定律与幂等性混为一谈，并错误地以此为由把 ratio 挡在 `combine` 之外。

`test/runtests.jl` 的高斯 oracle 从 $q = \mathcal{N}(0,4)$ 抽取 20 000 个样本，按 $q$ 相对于 $p = \mathcal{N}(0.5,1)$ 的精确密度比重新加权，并检查重加权后的均值与方差。

## 5. 能量来自估计，却没有相应的误差核算

项目中的其他因子都计算各自的能量。这个因子则*拟合*出能量：$\log r$ 来自在有限样本上训练的网络，所以能量带有符号和大小均未知的估计误差。

`Bayesian Lens.md` 允许不精确的**求逆**——*"选择的质量正是自由能所度量的。"*但这是另一类问题：不精确的**能量**，而自由能中没有对应的项，因为自由能*就是*被估计的对象。不能用这把尺子来测量尺子自身的误差。

这已记录为框架核算中的真实缺口，而不只是本文件的问题。一种候选修正是把判别器自身的验证损失作为置信项，但目前没有任何代码计算它。

## 6. 实现中的困难

粒子矩阵与 Mycelium 信念代数采用相同的约定：每列对应一个样本。重加权、矩、ESS 和生成器推前也沿用这一约定；对于由向量组成的向量输入亦如此。测试比较两种表示。零先验权重在重要性重加权下保持为零：其对数权重为 `-Inf`，而不是被抬高到某个正的 epsilon 下限。

### 6.1 似然消息与后验求逆

从前的粒子消息包含其腔（LP-016）。现在输出的消息只携带对数势；`likelihood_message` 和 `factor_message` 既不读取腔，也不读取任何目标通道的输入。`invert` 对其先验重加权，并保留 Dirac 钳制。

可调用对象捕获所提供的参数和网络状态。构造消息时不会对网络求值。每次密度求值都从捕获的状态开始，并丢弃返回的状态；若要确定性评分，请使用推理模式的状态。消息使用期间不得改动被捕获的可变参数和状态。可调用对象的同一性仅用于保守的收敛检查，而不是对势作数值比较。

### 6.2 参数化乘积需要更多结构

`invert` 支持 `SampleBelief`、Dirac 钳制以及缺失或平凡的先验（后一种情况保留一个表示无信息后验的占位）。参数化信念会抛出异常。Mycelium 同样拒绝高斯、分类和混合信念与任意对数势相乘，而不是静默采样或投影。即使是分类标签，也需要显式地解释为点；本实现不作这一假设。

`AbstractPotentialBelief` 为更丰富的似然类型预留空间，使其可以携带梯度、参数结构或批量求值，并拥有各自的精确乘积规则。

### 6.3 没有训练，所以 `logratio` 的质量取决于传给它的对象

这个包只负责评分，不负责拟合。未训练的 `net` 给出的比值毫无意义，下游所有结果都会因此自信地出错，而且没有任何诊断。测试中的高斯 oracle 正是为此设置的：只有*训练得完美的*判别器的输出才能核对。

相关：[[generator]]、[[AdversarialFactors]]、[[Implicit Generative Models]]、[[GANs as Two Factors]]、[[messages]]

## 图能量与博弈量（LP-016）

Mycelium 的 `messages_into` 提供传入的变量→因子消息 $\mu$，而不是变量边际分布。对于一元 ratio 因子，因子信念为 $b_f \propto r\mu$，因此 `local_free_energy` 返回 $\mathbb{E}_{b_f}[-\log r]$。计算该期望前，它会先对传入粒子重加权。这只是 Bethe 意义下的**能量贡献**：粒子云没有 Lebesgue 密度，因此不减去任何微分熵（LP-006）。它不是完整的连续 Bethe 自由能，一般情况下也不是 $\mathrm{KL}(q\|p)$。缺失或平凡的腔保留零贡献；不支持的腔类型会抛出异常。

对于 Dirac 先验，点保持不变。博弈方法保留能量 `-logratio` 和点熵为零的约定。粒子情形的博弈方法仍抛出 `ArgumentError`：尚未为其熵选定参考测度。

`test/conformance.jl` 检查 $p=N(0,1)$、$q=N(1,1)$，故 $\log r=1/2-x$。在等权粒子 $\{0,1\}$ 上，后验权重为 $\{e/(1+e),1/(1+e)\}$，能量贡献为 $1/(1+e)-1/2$。输出的势、目标排除、后验求逆以及带两个 ratio 因子的图边际分布分别有测试覆盖。先前 LP-016 中失败的三条断言现在均已通过。

## 精确律审计（2026-10-27，LP-009）

非 Dirac 的博弈先验仍明确不受支持。任意判别器加适当的高斯先验，无法给出重加权密度的解析归一化常数或熵。SampleBelief 提供经验分布，而非 Lebesgue 密度；改用有限权重的 Shannon 熵会改变参考测度（LP-006）。即使测试中的解析高斯比值，对公开 API 而言也只是一个任意的 Lux 层，没有经过认证的二次对数势契约。不能从求值结果推断任何高斯分布。既有的 Dirac 博弈与外部粒子图贡献仍在 `test/conformance.jl` 中检查；没有将任何新近似表示为精确结果。

## LP-018 有限粒子权重溢出（2026-10-29）

ESS 计算以及矩/能量计算所用的权重，都在求和前除以最大有限粒子权重。等权 `[1e308,1e308]` 在粒子 `{1,3}` 上因此给出均值 2、协方差 1、ESS 2。这也避免了 ratio 能量计算中将支集误判为不相交。对数权重归一化原本就已减去最大值，无需改动。缩放使用不修改原对象的除法，因此元组权重也继续受支持。证据：`test/lp018.jl` 的 "LP-018.9 finite overflowing particle weights"，包括一个独立的常数对数比能量，其值为 -2。

LP-113 ADV-H1 把 Float64 的 logits 缓冲换成状态显式传递的扫描。每个粒子按顺序评分一次，最终的 Lux 状态来自最后一个粒子。logits 保留网络的标量类型。无权重情形下的重加权不需要添加对数先验。`test/lp113.jl` 将 ForwardDiff 与 Zygote 的结果和中心差分比较，并检查 Float32 的能量与权重。

## Neon 评审的发现，已修复（Q44，LP-114）

**ADV-M4-ratio-scalar——粒子路径直接对原始样本评分。**标量样本会传给只接受向量的网络并报错。`_particle_logits` 现在用 `_vec` 包装每个样本，与 Dirac 路径和对数势已有的归一化相同，因此在 `a = 2` 下，标量样本 1 和 2 的 logits 在 softmax 前为 `[2, 4]`（`test/lp114.jl`）。

**ADV-M6——单元素输出用 `only` 读取，它会对设备数组做标量索引。**`_scalar` 现在通过核心模块的 `_only_entry`（设备安全的单条目提取）读取，因此单元素 Float32 `JLArray` 的 logit 无需标量索引，结果为 `2f0`。

**ADV-L1-logweights——NaN 与 +Inf 的对数权重被报告为下溢。**二者过去与真正支集不相交的情形共用“全部重要性权重下溢”错误。`_normalise_logweights` 现在会先抛出 `ArgumentError`，说明对数权重*无效*（NaN 或 +Inf）；全 `-Inf` 仍表示下溢，有限值与 `-Inf` 的混合（零后验质量）仍受支持。公开的 `reweight` 路径也会报告这一错误。

**ADV-L1-ess-fallback——退化情形下 ESS 的零值被硬编码为 `0.0`。**该回退针对的是由调用者持有、并在构造后被置零的权重向量；它现在返回权重自身类型的 `zero`，因此 Float32 信念报告 `0f0`。证据中的 ADV-L1-ess-valid（有效权重丢失类型）未能复现：新构造的有效 Float32 权重原本就会产生 Float32 类型的 ESS。

**ADV-L1-point-y——Dirac 博弈方法忽略所给的 `y`。**该因子是一元的；观测参数指定了一个不存在的通道，过去该参数会被静默丢弃。带 Dirac 先验的 `free_energy` 与 `entropy` 现在只接受缺失的 `y`（`nothing` 或 `TrivialBelief`，如调用者所传），否则抛出 `ArgumentError` 并指出所给的通道。文档字符串中的相应改动通过方法行为体现；错误消息会说明哪个参数失败。

证据：`scratch/q44-evidence/ANSWER.md`（ADV-M6、ADV-L1-*）；每项修复都由 `test/lp114.jl` 中的回归测试覆盖。
