#implementation

> 判别器，读成它本来的样子：**密度比估计器**。而该文件对 Lenticulum 重要的原因与生成图像无关。

> 来源：代码：`ratio.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 图自由能的边方向

`RatioFactor` 声明 `Mycelium.uses_cavity == true`：其局部自由能读取
传入的点或粒子，构成因子信念 $b_f \propto r\mu$，并在该信念下平均
对数比的相反数。图自由能求值对附着的 `Emitting()` 边抛出 `ArgumentError`；
若该通道还必须发送消息，请用 `Bidirectional()`。被允许的
边上缺失的消息保留既有局部行为。见 [[free_energy]] 与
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

## 2. 为什么能量是 $-\\log r$

$\mathbb{E}_{q}[-\log r] = \mathrm{KL}(q\,\|\,p)$。所以该因子的能量是 KL 散度的被积函数，对产出 $q$ 的东西最小化它就把 $q$ 推向 $p$。这就是生成器的目标，写成因子能量而非训练循环。

## 3. `AmortisedInversion` 在这里是字面为真的

`lens.md` 把 `AmortisedInversion(net)` 描述为*"由学得网络实现的 $c'$——一个 VAE 编码器……一个因子有**两个独立参数化的两半**，这是因子不能是 Lux 层的结构性原因。"*

这是项目里第一个使该描述精确成立的因子。判别器
与产出它所评分样本的东西分开训练；求逆真的是一个有自己参数的
网络。其他每个因子的"求逆"都是对前向模型的算术。

## 4. 回报：绕过 `combine` 缺口的路

`RatioFactor` 发出对数势为 $\\log r(x)$ 的 `LogPotentialBelief`。
`Mycelium.combine` 以

$$
w_i \propto w_i^{\text{cavity}} r(x_i).
$$

把它与粒子腔合并。`reweight` 是显式的后验操作，也被 `invert` 使用。似然
消息不消费腔，也不消费目标通道的输入。两条 ratio 消息通过对数势相加
合并；其乘积与粒子先验合并时每个 ratio 恰施加一次。
`test/conformance.jl` 在单变量图上检查两种因子插入顺序。

权重在对数空间用 max-shift 归一化。严重的 ESS 塌缩上 Mycelium 发出警告；
`reweight` 的调用者可以自行查看 `effective_sample_size`。同一个
ratio 施加两次等于取平方，正如同一证据乘两次所应得。这不违反乘积的结合律或交换律。早先的笔记把这些律与幂等性混为一谈，并错误地以此为由把 ratio 挡在 `combine` 之外。

`test/runtests.jl` 的高斯 oracle 从 $q = \mathcal{N}(0,4)$ 抽取 20 000 个
样本，按对 $p = \mathcal{N}(0.5,1)$ 的精确比重加权，并检查所得的均值与方差。

## 5. 能量是估计出来的，而没有东西为此记账

项目里其他每个因子都计算其能量。这个因子*拟合*它：$\\log r$ 来自在有限样本上训练的网络，所以能量带着符号与大小未知的估计误差。

`Bayesian Lens.md` 许可不精确的**求逆**——*"选择的质量正是自由能所度量的。"*这是另一种动物：不精确的**能量**，而自由能没有为它设项，因为自由能*就是*被估计的那个东西。你不能用尺子量尺子的误差。

作为框架记账中的真实缺口记录，不只是在本文件里。一个候选修正是判别器自己的验证损失作为置信项，目前没有东西计算它。

## 6. 实现中的困难

粒子矩阵每样本一列，同 Mycelium 的信念代数。重加权、
矩、ESS 与生成器推前在向量之向量的输入下共享该约定；
测试比较两种表示。零先验权重在重要性重加权下保持为零：其对数权重是 `-Inf`，而不是某个正的 epsilon 地板。

### 6.1 似然消息与后验求逆

从前的粒子消息包含其腔（LP-016）。发出的消息现在只带
对数势；`likelihood_message` 与 `factor_message` 不读腔，也不读任何目标通道的输入。`invert` 重加权其先验并保留 Dirac 钳制。

可调用对象捕获所给的参数与网络状态。消息构造不
求值网络。每次密度求值从该捕获状态开始并丢弃
返回的状态；确定性评分请用推理模式的状态。被捕获的可变
参数与状态在消息使用期间不得被改动。可调用对象的同一性只是
保守的收敛检查，不是势的数值比较。

### 6.2 参数化乘积需要更多结构

`invert` 支持 `SampleBelief`、Dirac 钳制与缺席/平凡的先验（后者保留
一个无信息的后验占位）。参数化信念抛出异常。Mycelium 同样拒绝
高斯、分类与混合和任意对数势的乘积，而不是静默地采样或投影。就连分类标签也需要显式地解释为点；本实现不作该假设。

`AbstractPotentialBelief` 为更丰富的似然类型留出空间：携带梯度、
参数结构或批量求价，以及它们自己的精确乘积规则。

### 6.3 没有训练，所以 `logratio` 只和你交给它的东西一样好

这个包评分；它不拟合。未训练的 `net` 给出无意义的比值，
下游的一切都自信地错着，没有任何诊断。测试中的高斯
oracle 的存在，正因为*完美训练的*判别器是唯一能核对其输出的那个。

相关：[[generator]]、[[AdversarialFactors]]、[[Implicit Generative Models]]、
[[GANs as Two Factors]]、[[messages]]

## 图能量与博弈量（LP-016）

Mycelium 的 `messages_into` 提供传入的变量→因子消息 $\mu$，不是变量
边缘。对一元 ratio 因子，因子信念是 $b_f \propto r\mu$，所以
`local_free_energy` 返回 $\mathbb{E}_{b_f}[-\log r]$。它在取该期望前
重加权传入的粒子。这只是 Bethe 的**能量贡献**：粒子
云没有 Lebesgue 密度，不减任何微分熵（LP-006）。
它不是完整的连续 Bethe 自由能，一般也不是 $\mathrm{KL}(q\|p)$。
缺席/平凡的腔保留零贡献；不受支持的腔类型抛出异常。

对 Dirac 先验，点保持固定。博弈方法保留能量 `-logratio` 与
零点熵约定。粒子的博弈方法仍抛出 `ArgumentError`：
没有为它们的熵选定参考测度。

`test/conformance.jl` 检查 $p=N(0,1)$、$q=N(1,1)$，故 $\\log r=1/2-x$。
在等权粒子 $\{0,1\}$ 上后验权重是 $\{e/(1+e),1/(1+e)\}$，能量贡献是 $1/(1+e)-1/2$。
发出的势、目标排斥、后验求逆与带两个 ratio 因子的图边缘
分别测试。LP-016 原先失败的三条断言现在通过。

## 精确律审计（2026-10-27，LP-009）

非 Dirac 的博弈先验仍被显式声明为不受支持。任意的判别器加
正常高斯先验给不出重加权密度的解析归一化常数或熵。
SampleBelief 提供经验律而非 Lebesgue 密度；代入有限权重的
Shannon 熵会改变参考测度（LP-006）。就连测试中的解析
高斯比值，对公开 API 而言也是一个任意的 Lux 层，没有经认证的二次
对数势契约。不从求值推断任何高斯律。既有的 Dirac 博弈
与外部的粒子图贡献仍在 `test/conformance.jl` 中检查；没有任何新的
近似被当作精确的东西呈现。

## LP-018 溢出的有限粒子权重（2026-10-29）

ESS 与矩/能量权重在求和前除以最大的有限粒子权重。等权
`[1e308,1e308]` 于粒子 `{1,3}` 因此给出均值 2、协方差 1、ESS 2。
这也防止 ratio 能量中假的支集不相交错误。
对数权重归一化本就减去最大值，无需改动。
缩放用不改动的除法，所以元组权重也继续被支持。
证据：`test/lp018.jl` 的 "LP-018.9 finite overflowing particle weights"，包括一个
常数的独立对数比能量 -2。

LP-113 ADV-H1 把 Float64 的 logits 缓冲换成穿线状态的扫描。
每个粒子按顺序评分一次，最终的 Lux 状态来自
最后一个粒子。logits 保留网络的标量类型。无权重
重加权不需要加对数先验。`test/lp113.jl` 把 ForwardDiff 与 Zygote
和中心差分比较，并检查 Float32 的能量与权重。

## Neon 评审的发现，已修复（Q44，LP-114）

**ADV-M4-ratio-scalar——粒子路径对原始样本评分。**标量样本
到达只收向量的网络并报错。`_particle_logits` 现在用 `_vec` 包装每个样本，
即 Dirac 路径与对数势已经在用的同一归一化，所以 `a = 2` 下标量样本
1 与 2 的 logits 是 softmax 前的 `[2, 4]`（`test/lp114.jl`）。

**ADV-M6——单元素输出用 `only` 读取，它对设备数组做标量
索引。**`_scalar` 现在经 core 的 `_only_entry`（设备安全的单条目
提取）读取，所以单元素 Float32 `JLArray` 的 logit 不做标量
索引并给出 `2f0`。

**ADV-L1-logweights——NaN 与 +Inf 的对数权重被报告为下溢。**两者与
真正支集不相交的情形共用"全部重要性权重下溢"错误。
`_normalise_logweights` 现在先抛出 `ArgumentError`，说明对数权重
*无效*（NaN 或 +Inf）；全 `-Inf` 保留下溢含义，有限与 `-Inf` 的混合
（零后验质量）仍被支持。公开的 `reweight` 路径同样报告它。

**ADV-L1-ess-fallback——退化的 ESS 零被硬编码为 `0.0`。**该回退（调用者
拥有的、构造后被置零的权重向量）现在返回权重自身类型的 `zero`，所以 Float32 信念报告 `0f0`。证据中的 ADV-L1-ess-valid（有效权重丢失
类型）未能复现：新构造的有效 Float32 权重本来就给 Float32 的 ESS。

**ADV-L1-point-y——Dirac 博弈方法忽略所给的 `y`。**该因子是
一元的；观测参数命名了一个不存在的通道并被静默丢弃。带 Dirac 先验的
`free_energy` 与 `entropy` 现在只接受缺席的 `y`（`nothing` 或
`TrivialBelief`，如调用者所传），否则抛出 `ArgumentError` 并点名
该通道。改动经方法行为体现在 docstring 中；错误消息说明是哪个参数失败。

证据：`scratch/q44-evidence/ANSWER.md`（ADV-M6、ADV-L1-*）；每个修复都在
`test/lp114.jl` 中有回归测试。
