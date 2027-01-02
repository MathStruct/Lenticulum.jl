# [AdversarialFactors](@id adversarialfactors)

```@meta
CurrentModule = AdversarialFactors
```

作为因子的**隐式生成模型**——可以从中采样，却无法求值其密度的模型——以及把判别器读成它本来的东西：一个密度比估计器。

## 三个因子

```julia
src = NoiseSource(:z, 8; nsamples = 512)              # q(z)，发出粒子
gen = GeneratorFactor(my_decoder, (z = 8, x = 2))     # x = G_θ(z)
rat = RatioFactor(my_critic, 2)                        # log p(x) - log q(x)
```

三者都是**单向的**。生成器只是一个没有残差通路的函数，因此没有可反向运行的部分——对 ``G_\theta`` 求逆就是 GAN-inversion 问题，隐变量通道上的 `factor_message` 会如实说明，而不是假装可以做到。

这个包是唯一产生 `SampleBelief` 的包：一个带权粒子集，而不是点或参数化分布。

## 密度比恒等式

用相等的类先验训练一个分类器来分离 ``p`` 和 ``q``，在最优点处

```math
\operatorname{logit} D^\ast(x) = \log p(x) - \log q(x)
```

所以判别器的 logit *就是*对数密度比。`logratio` 与 `discriminator` 是同一个数字的两种读法。

## 重加权

比值在这里有用的原因与生成图像关系不大：重要性重加权需要的是*比值*而非密度，而分类器给你的正是比值。

```julia
pb, st = reweight(rat, particle_belief, ps, st)   # w_i ∝ w_i · r(x_i)
effective_sample_size(pb)                          # ……并检查它是否还有意义
weighted_mean(pb), weighted_cov(pb)
```

务必查看 `effective_sample_size`。重加权会使权重集中，粒子集可能塌缩到少数几个样本上，却不报任何错误。

## 它做不到什么

**对抗式训练。** 生成器下降的量正是判别器上升的量，而图的自由能只有一种符号取向。你可以在这里表达一个 GAN 的*接线*——它是一个 DAG，因为每个因子都是单向的——但不能表达它的目标。`RatioFactor` 上的 `local_free_energy` 报告的是因子-信念能量贡献，它一般不同于生成器在其原始样本分布下的期望。

这里不会训练这两个网络。Mycelium 将 RatioFactor 的似然势与粒子池化；显式的 `reweight` 施加同样的权重更新。施加同一个比值两次相当于对它取平方，这与证据被乘两次时的预期一致。

## API

```@index
Modules = [AdversarialFactors]
```

```@autodocs
Modules = [AdversarialFactors]
```

## 点博弈与一致性

当隐变量观测 `y` 为 Dirac 时，Generator 的博弈自由能和熵均为零。当 `π` 是固定的 Dirac 抽取且 `nsamples=1` 时，NoiseSource 也得到同样一对值，无需再次采样。对 Dirac 先验，Ratio 的博弈能量为 `-logratio`，熵为零。仍不支持非 Dirac 博弈先验：没有提供精确的重加权密度/熵律。粒子云没有 Lebesgue 密度（LP-006）。

`AffineGenerator(A,b)` 提供精确的高斯前向博弈，使用可逆方阵和恒等输入适配器：`y` 是隐变量高斯，`π` 缺席或为平凡信念。
`pushforward_entropy` 计算 `H(source)+log|det A|`；`entropy` 返回该值，
`free_energy` 返回其相反数。输出的条件化、奇异/矩形映射与反常源都会抛出异常。内建的标准正态 NoiseSource 在 `π=TrivialBelief()` 且无观测时具有精确的无条件熵，无需抽取粒子；自定义采样器不提供密度契约。

对调用者认证的非线性双射，`InvertibleGenerator(net,logabsdet)` 与
`estimate_pushforward_entropy(...;rng,nsamples)` 提供一个带采样标准误的 `EntropyEstimate`，该估计与精确博弈熵分开。有限支集/Dirac 律不会从有限的
Jacobian 期望获得 Lebesgue 熵。

Ratio 对 `logratio(x)` 发出一个 `LogPotentialBelief`，而不读取腔或目标输入。`invert` 和显式 `reweight` 返回后验。Mycelium 通过重要性加权将该势与粒子池化。图能量贡献是在重加权腔下对 `-logratio` 取平均；它不包含连续粒子熵，通常也不等于
`KL(q || p)`。

`test/conformance.jl` 检查点博弈、双粒子高斯比的闭式解、目标排斥，以及一个变量上带两个 RatioFactor 的粒子先验。两种插入顺序得到的权重都正比于先验与每个比值各乘一次的乘积（LP-016）。
