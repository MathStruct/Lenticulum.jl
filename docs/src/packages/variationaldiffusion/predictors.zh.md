# [预测器与后端](@id vd-predictors)

```@meta
CurrentModule = VariationalDiffusion
```

## 小网络，任意 AD 后端

这里的扩散模型是**单个因子**联合空间上的先验，只含几个坐标，不是图像。每次查询都需要多次求值，因此重点是小模型，架构则不限。带正弦时间嵌入的 MLP 是已测试基线；
`input` 将 ``(x, t)`` 适配为模型所需的任意形式。

隐式学习器需要网络的两种导数：输入 Jacobian（用于 Newton 步和伴随求解）和参数 VJP（用于反向传播）。后端是预测器的字段：

```julia
using DifferentiationInterface, Zygote          # 或 Enzyme、ForwardDiff、Mooncake, …
pred = NoisePredictor(mlp, VPSDE(); input, ad = AutoZygote())

using Reactant                                  # XLA 编译的前向与 Enzyme VJP
pred = NoisePredictor(mlp, VPSDE(); input, ad = AutoReactant())
```

两者都是包扩展；缺少它们时，Jacobian 回退到有限差分。
`examples/circle_mlp.jl` 在 CPU 上用约 20 秒训练一个含 5k 参数的圆上 MLP，随后推断两个分支，并对照有限差分检查伴随。Lux 上的 Enzyme 请使用 `AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))`。

## 能量参数化的模型

`NoisePredictor(EnergyNetwork(net), VPSDE(); input, ad = AutoZygote())`：网络输出标量能量，``\varepsilon_\theta = \sigma_t\nabla_x E_\theta``，因此得分天生就是保守的。隐式学习器的场于是是 `implicit_energy` 的梯度，后者是学得关系的真实能量。使用 `denoising_gradient`（损失梯度是一个混合二阶导数，循环中没有嵌套 AD）和任意优化器训练。

`EnergyNetwork(net; reference = GaussianReference(X))` 会加上按数据拟合的对角高斯的精确能量，``\sum_i (x_i - \alpha_i\mu_i)^2 / 2(\alpha_i^2 v_i + \sigma_i^2)``，网络学习残差。其导数以闭式加入。在高噪声下——网络的 ε 误差在去噪图像中放大最明显——参考已经给出得分，但不含数据的相关性。在 MNIST 上，它使卷积能量网络的样本变得干净。

## 在 GPU 上

`device = (to = gpu_device(), back = cpu_device())`（MLDataDevices）使网络及其所有导数在 GPU 上运行，求解器状态则留在 CPU 上。请自行移动参数（`ps = gpu_device()(ps)`），并让 `input` 在 `x` 所在设备上构造时间特征。能量网络请使用 `ad = SecondOrder(AutoForwardDiff(), AutoZygote())`：随后在设备上先反向、再前向计算二阶导数。在 RTX 3080 上，MNIST 规模（794
个输入、两个含 512 单元的隐藏层）下，128 个点的一步训练耗时 6 毫秒，CPU 上为 300 毫秒。带十个自由坐标的分类查询在同时求解 1000 个查询时，每次迭代耗时 1.8 毫秒。Float64 下，结果与 CPU 约在
1e-7 内一致。

## 每块一个噪声水平

`NoisePredictor(net, VPSDE(); input, blocks = [1:784, 785:794])` 使坐标块处于不同噪声水平（[bao2023unidiffuser](@cite)）。此时时间可以是一个数、每块一个数，或每输入列一列的矩阵，`input` 接收该矩阵。使用
`block_times(rng, pred, B)`（每块时刻独立；`clean` 使一个块在一部分列中保持于 `tmin`，与查询中的处理相同）和 `denoising_gradient(…; weights)`（每坐标或每条目的损失权重）训练。保持在低水平的块是干净条件，处于水平 1 的块是噪声：一个网络给出联合得分、每个条件分布和所有边际。闭式混合和能量网络能精确处理逐坐标噪声，设备上同样如此。

## 闭式与核预测器

`GaussianMixtureEps` 是高斯混合的精确噪声预测器：求解器所需的每种导数都有闭式，因此它是测试 oracle。`kde_predictor` 将数据点转换为这样的混合（核密度估计），`OnlineKDE` 维护一个会从数据流学习并遗忘的版本。

## API

### 预测器

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["predictor.jl"]
```

### 闭式预测器

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["analytic.jl"]
```

### 核预测器

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["kernel.jl"]
```

### 能量网络

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["energy_network.jl"]
```
