# [预测器与后端](@id vd-predictors)

```@meta
CurrentModule = VariationalDiffusion
```

## 小网络，任意 AD 后端

这里的扩散模型是**单个因子**联合空间上的先验：几个坐标，
不是一张图像。每次查询要对它求值很多次，所以小模型才是重点，
架构是自由的。带正弦时间嵌入的 MLP 是测试过的基线；
`input` 把 ``(x, t)`` 适配到模型期望的任何形式。

隐式学习器需要网络的两种导数：输入 Jacobian（Newton 步、
伴随求解）与参数 VJP（反向传播）。后端是预测器的一个字段：

```julia
using DifferentiationInterface, Zygote          # 或 Enzyme、ForwardDiff、Mooncake, …
pred = NoisePredictor(mlp, VPSDE(); input, ad = AutoZygote())

using Reactant                                  # XLA 编译的前向与 Enzyme VJP
pred = NoisePredictor(mlp, VPSDE(); input, ad = AutoReactant())
```

两者都是包扩展；没有它们时 Jacobian 回退到有限差分。
`examples/circle_mlp.jl` 在 CPU 上约 20 秒内训练一个 5k 参数的圆上 MLP，
然后推断两个分支并把伴随对照有限差分检查。
对 Lux 上的 Enzyme 用 `AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))`。

## 能量参数化的模型

`NoisePredictor(EnergyNetwork(net), VPSDE(); input, ad = AutoZygote())`：网络输出
标量能量，``\varepsilon_\theta = \sigma_t\nabla_x E_\theta``，所以得分在构造上就是保守的。隐式
学习器的场于是是 `implicit_energy` 的梯度，即学得关系的一个真实
能量。用 `denoising_gradient`（损失梯度作为一个混合二阶
导数，循环中没有嵌套 AD）与任意优化器训练。

`EnergyNetwork(net; reference = GaussianReference(X))` 加上一个对角
高斯按数据拟合出的精确能量，``\sum_i (x_i - \alpha_i\mu_i)^2 / 2(\alpha_i^2 v_i + \sigma_i^2)``，
网络学习残差。其导数以闭式加入。在高噪声处——网络
的 ε 误差在去噪图像中被放得最大的地方——参考已经把
得分给到了数据的关联程度。在 MNIST 上，正是它让卷积
能量网络的样本干净。

## 在 GPU 上

`device = (to = gpu_device(), back = cpu_device())`（MLDataDevices）让网络及其全部
导数跑在 GPU 上，而求解器的状态留在 CPU 上。请自己移动参数
（`ps = gpu_device()(ps)`），并在 `input` 中于 `x` 所在的设备上构造时间
特征。能量网络请用 `ad = SecondOrder(AutoForwardDiff(), AutoZygote())`：
二阶导数随后是在设备上反向之上取前向。在 RTX 3080 上对 MNIST 规模（794
个输入、两个 512 的隐藏层），128 个点上的一步训练用 6 毫秒，
而 CPU 上是 300 毫秒。带十个自由坐标的分类查询在 1000 个
查询一起求解时每迭代 1.8 毫秒。Float64 下结果与 CPU 一致到约
1e-7。

## 每块一个噪声水平

`NoisePredictor(net, VPSDE(); input, blocks = [1:784, 785:794])` 让坐标块处在
不同的噪声水平（[bao2023unidiffuser](@cite)）。时间于是是一个数、每块一个数、或每输入列一列的矩阵，`input` 收到该矩阵。用
`block_times(rng, pred, B)`（每块独立的时刻；`clean` 让一个块保持在 `tmin`，占
一部分列，如同查询所做）与 `denoising_gradient(…; weights)`（每坐标或每条目的
损失权重）训练。保持在低水平的块是干净的条件，处于
水平 1 的块是噪声：一个网络给出联合得分、每个条件分布与每个边际。
闭式混合与能量网络精确处理逐坐标噪声，在
设备上同样如此。

## 闭式与核预测器

`GaussianMixtureEps` 是高斯混合的精确噪声预测器：求解器需要的
每种导数都有闭式，这使它成为测试的 oracle。`kde_predictor` 把数据点
变成这样的混合（核密度估计），`OnlineKDE` 维护一个从数据流学习
并遗忘的版本。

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
