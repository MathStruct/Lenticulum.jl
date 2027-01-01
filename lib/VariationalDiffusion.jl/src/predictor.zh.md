#implementation

> `NoisePredictor` 把 Lux 模型包成 $\\varepsilon_\\theta(x,t)$ 并从中导出包
> 其余部分需要的两个量：**得分**与**去噪器**。

> 来源：代码：`predictor.jl`；噪声块：Bao et al., *One Transformer Fits All Distributions in Multi-Modal Diffusion at Scale*, ICML 2023（UniDiffuser）
>
> 文献：[[Bibliography#^bao2023unidiffuser|Bao et al. 2023]]
>
> 理论（CT-ML wiki）：[Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 1. 是 LuxCore，不是 Lux

提示词要包"某个 Lux.jl 模型"。它做到了——而 `Lux` 不是依赖。任何 Lux 层都是
`LuxCore.AbstractLuxLayer`，包装器只调 `LuxCore.apply(model, input, ps, st)`。
所以 `Lux`、`Zygote`、`Optimisers` 等都留在依赖树之外，恰如父包依赖的是
`LuxCore` 而非 `Lux`（[[Lux as a Parametric Lens]] §"What is kept
unchanged"）。

`NoisePredictor <: LuxCore.AbstractLuxWrapperLayer{:model}`，这是 LuxCore 的
"我的参数*就是*我孩子的参数、没有额外嵌套"技巧。所以

```julia
LuxCore.setup(rng, NoisePredictor(unet, VPSDE())) == LuxCore.setup(rng, unet)
```

包装零成本。这是项目逐名镜像 LuxCore API 的决定直接兑现（而非愿景化）的唯
一一处。

## 2. 三个量、一个网络

$$
\underbrace{\varepsilon_\theta(x,t)}_{\texttt{epsilon}}
\qquad
\underbrace{s_\theta = -\frac{\varepsilon_\theta}{\sigma_t}}_{\texttt{score}}
\qquad
\underbrace{\hat x_0 = \frac{x - \sigma_t\varepsilon_\theta}{\alpha_t}}_{\texttt{denoise}}
$$

第二与第三个是**导出的、不是学得的**，而它们是导出的这一点正是噪声预测器能
当先验而不只是当采样器的全部理由。

得分恒等式对扰动核精确：取
$x_t = \alpha_t x_0 + \sigma_t\varepsilon$，

$$\nabla_{x_t}\log p_{0t}(x_t\mid x_0) = -\frac{x_t-\alpha_t x_0}{\sigma_t^2} = -\frac{\varepsilon}{\sigma_t}$$

所以完美的 $\\varepsilon_\\theta$ 就是完美的得分。去噪器是 Tweedie 公式，
且

> [!important] Tweedie 是精确的，测试套件证明了它
> 对 Gaussian 数据 $x_0\sim\mathcal{N}(0,v_0)$，闭式后验均值是
> $\mathbb{E}[x_0\mid x_t] = \alpha_t v_0 x_t/(\alpha_t^2v_0+\sigma_t^2)$，
> 而 `denoise` 对每个被测的 $t$ **到浮点精度**复现它。Tweedie 公式把噪声预
> 测器变成 MMSE 去噪器；这是扩散模型作为先验的准确含义，也是 RED-Diff 正则
> 项对其计分的对象。

## 3. `input` 适配器

扩散架构对 $t$ 怎么进来各执一词：第二个位置参数、正弦嵌入、拼接的通道、一
个 `NamedTuple`。包装器取一个 `input` 函数（默认 `(x, t) -> (x, t)`），
**对时间嵌入一无所知**——那是模型的事。

代价是错的 `input` 会带着用户的错误消息在用户的模型里失败，而不是在这里带
着一个好的失败。不知道架构就无法验证它，所以不验证。

## 4. 实现困难

### 4.1 能只用前向处只用前向，不能处用任意 AD 后端

`epsilon` 是唯一前向求值网络的地方，而 RED-Diff 从不需要穿过 `model` 的反
向。这是 RED-Diff 的 stop-gradient 被提升为架构性质：采样与 RED-Diff 完全
无 AD 可工作。`reddiff.md` §5。

隐式学习器不同。其 Newton 步要输入 Jacobian、反向要参数 VJP。两者都走
`ad` 字段——任意 ADTypes 对象——由包扩展提供，所以包仍没有自己的 AD 依
赖。`epsilon` 自己调钩子 `_apply(ad, …)`，后端可以把它替换成编译的前向
（`ad = AutoReactant()`）。见 [[backends]]。用去噪得分匹配训练
$\\varepsilon_\\theta$ 是普通 Lux 训练（`examples/circle_mlp.jl`）。

### 4.2 `score` 里的 1/σ_t 是真实的奇性

`score` 除以 $\\sigma_t$，所以 $t=0$ 处不可用、即便有 `tmin` 下限小 $t$
处也不准。本包没有东西调用 `score`——RED-Diff 的梯度恰好用 $\\varepsilon$
空间表达以避开它——所以它为完整性而存在、也为在其上构建采样器的人。你在
$t=0$ 附近调用它，责任在你。

### 4.3 `denoising_loss` 返回标量，所以不能是向量能量

[[Scalar and Multivariate Energy]] 主张因子应暴露其*向量*残差，因为隐函数
定理需要 Jacobian。`denoising_loss` 立即塌缩为 `sum(abs2, ε̂ - ε)`。

向量残差就在那里——$\\varepsilon_\\theta - \\varepsilon$——返回它就能让
`SquaredNorm` 做标量化、并把扩散因子的能量空间变成 $\\mathbb{R}^n$ 而非
$\\mathbb{R}$。没做是因为 RED-Diff 的梯度已有闭式、而 Jacobian 恰是该方法
拒绝计算的东西；向量形式会是诚实的簿记而下游没有东西消费它。**记录为与
vault 宣称的设计的真实不一致，附理由。**

## 5. 在设备上运行

`NoisePredictor(model, schedule; input, ad, device = (to = gpu_device(), back = cpu_device()))`
在加速器上跑网络、其余留在原地。求解器的状态、场的噪声抽取、小的稠密块与
Krylov 向量留在 CPU。每个求值或求导网络的入口（`epsilon`、`energy`、
`energy_columns`、输入 Jacobian 及其块、输入 VJP 与 JVP、参数 VJP）用
`to` 移动其数组参数、调用一个不带设备的预测器拷贝、经 `back` 返回结果。
参数余切不移回：它们属于参数，调用方已把参数放在设备上。

两个决定使其快而不只是对。

- **导数发生在设备上。**第一版把模型包在一个移动其输入的层里。前向模式的
  对偶数于是先在 CPU 上做、转换、再进出每个 Hessian-向量乘积：4000 列的一
  次乘积 234 ms，而设备本身约需 20。把设备放在预测器入口处，对偶在设备上
  创建，同一乘积 21 ms。
- **钩子里没有 CPU-only 构造。**`collect` 把 GPU 数组搬回家、用 `zeros` 做
  的基向量住在 CPU。DifferentiationInterface 扩展用 `similar` 拷贝、把常数
  移到输入旁。设备上它用每个自由坐标一次乘积构建 Jacobian 与 Hessian 块，
  而非分块的 Jacobian。

`input` 函数收到设备数组、必须在设备上构建时间特征。每列八个数在 CPU 上做
好、拷到 `x` 旁。MLDataDevices 的 `gpu_device()` 还会把 `Float64` 转成
`Float32`；消费级 GPU 算 `Float64` 只有 1/64 的速率。

测试用 JLArrays 跑每个钩子——在 CPU 上运行、禁止标量索引的参考 GPU 数组类
型——所以 CPU-only 构造在没有 GPU 的 CI 里就失败。CUDA 上的实测开销在
[[energy_network]] §8。

## 6. 每个坐标块一个噪声水平

`NoisePredictor(model, schedule; input, blocks = [1:784, 785:794])` 把坐
标分成可处于不同噪声水平的块，如同 UniDiffuser 对图像与文本所做（Bao et
al. 2023）。时间于是是一个数（每块同水平）、每块一个时间的向量、或批的
$(\#\text{blocks}\times B)$ 矩阵；`input` 永远收到矩阵、每块建一个时间嵌
入。$\\alpha$ 与 $\\sigma$ 逐坐标作用：
$x_t = \alpha_\tau \odot x_0 + \sigma_\tau \odot \varepsilon$、`score` 逐
坐标除以 $\sigma$、`denoise` 逐坐标用 Tweedie 公式。

为什么：所有坐标一个水平时模型学该水平下的联合得分，而查询固定一些坐标、
网络却还期望它们带噪。低水平持有的块是**干净条件**，网络在其他块上的输出就
是条件得分 $\nabla\log p_t(x_F\mid x_C)$。水平 1 的块是噪声，输出是其他的边
际得分。一个网络于是服务联合、每个条件与每个边际，这是向每个方向查询的关
系所需要的（[[MNIST in Both Directions]] §6–7）。

- **训练**：`block_times(rng, pred, B; joint, clean)` 从 $[t_{\min}, 1]$
  独立抽每块的时间（比例 `joint` 的列共享一个时间；其余中比例 `clean` 的
  列恰好把一块保持在 $t_{\min}$，即持有干净块的查询所用的条件——均匀时间
  约 1% 的列才达到它），`denoising_gradient(pred, x₀, T, ε, ps, st;
  weights)` 以其块的水平给每个坐标加噪。`weights` 按坐标或按元素（矩阵）
  加权损失；小块（标签）需要大权重，干净持有的块可以排除（权重 0）：那里
  它是条件。在 MNIST 上正是这个训练让 label → image 样本干净（[[MNIST in
  Both Directions]] §9）。
- **闭式混合**保持精确。带逐坐标方差时，
  $p_\tau(x) = \sum_j w_j\,\mathcal N(x;\ \alpha\odot\mu_j,\
  \operatorname{diag}(\alpha^2 s^2 + \sigma^2))$；其 Jacobian 是
  $\operatorname{diag}(\sigma)$ 乘对称矩阵，所以 JVP 与 VJP 现在是分开的公
  式。
- **能量网络**有 $\\varepsilon = \sigma\odot\nabla_x E$ 与 Jacobian
  $\operatorname{diag}(\sigma)\nabla^2E$：
  $J^\top w = \nabla^2E\,(\sigma\odot w)$ 与
  $Jv = \sigma\odot\nabla^2E\,v$，各一次 Hessian-向量乘积。混合导数与之前
  一样取 $\sigma\odot w$。
- **$x$ 已在设备上**且无 `device` 时，宿主上给的时间以 $x$ 的元素类型移过去
  （LP-125，R2）。
- **设备上**时间矩阵随 $x$ 移动、$\sigma$ 在那里铺到坐标上；在 JLArrays 上
  测试。

相关：[[schedule]]、[[reddiff]]、[[factor]]、[[backends]]、[[The VP-SDE]]、
[[Lux as a Parametric Lens]]、[[Scalar and Multivariate Energy]]

Reactant 后端在追踪调用前检查层保持其状态。返回不同状态的层抛
`ArgumentError`。
