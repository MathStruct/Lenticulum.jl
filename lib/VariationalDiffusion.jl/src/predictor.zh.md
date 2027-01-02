#implementation

> `NoisePredictor` 把 Lux 模型包成 $\varepsilon_\theta(x,t)$ 并从中导出包其余部分需要的两个量：**得分**与**去噪器**。

> 来源：代码：`predictor.jl`；噪声块：Bao et al., *One Transformer Fits All Distributions in Multi-Modal Diffusion at Scale*, ICML 2023（UniDiffuser）
>
> 文献：[[Bibliography#^bao2023unidiffuser|Bao et al. 2023]]
>
> 理论（CT-ML wiki）：[Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 1. 是 LuxCore，不是 Lux

需求要求该包"包装某个 Lux.jl 模型"。该包做到了这一点——而 `Lux` 不是依赖。任何 Lux 层都是
`LuxCore.AbstractLuxLayer`，包装器只调用 `LuxCore.apply(model, input, ps, st)`。因此 `Lux`、`Zygote`、`Optimisers` 等都留在依赖树之外，与父包依赖
`LuxCore` 而非 `Lux` 的方式一致（[[Lux as a Parametric Lens]] §"What is kept
unchanged"）。

`NoisePredictor <: LuxCore.AbstractLuxWrapperLayer{:model}`，这是 LuxCore 的
"我的参数*就是*我子层的参数，没有额外嵌套"技巧。因此

```julia
LuxCore.setup(rng, NoisePredictor(unet, VPSDE())) == LuxCore.setup(rng, unet)
```

包装没有额外成本。这是项目逐名镜像 LuxCore API 的决定直接带来收益、而不只是停留在设想中的唯一一处。

## 2. 三个量、一个网络

$$
\underbrace{\varepsilon_\theta(x,t)}_{\texttt{epsilon}}
\qquad
\underbrace{s_\theta = -\frac{\varepsilon_\theta}{\sigma_t}}_{\texttt{score}}
\qquad
\underbrace{\hat x_0 = \frac{x - \sigma_t\varepsilon_\theta}{\alpha_t}}_{\texttt{denoise}}
$$

第二与第三个是**导出的，而不是学习得到的**；它们是导出的这一点，正是噪声预测器可以用作先验、而不只是采样器的全部理由。

对于扰动核，得分恒等式精确成立：取
$x_t = \alpha_t x_0 + \sigma_t\varepsilon$，

$$\nabla_{x_t}\log p_{0t}(x_t\mid x_0) = -\frac{x_t-\alpha_t x_0}{\sigma_t^2} = -\frac{\varepsilon}{\sigma_t}$$

因此完美的 $\varepsilon_\theta$ 就是精确的得分。去噪器是 Tweedie 公式，且

> [!important] Tweedie 是精确的，测试套件证明了它
> 对 Gaussian 数据 $x_0\sim\mathcal{N}(0,v_0)$，闭式后验均值是
> $\mathbb{E}[x_0\mid x_t] = \alpha_t v_0 x_t/(\alpha_t^2v_0+\sigma_t^2)$，而 `denoise` 对每个被测的 $t$ 都在浮点精度内复现它。Tweedie 公式把噪声预测器变成 MMSE 去噪器；这正是扩散模型可以作为先验的确切含义，也是 RED-Diff 正则项所对照的对象。

## 3. `input` 适配器

扩散架构对 $t$ 的传入方式各有不同：第二个位置参数、正弦嵌入、拼接的通道、一个 `NamedTuple`。包装器接受一个 `input` 函数（默认 `(x, t) -> (x, t)`），
**对时间嵌入一无所知**——那是模型的事。

代价是错误的 `input` 会在用户的模型里失败，并显示用户的错误消息，而不是在这里给出清晰的错误消息。不了解架构就无法验证它，因此不对它作验证。

## 4. 实现困难

### 4.1 能只用前向处只用前向，不能处用任意 AD 后端

`epsilon` 是唯一对网络作前向求值的地方，而 RED-Diff 从不需要对 `model` 作反向传播。这正是把 RED-Diff 的 stop-gradient 提升为架构性质：采样和 RED-Diff 完全可以在没有 AD 的情况下工作。`reddiff.md` §5。

隐式学习器不同。其 Newton 步需要输入 Jacobian，反向传播需要参数 VJP。两者都通过 `ad` 字段（任意 ADTypes 对象）完成，并由包扩展提供实现，因此该包仍然没有自己的 AD 依赖。`epsilon` 自身调用钩子 `_apply(ad, …)`，后端可以将其替换为编译后的前向传播（`ad = AutoReactant()`）。见 [[backends]]。通过去噪得分匹配训练
$\varepsilon_\theta$ 是普通的 Lux 训练（`examples/circle_mlp.jl`）。

### 4.2 `score` 里的 1/σ_t 是真实的奇性

`score` 除以 $\sigma_t$，因此在 $t=0$ 处不可用；即使有 `tmin` 下限，在较小的 $t$
处也不准确。本包没有任何代码调用 `score`——RED-Diff 的梯度恰好用 $\varepsilon$
空间表达以避开它——因此它的存在是为了完整性，也供想在其上构建采样器的人使用。若在
$t=0$ 附近调用它，由此产生的后果由调用方负责。

### 4.3 `denoising_loss` 返回标量，所以不能是向量能量

[[Scalar and Multivariate Energy]] 主张因子应暴露其*向量*残差，因为隐函数定理需要 Jacobian。`denoising_loss` 直接塌缩为 `sum(abs2, ε̂ - ε)`。

向量残差就在现成的位置——$\varepsilon_\theta - \varepsilon$——返回它就能让
`SquaredNorm` 作标量化，并把扩散因子的能量空间变成 $\mathbb{R}^n$ 而非
$\mathbb{R}$。没有这样做，是因为 RED-Diff 的梯度已经有闭式，而 Jacobian 正是该方法拒绝计算的对象；向量形式虽然能如实记账，但下游没有代码使用它。**这里记录为与
vault 所宣称设计之间真实不一致，并附上原因。**

## 5. 在设备上运行

`NoisePredictor(model, schedule; input, ad, device = (to = gpu_device(), back = cpu_device()))`
在加速器上运行网络，其余部分留在原处。求解器的状态、场的噪声抽取、小的稠密块与
Krylov 向量留在 CPU。每个对网络求值或求导的入口（`epsilon`、`energy`、
`energy_columns`、输入 Jacobian 及其块、输入 VJP 与 JVP、参数 VJP）都用
`to` 移动数组参数，调用一个不带设备的预测器副本，再经 `back` 返回结果。参数余切不移回：它们属于参数，调用方已把参数放在设备上。

两个设计决定使它不仅正确，而且快速。

- **导数发生在设备上。**第一版把模型包在一个移动其输入的层里。前向模式的对偶数于是先在 CPU 上创建、转换，再进出每次 Hessian-向量乘积：对 4000 列作一次乘积需 234 ms，而设备本身约需 20 ms。改为在预测器入口处处理设备后，对偶在设备上创建，同一乘积耗时 21 ms。
- **钩子中没有仅限 CPU 的构造。**`collect` 把 GPU 数组传回主机，用 `zeros` 构造的基向量位于 CPU。DifferentiationInterface 扩展用 `similar` 复制，并将常量移到输入附近。设备上它用每个自由坐标一次乘积构建 Jacobian 与 Hessian 块，而不是分块构建 Jacobian。

`input` 函数收到设备数组，必须在设备上构建时间特征。每列的八个数在 CPU 上构造，再复制到 `x` 旁。MLDataDevices 的 `gpu_device()` 还会把 `Float64` 转成
`Float32`；消费级 GPU 计算 `Float64` 的速率是 `Float32` 的 1/64。

测试用 JLArrays 运行每个钩子——即在 CPU 上运行、并禁止标量索引的参考 GPU 数组类型——因此，即使 CI 没有 GPU，仅限 CPU 的构造也会失败。CUDA 上的实测开销在
[[energy_network]] §8。

## 6. 每个坐标块一个噪声水平

`NoisePredictor(model, schedule; input, blocks = [1:784, 785:794])` 把坐标分成可处于不同噪声水平的块，如同 UniDiffuser 对图像与文本所做（Bao et
al. 2023）。此时时间可以是一个数（所有块处于同一水平）、每个块一个时间的向量，或批量的
$(\#\text{blocks}\times B)$ 矩阵；`input` 始终收到矩阵，并为每块构建一个时间嵌入。$\alpha$ 与 $\sigma$ 逐坐标作用：
$x_t = \alpha_\tau \odot x_0 + \sigma_\tau \odot \varepsilon$，`score` 逐坐标除以 $\sigma$，`denoise` 逐坐标使用 Tweedie 公式。

原因如下：所有坐标处于同一水平时，模型学习该水平下的联合得分，而查询会固定一些坐标，网络却仍期望这些坐标带噪。保持在较低噪声水平的块是**干净条件**，网络在其他块上的输出就是条件得分 $\nabla\log p_t(x_F\mid x_C)$。处于水平 1 的块是噪声，输出是其他坐标的边际得分。一个网络于是同时提供联合、各种条件和各种边际得分，这是向每个方向查询的关系所需要的（[[MNIST in Both Directions]] §6–7）。

- **训练**：`block_times(rng, pred, B; joint, clean)` 从 $[t_{\min}, 1]$
  独立抽取每个块的时间（比例 `joint` 的列共享一个时间；其余列中，比例 `clean` 的列恰好将一个块保持在 $t_{\min}$，这是固定干净块的查询所用的条件——均匀时间仅在约 1% 的列达到这一条件），`denoising_gradient(pred, x₀, T, ε, ps, st; weights)`
  按各坐标所属块的水平加噪。`weights` 按坐标或按矩阵元素对损失加权；小块（标签）需要大权重，保持干净的块可以排除（权重 0），因为那里它是条件。在 MNIST 上，正是这个训练使 label → image 样本变得干净（[[MNIST in Both Directions]] §9）。
- **闭式混合**保持精确。带逐坐标方差时，
  $p_\tau(x) = \sum_j w_j\,\mathcal N(x;\ \alpha\odot\mu_j,\ \operatorname{diag}(\alpha^2 s^2 + \sigma^2))$；其 Jacobian 是
  $\operatorname{diag}(\sigma)$ 与一个对称矩阵的乘积，因此 JVP 与 VJP 现在是分开的公式。
- **能量网络**有 $\varepsilon = \sigma\odot\nabla_x E$ 与 Jacobian
  $\operatorname{diag}(\sigma)\nabla^2E$：
  $J^\top w = \nabla^2E\,(\sigma\odot w)$ 与
  $Jv = \sigma\odot\nabla^2E\,v$，每式各需一次 Hessian-向量乘积。混合导数仍与之前一样取 $\sigma\odot w$。
- **$x$ 已在设备上**且未提供 `device` 时，主机上给定的时间会按 $x$ 的元素类型移到设备上（LP-125，R2）。
- **设备上**时间矩阵随 $x$ 移动，$\sigma$ 在那里展开到各坐标；已在 JLArrays 上测试。

相关：[[schedule]]、[[reddiff]]、[[factor]]、[[backends]]、[[The VP-SDE]]、
[[Lux as a Parametric Lens]]、[[Scalar and Multivariate Energy]]

Reactant 后端在追踪调用前检查层是否保持其状态。返回不同状态的层会抛出
`ArgumentError`。
