#implementation

> 闭式噪声预测器：Gaussian 混合的最优 $\varepsilon^\ast$，并带精确的输入
> Jacobian 和参数 VJP。一个由窄分量组成的环是**带精确得分**的圆关系，这使隐式推断及其反向传播能够用算术结果核对。

> 来源：代码：`analytic.jl`
>
> 理论（CT-ML wiki）：[Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 1. 公式

在 VP-SDE 下，设 $p_0 = \frac1J\sum_j\mathcal N(\mu_j, s^2I)$，则 $p_t$ 是均值为
$\alpha_t\mu_j$、方差为 $v_t = \alpha_t^2s^2+\sigma_t^2$ 的混合。记
$u_j = (x-\alpha_t\mu_j)/v_t$、响应度
$\gamma_j \propto \exp(-\lVert x-\alpha_t\mu_j\rVert^2/2v_t)$、
$\bar u = \sum_j\gamma_ju_j$：

$$
\varepsilon^\ast = \sigma_t\,\bar u,\qquad
\partial_x\varepsilon^\ast = \sigma_t\Bigl[\tfrac{1}{v_t}I - \textstyle\sum_j\gamma_j u_j(u_j-\bar u)^\top\Bigr],\qquad
(\partial_{\mu_j}\varepsilon^\ast)^\top w = \sigma_t\alpha_t\gamma_j\bigl[-\tfrac{w}{v_t} + u_j\,(u_j-\bar u)^\top w\bigr].
$$

输入 Jacobian 是 $\sigma_t$ 乘以（$1/v_t$ 减去 $u_j$ 的协方差矩阵），因此它是
**对称的**，与 $-\sigma_t\nabla^2\log p_t$ 必须满足的性质一致。

## 2. 实现困难

- **协方差项的符号。**第一个原型使用 $+\operatorname{Cov}$；有限差分发现了这一错误（误差 0.58）。响应度的梯度是 $\gamma_j(\bar u - u_j)$，不是
  $\gamma_j(u_j - \bar u)$。
- **Log-sum-exp。**响应度从平移后的对数权重计算，因为小 $t$ 时指数的量级为
  $1/v_t\sim10^4$。
- **等权和各向同性分量。**对于沿曲线的关系已经足够；一般权重和协方差会增加参数，但不会带来新想法。

## 3. 为什么它在 `src/` 而不在 `test/`

它是一个 *oracle*，与父包中 `GaussianFactor` 的角色相同。它也是可用的模型：一个均值由 [[implicit]] 的伴随训练的混合模型是带精确得分的隐式学习器，
[[Backpropagation through Implicit Inference]] §7 用它从圆学习抛物线。

## 4. 它实现的导数接口

`epsilon_jacobian`、`epsilon_jacobian_block`（自由坐标上的块，对同一噪声水平的各节点求和）、`epsilon_vjp_input` 与 `epsilon_vjp_params` 在本文件中为每个预测器定义。闭式预测器如上精确实现这些接口。包裹 Lux 网络的 `NoisePredictor`
通过包扩展从其 `ad` 字段指定的 AD 后端获得这些接口；未设置 AD 后端时，Jacobian 回退到有限差分，VJP 抛出指明修复方法的错误（[[backends]]）。`MixtureProx`（精确的近端算子，[[proxdm]]）复用混合模型的 $\log p_t$ 梯度与
Hessian。

相关：[[implicit]]、[[predictor]]、[[backends]]、[[proxdm]]、[[Implicit Diffusion Learners]]

## LP-018 列时间与有限权重（2026-10-29）

一般批输入 VJP 按对应的状态列选择时间列，包括在噪声块上展开的标量时间。将整个时间矩阵传入每个单点 Jacobian 曾导致形状错误。混合构造器的权重在求和前除以其最大值，非有限权重会被拒绝。证据：`test/lp018.jl`，
"LP-018.4 generic batched VJP column times"（`epsilon = X .* T`，矩阵与标量时间）与 "LP-018.9 mixture weights avoid finite overflow"。混合特有的
Jacobian 块、VJP 和 JVP 本来就按列选择坐标时间。

## LP-113 评审修复

混合前向曾将观测对分量均值广播，就像整个批只是一个点。现在它在各自的噪声水平下逐列求值，并加上相应的参数 VJP。`LP-113 VD-H1` 将批预测器、先验场和去噪梯度与分开的逐列求值比较。

对该修复的评审（Gemini Hydrogen）发现两个缺口，都由 `LP-113 Q32 review` 展示：宽度既不是 1 也不是批大小的时间矩阵会被静默截断到批大小（或抛出 `BoundsError`）；现在会抛出 `DimensionMismatch`。修复前，空批返回输入的元素类型，非空批则返回与均值和时间提升后的类型；现在两者一致。

## LP-114 默认尺度

默认的 Gaussian 混合宽度使用均值的浮点元素类型。显式宽度保留其类型并参与通常的提升。

输入有限差分的步长按（1 + 该点大小）缩放，并使用工作原初类型。Float64 保留历史相对步长 `1e-6`。其他浮点类型使用机器 epsilon 的立方根。

有限差分 Jacobian 从输入类型选择增量，矩阵元素类型则取自第一个差分结果。产生更宽的类型或对偶值输出的参数会在 Jacobian 中保留该算术。混合模型对数密度所用的 Gaussian 归一化器，其类型取自对数混合权重，当所有输入都使用 Float32 时，密度求值也保持在 Float32。
