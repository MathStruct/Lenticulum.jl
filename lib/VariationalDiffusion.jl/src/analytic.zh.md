#implementation

> 闭式噪声预测器：Gaussian 混合的最优 $\\varepsilon^\\ast$，带其精确输入
> Jacobian 与参数 VJP。一个窄分量的环是**带精确得分**的圆关系，这使隐式推
> 断及其反向传播可以用算术核对。

> 来源：代码：`analytic.jl`
>
> 理论（CT-ML wiki）：[Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## 1. 公式

对 VP-SDE 下的 $p_0 = \frac1J\sum_j\mathcal N(\mu_j, s^2I)$，$p_t$ 是均值为
$\alpha_t\mu_j$、方差为 $v_t = \alpha_t^2s^2+\sigma_t^2$ 的混合。记
$u_j = (x-\alpha_t\mu_j)/v_t$、响应度
$\gamma_j \propto \exp(-\lVert x-\alpha_t\mu_j\rVert^2/2v_t)$、
$\bar u = \sum_j\gamma_ju_j$：

$$
\varepsilon^\ast = \sigma_t\,\bar u,\qquad
\partial_x\varepsilon^\ast = \sigma_t\Bigl[\tfrac{1}{v_t}I - \textstyle\sum_j\gamma_j u_j(u_j-\bar u)^\top\Bigr],\qquad
(\partial_{\mu_j}\varepsilon^\ast)^\top w = \sigma_t\alpha_t\gamma_j\bigl[-\tfrac{w}{v_t} + u_j\,(u_j-\bar u)^\top w\bigr].
$$

输入 Jacobian 是 $\sigma_t$ 乘（$1/v_t$ 减 $u_j$ 的一个协方差），所以它是
**对称的**，恰如 $-\sigma_t\nabla^2\log p_t$ 必须的那样。

## 2. 实现困难

- **协方差项的符号。**第一个原型是 $+\operatorname{Cov}$；有限差分抓住了它
  （误差 0.58）。响应度的梯度是 $\gamma_j(\bar u - u_j)$，不是
  $\gamma_j(u_j - \bar u)$。
- **Log-sum-exp。**响应度从平移过的对数权计算，因为小 $t$ 时指数的量级是
  $1/v_t\sim10^4$。
- **等权、各向同性分量。**对沿曲线的关系足够；一般的权与协方差加参数但不
  加新想法。

## 3. 为什么它在 `src/` 而不在 `test/`

它是一个 *oracle*，与父包里 `GaussianFactor` 的角色相同。它也是可用的模型：
一个均值由 [[implicit]] 的伴随训练的混合是带精确得分的隐式学习器，
[[Backpropagation through Implicit Inference]] §7 用它从圆学出抛物线。

## 4. 它实现的导数接口

`epsilon_jacobian`、`epsilon_jacobian_block`（自由坐标上的块，对一个噪声水
平的节点求和）、`epsilon_vjp_input` 与 `epsilon_vjp_params` 在本文件中对每
个预测器定义。闭式预测器如上精确实现它们。围绕 Lux 网络的 `NoisePredictor`
经包扩展从其 `ad` 字段的 AD 后端获得它们；没有后端时 Jacobian 回退到有限差
分、VJP 抛出指名修复方法的错误（[[backends]]）。$\log p_t$ 的混合梯度与
Hessian 被 `MixtureProx`（精确的近端算子，[[proxdm]]）复用。

相关：[[implicit]]、[[predictor]]、[[backends]]、[[proxdm]]、[[Implicit Diffusion Learners]]

## LP-018 列时间与有限权重（2026-10-29）

一般的批输入 VJP 用对应的状态列选时间列，包括在噪声块上展开的标量时间。把
整个时间矩阵传进每个单点 Jacobian 曾导致形状错误。混合构造器的权重在求和
前按其最大值缩放，非有限的权重被拒绝。证据：`test/lp018.jl`，
"LP-018.4 generic batched VJP column times"（`epsilon = X .* T`，矩阵与标量
时间）与 "LP-018.9 mixture weights avoid finite overflow"。混合特有的
Jacobian 块、VJP 与 JVP 本就选逐列坐标时间。

## LP-113 评审修复

混合前向曾把整个批当作一个点那样把观测对分量均值广播。现在它在自己的噪声
水平处求值每列并加上相应的参数 VJP。`LP-113 VD-H1` 把批预测器、先验场与去
噪梯度与分开的逐列求值比较。

对该修复的评审（Gemini Hydrogen）发现两个缺口，都由 `LP-113 Q32 review` 展
示：宽度既非 1 也非批大小的时间矩阵被静默切到批（或抛 `BoundsError`）；现在
抛 `DimensionMismatch`。空批返回输入的元素类型，而满批返回与均值和时间提升
后的类型；现在两者一致。

## LP-114 默认尺度

默认的 Gaussian 混合宽度取均值的浮点元素类型。显式宽度保留其类型并参与通常
的提升。

输入有限差分按一加点的大小缩放步长并用工作原始类型。Float64 保留历史上的
相对步 `1e-6`。其他浮点类型用机器 epsilon 的立方根。

有限差分 Jacobian 从输入类型选增量、从第一个差分选矩阵元素类型。产生更宽
或对偶值输出的参数在 Jacobian 中保留该算术。混合对数密度从对数混合权重取
其 Gaussian 归一化器的类型，当全部输入用 Float32 时把 Float32 密度求值保持
在 Float32。
