#implementation #derivation

> 精确的塌缩线性-Gaussian 复合，内部通道被积分掉。张量博弈用分量通道信念的显式独立乘积。

> 来源：原始 Gaussian 边际化，在 `test/game_composition.jl` 中检查；代码：`composition.jl`、`lib/LenticulumCore.jl/src/statistical_game.jl`。
>
> 理论（CT-ML wiki）：[Composition of Statistical Games](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22)

## 塌缩一对（2026-10-27，LP-009）

对 $u=Ax+a+\epsilon_1$、$y=Bu+b+\epsilon_2$，独立 Gaussian 噪声给出

$$
y\mid x\sim N(BAx+Ba+b,\;BQ_1B^\top+Q_2).
$$

`ComposedFactor(::GaussianFactor,::GaussianFactor)` 将这一精确条件分布用于其能量空间、残差、标量化、消息、求逆、熵、博弈和图自由能。端点通道被暴露；共享的内部通道消失。维度与中间通道名必须匹配；端点名必须不同。参数/状态树保留 `(first,second)`。每次调用都会读取当前学得的协方差；分量噪声超先验被拒绝，因为塌缩似然没有算上它们。残差标量化局部化到参数的当前协方差。每个
GaussianFactor 及该对上的 `pushforward` 支持正常的 Gaussian/Dirac 输入。

所得自由能恰是 GaussianFactor 既有的进入消息量：期望的归一化条件能量减后验熵。先验自身的负对数密度仍单独作为先验因子的贡献。这是一个**塌缩**博弈，不是 `compose_free_energy` 保留内部通道熵的路径式对。在各自均值处把分量自由能相加，两种结果都得不到。

公共检查器在两个端点极性下运行。测试独立消去内部 Gaussian，并推导后验、拟合结果、归一化因子和熵，还将顺序推前得到的均值和协方差与塌缩结果比较。同时检查点观测和软 Gaussian
观测，以及不兼容的维度和不支持的泛型分量。

## 独立乘积

Core 的 TensorFactor 按顺序接受 `π` 和 `y`，二者都是键与 `parts` 完全相同的 NamedTuple。每个条目都提供相应分量完整的先验/观测通道博弈。这是显式的乘积信念约定；相关的联合 Gaussian 被拒绝而非投影到边际。结果保留分支分级，状态按分支传播，标量化把它们的标量自由能与熵相加。

只接受声明了精确乘积博弈的分量：GaussianFactor、GaussianPrior、受支持的
Gaussian 对、及它们的嵌套乘积。其他分量会抛出异常。测试将分级分量、熵和标量和与闭式结果对照。不加任何张量图接线或乘积信念求逆：该 API 组合独立的通道博弈，所以通用的连接因子检查器不适用于 TensorFactor 本身。一般复合因子（包括嵌套链）仍不受支持，并会给出显式原因。不添加任何梯度耦合行为。

## LP-011 实现（2026-10-27）

塌缩 Gaussian 端点博弈接受全部四种耦合注记。其对角的既有导数已经积分了内部连线，因此，精确路径式端点梯度和解析路径式端点梯度都与它一致。得分梯度对 Dirac 端点采样精确的内部后验并返回 GradientEstimate。每个重复样本对联合 NLL + 对数后验求导，并加上以“参考端点自由能减固定基线”为权重的后验得分项。取端点 NLL 作为基线可消掉该得分噪声。其他得分端点定义域会抛出异常。通用核心回退会拒绝不支持族的非对角梯度求值。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不支持的组合在
[[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。

## LP-002 batch B 重放上下文（2026-10-27）

私有的梯度消息钩子现在以所选 AD 后端作为第一个参数。
GaussianFactor、GaussianPrior 与 GaussianComposite 保留既有的函数式消息公式并转发该常数上下文。第一次完整的顶层运行发现，保留旧签名会绕过这些方法，并使普通的 Cholesky 求逆消息在 Zygote 下被追踪进 LAPACK。更新全部三个特化后，恢复了既有的矩阵求逆重放路径，且不改变普通推断的算术。
`test/gradient_couplings.jl` 将 Gaussian 边际似然梯度与闭式对照，并实际执行塌缩复合；不添加稠密 Gaussian 设备分解。

## 元素类型（Q4）

塌缩协方差取端点输入与两个参数子树的类型。固定的分量协方差在传播前转换，得分求值所用的归一化因子采用算术的元素类型。独立张量博弈把每个分量各自的参数子树和信念传给该分量处理。

## 设备数组（Q7）

塌缩 Gaussian 因子把其分量噪声与仿射参数带到所选后端。并在所选后端验证和使用复合协方差。设备矩阵测试复用元素类型组合的夹具。

LP-114 LT-M11h 在梯度、透镜、逐点与推前路径中把输入上下文传给 Gaussian 塌缩。确定设备时，信念和点优先于参数。委托的推前操作将矩和系数对齐到工作协方差。
