#implementation #derivation

> 精确的塌缩线性-Gaussian 复合，内部通道被积分掉。张量博弈用分量通道信
> 念的显式独立乘积。

> 来源：原始 Gaussian 边际化，在 `test/game_composition.jl` 中检查；代码：`composition.jl`、`lib/LenticulumCore.jl/src/statistical_game.jl`。
>
> 理论（CT-ML wiki）：[Composition of Statistical Games](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22)

## 塌缩一对（2026-10-27，LP-009）

对 $u=Ax+a+\epsilon_1$、$y=Bu+b+\epsilon_2$，独立 Gaussian 噪声给出

$$
y\mid x\sim N(BAx+Ba+b,\;BQ_1B^\top+Q_2).
$$

`ComposedFactor(::GaussianFactor,::GaussianFactor)` 用该精确条件于其能量
空间、残差、标量化、消息、求逆、熵、博弈与图自由能。端点通道被暴露；共享
的内部通道消失。维度与中间通道名必须匹配；端点名必须不同。参数/状态树保
留 `(first,second)`。当前学得的协方差每次调用都被读取；分量噪声超先验被拒
绝，因为塌缩似然没有算上它们。残差标量化局部化到参数的当前协方差。每个
GaussianFactor 及该对上的 `pushforward` 支持正常的 Gaussian/Dirac 输入。

所得自由能恰是 GaussianFactor 既有的进入消息量：期望的归一化条件能量减后
验熵。先验自身的负对数密度仍是单独的先验因子贡献。这是一个**塌缩**博弈，
不是 `compose_free_energy` 保留内部通道熵的路径式对。在均值处把分量自由能
相加两个律都给不出。

公共检查器在两个端点极性下运行。测试独立消去内部 Gaussian、推导后验、拟
合、归一化因子与熵，并把顺序推前与塌缩均值和协方差比较。点与软 Gaussian
观测被检查，不兼容的维度与不支持的泛型分量也是。

## 独立乘积

Core 的 TensorFactor 接受 `π` 与 `y` 为按键恰如 `parts` 的 NamedTuple、按
序。每个表项提供其分量完整的先验/观测通道博弈。这是显式的乘积信念约定；相
关的联合 Gaussian 被拒绝而非投影到边际。结果保留分支分级，状态按分支传
播，标量化把它们的标量自由能与熵相加。

只接受声明了精确乘积博弈的分量：GaussianFactor、GaussianPrior、受支持的
Gaussian 对、及它们的嵌套乘积。其他分量抛出。测试把分级分量、熵与标量和
对照闭式。不加任何张量图接线或乘积信念求逆：该 API 组合独立的通道博弈，
所以公共的有线因子检查器不适用于 TensorFactor 本身。一般复合因子（含嵌套
链）仍不支持、附显式理由。不加任何梯度耦合行为。

## LP-011 实现（2026-10-27）

塌缩 Gaussian 端点博弈接受全部四种耦合注记。其对角的既有导数已经积分了内
部连线，所以精确与解析的路径式端点梯度与它一致。得分梯度对 Dirac 端点采样
精确的内部后验并返回 GradientEstimate。重复对联合 NLL + 对数后验求导、并加
以参考端点自由能减固定基线加权的后验得分项。等于端点 NLL 的基线消掉该得
分噪声。其他得分端点域抛出。泛型 core 回退对不支持的族拒绝非对角梯度求
值。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不支持的组合在
[[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。

## LP-002 batch B 重放上下文（2026-10-27）

私有的 gradient-message 钩子现在以所选 AD 后端为其第一个参数。
GaussianFactor、GaussianPrior 与 GaussianComposite 保留既有的函数式消息公
式并转发该常数上下文。第一次完整的顶层运行发现，留着旧签名会绕过这些方
法、把普通的 Cholesky 求逆消息在 Zygote 下追踪进 LAPACK。更新全部三个特
化恢复既有的矩阵求逆重放路径而不改普通推断算术。
`test/gradient_couplings.jl` 把 Gaussian 边际似然梯度对照闭式并练习塌缩复
合；不加稠密 Gaussian 设备分解。

## 元素类型（Q4）

塌缩协方差取端点输入与两个参数子树的类型。固定的分量协方差在传播前转
换，得分求值用算术元素类型的归一化因子。独立的张量博弈以各自的参数子树
与信念委托给每个分量。

## 设备数组（Q7）

塌缩 Gaussian 因子把其分量噪声与仿射参数带到所选后端。复合协方差在那里验
证并使用。设备矩阵复用元素类型组合的夹具。

LP-114 LT-M11h 在梯度、透镜、逐点与推前路径中把输入上下文传给 Gaussian 塌
缩。信念与点先于参数供给设备。被委托的推前把其矩与系数对齐到工作协方差。
