#implementation

> 进入点的因子博弈与解出点的透镜博弈，针对 DEQ 与 NeuralODE 因子；
> 残差 Jacobian 提供连接两者的锚度量。

> 来源：原始推导；代码：`point_game.jl`、`deq.jl`、`neuralode.jl`、`../test/conformance.jl`
>
> 理论（CT-ML wiki）：[Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens)

## 两种求值

无极性的因子博弈把 `π` 映到第一通道、`y` 映到第二通道，沿用
`GaussianFactor`。两者都必须是通道维数的 Dirac 信念。它委托给
`local_free_energy`，所以它给进入的点计分而不做求逆。熵是标量零。

装配好的透镜把关系限制到一种极性。其博弈接受与 `invert` 相同的命名观测通道
输入，或单个 Dirac 观测。它运行 `invert`，然后在返回的点处给残差计分，并
加上未知量先验的代价。这实现了 Definition 20 的期望在那个点求逆之下，带指
定的残差加锚能量与零点信念熵。它不主张以先验为条件做求逆。DEQ 从先验热启
动；NeuralODE 在求逆中忽略它。

先验代价对 `TrivialBelief` 为零；对 Dirac 只在恰同一点为零、否则无穷（无穷哨
兵带锚自己的元素类型）；对真正的 Gaussian 是二次惩罚。后者相对 Gaussian 的
均值：`-log p(u*) + log p(μ)`，不含归一化常数。通道精度不软化 Dirac。软观
测、奇异 Gaussian 锚、非点观测与其他先验族抛出 `ArgumentError`。

两个博弈的值与熵都居住在 `ScalarEnergySpace()` 中，带恒等标量化。Core 的
`scalar_free_energy` 在某透镜的族提供博弈与标量化时接受该透镜；不对其他透镜
假设通用博弈。装配好的透镜已固定其极性，所以调用其标量包装无需 `polarity`
覆盖。任意点计分用 `energy`/`scalar_energy`，见
[[L-ADR-0003 Pointwise energy and free energy are separate levels]]。

## 恒等式及其极限

对固定的观测 `x`，设 `r(x,u*)=0` 且残差对 `u` 仿射。那么

$$
r(x,u_0)=J_u(u_0-u^*),\qquad
\tfrac12\|r(x,u_0)\|^2=\tfrac12(u^*-u_0)^\top J_u^\top J_u(u^*-u_0).
$$

右边是中心在 `u₀`、精度 `J_u'J_u` 的 Gaussian 锚下的透镜博弈，因为解出的残差
为零。等价地，它是无锚透镜博弈加上那个锚。调用方经 `energy_jacobian` 计算
`J_u` 并提供 Gaussian；博弈不从先验导出精度。该表示需要正定的 `J_u'J_u`；秩
亏的度量在这里不被支持为 Gaussian 锚。

对光滑非线性残差与在根处冻结的 Jacobian，Taylor 展开给出
`r(x,u₀)=J_u δ + O(‖δ‖²)`。平方能量一般相差 `O(‖δ‖³)`，不是精确恒等式。
`test/conformance.jl` 检查闭式的 DEQ/零流恒等式，并对一个二次 DEQ 推导立
方间隙；[[deq]] 与 [[neuralode]] 给出算术。

## 实现限制

博弈在**进入的**状态——求逆所解向的那个——处求值解出点的残差能量，并返回
求逆返回的状态，所以带状态的层每次博弈求值恰好前进一次（IL-M3：之前版本在
求逆后的状态处计分，使带状态的层双重前进并错计一个精确的离散终点）。被精确
解出的终点在进入状态处的自由能为零。熵只验证其域并返回零而不求解。点信念
约定不是相对 Lebesgue 测度的微分熵。不实现分布式求逆、Gaussian 协方差传输
或归一化后验博弈。DEQ 求解可能在到达根之前停止，反向的离散 ODE 流可能有往
返误差。博弈保留由此产生的残差能量；上面的精确恒等式要求其零残差前提。带
状态的层与既有求解器/积分器有同样的运行统计限制；见 [[deq]] 与
[[neuralode]]。

NeuralODE 透镜分发同时接受 `SolverInversion` 与 `ExactInversion`。显式与自适应
的终点积分在博弈中保留实际的反向往返残差；只有对称的固定步长、网格匹配的
配置能宣布离散精确性。两种情形的一致性见 [[neuralode]] §2 与 §4.3 及
`test/sciml.jl`。

`_incoming_point_messages` 被内联，使 Enzyme 能在活动分析之前消掉固定信念的
临时 NamedTuple。这个常量聚合的外联返回曾在仅参数的自由能梯度中引发活动性
错误。`test/parameter_ad.jl` 对全部四个 AD 后端把 DEQ 终点自由能梯度与闭式
残差梯度比较。
