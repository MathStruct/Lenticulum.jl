#implementation

> 公开的 Lenticulum 模块加载高斯、约束、非线性与似然
> 因子，连同它们的信念工具与可选的协方差学习 API。

> 来源：代码：`Lenticulum.jl`、`gaussian.jl`、`noise.jl`、`test/learnable_noise.jl`。
>
> 理论（CT-ML wiki）：[Statistical Games](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Games)。

`noise.jl` 在 `gaussian.jl` 之前加载，以便高斯构造器共享协方差
参数化与先验密度辅助器。该模块导出 `noise_covariance`、
`WishartPrecisionPrior` 与 `LogNormalVariancePrior`；谱 AD 规则仅在
ForwardDiff 或 ChainRulesCore 存在时加载。其理论与限制记录在
[[noise]] 与 [[lib/Lenticulum.jl/src/gaussian|gaussian]]。既有的因子导出保留各自含义。

## 精确组合（2026-10-27，LP-009）

该模块现在在高斯实现之后加载 `composition.jl`。它为高斯对扩展了
core 的 ComposedFactor，包括精确的塌缩、消息、博弈与
推前，并声明受支持的精确张量博弈分量。见 [[composition]]
与 `test/game_composition.jl`。其他组合律被显式声明为不受支持。

## AD 后端矩阵（Q5）

2026-11-24 用 `lib/Lenticulum.jl/test/ad_matrix.jl` 实测。

| 入口 | Zygote | ForwardDiff | Enzyme | Mooncake |
|---|---|---|---|---|
| `energy/GaussianFactor` | pass | pass | pass | pass |
| `factor_message/GaussianFactor` | pass | pass | broken: other | broken: mutation/unsupported construct |
| `local_free_energy/GaussianFactor` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `energy/GaussianPrior` | pass | pass | pass | pass |
| `factor_message/GaussianPrior` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `local_free_energy/GaussianPrior` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `energy/NonlinearFactor` | pass | pass | pass | pass |
| `factor_message/NonlinearFactor` | broken: mutation/unsupported construct | pass | broken: other | broken: mutation/unsupported construct |
| `local_free_energy/NonlinearFactor` | broken: mutation/unsupported construct | pass | broken: other | broken: mutation/unsupported construct |
| `energy/LinearConstraintFactor` | pass | pass | broken: mutation/unsupported construct | pass |
| `factor_message/LinearConstraintFactor` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `local_free_energy/LinearConstraintFactor` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `factor_message/HardConstraintFactor` | pass | pass | broken: other | broken: mutation/unsupported construct |
| `local_free_energy/HardConstraintFactor` | pass | pass | broken: other | broken: mutation/unsupported construct |
| `factor_message/SplitFactor` | broken: mutation/unsupported construct | pass | broken: other | broken: mutation/unsupported construct |
| `local_free_energy/SplitFactor` | broken: mutation/unsupported construct | pass | broken: other | broken: mutation/unsupported construct |
| `factor_message/ScaleShiftFactor` | pass | pass | skip | broken: mutation/unsupported construct |
| `local_free_energy/ScaleShiftFactor` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `energy/SwitchingConstraintFactor` | pass | pass | broken: other | broken: mutation/unsupported construct |
| `factor_message/SwitchingConstraintFactor` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `local_free_energy/SwitchingConstraintFactor` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `factor_message/RegimeFactor` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | pass |
| `local_free_energy/RegimeFactor` | pass | pass | broken: mutation/unsupported construct | pass |
| `energy/LikelihoodFactor` | pass | pass | pass | pass |
| `factor_message/LikelihoodFactor` | broken: mutation/unsupported construct | pass | broken: other | broken: mutation/unsupported construct |
| `local_free_energy/LikelihoodFactor` | pass | pass | broken: other | pass |
| `free_energy after infer!/Kalman` | pass | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `moment_statistics/regime` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `energy/HardConstraintFactor` | skip | skip | skip | skip |
| `energy/SplitFactor` | skip | skip | skip | skip |
| `energy/ScaleShiftFactor` | skip | skip | skip | skip |
| `energy/RegimeFactor` | skip | skip | skip | skip |

NonlinearFactor 与 LikelihoodFactor 使用连续输入，SplitFactor 使用传入信念，因为这些夹具的参数树为空。HardConstraintFactor、SplitFactor、ScaleShiftFactor 与 RegimeFactor 有图能量方法而没有逐点的 `energy` 方法。ScaleShiftFactor 消息的 Enzyme 反向隔离探针达到了它 185 秒的时限。

第一版默认矩阵用时 4m52s。默认层级现在覆盖逐点能量与高斯转移消息。修订后的慢速矩阵（包括两个图情形）用时 14m27s。

## 元素类型（Q4）

高斯、关系与似然实现使用 LenticulumCore 的数值类型
与零缓冲辅助器。这些辅助器检查数值输入存储，并让离散标签、
极性与结构标志与计算分离。

## 设备数组（Q7）

Adapt 是因子、噪声配置及其开放模型的直接依赖。高斯
操作复用 LenticulumCore 中的存储与分解入口。
