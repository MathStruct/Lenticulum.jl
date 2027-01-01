# 层级模型

在仓库根目录运行 `julia --project=docs lib/Lenticulum.jl/examples/hierarchical_models.jl`。解释是 vault 笔记
[`Hierarchical Models`](../vault/Factor%20Graphs/Hierarchical%20Models.md)；该脚本被
`test/hierarchical_models.jl` 包含而不运行 `main()`。

三个线性高斯层级，由 `GaussianPrior`、`GaussianFactor`、
`LinearConstraintFactor` 与 `DataFactor` 构建。不需要改动任何包源码或 API。每个
结果都与一个用普通线性代数做条件化的稠密高斯
（`schools_dense`、`slopes_dense`、`crossed_dense`）对比，后者与 Lenticulum 无共享代码。

| 示例 | 图 | 调度 | 检查内容 |
|---|---|---|---|
| 八学校（Rubin 1981），随机截距 | 树（绕 μ 的星形） | `tree_schedule` | 均值、方差、−log p(y∣τ)；一所没有数据的第九学校 |
| 随机斜率，5 组 × 6 点 | 树 | `tree_schedule` | 均值、2×2 协方差、−log p(y) |
| 交叉效应，4 行 × 3 列 | 6 个独立的环 | `flooding_schedule` | 均值精确；方差不精确 |

## 设计

- **量测是两块。**与定位教程一样，每次观测是一个
  指向辅助变量的噪声因子加一个 `DataFactor`，所以去掉读数后
  同一张图就变成预测器。
- **随机斜率把权重放在图上。**设计矩阵 $X_j$ 是观测
  `GaussianFactor` 的参数 `A`，而组的权重 $\\beta_j$ 是其*输入
  通道*。权重放在 `ps` 里的回归无法接受一个总体因子；这个
  可以，因为层级的任何东西都不触碰因子的参数。
- **交叉效应用 n 元约束。**每次观测是
  `LinearConstraintFactor((a = 1, b = 1), 1)`，读数作其常数 $c$：残差
  $a_r + b_c - y_{rc}$ 不经辅助变量就连接两个变量。
- **τ 是参数，不是变量。**总体方差是总体
  因子的噪声，所以本示例对它扫描：每个 τ 处的自由能是
  $-\\log p(y \\mid \\tau)$，网格上的均匀先验把扫描变成 τ 上混合的权重，在图外计算。把 τ 设为变量需要一个非高斯
  （Gamma 或逆 Gamma）信念，LenticulumCore 没有。

## 实测（2026-10-29）

- 八学校：图与稠密在 τ ∈ {0.5, 5, 10, 25} 时相差 $1.2\\cdot10^{-13}$ 以内（均值、方差、自由能），在 160 个网格点上 −log p(y∣τ) 相差
  $6.4\\cdot10^{-14}$ 以内。
- 边际似然在网格下端（τ = 0.25）最大：II 型极大
  似然把学校完全合并。τ ∈ [0.25, 40] 上的均匀先验下，E[τ∣y] = 6.61，
  学校 A 的效应是 11.41 ± 8.34（y = 28）。
- 随机斜率：图与稠密相差 $2.2\\cdot10^{-10}$ 以内。
- 交叉效应：收敛；均值与精确后验相差 $1.3\\cdot10^{-13}$ 以内；带环的
  方差是精确值的 0.599 到 0.646（过度自信）。

## 困难

- 一所没有数据的第九学校让它的总体因子向 μ 发送平凡消息；
  Mycelium 对此发出警告（`no informative inputs`），在这里是正确且无害的。
- 不允许 `τ = 0`（噪声协方差必须正定）；扫描从
  0.25 开始，完全合并的测试用 τ = 10⁻³。
- μ 的先验是 N(0, 100²) 而非平坦，这样稠密参考与图有相同的
  正常先验；测试中合并的均值计入其精度 $10^{-4}$。

`LENTICULUM_SMOKE=true`（`bench/smoke.jl`）以 2 个斜率组各 2 点、2×2 交叉效应与 2 个 τ 网格点运行本示例。
