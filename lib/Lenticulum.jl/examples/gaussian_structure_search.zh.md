# 高斯结构搜索（LP-010）

在仓库根目录运行 `julia --project=docs lib/Lenticulum.jl/examples/gaussian_structure_search.jl`。
公开的解释与实测轨迹在
[`Finding a Factor Graph`](../../../vault/Structure%20and%20Regimes/Finding%20a%20Factor%20Graph.md)。
该脚本被 `test/gaussian_structure_search.jl` 包含而不运行 `main()`。

这是顶层包的示例，因为 Lenticulum 拥有 `GaussianFactor` 与
`GaussianPrior`，而 Mycelium 拥有图/BP/Bethe 操作。不需要改动任何包源码或
公开 API。Newton 精度拟合与图 lasso 的 ADMM 是
小型稠密参考求解器，仅留在示例内部，而不是安装成
通用的结构学习设施。

流水线把均值固定在零，按精确的高斯极大似然拟合每个候选模型的全部允许精度
条目，把该精度表示为一元/二元高斯势，然后用 Mycelium 的 Bethe
归一化常数估计归一化后的数据 NLL。可选的 BIC 项统计 d 个对角元和每条边一个参数。势的
归一化常数同时出现在数据能量与未钳制的自由能中并相消。BP 在
新图上运行；不被求微分，也不用作拟合的
优化器。一条候选边会触发全部允许参数与一元余项的重新拟合。

分解要求严格对角占优，条件不满足时报错停止；它不处理任意的正定精度
矩阵。测试夹具有意选在这个类里。Newton 收敛与 BP 收敛都被
检查。Armijo 检验中一个小的目标-舍入余量避免目标
已到机器精度、而其梯度仍需一步 Newton 时的停滞。一元
消息与腔在同步 BP 之前被显式播种。

图 lasso 使用非对角惩罚约定与 rho=1 的 ADMM，遵循
Boyd 等（2011）§6.5 式 (6.5)。精度的近端步是对称特征分解；
分裂变量经软阈值后有精确的非对角零。原始与
对偶残差都必须收敛。固定的对数惩罚路径提出支集；
精确重拟合的 BIC 在其中选择。标签只在最终的精度/召回
报告中使用。测试除实际的链恢复与森林归一化对比外，还独立检查
KKT 条件与无惩罚的逆协方差
解。

主要的困难在统计而非计算：拟合的似然没有
自动的参数计数惩罚，而带环的 Bethe 误差可以盖过 BIC 的边代价。
默认的八变量运行即便带 BIC 也保留一条假边；更强耦合的
压力情形保留三条。误差也可能删掉一条真边，无论数据
多到什么程度：在等耦合的三
角形上搜索停在两条边（`bench/bethe_ranking.jl`，vault 笔记 RQ-004）。分开的六变量回归夹具能恢复它的链。
全部由 vault 笔记报告；不声称任何一致性或一般恢复保证。
没有删除搜索、留出调参、非高斯拟合、TDA 实现、
联合因子拆分或参数证据积分。

`LENTICULUM_SMOKE=true`（`bench/smoke.jl`）以 3 个变量、100 个样本与 2 个 lasso 惩罚运行本示例。
