#implementation #overview

> **MyceliumLearning** 包含改变因子图参数所需的功能：自由能的梯度、期望最大化与优化器步。它于
> 2026 年 11 月从 Mycelium 拆分（[[Refactor 2026-11]]）；Mycelium 推断，本包学习。

> 来源：代码：`MyceliumLearning.jl`；测试：`lib/MyceliumLearning.jl/test/`，以及 `lib/Lenticulum.jl/test/` 的学习测试（`lp020.jl`、`lp021.jl`、`em.jl`、`gaussian_oracle.jl`）

## 这里面有什么

| 文件 | 内容 | 注 |
|---|---|---|
| `gradient.jl` | 图的 `free_energy_gradient`、`parameter_step` | [[gradient]] |
| `gradient_couplings.jl` | 逐边耦合、有限调度的重放、得分估计、`StraightThroughFactor` | [[gradient_couplings]] |
| `graph_adjoint.jl` | 收敛的消息不动点的隐式伴随 | [[graph_adjoint]] |
| `em.jl` | `em_step`、`fit_em`、`m_step` 钩子 | [[em]] |
| `sample_gradient.jl` | 对 `SampleBuffer` 的样本取平均的梯度 | [[sample_gradient]] |
| `energy_discrepancy.jl` | 针对某个学得能量的损失，该能量并非其数据的归一化密度 | [[energy_discrepancy]] |
| `energy_level.jl` | 使能量成为归一化密度的常数及其标准误 | [[energy_level]] |

## 边界

Mycelium 不依赖这个包。这个包在 `MyceliumLearning.jl` 顶部的一个显式列表中导入所用的 Mycelium 名称（包括内部名称）；该列表由源码生成，需要新名称时手工扩充。

以下内容留在 Mycelium 中，因为推断需要它们，或因子类型会在那里扩展它们：

- 钩子 `factor_belief`、`belief_free_energy`、`factor_beliefs`、`belief_free_energies`
  （一个因子在给定信念下的信念与自由能）；
- `learns_unnormalised`（因子类型的一个 trait）；
- 检查 `_check_energy_edges` 与 `_check_tied_state`；
- 更新规则 `GradientDescent`、`Momentum`、`Nesterov` 与 `OptimiserFactor`（一个发出参数值的因子）；
- 冻结坐标的扁平向量辅助函数（`_gather_active`、`_mask_gradient`）。

因子类型通过在 Mycelium 中实现两个信念钩子（用于梯度）和 `MyceliumLearning.m_step`（用于 EM）来接入学习。

## 它做不到什么

- `free_energy_gradient(store, graph, …)` 方法从第三个包扩展了 LenticulumCore 中函数在
  Mycelium 类型上的定义。在同一个仓库内这是便利的；按字面理解属于类型盗用，且意味着只有加载这个包后梯度才存在。
- 测试尚未完全归类：高斯因子上图梯度的测试在
  `lib/Lenticulum.jl/test/`，因为因子在那里。
- 设备（JLArrays）重放测试只在 `LENTICULUM_DEVICE_TESTS=true` 时运行。

## 设备数组（Q7）

Adapt 是直接依赖，用于在后端之间传递矩统计量。
