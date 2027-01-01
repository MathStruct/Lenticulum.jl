#implementation #overview

> **MyceliumLearning** 收纳改变因子图参数的一切：自由能的梯度、期望最大化与优化器步。它于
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
| `energy_discrepancy.jl` | 为一个并非其数据之归一化密度的学得能量准备的损失 | [[energy_discrepancy]] |
| `energy_level.jl` | 使能量成为归一化密度的那个常数，带其标准误 | [[energy_level]] |

## 边界

Mycelium 不依赖这个包。这个包把它用到的 Mycelium 名称——包括
内部名称——放在 `MyceliumLearning.jl` 顶部的一个显式列表里导入；该列表由
源码生成，需要新名称时手工扩充。

因为推断需要、或因子类型在那里扩展而留在 Mycelium 的东西：

- 钩子 `factor_belief`、`belief_free_energy`、`factor_beliefs`、`belief_free_energies`
  （一个因子在给定信念下的信念与自由能）；
- `learns_unnormalised`（因子类型的一个 trait）；
- 检查 `_check_energy_edges` 与 `_check_tied_state`；
- 更新规则 `GradientDescent`、`Momentum`、`Nesterov` 与 `OptimiserFactor`（一个
  发出参数值的因子）；
- 被冻结坐标的扁平向量辅助器（`_gather_active`、`_mask_gradient`）。

一个因子类型通过在 Mycelium 里实现两个信念钩子（为
梯度）与 `MyceliumLearning.m_step`（为 EM）来选择加入学习。

## 它做不到什么

- 方法 `free_energy_gradient(store, graph, …)` 是从第三个包对 LenticulumCore 的函数在
  Mycelium 的类型上做的扩展。在一个仓库内部这是便利；按字面它是类型盗用（type piracy），且意味着只有加载了这个包梯度才存在。
- 测试没有完全归位：高斯因子上图梯度的测试在
  `lib/Lenticulum.jl/test/`，因为因子在那里。
- 设备（JLArrays）重放测试只在 `LENTICULUM_DEVICE_TESTS=true` 时运行。

## 设备数组（Q7）

Adapt 是直接依赖，用于在后端之间搬运矩统计量。
