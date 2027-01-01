#implementation

> 批式隐式推断在查询之间共享场与 Jacobian 求值。每个查询保留自己的收敛与
> 步决策。
>
> 来源：[[implicit]] §7、[[Shared Solver Layer]] D3。代码在 `many.jl`。测试
> "many queries at once: the same answers, shared network calls"（在
> `test/runtests.jl` 中）把批与逐个求解比较。
>
> 理论（CT-ML wiki）：—

`implicit_infer_many` 给每个查询分配一列并按噪声水平对活跃列分组做网络求
值。ImplicitSolvers 的 `solve_columns` 跑 Newton 与信赖域迭代。适配器给驱
动器提供全状态范数、批残差与 Jacobian 块，以及信赖域的效益与模型。它在当
前模型与最终稳定性检查之间共享信赖域 Jacobian 批。适配器保留批残差约简与
步缓冲的精度。每个输出是一个 `ImplicitSolution`，带工作元素类型的状态向量
与原始类型的残差，沿用单查询的同一报告约定。

残差与能量求值把模型状态穿过噪声水平与求解器调用（含试验求值）。与单查询
求解器一样，Jacobians 保持状态固定。

批式 Jacobian 前向模式用 JVP 构造列、反向模式用 VJP 构造行。混合模式后端
可以用反向模式路径。

分类丢弃未收敛与不稳定的根，并在请求解后 Jacobian 与能量之前去掉每个查询
内部的重复根。
