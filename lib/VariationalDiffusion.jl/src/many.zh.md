#implementation

> 批式隐式推断在查询之间共享场与 Jacobian 求值。每个查询保留自己的收敛与步决策。
>
> 来源：[[implicit]] §7、[[Shared Solver Layer]] D3。代码在 `many.jl`。测试
> "many queries at once: the same answers, shared network calls"（在
> `test/runtests.jl` 中）把批与逐个求解比较。
>
> 理论（CT-ML wiki）：—

`implicit_infer_many` 给每个查询分配一列并按噪声水平对活跃列分组做网络求值。ImplicitSolvers 的 `solve_columns` 执行 Newton 与信赖域迭代。适配器给驱动器提供全状态范数、批残差与 Jacobian 块，以及信赖域的效益与模型。它在当前模型求值与最终稳定性检查之间共享信赖域 Jacobian 批。适配器保持批残差约简和步缓冲的精度。每个输出是一个 `ImplicitSolution`，带工作元素类型的状态向量与原始类型的残差，沿用单查询的同一报告约定。

残差和能量求值使模型状态贯穿噪声水平和求解器调用（包括试验求值）。与单查询求解器一样，Jacobian 保持状态固定。

批式 Jacobian 在前向模式下用 JVP 构造列，在反向模式下用 VJP 构造行。混合模式后端可以使用反向模式路径。

分类会丢弃未收敛和不稳定的根，并在请求求解后的 Jacobian 与能量之前，去除每个查询内部的重复根。
