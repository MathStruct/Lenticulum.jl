#implementation

> 对 `Mycelium.SampleBuffer` 的样本取平均的参数梯度：当被采样的变量是离散的、其余被精确积分掉时，即 Monte Carlo EM。

> 来源：代码：`sample_gradient.jl`；采样器、缓冲区与理论在 Mycelium 的 [[sampling]] 中；测试：`lib/Lenticulum.jl/test/switching_constraint.jl`（"the gradient: with exact posterior weights …"）

`sample_gradient(buffer, sampler, ps, st)` 钉住每个存储的样本，在当前参数处重新运行推断，在所得信念处计算图梯度，并返回加权均值。带 `through_inference = true` 时，改为对作为参数函数的被钉住自由能求微分，包括推断过程。

它于 2026 年 11 月从 `sampling.jl` 移动到这里，因为它是该文件中唯一需要计算梯度的函数。

被钉住的传播使用会发生变异的存储。其穿过推断的导数使用中心差分和 ForwardDiff 测试。`AutoZygote()` 无法对变异求微分，在采样之前抛出 `ArgumentError`（LP-114，ML-M14；Zygote 导数是 `@test_broken`）。其他后端只是未经测试地透传。

归一化的样本权重在累积之前被转换为展平导数的元素类型。
