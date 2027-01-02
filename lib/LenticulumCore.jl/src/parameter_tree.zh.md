#implementation

> 数值型 Lux 参数树的展平/重建在 Core 中的导数、ImplicitLayers 与 VariationalDiffusion 之间共享同一实现。

> 来源：原始实现；代码：`parameter_tree.jl`、`../test/parameter_ad.jl`、`../../VariationalDiffusion.jl/ext/VariationalDiffusionDifferentiationInterfaceExt.jl`
>
> 理论（CT-ML wiki）：[Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens)

元组/NamedTuple 字段按深度优先遍历，数组按列主序。偏移与形状在被微分的函数之外计算。重建只对活动向量建立视图并重塑，保留其元素类型（含对偶数）、容器键、标量叶子与空子树。梯度使用同样的重建。

这些是内部辅助函数，不是一般的 Functors/ComponentArrays 协议。叶子必须是数值标量或数组，容器是元组/NamedTuple。混合数值类型会提升为同一个向量元素类型；空容器不影响类型提升，因此不会把
Float32 参数加宽成 Float64。Core 测试检查这一情形。`_flatten` 的分配跟随第一个数组叶子的存储，保留 VariationalDiffusion 的设备行为。
当 DEQ 求解嵌套在外层反向模式的计算记录中时，`_flatten_active` 使用函数式拼接。数组叶子在拼接前复制，避免向 Enzyme 的类型分析引入数组/视图联合类型；见 `ImplicitLayers.jl/test/parameter_ad.jl`。若在展平期间通过 `copyto!` 原地修改数组，就会破坏 Zygote。下文测试了这一嵌套求解路径在 JLArrays
上的子集。Core 的树梯度与 VD 回归测试会覆盖共享代码。

## LP-011 实现（2026-10-27）

`_freeze_paths` 规范化一条路径、多条路径或 `:all`；
`_trainable_indices` 验证每个选中的子树，并按既有展平顺序计算其活动数值坐标。优化器状态只为这些坐标分配存储。`stop_gradient` 在原初值上是恒等映射，并提供可选的 ForwardDiff 与 ChainRules 零导数规则。形状/索引计算不可微分。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、开销与不受支持的组合在 [[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。


## 设备空分支（LP-002 批次 B，2026-10-27）

函数式展平根据第一个数组叶子的存储进行分派。CPU
拼接保持原来的算术行为。GPUArraysCore 扩展移除空的拼接部分：空元组否则会引入宿主的 `Float64[]`、选择宿主的 `vcat`，并对活动的设备数组做标量索引。全空的设备树保留空设备叶子的副本及其元素类型。参数重建的数组视图使用同一设备路径。选择存储行为时不检查任何活动数值。

`lib/ImplicitLayers.jl/test/device_arrays.jl` 在 Float32/Float64 下检查嵌套空分支与全空设备数组，包括在 ForwardDiff/Zygote 下比较求解状态的参数梯度与稠密闭式梯度。标量参数叶子在设备向量上仍不受支持；请使用单元素数组。最后，完整的 Core 测试及依赖包测试也验证了共享的 CPU 辅助器。

## 展平的反向规则（Q57）

`_flatten_active` 对首叶是数或 `Array` 的宿主树有
`ChainRulesCore` 规则：每个叶子取得余切中对应的切片，并投影到该叶子上。带设备叶子的树，以及以另一种数组（视图、`Diagonal`）开头的树，照旧使用通用伴随。在 `test/parameter_ad.jl` 中以各叶子之和的梯度为基准测试。

## 活动空分支（P33）

CPU 的 `_flatten_active_tree` 现在像设备扩展那样移除空拼接部分。任何位置的空子树——含嵌套空分支——都是中性的：仅非空叶子决定类型提升与遍历顺序。全空的
CPU 树仍可能返回 `Float64[]`；全空的设备树照旧保留其设备叶子的副本。`_flatten` 与重建不变，包括仍用 `similar` 按第一个数组叶子的存储分配。

证据：`test/parameter_ad.jl` 的 "P33 active flatten: empty branches are neutral" 检查
Float32/Float64 顺序、类型、嵌套/全空树与 ForwardDiff/Zygote 导数。
`../../MyceliumLearning.jl/test/element_type.jl` 检查带固定因子空参数子树的加速 EM，包括从六十个观测学习到的共享均值。展平契约仍限于数值叶子与元组/NamedTuple 容器；该改动既不增加设备标量叶子支持，也不增加新的 AD 后端。

## 每因子一字段的树（I1，2026-11-22）

全图的树每个因子一个字段，其类型随结构改变。对它特化的代码会针对每种结构重新编译，因此实际运行的代码改为只编译一次：`offset_tree` 对字段数超过 32 的树在 `@nospecialize` 下改用循环（对元组尾部的递归每步推断一个元组类型，编译开销为 O(keys²)：在 61 个因子的链上，
Zygote 重放的首次调用耗时 2.4 s；960 字段树的首次调用现在耗时 0.02 s）。更窄的树保留递归，递归的类型可推断为常量：ImplicitLayers 的求解会在 Enzyme
所微分的代码中调用 `offset_tree`，改用循环会导致这些求解失败（`EnzymeRuntimeActivityError`）；`_eltype` 也不能改用循环，只能保持
参数展开的形式。而 `_unflatten` 有 Zygote 规则（`ext/LenticulumCoreChainRulesCoreExt.jl`），将每个叶子的余切加到同一个向量的对应切片中（向量元素类型取 θ 的元素类型与各余切元素类型的提升结果，LP-076），此前 Zygote 会在树上应用通用的元组伴随。该规则只应用于顶层调用：放在 `_rebuild` 上会在每层生效，给每个子树一个与 θ 等长的余切。值与类型与之前相同：`test/i1.jl` 把 `offset_tree` 与旧递归在随机树上比较，把该规则与
ForwardDiff 比较，所用余切会省略字段、取零值或使用延迟计算值。图驱动器的 ForwardDiff
调用使用固定的对偶数类型（`energy.md` §6）。没有测试在设备数组上覆盖该规则（`view(dθ, r) .+= Δ` 是专门为设备数组编写的）。

## ForwardDiff 脱离（LP-113）

`stop_gradient` 过去只剥离最外层的 ForwardDiff 对偶数，漏掉若干信念容器。现在它剥离所有层，递归进入复数分量与结构化数组，并脱离受支持的信念与分级能量中存储的数值字段。
`LP-113 LC-H2` 检查所得的梯度与现有的高斯方法。

## 混合设备树（LP-114, LC-L2）

树里有设备叶子时，两种展平都在**第一个设备叶子**所在的设备上分配（无论叶子顺序），并把宿主叶子按叶子顺序拷到那里；所有叶子都在宿主上的树仍返回宿主 `Vector`。之前 `_flatten` 取第一个数组叶子的存储——设备叶之前的宿主叶会使展平后的向量分配在宿主上——而 `_flatten_active` 的设备拼接在宿主叶子位于设备叶子之前时做标量索引。设备端的
`_flatten_active_tree` 先展平每个部分，再在 `vcat` 前把展平结果移到相应叶子的设备上，因此标量叶子的单元素宿主向量也会被移动（Q40 的评审）。
`test/lp114.jl` 在禁用标量索引的 JLArrays 上检查两种叶子顺序。

## Q48 存储转移与 Enzyme 脱离

设备展平在任何传输前丢弃空的部分。ChainRules 传输的拉回把每个余切返回到原始叶子所在的存储。

EnzymeCore 扩展保持 `stop_gradient` 在原初值上的恒等性。它为前向调用和拆分式反向调用分配全新的零值返回影子变量，每个批次通道
一个。反向规则对活动标量返回零，且不改动输入
影子变量。同时含可变部分和活动部分的混合输入在宽度 1 时可内联运行；对此类混合输入使用批量反向模式，会在规则运行前触发上游 Enzyme 0.13.221 的编译器断言（`n_shadow_roots == n_primal_roots + 1`）。
