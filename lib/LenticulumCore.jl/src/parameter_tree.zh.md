#implementation

> 数值 Lux 参数树的展平/重建在 core 导数、ImplicitLayers 与 VariationalDiffusion 之间共享同一实现。

> 来源：原始实现；代码：`parameter_tree.jl`、`../test/parameter_ad.jl`、`../../VariationalDiffusion.jl/ext/VariationalDiffusionDifferentiationInterfaceExt.jl`
>
> 理论（CT-ML wiki）：[Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens)

元组/NamedTuple 字段按深度优先遍历，数组按列主序。
偏移与形状在被微分的函数之外计算。重建只对活动
向量做查看与重塑，保留其元素类型（含对偶）、
容器键、标量叶子与空子树。梯度用同样的重构。

这些是内部辅助器，不是一般的 Functors/ComponentArrays 协议。叶子必须
是数值标量或数组，容器是元组/NamedTuple。混合数值类型
提升为一个向量元素类型；空容器是中性的，所以不会把
Float32 参数加宽成 Float64。core 测试检查这一情形。`_flatten` 在
第一个数组叶子旁分配，保留 VariationalDiffusion 的设备行为。
`_flatten_active` 在外层反向 tape 里嵌套 DEQ 求解时使用函数式
拼接。数组叶子在拼接前被拷贝，使重建的视图不给 Enzyme 的类型
分析引入数组/视图的并集；见 `ImplicitLayers.jl/test/parameter_ad.jl`。在该
展平期间改动的 `copyto!` 会破坏 Zygote。这一嵌套求解路径的 JLArrays
子集在下文测试。core 的树梯度与 VD 回归测试练习共享代码。

## LP-011 实现（2026-10-27）

`_freeze_paths` 归一化一条路径、多条路径或 `:all`；
`_trainable_indices` 验证每个选中的子树并按既有展平顺序计算其活动数值
坐标。优化器状态只分配这些坐标。`stop_gradient` 对原始值是恒等，带
可选的 ForwardDiff 与 ChainRules 零导数规则。形状/索引计算不可
微分。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不受支持的组合
在 [[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。


## 设备空分支（LP-002 批次 B，2026-10-27）

函数式展平经第一个数组叶子的存储分派。CPU
拼接保留原有算术。GPUArraysCore 扩展移除空的拼接
部分：空元组否则会引入宿主的 `Float64[]`、
选中宿主的 `vcat` 并对活动的设备数组做标量索引。全空的
设备树保留一个拷贝的空设备叶子及其元素类型。参数
重建的数组视图走同一设备路径。不检查任何活动数值来
选择存储行为。

`lib/ImplicitLayers.jl/test/device_arrays.jl` 在 Float32/Float64 下检查
嵌套空分支与全空设备数组，包括 ForwardDiff/Zygote 下解出状态的参数
梯度对稠密闭式解。标量参数叶子在设备向量上仍不受支持；请用
单元素数组。最终的完整 Core 与依赖包运行也验证共享的 CPU 辅助器。

## 展平的反向规则（Q57）

`_flatten_active` 对首叶是数或 `Array` 的宿主树有
`ChainRulesCore` 规则：每个叶子得到其余切的切片，并投影
到叶子上。带设备叶子的树、以及以另一种数组（视图、`Diagonal`）开头的
树，照旧用通用伴随。在 `test/parameter_ad.jl` 中对叶上求和的
梯度测试。

## 活动空分支（P33）

CPU 的 `_flatten_active_tree` 现在像设备扩展那样移除空拼接
部分。任何位置的空子树——含嵌套空分支——都是
中性的：仅非空叶子决定提升与遍历顺序。全空的
CPU 树仍可返回 `Float64[]`；全空的设备树照旧保留其拷贝的设备
叶子。`_flatten` 与重建不变，包括在
第一个数组叶子旁用 `similar` 分配。

证据：`test/parameter_ad.jl` 的 "P33 active flatten: empty branches are neutral" 检查
Float32/Float64 顺序、类型、嵌套/全空树与 ForwardDiff/Zygote 导数。
`../../MyceliumLearning.jl/test/element_type.jl` 检查带固定因子空参数子树的
加速 EM，包括从六十个观测学得的共享均值。展平契约仍限于数值叶子与
元组/NamedTuple 容器；该改动不添加设备标量叶子的支持或新的 AD 后端。

## 每因子一字段的树（I1，2026-11-22）

全图的树每个因子一个字段，其类型随每次结构变化。对它
特化的代码对每个结构都重新编译，所以跑在上面的代码写成只编译
一次：`offset_tree` 对宽于 32 字段的树在 `@nospecialize` 下取循环（对
元组尾部的递归每步推断一个元组类型，编译量 O(keys²)：61 因子链上
Zygote 重放首次调用的 2.4 s；960 字段树的首次调用现在是 0.02 s）。更窄
的树保留递归，其类型被推断为常量：ImplicitLayers 的求解在 Enzyme
微分的代码内调用 `offset_tree`，循环破坏了它们
（`EnzymeRuntimeActivityError`）；`_eltype` 里的循环也一样，它保持
splat。而 `_unflatten` 有 Zygote 规则
（`ext/LenticulumCoreChainRulesCoreExt.jl`），把每个叶子的余切加进
一个向量的切片（θ 的元素类型与余切类型提升后，LP-076），此前 Zygote 在
树上映射其通用元组伴随。该规则只在顶层调用上：放在 `_rebuild` 上
会在每层生效，给每个子树一条 θ 那么长的余切。值与类型与之前
相同：`test/i1.jl` 把 `offset_tree` 与旧递归在随机树上比较，把该规则与
ForwardDiff 比较，余切有省略字段、零与 thunk。图驱动器的 ForwardDiff
调用取固定的对偶类型（`energy.md` §6）。该规则未在设备数组上被测试
覆盖（`view(dθ, r) .+= Δ` 是为它们写的）。

## ForwardDiff 脱离（LP-113）

`stop_gradient` 过去只剥离最外层的 ForwardDiff 对偶，漏掉若干信念
容器。现在它剥离每一层，递归进复数的分量与结构化数组，
并脱离受支持的信念与分级能量中存储的数值字段。
`LP-113 LC-H2` 检查所得的梯度与既有的高斯方法。

## 混合设备树（LP-114, LC-L2）

树里有设备叶子时，两种展平都在**第一个设备叶子**的设备上
分配（无论叶子顺序），并把宿主叶子按叶子顺序拷到那里；全宿主树仍给
宿主 `Vector`。之前 `_flatten` 取第一个数组叶子的存储——设备叶前的
宿主叶子把扁平向量放到宿主上——而 `_flatten_active` 的设备
拼接在宿主叶子先于设备叶子时做标量索引。设备的
`_flatten_active_tree` 先展平每个部分，再在 `vcat` 之前把它移到叶子的
设备上，所以标量叶子的单元素宿主向量也会移动（Q40 评审）。
`test/lp114.jl` 在禁用标量索引的 JLArrays 上检查两种叶子顺序。

## Q48 存储转移与 Enzyme 脱离

设备展平在任何转移前丢弃空的部分。ChainRules 的转移
pullback 把每个余切送回原始叶子的存储。

EnzymeCore 扩展保留 `stop_gradient` 的原始值同一性。它
为前向与 split 反向调用分配全新的零返回 shadow，每 lane
一个。反向规则对活动标量返回零，不触碰输入
shadow。混合可变+活动输入在宽度 1 时内联可行；混合可变+活动输入上的
批量反向模式在规则运行前命中上游 Enzyme 0.13.221 的编译器
断言（`n_shadow_roots == n_primal_roots + 1`）。
