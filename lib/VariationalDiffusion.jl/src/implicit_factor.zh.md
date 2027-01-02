#implementation

> `DiffusionFactor` 以确定性隐式求解器作为求逆：
> `DiffusionFactor(blocks, pred; prox = ImplicitProx(nodes))`。`invert`、
> `factor_message` 与 `local_free_energy` 保持原有行为；`implicit_solution` 返回求解器报告，`implicit_factor_pullback` 按通道返回反向传播。

> 来源：代码：`implicit_factor.jl`、`factor.jl`、`implicit.jl`
>
> 理论（CT-ML wiki）：[Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model)

## 1. 怎么接线

- `DiffusionFactor` 的 `prox` 字段可以是 `REDDiff` 或 `ImplicitProx`。
  `_run_prox(f, …)` 按**字段类型**分发，所以 `factor.jl` 中的 `invert`、
  `factor_message` 与 `local_free_energy` 除那一行外无需改动。
- 问题完全按 RED-Diff 的方式从因子构建：`assemble_state` 把输入信念填入状态向量，`precision_vector` 读取极性，无穷精度成为求解器精度向量的 `Inf` 表项（硬钳）。
- **先验是热启动**，如同 `ImplicitLayers` 的 DEQ 因子：其点作为求解器的种子，并在多值关系上选择分支。它是否还*锚定*解取决于极性：
  `default_precision(Unobserved()) == 1` 是锚；精度 `0` 表示纯条件。
- 分级能量的 `score` 加项是加权去噪损失在固定节点上的求积，因此因子的自由能是
  **确定性的**（RED-Diff 的自由能来自单个 Monte-Carlo 样本）。

## 2. 按通道的反向传播

`implicit_factor_pullback(f, polarity, inputs, π, z̄, ps, st)` 接受按通道组织的
`NamedTuple` 形式的下游余切，返回每个通道输入点（`inputs`）、预测器参数（`ps`）和每个通道精度（`precisions`）的余切。一个通道的所有坐标共用一个精度，因此其梯度是对整个块求和。硬钳的精度是无穷，没有梯度（返回零）。

## 3. 实现困难

1. **对值参数分发。**`DiffusionFactor{names,D,P,C}` 具有*值*参数（`names`，符号元组）。
   `DiffusionFactor{<:Any,<:Any,<:Any,<:ImplicitProx}` 上的方法永远无法匹配，因为 `<:Any` 约束的是类型；写成 `where {N,D,P}` 时能在 `isa` 中匹配，但因 `D` 和 `P` 的界被丢掉，在特异性上输给通用方法。改为对 `f.prox` 分发可同时绕过这两个问题。
2. **文件包含次序。**`ImplicitProx` 必须在 `DiffusionFactor` 的类型界被求值前存在，因此 `analytic.jl` 与 `implicit.jl` 先于 `factor.jl`，需要两者的函数位于这个单独的文件中。
3. **仍未修复的问题。**扩散模型自身的先验在每条消息里，因此消息是后验而非似然（[[The Diffusion Factor]] §4）；§5 会除掉锚，这是可以除掉的部分。

## 4. 怎么测试

测试集 "DiffusionFactor with the implicit solver as its inversion"：先验选择分支、与裸求解器一致、消息、确定性自由能、按通道拉回与 `invert` 的有限差分对照、维度检查，以及 RED-Diff 因子的错误情形。

测试集 "answers as beliefs" 覆盖 §5：闭式混合的能量与场对照、`laplace_belief`
对照 `implicit_laplace`、圆查询的两个分支作为混合，其权重恢复数据的 3:1 重加权（赔率比
3.0），以及因子的 Gaussian 消息（乘以锚后得到后验）。

## 5. Gaussian 消息

`ImplicitProx(nodes; λ, message = :gaussian)` 使因子在拼接的未观测块上返回 `GaussianBelief` 而非 `DiracBelief`：

| 调用 | 返回 |
|---|---|
| `invert` | 全部未观测块上的联合 Laplace 后验（[[implicit]] §5） |
| `likelihood_message` | 相同的联合信念，除去这些块上的锚 |
| `factor_message` | 同上，除去目标自身的锚 |

求解器的查询会把锚
$\mathcal N(z_0, \rho^{-2})$ 乘进去，该锚来自输入信念和极性精度，并作用于目标。对于联合目标，锚是拼接块上这些对角锚的乘积。如果消息保留它，变量会重复计算自己的信念两次：一次在消息中，一次在与自身池化时。典范形式下除法是减法，

$$\Lambda_{\text{msg}} = \Lambda_{\text{post}} - \operatorname{diag}(\rho^2), \qquad \eta_{\text{msg}} = \eta_{\text{post}} - \rho^2 z_0,$$

这对 Laplace 近似是精确的。边际化到目标与该除法可交换，因为锚是对角的，并位于目标自身的坐标上。结果可以是非正常的——即只约束部分方向的似然——`GaussianBelief` 允许。

无法除掉的是扩散模型自身的先验：消息是模型在给定输入下对目标的*条件*信念，不是似然（[[Open Problems in Implicit Diffusion Learning]] T10）。还有两个条件：

- 协方差只有在 `λ = density_lambda(schedule, nodes)` 时才以数据为单位。自
  P12（2026-11-19）起这是默认：`ImplicitProx(nodes)` 将 `λ = nothing` 保留，而了解预测器调度的 `DiffusionFactor` 构造器对 `:gaussian` 和 `:mixture` 消息将其设为 `density_lambda(schedule, nodes)`，对 `:point` 消息设为 1（带软证据的点答案依赖 λ，这些保持原样）。逐字段构建的 `λ = nothing` 因子在每次使用时解析它（`_resolve_lambda`），结果相同。显式 λ 会保留；若与
  `density_lambda` 相差超过 2 倍，非点消息会警告一次（LP-024 发现 14）。测试：`test/p12_default_lambda.jl`（默认值与显式 `density_lambda` 逐位相等；在 Gaussian oracle 上，消息精度与
  $\lambda\sum_k w_k\sigma_k^2/(\alpha_k^2V_0+\sigma_k^2)$ 一致到 1e-8，与
  $1/V_0$ 一致到 5%）；
- 答案必须收敛且稳定；否则调用会抛出异常，而不是发送无意义的曲率。

## 6. 代价选项

`ImplicitProx(nodes; batched = true, linsolve = KrylovSolve())` 传递这两个选项：因子的模型每次网络调用求值一个噪声水平，其求解、反向传播和
Gaussian 消息均为无矩阵的（[[krylov]]）。默认值保持旧行为。

## 7. 除锚，与先验的余切

`message = :mixture` 时，从每个分量中除去锚还会改变其归一化因子：消息的对数权是后验的对数权加上 $A(\text{message}_k) - A(\text{posterior}_k)$，$A$ 是 Gaussian 对数分割，使乘回锚时同时恢复后验的权重和分量。除锚后变为非正常的分量会抛出异常；它没有归一化形式。

拉回的 `prior` 字段跟随 `assemble_state`：只有没有输入点的未观测块才读取
$\pi$。联合先验点的余切填入相应拼接区间，共享块点的余切则相加。输入全部覆盖时先验余切为零。"Joint diffusion messages (LP-017)" 检查联合区间与余切、Gaussian
协方差与混合池化；单目标调用保留原路径。联合情形由 "Joint mixture anchor
pooling (LP-017)" 检查；去掉唯一的约束锚会被 "Joint mixture rejects
undefined anchor division (LP-017)" 拒绝。测试："mixture likelihood removes
anchor normalization"、"prior cotangent follows assemble_state
dependencies"（对照有限差分）。

相关：[[implicit]]、[[factor]]、[[The Diffusion Factor]]、[[Inference Signatures]]

## LP-113 评审修复

当先验提供缺失通道的点时，拉回曾对 `inputs` 与 `prior` 返回同一参考余切。缺失输入或没有点的信念现在在 `inputs` 中得到 `nothing`，点提供者仍得到先验余切。
`LP-113 VD-H10` 检查通过每个入口提供同一锚，以及有无无点信念的两种情形。

求逆按组装后的参考类型提升精度存储，并按提升后的解与通道种子的类型形成完整余切。

## 8. 来自信念的证据

图中极性给每个观测通道在其信念均值处的硬钳，并给没有信念的通道围绕 0 的精度
1。因此，圆上一个坐标上的传感器永远找不到交点：自由坐标被拉到 0。
`ImplicitProx(nodes; evidence = :belief)` 改为从信念读取精度（F33）。默认仍是
`:polarity`。

| 通道 | `:polarity`（图中） | `:belief` |
|---|---|---|
| 无信念 | 围绕 0 的精度 1 | 自由 |
| Gaussian 信念，观测 | 其均值处硬钳 | 其自己的精度 |
| 目标上的 Gaussian 信念 | 围绕其均值的精度 1 | 其自己的精度 |
| 部分方向平坦的 Gaussian 信念 | 无证据 | 平坦处自由，其余其精度 |
| `MixtureBelief`，观测 | 拒绝 | 每个分量运行查询，见下 |
| `DiracBelief`，观测 | 硬钳 | 硬钳 |
| 目标上的 `DiracBelief` | 围绕它的精度 1 | 仅起点 |

- **消息。**目标的证据如 §5 所述除去。在曲线上，这常常什么也不剩：当 $y$ 自由时，到二阶为止，圆除传感器外对 $x$ 不提供任何信息，因此混合的分量变为非正常，权重无定义。该情形下，消息采用期望传播的形式：使用后验混合均值和协方差的 Gaussian，再除以证据。与该证据池化会返回这些矩，但该通道的分支会丢失。
- **混合作为证据（F47）。**证据 $\sum_kw_kE_k$ 下答案是
  $\sum_kw_kZ_kp_k$，$p_k$ 是对 $E_k$ 单独的答案，$Z_k=\int e^{-U}E_k$ 是其证据。因此，查询对每一种分量组合各运行一次，所有答案进入一个混合。在 Laplace 近似下，$z$
  处的答案具有对数质量
  $$\log w_k+\tfrac12\log\det\Lambda_k-U(z)-\tfrac12\lVert z-m_k\rVert^2_{\Lambda_k}+\tfrac12\log\det\Sigma,$$
  $\Lambda_k$ 是 $E_k$ 的精度，$\Sigma$ 是答案处全部自由坐标的协方差。因子 $2\pi$ 相消，即使部分分量是点（没有 $\Lambda_k$）也一样。这要求
  `message = :mixture` 和带能量的预测器。代价是所有此类通道上分量数的乘积，且消息会增长，因为因子既不合并也不剪枝分量（由图中的 `MixtureReduction`
  节点完成）。目标上的混合由 `invert` 使用，而消息则排除它。
- **以 `ArgumentError` 拒绝**：没有均值的观测信念（如 `SampleBelief`）或在通道内相关的信念，因为求解器每个坐标取一个精度；不稳定的答案；宽于
  `100spread` 的答案，因为证据会留下自由方向。完全没有证据时，圆上的每一点都是答案，这不是混合。
- **`:point` 与 `:gaussian` 返回一个答案**，即从起点到达的那个，即使存在多个答案。只有 `:mixture` 会从 `spread` 大小的 `nstarts` 个随机起点搜索；它可能漏掉分支。
- **自由能。**`local_free_energy` 将答案与极性的钳制比较，因此两种设置下都保留极性的精度。当观测通道上是混合时，它因此抛出异常。

混合测试使用 `test/f47_mixture_evidence.jl`：两个通道带混合的随机 Gaussian
关系与精确混合在 1e-8 内一致，以及三分支关系、分量为点的情形和一行中的两个关系。其余测试使用 `test/f33_belief_evidence.jl`。图中的随机 Gaussian 关系（自由、
Gaussian 和被钳变量）与稠密联合在 1e-8 内一致。三分支的随机关系与精确混合一致。圆上的传感器找到两个交点，删除后则被拒绝。拉回与有限差分一致，包括对信念精度的平方根求微分。
