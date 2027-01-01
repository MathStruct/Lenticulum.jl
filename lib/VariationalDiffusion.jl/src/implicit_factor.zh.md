#implementation

> 以确定性隐式求解器为求逆的 `DiffusionFactor`：
> `DiffusionFactor(blocks, pred; prox = ImplicitProx(nodes))`。`invert`、
> `factor_message` 与 `local_free_energy` 原样工作；`implicit_solution` 返回
> 求解器报告、`implicit_factor_pullback` 按通道返回反向传播。

> 来源：代码：`implicit_factor.jl`、`factor.jl`、`implicit.jl`
>
> 理论（CT-ML wiki）：[Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model)

## 1. 怎么接线

- `DiffusionFactor` 的 `prox` 字段可以是 `REDDiff` 或 `ImplicitProx`。
  `_run_prox(f, …)` 按**字段类型**分发，所以 `factor.jl` 中的 `invert`、
  `factor_message` 与 `local_free_energy` 除那一行外无需改动。
- 问题完全按 RED-Diff 的方式从因子构建：`assemble_state` 把进入的信念铺进状
  态向量、`precision_vector` 读极性、无穷精度成为求解器精度向量的 `Inf` 表
  项（硬钳）。
- **先验是热启动**，如同 `ImplicitLayers` 的 DEQ 因子：其点播种求解器，并在
  多值关系上选分支。它是否还*锚定*解由极性决定：
  `default_precision(Unobserved()) == 1` 是锚；精度 `0` 是纯条件。
- 分级能量的 `score` 加项是加权去噪损失的固定节点求积，所以因子的自由能是
  **确定性的**（RED-Diff 的是单个 Monte-Carlo 样本）。

## 2. 按通道的反向传播

`implicit_factor_pullback(f, polarity, inputs, π, z̄, ps, st)` 取按通道的
`NamedTuple` 形式的下游余切，返回每通道进入点（`inputs`）、预测器参数
（`ps`）与每通道精度（`precisions`）的余切。一个通道的所有坐标共用一个精
度，所以其梯度是对块的求和。硬钳的精度是无穷、没有梯度（返回零）。

## 3. 实现困难

1. **对值参数分发。**`DiffusionFactor{names,D,P,C}` 有*值*参数（`names`，符
   号元组）。
   `DiffusionFactor{<:Any,<:Any,<:Any,<:ImplicitProx}` 上的方法永远不匹配，
   因为 `<:Any` 约束到类型；写成 `where {N,D,P}` 在 `isa` 中匹配但对通用
   方法在特异性上落败，因为 `D` 与 `P` 的界被丢掉。改为对 `f.prox` 分发两
   边都绕过。
2. **include 次序。**`ImplicitProx` 必须在 `DiffusionFactor` 的类型界被求值
   前存在，所以 `analytic.jl` 与 `implicit.jl` 先于 `factor.jl`，需要两者
   的函数住在这个单独的文件里。
3. **仍未修的。**扩散模型自己的先验在每条消息里，所以消息是后验而非似然
   （[[The Diffusion Factor]] §4）；§5 除掉锚，那是可以除掉的部分。

## 4. 怎么测试

测试集 "DiffusionFactor with the implicit solver as its inversion"：先验选分
支、与裸求解器一致、消息、确定性自由能、按通道拉回对照 `invert` 的有限差
分、维度检查、以及 RED-Diff 因子的错误。

测试集 "answers as beliefs" 覆盖 §5：闭式混合的能量对照场、`laplace_belief`
对照 `implicit_laplace`、圆查询的两分支作为权恢复数据 3:1 重加权（赔率比
3.0）的混合、以及因子的高斯消息（乘锚给后验）。

## 5. Gaussian 消息

`ImplicitProx(nodes; λ, message = :gaussian)` 使因子在拼接的未观测块上返
回 `GaussianBelief` 而非 `DiracBelief`：

| call | returns |
|---|---|
| `invert` | 全部未观测块上的联合 Laplace 后验（[[implicit]] §5） |
| `likelihood_message` | 同一联合信念，除掉那些块上的锚 |
| `factor_message` | 同上，除掉目标自己的锚 |

求解器的查询把来自进入信念与极性精度的目标上的锚
$\mathcal N(z_0, \rho^{-2})$ 乘进去。联合目标下锚是拼接块上这些对角锚的乘
积。若消息保留它，变量会把自己的信念数两次：一次在消息里、一次在与自己池
化时。典范形式下除法是减法，

$$\Lambda_{\text{msg}} = \Lambda_{\text{post}} - \operatorname{diag}(\rho^2), \qquad \eta_{\text{msg}} = \eta_{\text{post}} - \rho^2 z_0,$$

对 Laplace 近似精确。边际化到目标与它交换，因为锚是对角的、在目标自己的坐
标上。结果可以是非正常的——只约束部分方向的似然——`GaussianBelief` 允许。

除不掉的是扩散模型自己的先验：消息是模型在给定输入下对目标的*条件*信念，
不是似然（[[Open Problems in Implicit Diffusion Learning]] T10）。还有两个
条件：

- 协方差只有 `λ = density_lambda(schedule, nodes)` 时才以数据为单位。自
  P12（2026-11-19）起这是默认：`ImplicitProx(nodes)` 留 `λ = nothing`，而
  知道预测器调度的 `DiffusionFactor` 构造器对 `:gaussian` 与 `:mixture` 消
  息把它设为 `density_lambda(schedule, nodes)`、对 `:point` 消息设为 1（带软
  证据的点答案依赖 λ，那些保持原样）。逐字段建的 `λ = nothing` 因子在每次
  使用时解析它（`_resolve_lambda`），结果相同。显式 λ 被保留；若与
  `density_lambda` 相差超过因子 2，非点消息警告一次（LP-024 发现 14）。测
  试：`test/p12_default_lambda.jl`（默认与显式 `density_lambda` 逐位相
  等；在 Gaussian oracle 上消息精度
  $\lambda\sum_k w_k\sigma_k^2/(\alpha_k^2V_0+\sigma_k^2)$ 到 1e-8、
  $1/V_0$ 到 5%）；
- 答案必须收敛且稳定；否则调用抛出而非发送无意义的曲率。

## 6. 代价选项

`ImplicitProx(nodes; batched = true, linsolve = KrylovSolve())` 把两个选项
传下去：因子的模型每次网络调用求值一个噪声水平，其求解、反向传播与
Gaussian 消息是无矩阵的（[[krylov]]）。默认是旧行为。

## 7. 除锚，与先验的余切

`message = :mixture` 时，从每个分量除锚还改变其归一化因子：消息的对数权
是后验的加 $A(\text{message}_k) - A(\text{posterior}_k)$，$A$ 是 Gaussian 对
数分割，使乘回锚同时恢复后验的权与分量。除后变非正常的分量抛出；它没有归
一化形式。

拉回的 `prior` 字段跟随 `assemble_state`：只有没有进入点的未观测块读
$\pi$。联合先验点的余切填相应拼接区间；共享块点则相加。输入全部覆盖时先验
余切为零。"Joint diffusion messages (LP-017)" 检查联合区间与余切、Gaussian
协方差与混合池化；单目标调用保留原路径。联合对应由 "Joint mixture anchor
pooling (LP-017)" 检查；去掉唯一的约束锚被 "Joint mixture rejects
undefined anchor division (LP-017)" 拒绝。测试："mixture likelihood removes
anchor normalization"、"prior cotangent follows assemble_state
dependencies"（对照有限差分）。

相关：[[implicit]]、[[factor]]、[[The Diffusion Factor]]、[[Inference Signatures]]

## LP-113 评审修复

先验提供缺失通道的点时，拉回曾对 `inputs` 与 `prior` 返回同一参考余切。缺
失输入或无点的信念现在在 `inputs` 得到 `nothing`，点提供者仍得到先验余切。
`LP-113 VD-H10` 检查经每个入口供给同一锚、有与没有无点信念两种情形。

求逆用组装后的参考类型提升精度存储、在被提升的解与通道种子类型中形成完整
余切。

## 8. 来自信念的证据

图中极性给每个观测通道在其信念均值处的硬钳、给无信念的通道围绕 0 的精度
1。圆上一个坐标上的传感器于是永远找不到交点：自由坐标被拉到 0。
`ImplicitProx(nodes; evidence = :belief)` 改从信念读精度（F33）。默认仍是
`:polarity`。

| channel | `:polarity`（图中） | `:belief` |
|---|---|---|
| 无信念 | 围绕 0 的精度 1 | 自由 |
| Gaussian 信念，观测 | 其均值处硬钳 | 其自己的精度 |
| 目标上的 Gaussian 信念 | 围绕其均值的精度 1 | 其自己的精度 |
| 部分方向平坦的 Gaussian 信念 | 无证据 | 平坦处自由，其余其精度 |
| `MixtureBelief`，观测 | 拒绝 | 每分量跑查询，见下 |
| `DiracBelief`，观测 | 硬钳 | 硬钳 |
| 目标上的 `DiracBelief` | 围绕它的精度 1 | 仅起点 |

- **消息。**目标的证据如 §5 除掉。曲线上这常常什么都不剩：$y$ 自由时，
  到二阶为止圆对 $x$ 什么也不说，传感器之外。混合的分量于是非正常、权无定
  义。该情形下消息是期望传播的那个：带后验混合均值与协方差的 Gaussian，除
  以证据。与该证据池化返回这些矩，但该通道的分支丢失。
- **混合作为证据（F47）。**证据 $\sum_kw_kE_k$ 下答案是
  $\sum_kw_kZ_kp_k$，$p_k$ 是对 $E_k$ 单独的答案、$Z_k=\int e^{-U}E_k$ 其
  证据。于是查询对每个分量选择跑一次，全部答案进一个混合。Laplace 下 $z$
  处的答案有对数质量
  $$\log w_k+\tfrac12\log\det\Lambda_k-U(z)-\tfrac12\lVert z-m_k\rVert^2_{\Lambda_k}+\tfrac12\log\det\Sigma,$$
  $\Lambda_k$ 是 $E_k$ 的精度、$\Sigma$ 是答案处全部自由坐标的协方差。
  因子 $2\pi$ 相消，部分分量是点（无 $\Lambda_k$）也一样。这要求
  `message = :mixture` 与带能量的预测器。代价是所有此类通道上分量数的乘
  积，且消息增长，因为因子不合并也不剪枝分量（图中的 `MixtureReduction`
  节点做）。目标上的混合被 `invert` 使用，消息则排除它。
- **以 `ArgumentError` 拒绝**：无均值的观测信念（如 `SampleBelief`）或通
  道内相关的，因为求解器每坐标取一个精度；不稳定的答案；宽于
  `100spread` 的答案，因为证据留下自由方向。完全没有证据时圆的每点都是
  答案，那不是混合。
- **`:point` 与 `:gaussian` 返回一个答案**，从起点到的那个，即便有多个。
  只有 `:mixture` 从 `spread` 大小的 `nstarts` 个随机起点搜索；它可能漏
  掉分支。
- **自由能。**`local_free_energy` 把答案与极性的钳比较，所以两种设置下都
  保留极性的精度。观测通道上是混合时它因此抛出。

测试：混合用 `test/f47_mixture_evidence.jl`：两个通道带混合的随机 Gaussian
关系对照精确混合到 1e-8、三分支关系、点是分量的情形、以及一行中两个关系。
其余用 `test/f33_belief_evidence.jl`。图中的随机 Gaussian 关系（自由、
Gaussian 与被钳变量）与稠密联合一致到 1e-8。三分支的随机关系与精确混合一
致。圆上的传感器找到两个交点、删除后被拒绝。拉回与有限差分一致，包括对信
念精度的根。
