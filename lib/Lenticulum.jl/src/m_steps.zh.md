#implementation

> `LinearConstraintFactor`、`SwitchingConstraintFactor` 与 `RegimeFactor` 的闭式 M 步（`MyceliumLearning.m_step`）：在给定固定块的情况下对学习系数块作加权最小二乘，以结果质量为权，`RegimeFactor` 并带逐结果噪声。

> 来源：代码：`m_steps.jl`；Mycelium `lib/MyceliumLearning.jl/src/em.jl`（统计与 `em_step`）；测试：`test/em.jl`、`test/evidence.jl`；MacKay, *Bayesian Interpolation*, Neural Computation 4(3), 1992（超参数的证据）
>
> 文献：[[Bibliography#^mackay1992bayesian|MacKay 1992]]
>
> 理论（CT-ML wiki）：[[Switching Constraint Factors]]

## 1. 最小化子

取 $x$ 为因子的连续通道、$\varphi = [x;\, e_k]$，残差是
$r = W \varphi$、$W = [A,\ -B]$，且

$$
\mathbb E_b[-\log f] = \tfrac12 \operatorname{tr}\bigl(Q^{-1} W S_\varphi W^\top\bigr) + \tfrac12 \sum_k n_k \log\det 2\pi Q_k - \sum_k n_k \log w_k,
\qquad
S_\varphi = \begin{pmatrix} \sum_k S_k & M \\ M^\top & \operatorname{diag}(n) \end{pmatrix},
$$

$M = [m_1, \dots, m_K]$。把 $W$ 的列分成学习（$L$）与固定（$F$：声明的输出、冻结路径）。关于 $W_L$ 的最小化子对每个 $Q$ 都相同：

$$
W_L = -W_F\, S_{FL}\, S_{LL}^{+}, \qquad \text{加 } W_L^{\text{old}} (I - S_{LL} S_{LL}^{+}),
$$

第二项在统计看不见的方向上保留旧值（质量为零的结果、从不变化的通道）。权重是 $w_k = n_k / \sum_j n_j$。`RegimeFactor` 按结果求解（$\varphi = [x; 1]$ 配该结果的矩），并在学得噪声时设置
$Q_k = W_k S_{\varphi,k} W_k^\top / n_k$，同时存储其 Cholesky 因子（`L`、对数对角）。

**什么都不固定时最小化子是 $W = 0$**（LP-022）：按残差归一化的关系会把每个点映到它自身。`m_step` 会抛出指明 LP-022 的 `ArgumentError` 予以拒绝。声明 `output`
或冻结一个系数。

## 2. 由谁检查

`test/em.jl`：
- **一个回归混合**，每条线一个噪声水平：图的 EM 在 1、3、8 步后与手写
  EM（逐线加权最小二乘与残差方差）的结果一致，达到 $10^{-10}$，且 $F$ 从不上升。冻结权重保持不变。
- **一个因子分析混合**（每点一个聚类、三个体制、$x \in \mathbb R^2$ 隐）：
  EM 把 $F$ 降 100 以上，并停在 $A$、$b$ 与噪声的自由能梯度（ForwardDiff）低于 $10^{-4}$ 处。
- **冻结和上的切换**：在 $10^{-5}$ 内平稳，冻结路径不变，SQUAREM 达到普通
  EM 的不动点。
- **对所有系数均学习的和的拒绝情况**。

## 3. Gaussian 因子（2026-11-05）

`GaussianFactor`（$y = Ax + b + \varepsilon$）与 `GaussianPrior` 现在有聚类形式：残差 $y - Ax - b$、$y$ 的系数固定为恒等、当前噪声协方差（`noise_covariance`、含特征值下限）。噪声先验以该形式唯一结果的对数权进入聚类，不改变信念，并使自由能在每个节点收取一次先验（L2，2026-12-25；之前被拒绝）。它们的 M 步：

- `GaussianFactor`：通过同一块求解对 $A$ 与 $b$ 作最小二乘（$y$ 块固定），学得噪声时残差协方差为 $W S_\varphi W^\top / n$。其下限按 `_noise_metrics` 的方式设置（协方差特征值至少 `eigenvalue_floor`）并以因子自己的坐标存储（对数精度、或精度的 Cholesky 因子）。
- `GaussianPrior`：其均值固定。学得噪声时其协方差是
  $\mathbb E[(x - \mu)(x - \mu)^\top]$。均值不同的绑定先验会被拒绝：一个二阶矩无法同时服务两者（直到 2026-12-25 它们还围绕第一个先验的均值池化）。
- **带噪声先验时**噪声取其 MAP 值。$A$ 与 $b$ 不依赖 $Q$，所以先形成上述两种形式任一给出的协方差 $S$，$Q$ 最小化
  $\tfrac12(\log\lvert Q\rvert + \operatorname{tr}Q^{-1}S) - \log p(Q)$，且不使用下限。
  - 对精度使用具有 $\nu$ 个自由度、尺度 $V$ 的 Wishart 先验，维数为 $d$：
    $Q = (S + V^{-1})/(\nu - d)$。当 $\nu\le d$ 时，自由能随 $Q$ 增大而无下界地下降，因此该步抛出异常。
  - 对数正态先验下，每个方差 $v$ 带观测 $s$：
    $v = \exp(m - \tfrac32\sigma^2 + W(z))$，其中
    $z = \tfrac12\sigma^2 s\,e^{3\sigma^2/2 - m}$、$W$ 是 Lambert W，从
    $\log z$ 出发用 Newton 法计算。
- **$N$ 个绑定因子共用一个先验。**自由能在每个节点收先验，所以 $N$ 个带先验 $p$ 的绑定因子会将其计入 $N$ 次。`per_replica(p, N)` 给每个因子相应的份额，即同族先验，其负对数密度乘以 $N$ 后与 $p$ 的相差仅一个常数。Wishart 的
  $\nu' = d + 1 + (\nu - d - 1)/N$、$V' = NV$；对数正态的
  $m' = m + (N-1)\sigma^2$、$\sigma'^2 = N\sigma^2$。

`test/em.jl` 的 "Gaussian factors"：
- **回归，全观测**：一步 M 步使最小二乘结果达到 $10^{-10}$，残差协方差达到
  $10^{-8}$。
- **因子分析**（$x$ 隐、对角噪声）：聚类自由能等于非聚类的，达到 $10^{-10}$，
  EM 不使其上升，并停在 $A$、$b$ 与对数精度的梯度低于 $10^{-5}$ 处。
- **先验中学得的协方差**等于围绕其均值的样本协方差。

`test/map_noise.jl`（L2），在两个协方差都带 Wishart 或对数正态先验的随机因子分析上：
- 聚类图的自由能等于非聚类的到 $10^{-10}$；
- 上面目标的梯度在 M 步处消失，其附近 20 个随机点的目标值更高；
- EM 不使自由能上升，且 $A$、$b$ 与两个协方差的梯度最终低于 $10^{-4}$；
- 使用 `per_replica` 时，七个观测给出 $(T + V^{-1})/(N + \nu - d - 1)$，即单个先验的 MAP 值（[[noise]]）。

## 4. 它做不到什么

- `LinearConstraintFactor` 与 `SwitchingConstraintFactor` 噪声固定，不更新。
- `NonlinearFactor`、`LikelihoodFactor`（不可学习）及其他族无 M 步。

## 绑定因子与固定噪声（GH-16，2026-11-17）

`m_step_signature` 曾只列出输出通道及其固定系数，因此固定噪声不同的绑定因子会池化其 `MomentStats`，并由一个未加权回归同时服务两者——公共的噪声精度可在单个因子的
M 步内相消，却不能在绑定因子之间相消；池化后的目标是另一个加权最小二乘问题（复现使最优值从 `10/101` 移到 `5`，并升高自由能）。固定噪声现在是约束因子、以及噪声不被学习的 `GaussianFactor` 的签名的一部分（学得噪声是参数，且已经通过
`ps` 绑定），不兼容的绑定在池化之前以既有的 "differ in fixed structure"
错误拒绝。测试：Lenticulum `test/em.jl` 的 "GH-16"——异质噪声的绑定抛出，而同噪声绑定池化到联合最优。

## 元素类型

计算跟随它所读的参数、噪声、进入消息与数据的 Julia 提升；不会为强行指定结果类型而转换数据和参数。常数与数值超参数在使用处转换。

回归工作空间与参数拷贝跟随参数与统计的提升，结果质量下限在使用处转换。求解本身保持 Float32，这一点已由 `p31_element_type.jl` 中与独立回归 oracle 的对照检查。在 P32 使 `MyceliumLearning.MomentStats{T}` 泛化之前，端到端 EM 使用
Float64；Float32 输入上的一次 EM 步现在返回 Float32 参数（`p31_element_type.jl`）。加速 EM（`accelerate = true`）仍经
`LenticulumCore/src/parameter_tree.jl` 加宽（空的展平子树是
`Float64[]`；MyceliumLearning `element_type.jl` 的 `@test_broken`）。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现并不声称覆盖每一种混合精度、导数或设备配置。

## 设备数组（Q7）

回归在统计和参数后端上组装矩的 Gram 矩阵，并求解学习块。秩亏最小二乘用核心谱辅助器计算小规模伪逆。学得的完全协方差设置下限时也使用宿主谱辅助器。正质量体制
决策为每个结果读取一个标量约简。Q7 夹具含固定输出回归与学得噪声更新。

LP-114 LT-L4 在任一后端上都使用学得正规块的上三角。伪逆与保留零空间的更新都用同一个对称块。

LP-114 LT-M12 在裁剪前把协方差特征值下限转换到工作原始类型，对角与完全噪声更新都一样。

## 按证据定超参（L8）

当权重 $w$ 是图的变量时，带学得协方差的 `GaussianPrior` 是其强度 $\lambda$
可变的正则化器。权重由信念积分掉，因此自由能是 $-\log p(y\mid\lambda)$，
`fit_em` 下降的是证据而非带罚拟合：先验的对数归一化因子使 $\lambda$ 不落到零（[[The Regulariser and the Loss]] §2）。

- `learn_noise = :isotropic`：全部 $d$ 个权重共用一个 $\lambda$，
  $\lambda'=d/\mathbb E\lVert w-\mu\rVert^2$；
- `learn_noise = :diagonal`：每个权重一个，并提高无关权重的精度；
- 似然上的相同选项学得噪声。回归请把设计矩阵放进
  `GaussianFactor(p => N)`，冻结 `A` 与 `b`
  （`freeze = ((:A,), (:b,))`），并与先验聚类，因为 M 步读聚类信念。

EM 的不动点处 MacKay 的条件成立：其中有
$\gamma=d-\lambda\operatorname{tr}\Sigma$ 个良定权重，且
$\lambda=\gamma/\lVert m\rVert^2$ 与
$\beta=(N-\gamma)/\lVert y-Xm\rVert^2$。他的更新迭代求解这些方程；EM 较慢，且从不使自由能上升。当证据倾向于完全不要权重时，$\lambda$ 增大，直到被特征值下限拦住。

`test/evidence.jl`：在随机回归上，将自由能、梯度、一次 EM 步与不动点条件对照稠密证据；概率 PCA 对照其闭式；还检查 Float32 和一次 JLArrays 自由能计算。未覆盖：其他形状的先验（固定协方差的学得尺度）、带闭式 M 步的 $\lambda$ 上的超先验。
