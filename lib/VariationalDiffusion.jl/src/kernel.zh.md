#implementation

> 把核模型当作关系。Gaussian 核密度估计是一个每样本一个中心的 Gaussian 混
> 合，所以 [[analytic]] 的闭式混合本来就是一个，带精确导数：
> `kde_predictor` 从样本构建它，`kde_bandwidth` 选其带宽，而 `OnlineKDE`
> 从流中学习，合并邻近样本并遗忘旧的。

> 来源：代码：`kernel.jl`、`analytic.jl`（权重）；Kristan, Leonardis & Skočaj, *Multivariate online kernel density estimation with Gaussian kernels*, Pattern Recognition 2011（带压缩的在线 KDE，`OnlineKDE` 背后的想法；未与其算法逐细节核对）
>
> 文献：[[Bibliography#^kristan2011okde|Kristan et al. 2011]]
>
> 理论：[[Kernel Methods for Implicit Learning]] · [[Implicit Diffusion Learners]]

## 1. 批式 KDE

`kde_predictor(schedule, data; bandwidth)` 是以样本为中心的
`GaussianMixtureEps`。每个查询函数（`implicit_infer`、`implicit_roots`、
`implicit_laplace`）原样可用；该关系是 KDE 在场噪声水平下平滑后的脊。

`kde_bandwidth(data)` 在对数网格上（数据尺度的 0.5% 到 100%）最大化留出对
数似然。它选的是最好的*密度*，不用任何查询信息。在机器臂上这不是答案最好
的带宽，但没有带宽能救活小数据集（文档的核基线教程：500 个样本，中位失准
0.080，而同一数据训练的网络是 0.010；即便按查询误差本身调优，仍约 0.07）。

## 2. 权重

`GaussianMixtureEps(…; weights)` 存归一化的对数权重并把它加进对数响应度。
每个闭式（噪声预测、其 Jacobian、参数导数、对数密度、`MixtureProx`）都以响
应度写出，所以全部无需再改就成为加权的。等权仍是默认，所以既有的一切都没
变。

## 3. 在线的、遗忘的 KDE

`OnlineKDE(dim; bandwidth, forget, merge_radius, budget)` 与
`observe!(kde, samples)`；每样本：

| step | what | why |
|---|---|---|
| forget | 全部权重 × `forget` | ``k`` 步前看到的样本权重为 ``\text{forget}^k``；记忆 ≈ ``1/(1-\text{forget})`` 个样本 |
| merge or insert | 并入 `merge_radius` 内最近的中心（加权均值），否则新中心 | 限制稠密流的中心数 |
| prune | 丢弃低于 `prune` × 最大权重的中心 | 被遗忘的质量 |
| budget | 超过 `budget` 时，把**最轻的**中心并入其最近邻 | 质量与均值保持 |

`kde_predictor(schedule, kde)` 把当前状态作为加权混合返回，所以查询看到
的是此刻的模型。

**在一个漂移的关系上实测**（半径从 1.0 涨到 1.5 的圆，跨 3000 个样本；查询
"y given x = 0"）：

| after sample | true radius | remember all (`forget = 1`) | forget, memory ≈ 200 |
|---|---|---|---|
| 750 | 1.125 | 1.053 | 1.085 |
| 1500 | 1.250 | 1.117 | 1.208 |
| 2250 | 1.375 | 1.162 | 1.329 |
| 3000 | 1.500 | 1.213 | 1.445 |

遗忘模型以约其记忆的滞后跟踪当前关系；记住的模型用整个历史的平均回答（至
今见过的平均半径，减去平滑偏置）。两者都没有错：哪个对取决于漂移是系统的
变化还是要被平均掉的噪声。查询保持约 0.07 s，因为预算把中心封顶在 400。

## 4. 这能变成扩展吗？

核模型本身不需要包之外的任何东西：它们就是闭式混合。包扩展是与 Julia 核生
态连接的正确归宿，沿用 AD 后端的模式（[[backends]]）：

- **KernelFunctions.jl**：各向同性 Gaussian 之外的核（Matérn、各向异性、
  周期）。闭式导数是 Gaussian 特有的，所以其他核的 Jacobian 得取自 AD 后
  端。
- **AbstractGPs.jl**：Gaussian 过程隐式因子，其答案是关系自身上的信念
  （[[Kernel Methods for Implicit Learning]] §4）。
- **KernelDensity.jl**：一二维的快速 FFT 估计。

一个都没建。

## 5. 实现困难

- **第一条预算规则丢弃最轻的中心**，`forget = 1` 时那是*最新*的样本（较老
  的中心经合并积累了权重）。模型静默地停止学习：它的答案冻结在它见过的第
  一个半径上。把最轻的中心并入其邻居修复了它；现在有一个测试检查压缩守恒
  总权重。
- **带宽**在构造后固定。在线重选它（比如从最近窗口）是显然的扩展；合并半
  径得跟着。
- **合并是贪心的且各向同性。**它至多把中心移动合并半径、从不加宽它，所以
  合并后的中心只用均值代表其样本。保矩的合并（合并对用更宽的分量）更忠实，
  但需要逐分量的宽度。

相关：[[analytic]]、[[implicit]]、[[Kernel Methods for Implicit Learning]]、[[backends]]

带宽选择要求至少两个样本列以分开训练点与留出点。在线 KDE 要求严格为正的
预算。
