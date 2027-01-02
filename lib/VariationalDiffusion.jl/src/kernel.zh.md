#implementation

> 将核模型视为关系。Gaussian 核密度估计是每个样本对应一个中心的 Gaussian 混合，因此 [[analytic]] 的闭式混合本身就是这种混合，带精确导数：`kde_predictor` 从样本构建它，`kde_bandwidth` 选其带宽，而 `OnlineKDE` 从流中学习，合并邻近样本并遗忘旧样本。

> 来源：代码：`kernel.jl`、`analytic.jl`（权重）；Kristan, Leonardis & Skočaj, *Multivariate online kernel density estimation with Gaussian kernels*, Pattern Recognition 2011（带压缩的在线 KDE，`OnlineKDE` 背后的想法；未与其算法逐细节核对）
>
> 文献：[[Bibliography#^kristan2011okde|Kristan et al. 2011]]
>
> 理论：[[Kernel Methods for Implicit Learning]] · [[Implicit Diffusion Learners]]

## 1. 批式 KDE

`kde_predictor(schedule, data; bandwidth)` 是以样本为中心的 `GaussianMixtureEps`。每个查询函数（`implicit_infer`、`implicit_roots`、`implicit_laplace`）都可原样使用；该关系是 KDE 在场噪声水平下平滑后的脊线。

`kde_bandwidth(data)` 在对数网格上（数据尺度的 0.5% 到 100%）最大化留出对数似然。它选择的是最佳*密度*，不使用任何查询信息。在机器臂上，这不是能给出最佳答案的带宽，但再调整带宽也无法挽救小数据集（文档的核基线教程：500 个样本，中位失准 0.080，而同一数据上训练的网络为 0.010；即便按查询误差本身调优，仍约 0.07）。

## 2. 权重

`GaussianMixtureEps(…; weights)` 存储归一化的对数权重，并将其加入对数响应度。每个闭式（噪声预测、其 Jacobian、参数导数、对数密度、`MixtureProx`）都用响应度表示，因此全部无需修改即可支持加权。等权仍为默认，因此现有行为不变。

## 3. 在线的、遗忘的 KDE

`OnlineKDE(dim; bandwidth, forget, merge_radius, budget)` 与 `observe!(kde, samples)`；每个样本依次执行：

| 步骤 | 内容 | 原因 |
|---|---|---|
| forget | 全部权重 × `forget` | ``k`` 步前看到的样本权重为 ``\text{forget}^k``；记忆 ≈ ``1/(1-\text{forget})`` 个样本 |
| 合并或插入 | 并入 `merge_radius` 内最近的中心（加权均值），否则新中心 | 限制稠密流的中心数 |
| prune | 丢弃低于 `prune` × 最大权重的中心 | 被遗忘的质量 |
| budget | 只要超过 `budget`，就持续把**最轻的**中心并入其最近邻 | 质量与均值保持 |

`kde_predictor(schedule, kde)` 返回当前状态作为加权混合，因此查询看到的是当前模型。

**在漂移关系上实测**（半径从 1.0 涨到 1.5 的圆，共 3000 个样本；查询 "y given x = 0"）：

| after sample | true radius | remember all (`forget = 1`) | forget, memory ≈ 200 |
|---|---|---|---|
| 750 | 1.125 | 1.053 | 1.085 |
| 1500 | 1.250 | 1.117 | 1.208 |
| 2250 | 1.375 | 1.162 | 1.329 |
| 3000 | 1.500 | 1.213 | 1.445 |

遗忘模型对当前关系的跟踪滞后约为其记忆长度；记住全部历史的模型以整个历史的平均值作答（迄今为止见过的平均半径，减去平滑偏置）。两者都没有错：哪个正确取决于漂移是系统变化还是需要平均掉的噪声。查询耗时保持约 0.07 s，因为预算将中心数限制在 400。

## 4. 这能变成扩展吗？

核模型本身不需要包之外的任何依赖：它们本身就是闭式混合。包扩展是连接 Julia 核生态的合适位置，可沿用 AD 后端的模式（[[backends]]）：

- **KernelFunctions.jl**：各向同性 Gaussian 之外的核（Matérn、各向异性、周期）。闭式导数是 Gaussian 特有的，因此其他核的 Jacobian 需从 AD 后端获取。
- **AbstractGPs.jl**：Gaussian 过程隐式因子，其答案是关系自身上的信念（[[Kernel Methods for Implicit Learning]] §4）。
- **KernelDensity.jl**：一维或二维的快速 FFT 估计。

这些都尚未实现。

## 5. 实现困难

- **最初的预算规则丢弃最轻的中心**，`forget = 1` 时被丢弃的是*最新*样本（较老的中心经合并积累了权重）。模型静默地停止学习：其答案冻结在首次见到的半径上。将最轻中心并入其邻居后修复了这一问题；现在有一个测试检查压缩保持总权重不变。
- **带宽**在构造后固定。在线重新选择它（例如从最近窗口）是显然的扩展；合并半径也必须随之调整。
- **合并是贪心的且各向同性。**它至多将中心移动合并半径的距离，从不加宽该中心，因此合并后的中心只能用均值代表其样本。保持矩的合并（为合并的两个分量使用一个更宽的分量）会更忠实，但需要每个分量各自的宽度。

相关：[[analytic]]、[[implicit]]、[[Kernel Methods for Implicit Learning]]、[[backends]]

带宽选择要求至少两个样本列，分别用作训练点和留出点。在线 KDE 要求预算严格为正。
