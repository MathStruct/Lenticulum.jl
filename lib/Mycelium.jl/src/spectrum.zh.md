#implementation

> `sweep_spectrum`（`spectrum.jl`、I14）：消息传递一轮的特征值，在其不动点处线性化。它们在长跑开始前给出收敛速率，并说明哪种加速合适：实慢模态接近 1 时使用动量或 Anderson 混合，接近 $-1$ 时使用阻尼，复模态则使用另一阶或 Anderson 混合。

> 来源：Weiss & Freeman, *Correctness of Belief Propagation in Gaussian Graphical Models of Arbitrary Topology*, Neural Computation 13(10), 2001（精度收敛后 Gaussian BP 作为均值上的线性迭代）。代码：`spectrum.jl`；测试：`lib/Lenticulum.jl/test/sweep_spectrum.jl`；
> 仓库笔记：[[Composing Optimisers]] §4。
>
> 文献：[[Bibliography#^weiss2001gaussian|Weiss & Freeman 2001]]

## 理论

把存储的消息写成一个向量 $x$，一轮写成 $x\mapsto\Phi(x)$，并设
$x^*=\Phi(x^*)$。其附近的误差服从 $e'=J e$，其中 $J=\partial\Phi/\partial x$ 在
$x^*$ 处取值，因此长期每轮按谱半径 $\rho(J)$ 收缩，
$-1/\log_{10}\rho$ 轮得到一位数字。$\rho>1$ 时，几乎每个 $x^*$ 附近的起点都会被推离。

线性 Gaussian 模型的精度不依赖均值，因此 $J$ 是块三角矩阵，其特征值是均值块和精度块特征值的并集。

## 实现

- **坐标。**每个存储的 Gaussian 消息都取其 $\eta$ 与 $\Lambda$ 的下三角，并各自除以该消息的尺寸。该除法是相似变换，因此只改变舍入误差，不改变特征值。点与平凡消息是常数。
- **差分。**采用中心差分，在除后的坐标上步长为 $\epsilon^{1/3}$；对线性模型的均值，结果精确到舍入误差。若向后一步会离开有效消息，则改为向前差分，误差为
  $\epsilon^{1/3}$ 阶。所有轮都在消息存储的一个副本上运行。
- **代价。**具有 $n$ 个坐标的矩阵需要 $2n$ 轮，然后是 $O(n^3)$。
  `krylov = k` 时，需要 $2k$ 轮和 $O(nk^2)$：采用进行两次 Gram–Schmidt 正交化的 Arnoldi 方法。谱边缘的 Ritz 值先稳定。`errors` 保存单位向量 $v$ 的残差
  $\lVert Jv-\lambda v\rVert$；对于远离正规矩阵的 $J$，小残差不界定到特征值的距离。
- **零特征值。**顺序轮在读取之前覆写消息，在树上 $J$ 是幂零的。重数 $k$ 的亏损零表现为规模为 $\epsilon^{1/k}$ 的值：约 $10^{-2}$ 以下的值意味着
  “快”。
- **拒绝：**`AndersonSchedule` 与 `ResidualSchedule`——其轮不是固定映射；采样的消息；一轮仍会改变的消息存储；以及 `Float64` 或 `Float32` 的
  Gaussian 以外的其他信念。
- **设备（I48）。**坐标、差分与 Arnoldi 基留在宿主，只有轮在设备上运行。消息在那里合并，每轮通过一次传输读入，并通过一次传输写出，无论消息数目多少。
- **Float32。**步长跟随类型，$\epsilon^{1/3}\approx5\cdot10^{-3}$，并且
  消息存储可偏离其不动点 $10^{-4}$。六个随机环状图上，半径与 `Float64` 的
  结果相差在 2% 内（Arnoldi：3%）。小特征值丢在舍入中，约为 $10^{-4}$。

## 检查

在八个标量变量的随机环状图上，flooding 轮的平方特征值与闭式写出并用
ForwardDiff 微分的 Gaussian BP 的平方特征值分别对照两次，误差到 $10^{-6}$（取平方，因为库的一轮完成该往返的一半）。在向量变量上，扰动的实测衰减对 flooding、阻尼 flooding、顺序与生成树次序均跟随谱半径。在 [[Composing Optimisers]] §4.1 的分压器上，它给出 flooding 的 $\rho=0.9347$（$R_1=2$、$R_2=3$），以及生成树次序的
$0.6667=\rho^6$。

在 JLArrays 上，向量变量的环单独运行以及作为盘的三个副本运行时，谱与宿主上的结果相等：
`Float64` 到 $10^{-7}$，`Float32` 到 3%
（`test/device_spectrum.jl`；它在 CUDA 上也通过，2026-12-25）。

未覆盖：期望传播（代码路径相同，但没有测试运行它），以及多于几百个坐标的图。
