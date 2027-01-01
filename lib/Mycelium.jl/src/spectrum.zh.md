#implementation

> `sweep_spectrum`（`spectrum.jl`、I14）：消息传递一轮的
> 特征值、在其不动点处线性化。它们在长跑开始前给出收敛速率、并说明哪种
> 加速合适：实慢模态近 1 用动量或 Anderson 混合、近 $-1$ 用阻尼、复
> 模态用另一阶或 Anderson 混合。

> 来源：Weiss & Freeman, *Correctness of Belief Propagation in Gaussian Graphical Models of Arbitrary Topology*, Neural Computation 13(10), 2001（精度收敛后 Gaussian BP 作为均值上的线性迭代）。代码：`spectrum.jl`；测试：`lib/Lenticulum.jl/test/sweep_spectrum.jl`；
> vault：[[Composing Optimisers]] §4。
>
> 文献：[[Bibliography#^weiss2001gaussian|Weiss & Freeman 2001]]

## 理论

把存储的消息写成一个向量 $x$、一轮写成 $x\mapsto\Phi(x)$、
$x^*=\Phi(x^*)$。其附近误差服从 $e'=J e$、$J=\partial\Phi/\partial x$ 在
$x^*$ 处、所以长期每轮按谱半径 $\rho(J)$ 收缩、
$-1/\log_{10}\rho$ 轮给一个数字位。$\rho>1$ 时几乎每个 $x^*$ 附近的
起点都被推离。

线性 Gaussian 模型的精度不依赖均值、所以 $J$ 是块三角的、其特征值是均值
块与精度块特征值的并。

## 实现

- **坐标。**每个存储 Gaussian 消息的 $\eta$ 与 $\Lambda$ 的下三角、各
  除以其消息的尺寸。该除法是相似变换、所以只改变舍入误差而不改变特征
  值。点与平凡消息是常数。
- **差分。**中心差、除后坐标上步长 $\epsilon^{1/3}$；对线性模型的均值
  精确到舍入。向后一步离开有效消息处、差分向前取、误差
  $\epsilon^{1/3}$ 阶。全部轮在 store 的一个拷贝上跑。
- **代价。**$n$ 个坐标的矩阵要 $2n$ 轮、然后 $O(n^3)$。
  `krylov = k` 时、$2k$ 轮与 $O(nk^2)$：两次 Gram–Schmidt 的 Arnoldi 方
  法。谱边缘的 Ritz 值先稳定。`errors` 持有单位向量 $v$ 的残差
  $\lVert Jv-\lambda v\rVert$；对远离正规的 $J$、小残差不界定到特征值的
  距离。
- **零特征值。**顺序轮在读之前覆写消息、树上 $J$ 是幂零的。重数 $k$ 的
  亏损零表现为 $\epsilon^{1/k}$ 阶的值：约 $10^{-2}$ 以下的值意味着
  "快"。
- **拒绝：**`AndersonSchedule` 与 `ResidualSchedule`——其轮不是固定映
  射；采样的消息；一轮仍会改变的 store；`Float64` 或 `Float32` 的
  Gaussians 之外的信念。
- **设备（I48）。**坐标、差分与 Arnoldi 基留在宿主、只有轮在设备上跑。
  消息在那里合并、每轮一次传输读入、一次写出、无论数目多少。
- **Float32。**步长跟随类型、$\epsilon^{1/3}\approx5\cdot10^{-3}$、
  store 可离其不动点 $10^{-4}$。六个随机环状图上半径在 `Float64` 的
  2% 内（Arnoldi：3%）。小特征值丢在舍入中、约 $10^{-4}$。

## 检查

八个标量变量的随机环状图上、flooding 轮的平方特征值等于闭式写出并用
ForwardDiff 微分的 Gaussian BP 的、各两次、到 $10^{-6}$（平方、因为库的
一轮做该往返的一半）。扰动的实测衰减对 flooding、阻尼 flooding、顺序与
生成树次序在向量变量上跟随半径。[[Composing Optimisers]] §4.1 的分压器
上它给 flooding 的 $\rho=0.9347$（$R_1=2$、$R_2=3$）、生成树次序的
$0.6667=\rho^6$。

JLArrays 上向量变量的环、单独与作盘的三个副本、谱与宿主上的相等：
`Float64` 到 $10^{-7}$、`Float32` 到 3%
（`test/device_spectrum.jl`；它在 CUDA 上也通过、2026-12-25）。

未覆盖：期望传播（代码路径相同、但没有测试跑它）、多于几百个坐标的图。
