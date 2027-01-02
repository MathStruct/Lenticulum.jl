#implementation #derivation

> 比较参数已拟合的结构所用的得分：证据的 Laplace 近似，以及一种即使因子未归一化也会归一化的预测自由能。

> 来源：MacKay, *Bayesian Interpolation*, Neural Computation 4(3), 1992（证据的 Laplace 方法）；[[The Regulariser and the Loss]] §2、§6；代码：`structure_scores.jl`、Mycelium 的 `_without_factors`（`edits.jl`）；测试：Lenticulum 的 `test/structure_scores.jl`；测量：`bench/structure_scores.jl`
>
> 文献：[[Bibliography#^mackay1992bayesian|MacKay 1992]]

## Laplace 证据

拟合好的结构的自由能 $F(\hat\theta)=-\log p(D\mid\hat\theta)$ 随每个添加的部件下降。BIC 每参数加 $\tfrac12\log N$。在 $\hat\theta$ 处令 $J=F-\log p(\theta)$、$g=\nabla J$、$H=\nabla^2J$，对 $J$ 的二阶展开积分得到

$$-\log p(D)\;\approx\;J(\hat\theta)-\tfrac12 g^\top H^{-1}g-\tfrac p2\log 2\pi+\tfrac12\log\det H .$$

该近似在 $J$ 为二次时精确（已知噪声的线性回归）。$g$ 那一项允许该点采用极大似然拟合；`decrement` 报告它，值较大意味着展开是在错误的点附近作出的。

**图的 Hessian** 是包络梯度的中心差分，每次都在针对改动后参数收敛的消息处计算。若在固定信念处对每个因子的项求两次导数，会漏掉信念的移动，得到的是 EM 界的曲率，而不是似然的曲率。代价是 $2p+2$ 次推断和梯度计算。

**它拒绝什么。**没有先验（没有正常先验时积分不存在；从 $\log p(\theta)$ 中漏掉的加性常数会改变不同尺寸结构之间的比较）。非正定的 Hessian：没有极小值点，或存在平坦方向。旋转不变先验下的因子分析，两个因子在每个众数处都会带来一个平坦方向。在其数据通道中未归一化的学习关系，其 $F$ 不是 $-\log p$（[[LP-022 Constraint factors are normalised in their residual, not their channels]]）。

**它看不见什么。**其他众数：$m$ 个等价众数会使该值偏高 $\log m$（因子的符号、混合分量的次序）。带环图上 $F$ 是 Bethe 自由能，无论数据量多大，都可能偏好错误结构（[[RQ-004 Is the Bethe Criterion Consistent for Structure Learning]]）；这里的两个得分都不能纠正这一问题。

## 留出数据

留出数据的普通自由能无法评判未归一化的部件：$A=B=0$、$c=0$ 的关系 $Ax+Bz=c+\varepsilon$ 在每个数据集上都有低自由能。`predictive_free_energy` 取两者之差：

$$F(y\ \text{观测})-F(y\ \text{自由})=-\log\frac{Z(y)}{\int Z(y')\,dy'}=-\log p(y\mid\text{其余数据},\theta),$$

其中 $Z(y)$ 对隐变量积分因子乘积。第二项是归一化常数，因此在自由能精确（具有精确消息的树）且归一化常数有限的条件下，无论因子是什么，该得分都是 $y$ 的对数密度。测试在随机关系上对 $y$ 数值积分该得分对应的密度：结果为 1，而 $e^{-F}$ 给出其他结果。关系失效时密度变平，得分上升。

目标会从图中移除，因此只吸收其目标的因子无法预测该目标，会被拒绝。每个副本都失去一个节点的盘仍是盘，并保留其权重。

## 对照精确证据

`bench/structure_scores.jl`，2026-12-25，每行 200 个随机数据集：三维的 $x=wz+\varepsilon$，五个结构（哪些载荷自由），真值及其参数从先验抽取。精确证据是闭式似然积分的重要性采样估计（4000 次抽取，最大标准误 0.08 nats，因此近乎相等的结构之间的选择可能出于偶然）。误差指该得分相对于无载荷结构的得分之差的误差，单位为 nats。

| $N$ | score | same choice as the evidence | error, loadings present in the truth | error, a loading absent | evidence lost by the choice |
|---|---|---|---|---|---|
| 30 | BIC/2 | 70.0 % | 1.41 | 1.54 | 0.144 |
| 30 | Laplace, both signs counted | 83.0 % | 0.29 | 0.43 | 0.112 |
| 30 | Laplace, one mode | 76.0 % | 0.71 | 0.69 | 0.105 |
| 30 | 5-fold prediction | 65.5 % | 1.82 | 1.62 | 0.188 |
| 300 | BIC/2 | 91.0 % | 1.52 | 2.26 | 0.068 |
| 300 | Laplace, both signs counted | 96.5 % | 0.12 | 0.31 | 0.036 |
| 300 | Laplace, one mode | 94.5 % | 0.68 | 0.60 | 0.019 |
| 300 | 5-fold prediction | 77.0 % | 3.76 | 3.03 | 0.268 |
| 1000 | BIC/2 | 91.0 % | 1.83 | 2.46 | 0.115 |
| 1000 | Laplace, both signs counted | 98.5 % | 0.09 | 0.29 | 0.027 |
| 1000 | Laplace, one mode | 99.0 % | 0.68 | 0.59 | 0.003 |
| 1000 | 5-fold prediction | 72.0 % | 4.23 | 4.16 | 0.486 |

- Laplace 的选择在每行都至少与 BIC 一样频繁地与证据一致；$N=10$（不在表中）时两者与证据一致的频率相同（64%），且那里 BIC 的选择所损失的证据更少（0.137 对 0.275 nats）。
- BIC 的误差不随 $N$ 下降：它漏掉了常数阶的项。
- Laplace 的误差在结构的载荷全部在真值中时下降，缺一个时保持在 0.3 附近。在任何 $N$ 下，那里的后验都不是一个高斯，也不是两个分离的高斯：缺失载荷的众数 $\pm w$ 在零处相遇。
- 交叉验证回答的是另一个问题——拟合模型的预测有多好——而不是对证据的估计。

未测量：带环的图、多于四个参数、带离散隐变量的结构、先验与数据不符的情形。
