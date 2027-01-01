#implementation

> `LinearConstraintFactor`：任意数目通道上的一个方程
> $0 = \sum_i A_i x_i - c + \varepsilon$、没有任何通道被区分。是带噪声项的
> ModelingToolkit `0 ~ ...`、也是本项目第一个**完全没有偏好方向**的因子。

> 来源：代码：`constraint.jl`、`beliefs.jl`、`gaussian.jl`
>
> 理论（CT-ML wiki）：[Hypergraph Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Hypergraph-Category) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 图自由能的边方向

`LinearConstraintFactor` 声明 `Mycelium.uses_cavity == true`：其局部自由
能使用残差统计与由进入消息形成的信念的熵。图自由能求值以
`ArgumentError` 拒绝附着的 `Emitting()` 边；若该通道还须发消息、用
`Bidirectional()`。允许边上缺失的消息保持其现有局部行为。见
[[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. 这个因子为何存在

原始表格（[[The Table Revisited]]）承诺*"对称性处理：对称、无区分的输入/输
出"*。`GaussianFactor` 没有兑现。它有 `in_channel` 与 `out_channel`、写作
$y = Ax + b$、且无论你怎么构造它都只允许恰好两个极性。它是*双向的*、这
是比*非因果*更弱的性质：它可以倒着跑、但仍知道哪边是正向。

这个因子兑现它。有 $n$ 个通道、方程是对它们全部的求和、给定其余时每个通
道都可以是被求解的那个：$n$ 个极性、每通道一个、其中没有一个是因子自己
的。数目就是内容：**"非因果"是方向数等于通道数这个陈述**、而非被因子构
造器固定为二。（自 2026-11-01 起 `supported_polarities` 列出
$n \cdot 2^{n-1}$ 个：每个其他通道也可以是隐的、且列表须匹配
`supports_polarity`、L-SPEC-001。）

它从哪来见 [[ModelingToolkit as an Acausal Relation]]、为什么非正常
`GaussianBelief` 使其可能见
[[Acausal Composition is a Hypergraph Category]]。

## 2. 它包含 `GaussianFactor`

$y = Ax + b + \varepsilon$ 即 $0 = (-A)x + Iy - b + \varepsilon$、所以

| `GaussianFactor` | `LinearConstraintFactor` |
|---|---|
| `ps.A` | `ps.A.x = -A` |
| — | `ps.A.y = I` |
| `ps.b` | `ps.c = b` |

两者在**双向消息、逐点残差、与分级自由能的全部三个分量**上一致。该相等
在测试套件中断言而非在此论证、且它是信任 n 元代码的主要理由：它归约到已
对闭式检查过的代码。

覆盖所有方向的一个公式是

$$
d = c - \sum_{i \ne t} A_i m_i,
\qquad
R = Q + \sum_{i \ne t} A_i S_i A_i^\top,
\qquad
\mu_{c\to t} = \mathcal{N}^{-1}\bigl(A_t^\top R^{-1} d,\ A_t^\top R^{-1} A_t\bigr)
$$

目标通道*只*作为"哪个 $A_i$ 叫 $A_t$"进入。没有正向情形也没有反向情形；
`gaussian.jl` 的两个分支是把两个通道命名为 `in` 与 `out` 的人为产物。

> [!note] 该消息通常非正常、这不是缺陷
> $A_t^\top R^{-1} A_t$ 的秩至多是方程数 $m$。方程少于 $x_t$ 未知数的因
> 子——连接器方程的常态——产生奇异精度。只有 `beliefs.jl` 的典范形式能写
> 下它；矩形式根本无法表示。见 §5。

## 3. `energy` 签名有因果偏置

`LenticulumCore.energy(factor, x, a, y, ps, st)` 按 AutoBayes 的
$X \times \llbracket c \rrbracket \times Y$ 划分取参数。非因果因子没有这样
的划分、所以这里的主 API 是

```julia
residual(f, vals::NamedTuple, ps)     # 全部通道、不划分
```

`energy` 合并递给它的任何 `NamedTuple`、给位置数组时抛出特定错误。这是一
个有真实原因的小瑕疵：

> 核心接口自己的 `energy` 签名预设因果因子。它按定义 20 写、其中 $X$ 与
> $Y$ 是开模型的一部分给出、而非因果因子只有在选定极性之后才有 $X$/$Y$
> 划分——那比 `energy` 被调用晚一步。

诚实的修复是接口上的 `energy(factor, vals::NamedTuple, ps, st)` 方法、四参
数形式作为因果便利。那是 `LenticulumCore` 的改动、不在此做、因为接口被
`Mycelium` 和 `VariationalDiffusion.jl` 使用、为一个因子改它是不对的权
衡。记录而非修复。

## 4. 实现困难

### 4.1 隐通道在平先验下被积分掉（2026-11-01 修复）

直到 2026-11-01、若任一非目标通道不携带信息、`_message` 返回
`TrivialBelief()`。理由是 $x_j$ 上平先验时残差的方向
$\operatorname{range}(A_j)$ 无约束、所以方程什么也没说。

**那太粗糙了。**尖锐的答案正确取 $S_j \to \infty$ 的极限。平通道上取先验
$\mathcal N(0, \tau \Sigma_0)$、$G$ 堆叠它们的 $A$、
$(R + \tau G \Sigma_0 G^\top)^{-1}$ 趋于去掉 $\operatorname{range}(G)$ 的
$R^{-1}$-正交投影、对每个 $\Sigma_0 \succ 0$ 同一极限：

$$
\mu_{c\to t} \;=\; \mathcal{N}^{-1}\bigl(A_t^\top \Pi\, d,\ A_t^\top \Pi\, A_t\bigr),\qquad
\Pi = R^{-1} - R^{-1}G (G^\top R^{-1} G)^{+} G^\top R^{-1}
$$

除非 $G$ 满行秩这不是零。具体地：取两个方程和一个只出现在其中一个的自
由变量；另一个方程存活。随 $\tau$ 发散的归一化因子不依赖 $x_t$、所以极限
是关于消息的正常陈述。

代码通过一个分解算 $\Pi$：`_residual_metric` 返回
$T = U_\perp^\top L^{-1}$、其中 $R = LL^\top$、$U_\perp$ 是
$\operatorname{range}(L^{-1}G)$ 的补空间的正交归一基、所以
$T^\top T = \Pi$。$G$ 满行秩时 $T$ 没有行、消息如前是 `TrivialBelief()`。
`_projected_rank` 决定 $A_t$ 还剩什么：投影中的舍入留下
$\epsilon \lVert L^{-1}A_t \rVert$ 阶的奇异值、那些算零。无平通道时代码不
变。平均场消息以其他通道在其均值处读同一规则。多个平通道一起投影掉、所
以其次序无关。

测试（`test/switching_constraint.jl`、"flat inputs are integrated
out"）把平坦消息与方差 $10^7$ 的正常输入的消息比较到 $10^{-5}$ 以内。同一
辅助器服务切换因子（`switching.md` §5）。

这是 vault 一直推迟的"边缘化一个隐通道"操作（[[Open Models and Latent
Channels]] §"marginalisation is the expensive one"）、在此特化为线性
Gaussian 情形、其中它是伪逆而非积分。

**部分非正常输入（2026-11-02）。**带奇异 $\Lambda_i$ 的 Gaussian 输入
$\mathcal N^{-1}(\eta_i, \Lambda_i)$ 只是某些方向上的同一极限。
`_split_moments`（`gaussian.jl`）按 $\Lambda_i$ 的特征分解拆它：其值域
上、均值 $\Lambda_i^{+}\eta_i$ 协方差 $\Lambda_i^{+}$ 的正常部分、如前进
入 $d$ 与 $R$；其零空间 $N_i$ 沿着、一个平坦部分、其系数 $A_i N_i$ 并入
$G$。低于 $16 n \epsilon\, \lambda_{\max}$ 的特征值算零、这也抓住声明非
正常位置的舍入。两种输入被拒绝、因为都不是 Gaussians 的极限：超出该容差
带负特征值的精度、与沿 $N_i$ 分量超出 $\sqrt\epsilon$ 相对量的 $\eta_i$
（平坦方向上的 $\exp(\eta^\top x)$）。平均场消息读正常部分的均值、同样处
理 $N_i$。测试（"a partially improper input is split"）在轴对齐与旋转基
中与沿 $N_i$ 方差 $10^7$ 的正常输入比较。

（投影后）$A_t$ 秩亏的消息被声明非正常
（`GaussianBelief(η, Λ, true)`）、有无平坦方向都是；秩在值上算
（`stop_gradient`）、所以消息的导数不变。带平坦方向时投影需要 SVD、
ForwardDiff 无法求导：它于是以 `MethodError` 失败、而非给出忽略平坦方向
如何移动的导数。今天没有调用方对这样的消息求导（全部测试套件通过）；导数
需要经 $G$ 的满列秩基写的投影。

### 4.2 环状非因果图无法自启动

每条消息需要每个*其他*通道有信息。无先验的环上、第一轮到处产生
`TrivialBelief`、之后每轮也是。图死锁——不是错误、而是一个看似收敛的无
信息不动点。

测试套件按实践者的方式绕开：每个变量上一个弱的正则先验、足以启动、且联合
oracle 也带它以保持比较诚实。但那是绕开、它指向与 ModelingToolkit 的真
正区别：**MTK 从不传播。它组装整个系统并求解。**线性非因果系统是一次线性
求解；信念传播是不动点迭代、在这类问题上严格更差。见
[[ModelingToolkit as an Acausal Relation]] §6。

### 4.3 环上即使均值精确方差也是错的

测试套件在电阻分压器上断言：Gaussian 环状 BP 以机器精度复现精确均值、而每
个方差都差一个公共因子（弱先验下约 $5\times$ 过大）。那是 Weiss &
Freeman 定理、方向依赖模型——负环增益放大而非缩小。

对非因果库的实际后果严重、值得直说：

> [!warning] 点估计穿过环存活；不确定性不
> 若你用这个因子建电路并读电流、数字是对的。若你读误差条、它们是错的、
> 且 API 中没有任何东西告诉你。`ConvergenceReport` 报告的是*消息*停了移
> 动、这与边际正确是不同的主张。

见 [[Loopy Message Passing]]。

### 4.4 Dirac 通道被替换而非表示

`residual_statistics` 把被钳通道移进常数、$c \mapsto c - A_j v_j$、并从联
合中丢掉。这保持联合精度有限（Dirac 是 $\Lambda = \infty$）、并使全钳情形
从同一代码落出、无需自己的分支——`gaussian.jl` 对这里是单循环的东西有三
个手写分支。代价是代码路径依赖每条进入消息的*运行时类型*、所以在信念类型
间不稳定。

某方向平坦的因子信念（留下一个自由坐标的输入与够不到它的 $A$）没有自由
能、`residual_statistics` 抛出。它按信念精度上的相对容差 `_eig_tol` 判平
坦、如 `HardConstraintFactor`（2026-11-17、[[LP-047 Findings of the
review of P5]]）：之前它依赖 `GaussianBelief`、后者把 $10^{-16}$ 的特征值
（舍入后秩亏的精度）当正常的、熵于是成为由舍入组成的有限数；两个无信息
输入时这在 400 次随机抽取中发生 25 次
（`test/hard_free_energy.jl`、"Review of P5, F1"）。检查是
`_check_not_flat`、自 LP-113（LT-H8）起切换因子的 `switch_statistics`、
其块 `factor_beliefs` 与 `gaussian.jl` 的冻结信念也用它：
`switch_statistics` 曾在 3000 次随机抽取中 148 次对秩亏精度返回约 40 的
熵（`test/lp113.jl`）。容差是相对的（$16\,n\,\varepsilon\,\lambda_{\max}$）、
所以 Float32 中条件数超过约 $2.6\cdot10^5$（$n = 2$）的正常精度也算平
坦：噪声 $10^{-7}$ 对单位输入的 `switch_statistics` 在 Float32 中抛出、
Float64 中通过（Q31 的评审、以探针；保留、这是线性关系的规则）。

### 4.5 `Q` 是超参数、硬关系够不着

$Q \to 0$ 恢复硬关系 $\{x : \sum_i A_i x_i = c\}$、那才是 ModelingToolkit
说方程时真正指的。代码到不了那里：`Q` 必须正定（构造器中检查）、测试用
$10^{-3}$ 或 $10^{-4}$ 当"硬"。学 `Q` 有与 `gaussian.jl` 相同的障碍——需
要正定参数化。

极限处有一个真实的对象、它不是分布：它是由子空间表示的*线性关系*。
Gaussian 关系文献同时处理两者（[[Acausal Composition is a Hypergraph
Category]] §4）；本文件只处理内部。

### 4.6 `ps.A` 是矩阵的 `NamedTuple`、优化器故事还没见过它

`initialparameters` 返回 `(A = (x = ..., y = ...), c = ...)` ——比
`GaussianFactor` 的 `(A = ..., b = ...)` 深一层。`LuxCore.parameterlength`
处理它、但 `Mycelium` 的 `OptimiserFactor` 只见过平坦参数树。没有已知破
损；也没有测试过。

## 5. 为什么典范形式在这里是承重墙

`beliefs.jl` 以两条理由主张典范形式：池化成为加法、秩亏精度的似然变得可
表示。第二条是本文件赖以生存的。

一个连接器方程——Kirchhoff、质量平衡、界面约束——是 $n$ 个变量间的一个
标量方程。它到其中任一个的消息的精度在 $\dim x_t$ 维空间里秩 1。矩形式中
那是带无穷特征值的协方差、即不是协方差。每条非因果消息都是这种、所以非
因果因子在矩形式库中*不可能*、在典范形式库中不花额外的钱。

这不是 Julia 观察；它是 Gaussian 关系结果的内容——非正常先验正是把
Gaussian 映射完备成超图范畴的东西。见
[[Acausal Composition is a Hypergraph Category]]。

## 6. 不在这里的

- **没有导数。**MTK 方程可含 `D(x)`；这个不可、所以没有 DAE、没有指标、
  没有 `mtkcompile`。[[Differential Algebra and DAE Factors]] 是关于那要
  花什么的笔记。
- **没有非线性。**$A_i$ 是矩阵。一般残差 $r_\theta$ 是 [[Implicit
  Learners]] 的主题、且失去精确求逆。
- **没有结构分析。**MTK 的关联图*就是*因子图
  （[[ModelingToolkit as an Acausal Relation]] §4）、所以别名消去与撕裂在这
  里有直接意义、且都未实现。
- **没有单位、连接器、域。**MTK 的 `@connector` 生成这个因子表示的方程；
  这里没有替你生成它们的糖。

相关：[[ModelingToolkit as an Acausal Relation]]、
[[Acausal Composition is a Hypergraph Category]]、
[[Loopy Message Passing]]、
[[Channels and Polarity]]、[[Implicit Learners]]、
[[lib/Lenticulum.jl/src/gaussian|gaussian]]、[[beliefs]]

## LP-018 协方差验证（2026-10-29）

噪声必须恰好有残差的维数、且在正定性检查前对称。把未检查的矩阵包进
`Symmetric` 静默丢掉一个三角；短的方差向量也静默改变残差度量的尺寸。无
效形状或对称性现在抛出带所需性质的 `ArgumentError`。证据：
`test/lp018.jl`、"LP-018.7 residual covariance validation"、含报告的非对
称矩阵与单元素噪声向量、矩形矩阵与有效 SPD 噪声。

## LP-020：参数梯度保持信念固定（2026-11-01）

`Mycelium.factor_belief` 与 `belief_free_energy` 在此以块 $A_i$ 与偏移
$-c$ 实现（`gaussian.md`、"The factor belief, held fixed"）。固定信念能量
用 `inv(Symmetric(Q))` 而非 Zygote 没有规则的 Cholesky 因子的 `inv`。在
[[LP-020 The fixed-message parameter gradient is not the free-energy
gradient]] 的双变量例子上梯度现在精确、交替训练达到最大似然
（`test/lp020.jl`）。

## 平均场能量（2026-11-02）

`MeanField()` 节点在图自由能中的项（[[L-SPEC-005 The Hybrid Free
Energy]]）是 `Mycelium.mean_field_energy`：边际乘积处的因子自由能、熵略
去。`_product_belief` 把该乘积建为 `FrozenGaussianBelief`（点被替换、均值
堆叠、协方差块对角、熵零）、所以方法又是 `belief_free_energy`、固定边际
处的梯度复用 LP-020 代码。Gaussian 混合边际按其矩进入、对二次能量精确。
无平坦方向的扩展 Gaussian——带硬方向的边际在精确消息旁——按其均值与协方
差进入、硬方向上奇异（I28）：能量读 $A\Sigma A^\top$ 且从不求逆 $\Sigma$、
如 `_affine_gaussian_belief` 的冻结因子信念已持有的那样。非正常、平凡或
平坦的边际被拒绝：平坦方向上没有均值。测试：`test/hard_overlap.jl`、
"I27, I28: review of I26"（两个精确投影旁的一元平均场似然在每个后端下给
出稠密的 $-\log Z$ 及其梯度）。并在 `test/mean_field_free_energy.jl` 中
对照 Monte Carlo 与闭式朴素平均场检查。

## 盘子的批消息（2026-11-02）

*更新（2026-11-03）。*有消息块（`lib/Mycelium.jl/src/blocks.md`）后、块
的 `NamedTuple` 上有第二个方法：点块、平凡块、或共享一个精度的正常
Gaussian 块作输入走下面的共享路径。公共精度与
``H = Kc\,\mathbf 1^\top - \sum_n (K A_n) M_n`` 给满秩目标的
`GaussianBlock`。秩亏的浮点目标共享一次精度分裂并返回 `ExtendedGaussian`
消息的 `VectorBlock`（以无类型推导构造、使 Zygote 能穿过它们求导）。平坦
输入移除全部目标方向时、投影核返回 `TrivialBlock`。共享的秩亏对偶值消息
保持其声明非正常的 `GaussianBlock`。每副本一个精度且目标秩亏时、块方法用
逐副本消息计算（匹配 `factor_message`、包括其对混合 Float32/Float64 输
入的值域检查、其中 `_shared_block_message` 按设计跳过逐副本检查）。显式
的 `nothing` 输入在两条路径上都表示缺席通道。盘一行的自由能经块上的
`factor_beliefs`/`belief_free_energies`/`local_free_energies`、穿过
`FrozenGaussianBeliefs`（`gaussian.md`）；测试：`test/plates.jl`。

`Mycelium.factor_messages(fs, target, polarity, inputs, priors, ps, st)`
计算绑定副本的消息（`lib/Mycelium.jl/src/plates.md`）。当全部副本有一个噪
声协方差与维数、且每副本的输入有相同协方差与平坦方向时、度量 $R$、其分解
或残差度量 $T$、与秩测试只依赖参数、所以只算一次；副本 $i$ 的消息于是是
带共享 $K$ 与精度的 $K(c - \sum_n A_n m_{n,i})$。那是数据（点）与共享先
验的情形。全部副本的输入均值堆叠、消息来自一个乘积
$K(c\,\mathbf 1^\top - \sum_n A_n M_n)$、且共享一个精度矩阵（消息从不原地
改变）。否则每副本走 `_linear_message`。`test/plates.jl` 对
`factor_message` 检查两条路径。非正常消息（观测不固定的目标）在两条路径上
都是 `ExtendedGaussian`；共享路径分裂精度一次（其伪逆与零空间）并对照它检
查每副本的信息向量（LP-113、LT-H9：共享路径曾返回声明非正常的
`GaussianBelief`；`test/lp113.jl`）。"一个关系"指一个噪声协方差、相同通
道与相同固定输出通道和系数（`_same_relation`）：盘模板每副本调用一次、所
以副本可在 `output_coeff` 上不同而共享参数。每个批方法（信念向量上、块
上、`factor_beliefs`）先测这个再用第一副本的系数、逐副本回退合并每副本自
己的固定系数（`_coeffs(fs[i], ps)`）；切换因子的 `_same_switching` 含同
一测试。之前、每条批路径给全部副本第一个的系数、无错误的错值（LP-114、
LT-M10、Q39；`test/lp114.jl`、随机系数对单副本方法）。噪声与系数先按类
型再按值比较（`_same_value`）：Float32 与 Float64 中相等的值舍入不同、宿主
与设备数组的 `isequal` 会索引设备那个。`belief_free_energies` 对不是一个
关系的行抛出、因为其冻结信念是为一个建的。一个系数不同的行整体逐副本
走；分组一致的副本未做（是代价、不是错值）。

## 混合输入（2026-11-03）

- `Mycelium.mixture_message(f::LinearConstraintFactor, ...)`、给
  `MixtureReduction(M)` 节点：混合输入展开后的精确消息、输入分量每个组
  合一个分量、各按其证据 $\prod_i v_{i c_i}\, \mathcal N(d_c; 0, R_c)$ 加
  权。它是切换因子核取 $K = 1$、$b_1 = c$（`switching.md` §9、权与平坦
  方程在那里推出）。
- `residual_statistics` 现在把 Gaussian 混合消息塌缩到其矩、如
  `factor_message`。之前混合腔到 `_canon`、后者对它没有方法、所以隐混合
  旁的线性因子有消息而无局部自由能。塌缩的信念是因子消息从中算出的那个
  （假设密度滤波）；它不是精确混合信念、这种图的自由能是塌缩信念的。发
  现于带隐混合的盘子在其逐边路径上求值时（`test/plates.jl`）。

## 输出通道（2026-11-04、LP-022）

因子是其残差上的 Gaussian、在 $r \in \mathbb R^m$ 上归一、而不是任何通道
的密度。每个系数可学时、数据上的自由能被 $A = 0$、$c = 0$（关系上的每个
点）最小化、且切换或 regime 因子中噪声可学时下无界（一起缩放 $A$ 与噪
声）。[[LP-022 Constraint factors are normalised in their residual, not
their channels]] 量了两者。`output = :y` 把 `y` 的系数
（`dims[:y] == m`）固定在 `output_coeff`（默认恒等）并从参数中丢掉。因子
于是是在 $|\det A_y|$ 内、给定其他通道的 `y` 的归一化条件密度。
GaussianFactor 是 $A_y = I$ 的情形（§2）。

实现：一个访问器 `_coeffs(f, ps)` 返回并入固定系数的 `ps.A`、三个约束因子
的每个方法都经它读系数（消息、盘块、平均场与混合消息、信念与自由能、聚
类形式、`switch_overlaps`、`partial_sums`）。`ps.A` 持有输出的系数是
`ArgumentError`、而非被静默覆盖。合并重排 `NamedTuple` 的键；没有东西按位
置读 `A`。测试：`test/lp022.jl`。

`free_energy_gradient` 在无 `output` 的这种因子在数据上学其系数时警告一
次（`Mycelium.learns_unnormalised`、LP-022）。

## 穿过腔自由能的 Zygote（P23、2026-11-16）

固定消息下腔能量的 `local_free_energy` 对 `ps` 的 `Zygote.gradient`（区别
于 LP-020 的固定信念 `belief_free_energy`）对每个消息种类都失败、图的
`scalar_free_energy` 的 `Zygote.gradient` 也是、逐边与盘块上（P20 留作
`@test_broken`）。四个障碍、逐个遇到：

1. `_blockdiag`（消息精度的 n 元块对角）在 `sum(...; init = 0)` 后写进零
   矩阵。现在是 `cat(blocks...; dims = (1, 2))`、它也取块的元素类型而非
   `Float64`。
2. `inv(_chol(Q, ...))`：Zygote 没有 `inv(::Cholesky)` 的规则。包中每个
   `inv(_chol(M, what))` 现在是 `LenticulumCore._spd_inv(M, what)`、同一
   函数带 rrule
   （$dM = \operatorname{sym}(-P^\top \bar P P^\top)$、取对称部分因为
   `_chol` 分解 $(M + M^\top)/2$）。
3. `_reduced_relation` 用 `push!` 收集块与典范消息；现在改为重绑定元组。
4. 消息的预处理：混合被 `moment_match` 塌缩、后者调 `Gaussian` 于是又调
   `inv(::Cholesky)`（现在是 LenticulumCore 的 `_spd_inv`）；带硬方向的扩
   展 Gaussian 经 `_complement` 约化、一个 `full = true` 的 SVD、无 Zygote
   规则。`_complement` 不可微：子空间的基没有唯一导数、且消息是 `ps` 中
   自由能的常数。硬子空间移动的消息中的导数会丢掉那个运动；今天没有 AD
   路径取它（ForwardDiff 也不能、P21）。

测试：Lenticulum `test/zygote_cavity.jl`、带每种随机消息（正常、点、带
硬方向的扩展、混合）的随机因子、Zygote 对 ForwardDiff 到 $10^{-8}$、及
`_spd_inv` 的 rrule 对带非对称余切的 ForwardDiff；`test/plates.jl`、因子
分析盘、块上与逐边、到 $10^{-10}$（原为 `@test_broken`）。未覆盖：本测试
中带平坦方向的扩展 Gaussian（它们使因子信念非正常、除非其他消息固定那些
方向）。

## 秩容差与批逐副本核（GH-17、GH-20、2026-11-17）

`_range_svd` 与 `_projected_rank` 硬编码 `eps(Float64)`；两者现在用分解的
元素类型（`_eps_eltype`）、投影的容差在 `Ta` 与 `LiAt` 的提升类型
（GH-17）。批逐副本核
`_linear_block_each`/`_block_moments_each`/`_linear_block_loop` 物化
`Matrix{Float64}` 系数与累加器、活动系数一带导数就抛 `Float64(::Dual)`；
批现在只在它碰的每个数组是普通宿主浮点数组时取
（`_plain_batch_arrays`）、对偶或设备输入走逐副本路径、保持其标量类型
（GH-20）。测试：Lenticulum `test/plate_block_duals.jl` ——批调用上的
ForwardDiff 对有限差分、批对逐副本逐项、对偶下共享精度批路径、与 Float32
块。

## 元素类型（P30）

消息与能量在系数、常数、噪声与输入的提升类型中；平坦与点缓冲及逐副本批
工作空间取该类型、固定输出系数是 `LinearConstraintFactor` 的类型参数（其默
认恒等取噪声的浮点类型）。P31 把同一选择规则扩展到
`SwitchingConstraintFactor` 与 `RegimeFactor` 并移除四参数辅助器。细节与
P30 测试：`gaussian.md`、"Element type"。

**固定输出系数（P34）。**默认恒等取噪声浮点类型有 `bench/float32_cluster_plates.jl` 找到的代价：默认
`noise = 0.1` 下恒等是 Float64 矩阵、所以 Float32 参数与数据给出 Float64
图、`learn_noise = true` 的 `RegimeFactor` 也一样、其噪声是参数 `L`。现在
构造器原样存 Boolean 系数（`I` 是 `Matrix{Bool}`；`_output_eltype`）、
`_coeffs(f, ps)` 在使用处把它转换到参数系数与偏移的浮点提升
（`_fixed_at`、`_param_eltype`：`ps.A`、然后 `ps.b` 或 `ps.c`；没有时
Float64）。只对 Boolean：0 与 1 在每个数类型中精确、所以存储时相等的两个系
数——绑定因子的 M 步签名比较的——在使用处相等。第一版保持每个整数精确、
Float32 中整数系数 16777217 变成 16777216 而持有 16777217.0 的绑定因子保
持其值（P34 的评审、[[LP-064 Findings of the review of P34]]）。其他整数
保持之前的规则（`2I` 在噪声浮点类型、Float64 中的整数矩阵）。浮点系数
（`fill(2.0, 1, 1)`、`0.5f0 * I`）保持自己的类型、提升如处处一样决定：
Float32 参数下 Float64 系数仍加宽结果。固定系数是常数、所以 `_fixed_at`
是 `@non_differentiable`；ForwardDiff 参数下它成为带零偏导的对偶矩阵。
Float64 结果逐位不变（转换后的恒等是构造器之前存的矩阵）。三个构造器共
享此规则（`regime.jl`、`switching.jl`）。它没做的：固定噪声 `Q` 仍取构造
器的类型、所以默认噪声的 `LinearConstraintFactor` 与
`SwitchingConstraintFactor`（及 `learn_noise = false` 的 `RegimeFactor`）
仍把 Float32 参数加宽到 Float64；那是提升规则、噪声是调用方选的常数。测
试：`lib/Lenticulum.jl/test/p34_output_coeff.jl`。

## 元素类型

计算跟随它所读的参数、噪声、进入消息与数据的 Julia 提升；不转换数据与参数
以强求结果类型。常数与数值超参数在使用处转换。

声明输出的辅助器现在总是收到显式标量类型；切换与 regime 构造器用与
`LinearConstraintFactor` 相同的选择规则。选 Float64 的旧辅助器已移除。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现不主张覆盖每一
种混合精度、导数或设备配置。

## 元素类型（Q4）

固定噪声对单条消息、共享与逐副本消息、及自由能求值转换到提升的输入类
型。残差缓冲以当前协方差或残差作数组锚。Boolean 零数组表示空坐标或缺席
块。默认常数初始化器在任何数值输入存在前构造 Float64 参数。BigFloat 在标
量秩路径上工作、而完整平坦度量 SVD 与联合精度秩测试在矩阵 fixture 中仍
需 LAPACK。

## 设备数组（Q7）

残差协方差与累积贡献用输入后端。平坦残差度量经核心宿主谱辅助器算其完整
SVD、并在设备上用所得基与奇异值。联合精度检查对其特征值用同一传输边界。

平坦残差度量在通用完整 SVD 可用时接受 BigFloat 矩阵。同一秩阈值与值域补
计算适用。`test/eltypes.jl` 的 BigFloat 消息 fixture 加载
GenericLinearAlgebra。

## LP-094 part 2（2026-11-27、Q19 评审的元素类型）

- **发现 2。**`_range_complement` 加宽的 `Union{BlasFloat,BigFloat}` 签名
  跳过了 `ArgumentError` 回退、所以无 GenericLinearAlgebra 的 BigFloat 从
  `svd!` 冒出裸 `MethodError`。加宽的方法现在先对非 BLAS 的 `T` 检查
  `hasmethod(LinearAlgebra.svd!, Tuple{Matrix{T}})`、并抛出回退的错误、扩
  以 "load GenericLinearAlgebra.jl for BigFloat"。测试：
  `test/lp094.jl`、发现 2（在未加载 GenericLinearAlgebra 的进程中运
  行）。
- **发现 3。**盘方法 `Mycelium.factor_messages` 中、逐副本分支用从副本 1
  的协方差算的一个偏移 `c = _offset_at(ps.c, Q)`、所以元素类型更宽的副本
  的偏移被舍入（2^24 + 1 在 Float32 中变成 2^24）。每副本现在取
  `_offset_at(ps.c, covariances[i])`、每副本的消息等于它自己的
  `factor_message`。
- **发现 6。**`_param_eltype` 把全整数参数集加宽到 Float64
  （`float(promote_type(Bool, Int…))`）、所以存储的 Boolean
  `output_coeff` 转成 Float64 并加宽 Float32 调用。
  `_param_eltype(f, ps)` 现在是
  `_compute_eltype(float(eltype(f.Q)), ps)`：参数的浮点提升、参数无浮点时
  默认到存储噪声的浮点类型。`_fixed_at` 取因子（`regime.jl` 与 ChainRules
  扩展跟随）。

## Q20 设备消息路径

冻结仿射盘能量在设备上求列拟合、并把其标量值一批传到分级能量的宿主收
集。

直接构造器保留其协方差的设备存储与显式给的输出系数。它经宿主谱钩子检查
系数秩。

CUDA 上发现（LP-095）：平均场乘积信念（`_product_belief`）曾用 `Matrix`
把每个边际的协方差拷到宿主；它现在保持边际的存储（`_matrix`）。

## 块核前的函数屏障（T3、2026-11-28）

块上 `factor_messages` 的方法现在检查目标、并以其他通道
（`_other_channels(Val(names), Val(target))`）与系数（`_coeffs`）调
`_block_messages`、两者只在运行时知道、因为 `target` 与 `output` 是值。
体为其具体类型编译；JET 在入口数 50 个报告而非 85 个、64 副本的 Gaussian
块上的核在 d = 2 取 5.3 而非 5.75 μs（`lib/Lenticulum.jl/src/gaussian.md`、
"Type stability"、它也说明剩下什么：部分与 `nothing` 的并、
`_linear_block_each` 的 `Any[]` 累加器、经副本方法的回退）。测试是
`lib/Lenticulum.jl/test/jet.jl`。

## 输入部分与逐消息的秩检查（Q27、2026-11-29）

`bench/gibbs_profile.jl` 切换链上的 Gibbs 扫（I38）把大部分时间花在
`LinearConstraintFactor` 与 `SwitchingConstraintFactor` 每条消息的两个代价
上、两者都不是工作：

- **输入部分**是按运行时 `target` 过滤的 `names` 上的推导。Julia 把它收集
  到一个元素类型在运行时加宽的向量（`grow_to!`、内部在运行时算静态参
  数）：$T = 200$ 的增量扫描样本的 31.5 %。
  `_input_parts(split, Val(names), target, inputs, dims, T)` 改为在全部通
  道上建元组、目标的项是 `(target, nothing)`、`_accumulate` 跳过；两因子
  的 BP 与平均场规则都用它（`_split_moments`、`_mf_split`）。第一版在
  `_other_channels(Val(names), Val(target))` 上取元组：其长度依赖
  `target`、所以需要动态调用、JET 在类型化输入上数它
  （`test/jet.jl`、"linear-constraint message" 的 2 个预算中 4 个报告）、
  Gibbs 扫描花 5.02 对 4.54 ms。
- **秩检查**——无平坦输入时每条消息上的系数的
  `_projected_rank(At, At)`——取参数的两次 SVD。`_column_deficient(At)`
  做同一决定：$A_t$ 行少于列时为无；普通宿主 `Float32` 或 `Float64` 矩阵
  则用 `_rank_deficient` 的逐数组 memo（`gaussian.md`、"What the checks
  cost"、I18）、其阈值对这种矩阵相同。对偶与设备数组保持
  `_projected_rank(At, At)`：Float32 对偶的阈值在提升类型的 eps 而非
  Float32 的、改它会改决定。`_projected_rank(Ta, LiAt)` 在
  `LiAt === Ta` 时复用那一次 SVD、无平坦方向时切换因子的四个调用点传它
  （`T === Li`）。

两者逐位中性：会话的探针（留在仓库外随评审
（[[LP-108 Findings of the review of Q27|LP-108]]、其文件夹的
`session/bitwise.jl`））比较前后 3052 条记录、每个目标、BP 与平均场规则、
1 到 3 通道带点、正常、非正常与混合 Gaussian、平凡与缺失输入和秩一系数的
300 个随机因子、及两种更新模式下 $T = 5$ 与 30 的 Gibbs 链抽取；
`lib/Lenticulum.jl/test/q27_message_costs.jl` 保持秩决定与部分对旧形式。
对扫描的影响在 `lib/Mycelium.jl/src/sampling.md`、"Where a Gibbs sweep
spends its time"；`bench/sweep_profile.jl` 的 Kalman 链（`GaussianFactor`、
不走这些路径）上扫描保持 7.6–7.8 ms。

LP-114 LT-L3 在自己的尺度上分解协方差、并把维数乘 `log(2π)` 加到其对数行
列式。以 `2π` 缩放协方差会溢出时归一化因子仍有限。

LP-114 LT-M11a 在残差计算前把共享块系数与输入部分对齐到工作协方差。块信
念在系数前提供设备、宿主平坦占位与其余部分一起移动。

LP-114 LT-L7 每残差一次合并存储与固定的输出系数。
