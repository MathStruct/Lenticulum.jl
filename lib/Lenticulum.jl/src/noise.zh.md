#implementation

> Gaussian 因子的选入式完全与对角噪声协方差，带精度参数、归一化的噪声先验密
> 度与协方差特征值下限。

> 来源：下面的原始推导；代码：`noise.jl`、`gaussian.jl`、`test/learnable_noise.jl`、`ext/LenticulumForwardDiffExt.jl`、`ext/LenticulumChainRulesCoreExt.jl`。
>
> 理论（CT-ML wiki）：[Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Free-Energy)。

## 参数与目标

完全精度是 $P=Q^{-1}=LL^\top$，$L$ 的对角用其对数表示、其严格下三角按列
打包。于是 $\log\det Q=-2\sum_i\log L_{ii}$。对角模式存对数精度，给
$\log\det Q=-\sum_i\log P_{ii}$。各向同性模式存一个对数精度、被每维读
取；其最大值化子是对角者的均值，且它不取噪声先验。初始参数来自用户的
SPD 协方差。`ps.noise` 嵌套，使 LP-002 展平、AD 与 Mycelium 的优化器规则
无需额外 API 即可使用。

对带已知仿射均值的独立残差，取 $T=\sum_{k=1}^N r_k r_k^\top$。到常数
$Nd\log(2\pi)/2$ 为止，负对数似然是

$$
F(P)=\frac12\operatorname{tr}(PT)-\frac N2\log\det P.
$$

其驻点满足 $T-NP^{-1}=0$，故 $\widehat Q=T/N$；对角学习给
$\widehat Q_{ii}=T_{ii}/N$。这些是分母为 $N$ 的残差二阶矩，不是无偏协方差
估计。`test/learnable_noise.jl` 用对输入与截距平衡过的残差，使其均值梯度
相消而已知的 $A,b$ 在批更新下不变。

没有对数行列式时，重缩放 $P\mapsto cP$ 在 $c\to0$ 时把拟合送向零。所以对
逐点拟合的梯度下降会膨胀方差。$T=0$ 处，归一化似然反而把精度送向无穷。先
验或下限守卫该情形。

## 噪声先验与其密度坐标

`WishartPrecisionPrior(ν, V)` 指对 SPD 精度矩阵上 Lebesgue 测度的密度、均
值 $\nu V$。其负对数密度是

$$
-\log p(P)=\frac12\operatorname{tr}(V^{-1}P)
-\frac{\nu-d-1}{2}\log\det P
+\frac{\nu d}{2}\log2+\frac\nu2\log\det V+\log\Gamma_d(\nu/2).
$$

与 $N$ 个样本合并给出

$$
P_{\mathrm{MAP}}=(N+\nu-d-1)(T+V^{-1})^{-1},
$$

当分子为正。特别地，一次观测的精确拟合有 $P_{\mathrm{MAP}}=(\nu-d)V$。正
常的 Wishart 在 $N+\nu-d-1\leq0$ 时仍可以有朝零精度的边界模式；有限的内部
MAP 要求该系数为正。其指数尾抑制精度趋于无穷。

对角噪声用 `LogNormalVariancePrior(μ, s)` 指定方差 $v_i=Q_{ii}$ 上的独立密
度，$\log v_i\sim\mathcal N(\mu_i,s_i^2)$：

$$
-\log p(v)=\sum_i\left[\log v_i+\frac{(\log v_i-\mu_i)^2}{2s_i^2}
+\log s_i+\frac12\log(2\pi)\right].
$$

在 $N$ 个样本的精确拟合处，
$v_{i,\mathrm{MAP}}=\exp[\mu_i-(1+N/2)s_i^2]$。不加 log-Cholesky 坐标的
Jacobian：优化在声明的密度坐标中找 MAP，不是变换参数密度的模式。

每个局部自由能收取一次噪声先验密度。若调用方在独立观测间共享一个噪声参
数，必须安排每个数据集只数该先验一次（或相应地加权其贡献）；
`per_replica(prior, N)` 为 $N$ 个绑定的因子做这件事（[[m_steps]] §3）。把
正则化的局部能量重复 $N$ 次也把先验重复 $N$ 次。MLE 批测试无先验；MAP 测
试用一次观测并只数先验一次。

## 下限与一阶导数

无噪声先验时，`eigenvalue_floor=ε` 把精度特征值封顶在 $1/\varepsilon$。这
是精确的谱下限，不是对角表项的界。对角模式直接裁剪对数精度。给了先验则
禁用下限，包括低于配置下限的初始协方差。

完全模式用对称特征分解重建被裁的精度。对
$g(\lambda)=\min(\lambda,1/\varepsilon)$，其导数在特征基中把表项 $(i,j)$
乘以差商

$$
K_{ij}=\begin{cases}
\dfrac{g(\lambda_i)-g(\lambda_j)}{\lambda_i-\lambda_j},&\lambda_i\ne\lambda_j,\\
g'(\lambda_i),&\lambda_i=\lambda_j.
\end{cases}
$$

于是任一光滑分支内重复的特征值不引起除零。可选的 ForwardDiff 扩展把该
Frechet 导数施加到每个对偶方向；ChainRulesCore 扩展为 Zygote 提供其伴
随。在折点处完全谱规则取饱和侧导数零。折点处导数不唯一。硬下限会困住被
饱和的特征值；若从坍缩的光滑恢复要紧，请选先验。被裁的精度不必有原来的
Cholesky 表项：那些表示守卫前的原始精度。归一化用被守卫的精度，包括其改
变的行列式。

## 限制与验证

`test/learnable_noise.jl` 把归一化密度与 Distributions.jl 比较、参数梯度与
中心有限差分、完全/对角 MLE 与两个精确拟合 MAP 与上面的公式比较。它练习
ForwardDiff 与 Zygote、`parameter_step`、以及旋转与重复特征空间的谱导数。
消息与信念计算用当前被守卫的协方差。先验均值保持固定。设备执行、高阶 AD
与这两个之外的 AD 后端未建立。假设有限的可训练表项与数值上可表示的 SPD 矩
阵；任意大的优化器步仍可能使指数溢出。

## 元素类型（P30）

Wishart 与对数正态归一化因子以输入的类型构成 `π`、`2` 与 `log(2π)`，默认
特征值下限是初始协方差浮点类型的 `one(T) / 1000000`；显式下限保留自己
的。测试：`gaussian.md` 的 "Element type"。

## 元素类型（Q4）

完全与对角噪声计算从所用协方差与参数叶取类型。裁剪阈值是原始标量类型中的
固定值。Wishart 与对数正态超参数在求值其罚时转换，所以存储的默认值不加宽
损失。

## 设备数组（Q7）

Adapt 遍历学得噪声先验及其数组字段。完全精度组装与对角提取跟随参数后端。
谱裁剪用 core 的宿主特征分解边界、然后在设备上重建精度。

## Q20 设备消息路径

学得噪声构造器经宿主谱钩子验证对角结构与初始特征值下限。实际的协方差留在
输入存储中。

LP-114 LT-M6 用设备 gather 组装精度 Cholesky 三角。其拉回在工作后端上
gather 对角与严格下表项、并把它们返回到各自参数叶的存储。向量对数正态先
验常数转换到工作类型、在求值罚之前移到精度的设备上。
