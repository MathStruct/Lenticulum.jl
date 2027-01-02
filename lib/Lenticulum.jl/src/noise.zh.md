#implementation

> Gaussian 因子可选择以全协方差或对角协方差建模噪声，支持精度参数、归一化噪声先验密度和协方差特征值下限。

> 来源：下面的原始推导；代码：`noise.jl`、`gaussian.jl`、`test/learnable_noise.jl`、`ext/LenticulumForwardDiffExt.jl`、`ext/LenticulumChainRulesCoreExt.jl`。
>
> 理论（CT-ML wiki）：[Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Free-Energy)。

## 参数与目标

全协方差模式下，精度是 $P=Q^{-1}=LL^\top$，$L$ 的对角用其对数表示，严格下三角按列打包。于是 $\log\det Q=-2\sum_i\log L_{ii}$。对角模式存储对数精度，得到
$\log\det Q=-\sum_i\log P_{ii}$。各向同性模式存储一个对数精度，并由每一维读取；其最大化解是各对角对数精度的均值，且该模式不使用噪声先验。初始参数来自用户的
SPD 协方差。`ps.noise` 采用嵌套存储，无需新增 API，LP-002 的展平、AD 和 Mycelium 的优化器规则即可使用它。

对于带已知仿射均值的独立残差，令 $T=\sum_{k=1}^N r_k r_k^\top$。忽略常数
$Nd\log(2\pi)/2$ 后，负对数似然是

$$
F(P)=\frac12\operatorname{tr}(PT)-\frac N2\log\det P.
$$

其驻点满足 $T-NP^{-1}=0$，故 $\widehat Q=T/N$；对角学习得到
$\widehat Q_{ii}=T_{ii}/N$。这些是分母为 $N$ 的残差二阶矩，不是无偏协方差估计。`test/learnable_noise.jl` 使用相对于输入和截距达到平衡的残差，使均值梯度相互抵消，并确保已知的 $A,b$ 在批量更新下保持不变。

没有对数行列式时，重缩放 $P\mapsto cP$ 会在 $c\to0$ 时把拟合项送向零。因此，对逐点拟合项作梯度下降会膨胀方差。$T=0$ 处，归一化似然反而把精度送向无穷。先验或下限可避免这种情况。

## 噪声先验与其密度坐标

`WishartPrecisionPrior(ν, V)` 表示在 SPD 精度矩阵上关于 Lebesgue 测度定义、均值为 $\nu V$ 的密度。其负对数密度是

$$
-\log p(P)=\frac12\operatorname{tr}(V^{-1}P)
-\frac{\nu-d-1}{2}\log\det P
+\frac{\nu d}{2}\log2+\frac\nu2\log\det V+\log\Gamma_d(\nu/2).
$$

与 $N$ 个样本合并得到

$$
P_{\mathrm{MAP}}=(N+\nu-d-1)(T+V^{-1})^{-1},
$$

当分子为正。特别地，一次观测的精确拟合有 $P_{\mathrm{MAP}}=(\nu-d)V$。即使 Wishart 分布是正常的，在 $N+\nu-d-1\leq0$ 时仍可能有趋向零精度的边界众数；有限的内部
MAP 要求该系数为正。其指数衰减尾会抑制精度趋于无穷。

对角噪声用 `LogNormalVariancePrior(μ, s)` 指定方差 $v_i=Q_{ii}$ 上的独立密度，$\log v_i\sim\mathcal N(\mu_i,s_i^2)$：

$$
-\log p(v)=\sum_i\left[\log v_i+\frac{(\log v_i-\mu_i)^2}{2s_i^2}
+\log s_i+\frac12\log(2\pi)\right].
$$

在 $N$ 个样本的精确拟合处，
$v_{i,\mathrm{MAP}}=\exp[\mu_i-(1+N/2)s_i^2]$。不添加 log-Cholesky 坐标的
Jacobian：优化是在所声明的密度坐标中寻找 MAP，而不是寻找变换后参数密度的众数。

每个局部自由能计算都计入一次噪声先验密度。若调用方在独立观测间共享一个噪声参数，必须安排每个数据集只将该先验计入一次（或相应地加权其贡献）；
`per_replica(prior, N)` 对共享参数的 $N$ 个因子做这件事（[[m_steps]] §3）。把正则化的局部能量重复 $N$ 次也会把先验重复 $N$ 次。MLE 批测试无先验；MAP 测试用一次观测，并只将先验计入一次。

## 下限与一阶导数

无噪声先验时，`eigenvalue_floor=ε` 把精度特征值封顶在 $1/\varepsilon$。这是协方差的精确谱下限，不是对角元素的界。对角模式直接裁剪对数精度。提供先验时会禁用下限，即使初始协方差低于配置下限也是如此。

全模式用对称特征分解重建被裁剪的精度。对于
$g(\lambda)=\min(\lambda,1/\varepsilon)$，其导数在特征基中把元素 $(i,j)$
乘以差商

$$
K_{ij}=\begin{cases}
\dfrac{g(\lambda_i)-g(\lambda_j)}{\lambda_i-\lambda_j},&\lambda_i\ne\lambda_j,\\
g'(\lambda_i),&\lambda_i=\lambda_j.
\end{cases}
$$

因此，任一光滑分支内重复的特征值不会引起除零。可选的 ForwardDiff 扩展把该
Frechet 导数施加到每个对偶方向；ChainRulesCore 扩展为 Zygote 提供其伴随。在折点处，全谱规则取饱和侧的导数，即零。折点处导数不唯一。硬下限可能使饱和特征值无法恢复；如果需要从坍缩状态平滑恢复，请改用先验。被裁剪的精度不必保留原来的
Cholesky 元素：这些元素表示添加防护前的原始精度。归一化使用受下限保护的精度，包括其改变的行列式。

## 限制与验证

`test/learnable_noise.jl` 将归一化密度与 Distributions.jl 比较，将参数梯度与中心有限差分比较，并将全协方差和对角协方差下的 MLE、两种精确拟合情形下的 MAP 与上面的公式比较。它还会测试
ForwardDiff 与 Zygote、`parameter_step`，以及旋转后和重复的特征空间中的谱导数。消息与信念计算使用当前受保护的协方差。先验均值保持固定。设备执行、高阶 AD
与这两种之外的 AD 后端尚未验证。假设可训练元素均为有限值，且 SPD 矩阵可在数值上表示；任意大的优化器步仍可能使指数溢出。

## 元素类型（P30）

Wishart 与对数正态归一化常数以输入的类型构成 `π`、`2` 与 `log(2π)`，默认特征值下限以初始协方差的浮点类型计算 `one(T) / 1000000`；显式指定的下限保留其自身类型。测试见 `gaussian.md` 的“元素类型”一节。

## 元素类型（Q4）

全协方差与对角噪声计算从所用协方差和参数叶获取类型。裁剪阈值是原始标量类型中的固定值。Wishart 与对数正态超参数在计算罚项时转换类型，因此存储的默认值不会拓宽损失的类型。

## 设备数组（Q7）

Adapt 遍历可学习噪声先验及其数组字段。全精度矩阵的组装和对角线的提取所用后端与参数一致。谱裁剪使用 Core 的宿主端特征分解接口，随后在设备上重建精度矩阵。

## Q20 设备消息路径

可学习噪声构造器通过宿主端谱钩子验证对角结构与初始特征值下限。实际的协方差留在输入存储中。

LP-114 LT-M6 在设备上收集并组装精度 Cholesky 三角。其拉回在工作后端收集对角与严格下三角元素，并把它们返回到各自参数叶的存储。向量对数正态先验常数转换到工作类型，并在计算罚项前移到精度所在的设备上。
