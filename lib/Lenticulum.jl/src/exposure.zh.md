#implementation

> 把线性-Gaussian 因子的权重 `A` 与/或偏置 `b` 暴露为通道：带点输入时，因子
> 在被暴露的块上线性-Gaussian，所以其消息与 Bethe 项是精确闭式。

> 来源：代码：`exposure.jl`；Mycelium `exposure.jl` 中的一般包装器；测试在 `test/exposure.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

为 `GaussianFactor` 实现 L-SPEC-003 §1.2
（[[L-SPEC-003 Exposed Parameters and Energy Channels]]）。

## 理论

输入钳在 $x_0$ 处时残差是

$$
r = y - A x_0 - b = C_y\, y + C_A \operatorname{vec}A + C_b\, b,
\qquad C_y = I,\quad C_A = -(x_0^\top \otimes I),\quad C_b = -I,
$$

用 $\operatorname{vec}(A x_0) = (x_0^\top \otimes I)\operatorname{vec}A$。
因子 $\mathcal N(r; 0, Q)$ 因此是带信念的块之间的线性-Gaussian 关系，每条消
息都是通常的。对目标块 $t$，其他块的均值 $m_k$ 与协方差 $S_k$（点有
$S_k = 0$；未暴露的块是 `ps` 中的点）给出

$$
s = \sum_{k \ne t} C_k m_k, \qquad V = Q + \sum_{k \ne t} C_k S_k C_k^\top, \qquad
\mu_{c \to t} = \mathcal N^{-1}\bigl(-C_t^\top V^{-1} s,\; C_t^\top V^{-1} C_t\bigr).
$$

对输出这是后验预测
$\mathcal N(\bar A x_0 + \bar b,\ C_A S_A C_A^\top + S_b + Q)$；对
$\operatorname{vec}A$ 它在 $x_0 \ne 0$ 时秩为 `nout`（$x_0 = 0$ 时秩 0），
所以除 `nin = 1` 外非正常，权重上的先验使信念正常。某块上的进入信念自身
可以非正常，只要 $C_k$ 看到的方向正常（$C_k\Lambda^+\Lambda = C_k$）：那
么 $C_k z_k$ 有均值 $C_k\Lambda^+\eta$ 与协方差 $C_k\Lambda^+C_k^\top$；
否则消息抛出。若另一块无信息且系数满行秩（$I$，或 $x_0 \ne 0$ 时的
$x_0^\top \otimes I$），残差不受约束、消息恰为无信息。

Bethe 项用堆叠非点块 $z$ 上的联合因子信念，
$b_c(z) \propto \mathcal N(Gz + c; 0, Q) \prod_k \mu_{k \to c}(z_k)$，精度
$G^\top Q^{-1} G + \operatorname{blockdiag}(\Lambda_k)$、信息量
$\oplus_k \eta_k - G^\top Q^{-1} c$，并报告与 `local_free_energy` 相同的
`(fit, complexity, negentropy)` 分级（经 `_graded_free_energy` 共享）。

## 它做不到什么

- $x$ 上的信念与 $A$ 上的信念并存：$Ax$ 双线性、联合非 Gaussian，到 $x$ 的
  消息与自由能都抛出而不近似（VMP 或 EP 是下一步）。
- 暴露噪声协方差：`ps.noise` 只在 `learn_noise` 时存在，而协方差上的信念不
  是 Gaussian（Wishart 信念不在 LenticulumCore 中）。

## 实测

`test/exposure.jl`（2026-10-30）：七个绑定观测的 Bayesian 线性回归匹配闭式
后验、预测与 $-\log p(y)$；由三十个暴露回归因子构建的随机斜率层级匹配
`examples/hierarchical_models.jl` 的稠密参考（均值 rtol $10^{-9}$、
$-\log p(y)$ rtol $10^{-10}$）。

## 元素类型

计算跟随它所读的参数、噪声、进入消息与数据的 Julia 提升；不转换数据与参数
以强求结果类型。常数与数值超参数在使用处转换。

暴露块恒等式、投影矩、精度分解与自由能工作空间保留输入类型。空协方差与熵
贡献是类型化的零或 `false`。非正常信念分解与秩容差用提升后的系数与信念类
型。P31 检查参数消息与自由能，包括带稠密 oracle 的成对暴露回归图。仍要求点
输入；双线性推断不在本改动内。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现不主张覆盖每一
种混合精度、导数或设备配置。

LP-114 LT-M8b 在投影矩中对零两侧用同一谱容差。低于负该容差的特征值对不定
精度抛 `ArgumentError`。舍入内的负特征值仍算平坦。

LP-114 LT-M8 从工作协方差导出暴露残差恒等式与工作空间。信念先于参数选择设
备。奇异投影把小的平衡谱计算放在宿主上、把投影矩返回到工作设备上。
