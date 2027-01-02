#implementation

> 将线性 Gaussian 因子的权重 `A`、偏置 `b` 或二者暴露为通道：输入为点时，因子在被暴露的块上是线性 Gaussian 的，因此消息和 Bethe 项都有精确的闭式表达式。

> 来源：代码：`exposure.jl`；Mycelium `exposure.jl` 中的一般包装器；测试在 `test/exposure.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

为 `GaussianFactor` 实现 L-SPEC-003 §1.2（[[L-SPEC-003 Exposed Parameters and Energy Channels]]）。

## 理论

当输入钳制在 $x_0$ 时，残差为

$$
r = y - A x_0 - b = C_y\, y + C_A \operatorname{vec}A + C_b\, b,
\qquad C_y = I,\quad C_A = -(x_0^\top \otimes I),\quad C_b = -I,
$$

用 $\operatorname{vec}(A x_0) = (x_0^\top \otimes I)\operatorname{vec}A$。因子 $\mathcal N(r; 0, Q)$ 因此是带信念的块之间的线性 Gaussian 关系，每条消息也都有标准形式。对目标块 $t$，其他块的均值 $m_k$ 与协方差 $S_k$（点有 $S_k = 0$；未暴露的块是 `ps` 中的点）给出

$$
s = \sum_{k \ne t} C_k m_k, \qquad V = Q + \sum_{k \ne t} C_k S_k C_k^\top, \qquad
\mu_{c \to t} = \mathcal N^{-1}\bigl(-C_t^\top V^{-1} s,\; C_t^\top V^{-1} C_t\bigr).
$$

对输出而言，这是后验预测分布 $\mathcal N(\bar A x_0 + \bar b,\ C_A S_A C_A^\top + S_b + Q)$；对 $\operatorname{vec}A$，它在 $x_0 \ne 0$ 时秩为 `nout`（$x_0 = 0$ 时秩 0），因此除 `nin = 1` 外是非正常的，权重上的先验使信念正常。某块上的输入信念自身可以非正常，只要 $C_k$ 所涉及的方向正常（$C_k\Lambda^+\Lambda = C_k$）：此时 $C_k z_k$ 的均值为 $C_k\Lambda^+\eta$，协方差为 $C_k\Lambda^+C_k^\top$；否则构造消息时抛出异常。若另一块无信息且系数满行秩（$I$，或 $x_0 \ne 0$ 时的 $x_0^\top \otimes I$），残差不受约束，消息完全不提供信息。

Bethe 项使用非点块堆叠成 $z$ 后的联合因子信念，$b_c(z) \propto \mathcal N(Gz + c; 0, Q) \prod_k \mu_{k \to c}(z_k)$，精度 $G^\top Q^{-1} G + \operatorname{blockdiag}(\Lambda_k)$、信息向量 $\oplus_k \eta_k - G^\top Q^{-1} c$，并报告与 `local_free_energy` 相同的 `(fit, complexity, negentropy)` 分级（通过 `_graded_free_energy` 共享）。

## 它做不到什么

- $x$ 上的信念与 $A$ 上的信念并存：$Ax$ 是双线性的，联合分布不是 Gaussian；到 $x$ 的消息与自由能都会抛出异常，而不是作近似（VMP 或 EP 会是下一步）。
- 暴露噪声协方差：`ps.noise` 只在 `learn_noise` 时存在，而协方差上的信念不是 Gaussian（Wishart 信念不在 LenticulumCore 中）。

## 实测

`test/exposure.jl`（2026-10-30）：七个绑定观测的 Bayesian 线性回归与闭式后验、预测及 $-\log p(y)$ 匹配；由三十个暴露参数的回归因子构建的随机斜率层级模型与 `examples/hierarchical_models.jl` 的稠密参考匹配（均值 rtol $10^{-9}$、$-\log p(y)$ rtol $10^{-10}$）。

## 元素类型

计算所用类型遵循 Julia 对所读参数、噪声、输入消息和数据的提升规则；不会为强制得到某种结果类型而转换数据和参数。常数与数值超参数在使用时转换。

暴露块恒等式、投影矩、精度分解与自由能工作空间保留输入类型。空协方差和熵的贡献是带类型的零或 `false`。非正常信念分解与秩容差使用提升后的系数与信念类型。P31 检查参数消息与自由能，包括带稠密 oracle 的成对暴露回归图。仍要求点输入；双线性推断不在本次改动内。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现并不声称覆盖所有混合精度、导数或设备配置。

LP-114 LT-M8b 在投影矩中对零两侧使用同一谱容差。在精度矩阵不定的情况下，小于该容差相反数的特征值会抛出 `ArgumentError`。舍入误差范围内的负特征值仍视为平坦。

LP-114 LT-M8 从工作协方差导出暴露残差恒等式与工作空间。先由信念选定设备，再处理参数。奇异投影把均衡化的小型谱计算安排在宿主上，并把投影矩返回到工作设备上。
