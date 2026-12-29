---
title: 因子图
aliases:
  - zh/因子图
---

#definition #algorithm

> **中文翻译。** 术语以英文原文为准，译文可能落后于原文。

> `Mycelium.jl` 建于其上的数据结构，以及两个常被混为一谈的无环性问题。

> Sources: original to this vault（本库原创，设计与分析；无单一论文）。
>
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 二部图：线与节点

因子图有两类节点：

- **变量**——线（wire）。它们承载一个信念，自身没有行为。
- **因子**——[统计博弈](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)。它们有通道、能量、熵、反演，以及（有时）参数。

一条**边**把因子的一个*具名通道*连到一个变量。通道是具名的而非按位置的，因为因子没有特指的输入：哪个通道是输入，由每条消息经 [[Polarity Resolution]] 决定。

```tikz
\usepackage{tikz}
\begin{document}
\begin{tikzpicture}[font=\small,
  fac/.style={draw, fill=black!8, minimum size=7mm},
  var/.style={draw, circle, minimum size=7mm}]
  \node[fac] (dx) at (0,0)   {$\mathrm{data}_x$};
  \node[var] (x)  at (2.2,0) {$x$};
  \node[fac] (m)  at (4.4,0) {model};
  \node[var] (y)  at (6.6,0) {$y$};
  \node[fac] (l)  at (8.8,0) {loss};
  \node[var] (t)  at (8.8,-2){$t$};
  \node[fac] (dt) at (8.8,-4){$\mathrm{data}_t$};
  \draw[->]     (dx) -- node[above,font=\tiny]{$x$} (x);
  \draw[<->]    (x)  -- node[above,font=\tiny]{in} (m);
  \draw[<->]    (m)  -- node[above,font=\tiny]{out} (y);
  \draw[->]     (y)  -- node[above,font=\tiny]{pred} (l);
  \draw[->]     (t)  -- node[right,font=\tiny]{target} (l);
  \draw[->]     (dt) -- node[right,font=\tiny]{$t$} (t);
  \node at (4.4,-2.6) {\footnotesize $\rightarrow$ Emitting/Absorbing \quad $\leftrightarrow$ Bidirectional};
\end{tikzpicture}
\end{document}
```

四个因子，三个变量，六条边。注意什么**不是**变量：数据。见 [[Everything is a Factor]]。

## 边有方向；双向是特例，不是默认

每条边携带三个方向之一：

| 方向 | 消息 | 所连通道 |
|---|---|---|
| `Emitting()` | 仅因子 → 变量 | 永不是 `Observed()` |
| `Absorbing()` | 仅变量 → 因子 | 永不是 `Unobserved()` |
| `Bidirectional()` | 双向 | 两者皆可，按消息 |

**一条双向边恰恰是"隐式"的含义。**一条可以沿线的任一方向运行的因子是关系；不能的是函数。

这也是不可学习与单向因子自然进入的地方：数据源只发射，损失只吸收，两者都没有参数。它们不是外挂在框架上的特例——它们只是边的方向恰好受限的普通因子。

## 两个无环性问题

它们经常被混淆，而彼此独立。

| 谓词 | 作用于 | 决定 |
|---|---|---|
| `istree(g)` | **无向**二部图 | 消息传递是否**精确** |
| `isdag(g)` | **有向**重图 | 图是否 **Lux 兼容** |

- `istree` 是连通性加无环。在树上，两次扫动给出真正的边缘分布与真正的自由能（[[Schedules]]）。离开树，你就是在跑 loopy BP，没有任何保证（[[Loopy Message Passing]]）。
- `isdag` 读方向：发射边贡献弧 因子 → 变量，吸收边贡献 变量 → 因子，而**双向边两者都贡献**——这已经是一个 2-环。

所以**任何含双向边的图按构造就通不过 `isdag`**，而这是正确行为而非缺陷：`isdag(g)` 恰是谓词*"这个图本可以用 Lux 写出"*。

上面那个监督学习的例子是一棵**不是 DAG 的树**——推断精确、不可用 Lux 表达。这个组合正是本库的要点。

## 欧拉示性数

$$\chi(g) \;=\; |F| + |V| - |E|$$

连通树为 `1`，带 `L` 个独立环的图为 `1 - L`。它在 [[Bethe Free Energy]] 中作为计数数之和再次出现——一个衡量自由能记账重复计了多少的单个整数。测试套件断言这两个计算一致，因为这是检查图与记账没有漂移的最廉价手段。

## 复制是度大于 2 的变量

[[Open Models and Latent Channels]] 的**复制器**（copier）不需要一种节点类型。连着三个因子的变量*就是*复制器：三者看到同一个值。扇出因此是免费的，而度 $d_v$ 恰是消费者的个数——也不出所料，这正是 Bethe 计数数所修正的东西。

Related: [[Everything is a Factor]], [[Messages are Inversions]], [[Schedules]], [[graph]]
