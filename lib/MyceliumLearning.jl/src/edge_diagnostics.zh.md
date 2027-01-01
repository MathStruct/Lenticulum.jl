#implementation

> `edge_diagnostics`：拟合好的结构中每条边值多少。它把一条边被使用的频率与被使用时的收益分开，免得一条罕见但宝贵的连接被当作该剪的。

> 来源：愿望来自 Daniel（2026-11-05，行 S5）；代价用 BIC 的；整结构的得分见 [[structure_scores]]；代码：`edge_diagnostics.jl`、Mycelium 的 `replica_free_energies`（[[graph_batch]]）；测试：Lenticulum 的 `test/edge_diagnostics.jl`。

## 数字

一条边由去掉它的参数刻画：一个系数置零、一个对数权重为 $-\infty$ 的开关状态。数据是盘子的副本 $i$。以 $F_i$ 为副本的自由能，

$$
v_i = F_i(\theta_{\text{without}}) - F_i(\theta) = \log\frac{p(x_i\mid\theta)}{p(x_i\mid\theta_{\text{without}})}
$$

是该边在数据 $i$ 上的收益（第二个等号需要精确消息与在数据中归一化的因子）。设 $q_i$ 为使用该边的开关状态的后验质量。

| 字段 | 含义 |
|---|---|
| `usage` | 均值 $q_i$；无开关时为 $v_i>0$ 的数据的份额 |
| `gain_when_used` | $\sum q_i v_i/\sum q_i$ |
| `value` | $\sum_i v_i$，乘以盘子的权重 |
| `net` | `value` 减去参数的代价，默认 $\tfrac p2\log N$ |
| `stability` | `net > 0` 的数据自助重采样份额 |

对带开关的边，$v_i$ 包含选择的代价：必然使用它的数据得到对数似然比加 $\log\pi_{\text{on}}$，必然不用的损失 $-\log\pi_{\text{off}}$。

例子（`test/edge_diagnostics.jl`，200 个数据，3% 偏得远）：稀有边的 usage 为 0.03，使用处收益 73 nats，value 为 433，stability 为 0.999。一个每个数据都开的 0.02 系数帮到其中一半（0.5），各 0.016 nats，净值 $-3.0$。

## `value` 界定什么

其余参数保持。不带该边重拟合只会降低 $F(\theta_{\text{without}})$，所以 `value` 至少是对重拟合结构的收益。因此负的 `net` 是剪除的理由，无论重拟合给出什么；正的只是重拟合再比较的理由。两条能互相顶替的边，每条在另一条在场时都可能显得一文不值：先去掉一条，再问。

自助法在固定参数下重采样 $v_i$。它显示一条价值建立在少数数据上的边，因为某个重采样可能错过它们；它不显示拟合本身会怎么变。

## 限制

- 副本必须分开：拒绝盘子外有隐变量的图，因为那里单个数据没有自己的自由能。
- 带环的图上自由能是 Bethe 的。
- 没有围绕两者的聚类节点就读取开关的连续变量的边缘是混合，自由能拒绝它；请用 `cluster`。
- 每条边花一次整个盘子的推断。
- 对把边挡在内存之外的存储，`used` 说明哪些数据需要该边。不存在这种存储；这里没有为它测过任何东西。
