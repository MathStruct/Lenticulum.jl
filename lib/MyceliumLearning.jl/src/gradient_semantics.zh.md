#implementation

> `gradient_semantics`（L5）说明给定调用参数下 `free_energy_gradient` 返回的是哪个导数：固定信念处的包络梯度、有限重放的导数、还是收敛不动点的导数。`train!` 在第一步以 `gradient` 返回它，参数取该步计算梯度时的值。

> 来源：本仓库原创；导数是 [[gradient]]、[[gradient_couplings]] 与 [[graph_adjoint]] 的（LP-020、LP-021）。代码：`gradient_semantics.jl`；测试：
> `lib/MyceliumLearning.jl/test/gradient_semantics.jl`、`lib/Lenticulum.jl/test/lp021.jl`、`lib/Lenticulum.jl/test/train.jl`

## 规则

一条边是*活的*，如果其消息可能依赖参数；是*切断的*，如果其耦合是对角的或已分离。

| 调用参数 | 图 | `kind` | `beliefs` |
|---|---|---|---|
| 除 `adjoint = :implicit` 外的任何 | 全部耦合对角 | `:envelope` | `:store`（不使用 `schedule`） |
| 无 `schedule` | 精确或路径耦合，无直通因子 | `:envelope` | `:store` |
| `schedule` | 某条活边未被切断 | `:replay` | `:replayed`；另一条活边被切断则 `partial` |
| `schedule` | 非全部耦合对角，每条活边都被切断 | `:envelope` | `:replayed` |
| `adjoint = :implicit` | 有活边，均未被切断 | `:implicit` | `:converged` |
| `adjoint = :implicit` | 部分或全部活边被切断 | `:envelope` | `:converged` |

表从上往下读，因此全部耦合对角时，第一行以下都不适用。除此之外，score 耦合会产生重放，并标记 `estimate`。直通因子需要 `schedule` 或隐式伴随。无论哪种方式，都使用其替代导数，并标记 `surrogate`；除非该因子的某条边被切断或不携带参数，那时导数无法穿过该因子（LP-124, 74）。

三者在每个因子都有 `factor_belief` 的不动点处一致。离开该不动点时则不同；一个没有 `factor_belief`，且被固定在其消息处的因子给出的包络项，即便在那里也不是自由能的导数。`held` 中列出这些因子。

耦合驱动器也会固定因子：重放驱动器，以及没有混合切断的隐式伴随驱动器，会固定每条边都被切断的可学习因子；有混合切断的隐式伴随驱动器则像处理存储处那样处理任何因子。因子是否具有 `factor_belief` 可能取决于其消息，因此 `held` 会在驱动器提供的消息处询问。这需要驱动器进行推断，而且只有因子本身可以被固定时才可行。

## 为什么是函数而不是梯度的字段

梯度具有 `ps` 的结构，调用者也这样使用它（仅测试中就有约 235 次调用）。包装器会破坏所有这些调用，而放在梯度旁边的报告还必须通过关键字请求。仅凭同样的调用参数，不用计算导数，就能通过驱动器分支所依据的谓词回答这个问题。

## 检查

- 在存储尚未收敛的带环高斯图上，分别计算三个候选：存储处的包络梯度、重放的中心差分、收敛自由能的中心差分。它们不同，而 `free_energy_gradient` 只等于其中被指定的那一个。
- 在 LP-021 的图上：混合切断，以及唯一未切边为常数的图。
- 两种伴随下的直通因子；分别由重放驱动器和隐式驱动器固定的因子，其梯度等于固定消息处的差商；带 Nesterov 前瞻的 `train!`，其中因子在参数处有信念而在前瞻处没有（LP-124, 54 到 56）。
- 未测试：信念传播以外的规则下被固定的因子；阻尼、残差调度与权重的每种组合——它们不进入规则。
- **函数不检查**：存储是否在不动点，以及 `free_energy_gradient` 拒绝的一切。
