#implementation

> `gradient_semantics`（L5）说明给定参数下 `free_energy_gradient` 返回的是哪个导数：固定信念处的包络梯度、有限重放的导数、还是收敛不动点的导数。`train!` 在第一步、在该步取梯度的参数处，把它作为 `gradient` 返回。

> 来源：本仓库原创；导数是 [[gradient]]、[[gradient_couplings]] 与 [[graph_adjoint]] 的（LP-020、LP-021）。代码：`gradient_semantics.jl`；测试：
> `lib/MyceliumLearning.jl/test/gradient_semantics.jl`、`lib/Lenticulum.jl/test/lp021.jl`、`lib/Lenticulum.jl/test/train.jl`

## 规则

一条边是*活的*，如果其消息可能依赖参数；是*切断的*，如果其耦合是对角的或被 detach。

| 参数 | 图 | `kind` | `beliefs` |
|---|---|---|---|
| 除 `adjoint = :implicit` 外的任何 | 全部耦合对角 | `:envelope` | `:store`（不使用 `schedule`） |
| 无 `schedule` | 精确或路径耦合，无直通因子 | `:envelope` | `:store` |
| `schedule` | 某条活边未被切断 | `:replay` | `:replayed`；另一条活边被切断则 `partial` |
| `schedule` | 非全部耦合对角，每条活边都被切断 | `:envelope` | `:replayed` |
| `adjoint = :implicit` | 有活边，均未被切断 | `:implicit` | `:converged` |
| `adjoint = :implicit` | 部分或全部活边被切断 | `:envelope` | `:converged` |

表从上往下读，所以全部耦合对角时第一行以下都不适用。其后，score 耦合产生重放，标记 `estimate`。直通因子需要 `schedule` 或隐式伴随。两者都取其替代
导数并标记 `surrogate`，除非该因子的某条边被切断或不带参数：那时导数穿不过它（LP-124, 74）。

三者在每个因子都有 `factor_belief` 的不动点处一致。离开它则不同，而一个没有 `factor_belief`、被固定在其消息处的因子给出的包络项即便在那里也不是自由能的导数；`held` 为那些命名。

耦合驱动器也固定因子：重放、以及无混合切断的隐式伴随，各固定每条边都被切断的可学习因子；带混合切断的隐式伴随，任何因子都按存储处的处理。因子是否有 `factor_belief` 可以依赖其消息，所以 `held` 在驱动器所给的消息处询问。那要花驱动器的推断，且只有因子可以被固定时才行。

## 为什么是函数而不是梯度的字段

梯度有 `ps` 的结构，调用者也这样用它（仅测试中就约 235 次调用）。包装器会破坏它们全部，而梯度旁的报告又得靠关键字来问。这个问题用同样的参数、不用导数就能回答，靠驱动器所分支的那些谓词。

## 检查

- 在带未收敛存储的带环高斯图上，单独计算三个候选：存储处的包络梯度、重放的中心差分、收敛自由能的中心差分。
  它们不同，而 `free_energy_gradient` 等于被命名的那个、仅那一个。
- 在 LP-021 的图上：混合切断，以及唯一未切边为常数的图。
- 两种伴随下的直通因子；被重放与被隐式驱动器固定的因子，其梯度等于固定消息处的差商；带 Nesterov 前瞻的 `train!`，其中因子在参数处有
  信念而在前瞻处没有（LP-124, 54 到 56）。
- 未测试：信念传播以外的规则下被固定的因子；阻尼、残差调度与权重的每种组合——它们不进入规则。
- **函数不检查**：存储是否在不动点，以及 `free_energy_gradient` 拒绝的一切。
