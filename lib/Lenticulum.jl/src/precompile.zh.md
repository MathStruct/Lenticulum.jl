#implementation

> 在 Lenticulum 预编译时运行几个小图的工作负载，使一次会话中的首次推断、自由能、梯度和 EM 拟合都能直接使用已编译的代码（Q15）。

> 来源：代码：`precompile.jl`（子模块 `Workload`）；测试：`test/precompile_workload.jl`；测量：`bench/first_call.jl`、`bench/first_call_paths.jl`；[PrecompileTools](https://github.com/JuliaLang/PrecompileTools.jl)

## 它跑什么

`Workload.first_gradient(nothing)` 构建带 Gaussian 转移和观测、数据、先验与一个线性约束的两步链。它执行一次树形扫描和一次 flooding 调度，读取一个边际和自由能，并在不使用 AD 包的情况下计算自由能梯度。然后 `fit_em` 在四行、两个 regime 的盘子上做两次迭代。其中没有随机过程。`first_switches`（Q51）运行每步带一个双结果开关的链，以及除数据外所有内容都位于一个聚类中的同一张图。工作负载填充的秩缓存在结束时清空，只保留编译好的代码。

## 它能节省什么

新进程中的秒数，Julia 1.13.4、云容器 4 核、各一次运行（2026-12-24）。脚本中的图与工作负载中的图不同。

| | without | with |
|---|---|---|
| `using Lenticulum` | 0.15 | 0.74 |
| 首次 pass，无 AD 梯度 | 13.5 | 1.1 |
| 首次 pass，ForwardDiff | 18.2 | 9.4 |
| 首次 pass，Zygote | 29.5 | 21.7 |
| 首次 `fit_em`，含构建盘子 | 28.0 | 0.4 |
| 另一结构的第二张图 | 0.4 | 0.4 |
| 仅预编译 Lenticulum | 1.8 | 约 60 |
| 其缓存大小，MB | 2 | 70 |

一次 pass 是：构建、树形扫描、边际、自由能、梯度、flooding。

- **大部分代价每进程只发生一次。**没有工作负载时，首次 pass 为 13.5 s，之后的新结构只要 0.4 s，耗时少 97%。此时脚本自身的函数也已编译，因此这只是库中泛型代码所占份额的上界。这些路径上，编译后的图（Q16）在首次调用时还能节省的开销很少。
  `bench/structure_compile.md` 测量的是另一条路径——在更长链上通过 `infer!`
  使用 Zygote，那里的首次调用确实会随图增长；没有重新测量。
- **链和 EM 拟合各自约需 30 s 预编译**，另需 0.3 s 的 `using`。带
  `ExactCoupling` 的第二条链没有可测量的节省，已被放弃。

## 开关与聚类（Q51）

`bench/first_call_paths.jl`，新进程中的秒数，2026-12-25 各运行一次，且测试套件同时占用其余核心，因此这些数据只能粗略参考。

| | no workload | workload of Q15 | with switches |
|---|---|---|---|
| 每步带开关的链：构建、树扫掠、边际 | 14.1 | 6.0 | 0.4 |
| 同一图在一个聚类中：聚类、树、边际、自由能 | 21.4 | 10.1 | 1.8 |
| `using Lenticulum` | | 0.65 | 0.72 |
| 缓存大小，MB | | 71 | 87 |

中列用三步链测得，其余用四步；工作负载本身是三步。聚类对每个新结构的开销为
1.8 s，与有无工作负载无关：其代码依赖其因子参数的类型。带开关时预编译
Lenticulum 花 75 s，之前为 56 s。

## 隐式层与扩散：你自己的包

这些首次调用先用一个小网络测量，再用另一个多一层的网络测量。第二个数值大致表示库中的工作负载最多能达到的剩余开销，因为它不知道你网络的类型。

| | first | another network | first, after a startup package |
|---|---|---|---|
| DEQ，solve | 2.2 | 0.3 | 1.2 |
| DEQ，Zygote 梯度 | 16.9 | 4.3 | 0.3 |
| neural ODE，前向 | 2.3 | 0.6 | 1.3 |
| neural ODE，Zygote 梯度 | 14.9 | 2.2 | 1.3 |
| `ImplicitDiffusion` 的关系查询 | 18.1 | 6.4 | 4.6 |
| 其梯度 | 26.2 | 6.0 | 4.9 |

几乎全部是需要 AD 包的代码，查询也包括在内（其能量网络被求导）。
ImplicitLayers 与 VariationalDiffusion 只通过扩展提供 AD 包，因此在那里添加工作负载会像下节所述那样失败，所以没有添加。末列的启动包使用第一种形状、另一种宽度的网络运行了同样六次调用；其预编译耗时 43 s。如果把你自己的网络和输入函数放进去，剩余开销会更少。

## 带 AD 包

加载 ForwardDiff 或 Zygote 会引入工作负载未接触过的代码，因此其中缓存的一部分必须重新编译。Lenticulum 的扩展帮不上：预编译扩展时，Julia 只加载同一父包的扩展，因此缺少 LenticulumCore 扩展中的 AD 方法，工作负载会在那里失败（已尝试）。用户的包可以：

```julia
module Startup
using DifferentiationInterface, Lenticulum, PrecompileTools, Zygote
@compile_workload Lenticulum.Workload.first_gradient(AutoZygote())
end
```

带 `using Startup` 时，首次 pass 使用 Zygote 为 1.2 s，使用 ForwardDiff 为 1.1 s。该包有两个后端，预编译耗时 1 分 45 秒，加载耗时 1.6 s（含 AD 包）。更好的做法是让工作负载使用用户自己的图。同样的做法也适用于 DEQ、流和扩散模型：把模型的一次求解和一次梯度放入代码块。

## 关闭它

Lenticulum 或其下层包的每次改动都会重新运行工作负载。开发时，把以下内容放到活动项目旁的 `LocalPreferences.toml` 中；该项目必须将 Lenticulum 列为依赖：

```toml
[Lenticulum]
precompile_workload = false
```

如果工作负载抛出异常，`using Lenticulum` 就会失败。因此，工作负载只包含测试套件覆盖的调用。
