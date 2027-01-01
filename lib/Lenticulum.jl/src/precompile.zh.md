#implementation

> 在 Lenticulum 被预编译时跑几个小图的工作负载，使一次会话的首次推断、自由
> 能、梯度与 EM 拟合发现其代码已被编译（Q15）。

> 来源：代码：`precompile.jl`（子模块 `Workload`）；测试：`test/precompile_workload.jl`；测量：`bench/first_call.jl`、`bench/first_call_paths.jl`；[PrecompileTools](https://github.com/JuliaLang/PrecompileTools.jl)

## 它跑什么

`Workload.first_gradient(nothing)` 构建带 Gaussian 转移与观测、数据、先验
与一个线性约束的两步链。它跑一次树扫掠与一次 flooding 调度、读一个边际与
自由能、并不带 AD 包地取自由能梯度。然后 `fit_em` 在四行、两个 regime 的
盘子上做两次迭代。没有随机性。`first_switches`（Q51）跑每步带一个双结局
开关的链、以及除数据外全部在一个聚类中的同一张图。工作负载填的秩备忘在其
结束时清空，只保留编译好的代码。

## 它省下什么

新进程中的秒数，Julia 1.13.4、云容器 4 核、各一次运行（2026-12-24）。脚本
的图与工作负载的不是同一批。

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

一次 pass 是：构建、树扫掠、边际、自由能、梯度、flooding。

- **大部分代价每进程只来一次。**没有工作负载时，新结构在 13.5 s 的首次
  pass 之后只要 0.4 s，少 97%。脚本自己的函数那时也编译好了，所以这是库
  泛型代码份额的上界。这些路径上留给编译图（Q16）在首次调用可省的不多。
  `bench/structure_compile.md` 量的是另一条路径——更长链上穿过 `infer!`
  的 Zygote，那里首次调用确实随图增长；未重测。
- **链与 EM 拟合各约花 30 s 预编译**、0.3 s 的 `using`。带
  `ExactCoupling` 的第二条链没省下可测的东西、被放弃。

## 开关与聚类（Q51）

`bench/first_call_paths.jl`，新进程中的秒数，2026-12-25 各一次运行、同时测
试套件占用其余核，所以读作粗略。

| | no workload | workload of Q15 | with switches |
|---|---|---|---|
| 每步带开关的链：构建、树扫掠、边际 | 14.1 | 6.0 | 0.4 |
| 同一图在一个聚类中：聚类、树、边际、自由能 | 21.4 | 10.1 | 1.8 |
| `using Lenticulum` | | 0.65 | 0.72 |
| 缓存大小，MB | | 71 | 87 |

中列用三步链测得、其余用四步；工作负载本身是三步。聚类对每个新结构花
1.8 s，与有无工作负载无关：其代码依赖其因子参数的类型。带开关时预编译
Lenticulum 花 75 s、之前 56 s。

## 隐式层与扩散：你自己的包

对这些，首次调用先以一个小网络测量、再以多一层的另一个网络测量。第二个数
大约是库里的工作负载最多能留下的，因为它不知道你网络的类型。

| | first | another network | first, after a startup package |
|---|---|---|---|
| DEQ，solve | 2.2 | 0.3 | 1.2 |
| DEQ，Zygote 梯度 | 16.9 | 4.3 | 0.3 |
| neural ODE，前向 | 2.3 | 0.6 | 1.3 |
| neural ODE，Zygote 梯度 | 14.9 | 2.2 | 1.3 |
| `ImplicitDiffusion` 的关系查询 | 18.1 | 6.4 | 4.6 |
| 其梯度 | 26.2 | 6.0 | 4.9 |

几乎全部是需要 AD 包的代码，查询也包括在内（其能量网络被求导）。
ImplicitLayer 与 VariationalDiffusion 只以扩展持有 AD 包，所以那里的工作
负载会如下节所述失败，没有加。末列的启动包用第一形状的网络与另一宽度跑
了同样六个调用；它预编译用 43 s。把你自己网络与输入函数放进去，剩下的更
少。

## 带 AD 包

加载 ForwardDiff 或 Zygote 会带来该工作负载没见过的代码，其缓存的一部分要
重新编译。Lenticulum 的扩展帮不上：扩展被预编译时 Julia 只加载同一父包的
扩展，所以 LenticulumCore 扩展里的 AD 方法缺失，工作负载在那里失败（试
过）。用户的包可以：

```julia
module Startup
using DifferentiationInterface, Lenticulum, PrecompileTools, Zygote
@compile_workload Lenticulum.Workload.first_gradient(AutoZygote())
end
```

带 `using Startup` 时首次 pass 用 Zygote 1.2 s、ForwardDiff 1.1 s。该包有
两个后端、预编译 1 分 45 秒、加载 1.6 s（含 AD 包）。更好的是带用户自己
图的工作负载。同一配方服务 DEQ、流与扩散模型：把你模型的一次求解与一次梯
度放进块里。

## 关掉它

Lenticulum 或其下包的每次改动都会重跑工作负载。开发时把下面这段放进活动
项目旁的 `LocalPreferences.toml`，该项目必须在依赖里有 Lenticulum：

```toml
[Lenticulum]
precompile_workload = false
```

工作负载抛出则 `using Lenticulum` 失败。所以它只持有测试套件覆盖的调用。
