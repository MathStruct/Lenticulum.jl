# [Mycelium API](@id mycelium-api)

```@meta
CurrentModule = Mycelium
```

Mycelium 的每个导出类型与函数，按源文件列出。指南在
[Mycelium](@ref mycelium)页；调度、运行推断与消息规则在
[Mycelium API：调度与推断](@ref mycelium-api-inference)页，盘子与消息块在
[Mycelium API：盘子与消息块](@ref mycelium-api-plates)页。


```@index
Modules = [Mycelium]
```

## 图

```@autodocs
Modules = [Mycelium]
Pages = ["graph.jl"]
```

## 极性解析

```@autodocs
Modules = [Mycelium]
Pages = ["polarity_resolution.jl"]
```

## 消息与信念

```@autodocs
Modules = [Mycelium]
Pages = ["messages.jl", "gaussian.jl"]
```

## 自由能

```@autodocs
Modules = [Mycelium]
Pages = ["free_energy.jl"]
```

## 采样

```@autodocs
Modules = [Mycelium]
Pages = ["sampling.jl"]
```

## 结构因子与优化器

```@autodocs
Modules = [Mycelium]
Pages = ["factors.jl"]
```

## 暴露的参数

一个因子的参数块可以成为一个通道：变量持有该权重，其上的
先验是一个普通的因子，而把两个因子的暴露通道连到同一个
变量上就把权重绑在一起（L-SPEC-003 §1）。以点的形式观测该通道时，任何因子都可用；要在其上有
信念，则需要该因子的 `parameter_message` 与 `parameter_free_energy`。

```@autodocs
Modules = [Mycelium]
Pages = ["exposure.jl"]
```

## 其余

```@autodocs
Modules = [Mycelium]
Pages = ["Mycelium.jl"]
```
