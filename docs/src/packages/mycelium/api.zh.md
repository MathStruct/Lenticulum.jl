# [Mycelium API](@id mycelium-api)

```@meta
CurrentModule = Mycelium
```

本页按源文件列出 Mycelium 的所有导出类型和函数。指南见
[Mycelium](@ref mycelium)页；调度、运行推断和消息规则见
[Mycelium API：调度与推断](@ref mycelium-api-inference)页，盘子与消息块见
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

因子的参数块可以成为通道：变量保存该权重，其先验是普通因子；将两个因子的暴露通道连接到同一变量就会绑定权重（L-SPEC-003 §1）。将该通道观测为点时，任何因子都可用；若要在该通道上使用信念，则因子必须提供 `parameter_message` 和 `parameter_free_energy`。

```@autodocs
Modules = [Mycelium]
Pages = ["exposure.jl"]
```

## 其余

```@autodocs
Modules = [Mycelium]
Pages = ["Mycelium.jl"]
```
