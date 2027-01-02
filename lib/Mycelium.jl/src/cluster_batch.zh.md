#implementation

> 绑定的聚类副本共享 `cluster.md` 中描述的精度类别与堆叠求解。其联合数组、输出块与冻结信念跟随输入所用的存储后端。

> 来源：本仓库原创、代码：`lib/Mycelium.jl/src/cluster_batch.jl`、测试：`lib/Lenticulum.jl/test/device_inference.jl` 与 `lib/Lenticulum.jl/test/device_graphs.jl`
>
> 理论（CT-ML wiki）：见 `cluster.md`

第一个副本确定联合数组使用的存储后端与精度类别。点列、信息向量、Cholesky 因子与残差乘积在堆叠求解中使用该存储。类别与指派索引是结构性的宿主数据。若一个批次中各副本的输入结构不同，则遵循逐副本规则。冻结盘的数值数组跟随设备，其分级能量的最终标量部分则分批传回宿主，以构建宿主集合。

LP-113 ML-H9。当副本 1 是离群点时，从其已舍入的联合数组中减去数据项会损失有效数字。堆叠求解现在直接使用每个副本自己的残差来构造信息向量和对数权重。`LP-113 ML-H9` 对照逐副本消息检查 Float64 与 Float32 的计算结果，并用 JLArrays 检查设备存储与结果。
