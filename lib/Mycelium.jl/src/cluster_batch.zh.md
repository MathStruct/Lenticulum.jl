#implementation

> 绑定的聚类副本共享 `cluster.md` 中描述的精度类别与堆叠求解。其联合数
> 组、输出块与冻结信念跟随进入的存储后端。

> 来源：本仓库原创、代码：`lib/Mycelium.jl/src/cluster_batch.jl`、测试：
> `lib/Lenticulum.jl/test/device_inference.jl` 与
> `lib/Lenticulum.jl/test/device_graphs.jl`
> 理论（CT-ML wiki）：见 `cluster.md`

第一个副本确立联合的存储与精度类别。点列、信息向量、Cholesky 因子与残
差乘积在堆叠求解中使用该存储。类别与指派索引是结构性的宿主数据。副本的
输入结构不同的批遵循逐副本规则。冻结盘的数值数组跟随设备、其分级能量的
最终标量部分分批传输以构建宿主集合。

LP-113 ML-H9。当副本 1 是离群点时、从其已经舍入的联合中减去副本 1 的数据
项会丢数字。堆叠求解现在直接用每个副本自己的残差做其信息向量与对数权。
`LP-113 ML-H9` 对逐副本消息检查 Float64 与 Float32、并用 JLArrays 检查设
备存储与结果。
