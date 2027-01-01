#implementation

> 结构编辑：建好的图作为 builder 打开（`GraphBuilder(g)`）、按名字修改
> （`variable!`、`factor!`、`connect!`、`remove_factor!`、
> `remove_variable!`、`disconnect!`、`replace_factor!`）再构建；
> `transfer` 携带两图共享边的消息。用这种方式对开关接线做的贪心搜索
> 找到生成结构、以图的精确自由能评分
> （`examples/structure_edits.md`）。

> 来源：本仓库原创。代码：`edits.jl`；测试：`../test/edits.jl`、
> Lenticulum `test/structure_edits.jl`；示例：Lenticulum
> `examples/structure_edits.jl`
>
> 理论（CT-ML wiki）：[Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

实现：[[L-SPEC-010 Structure Edits]]、[[Extending Mycelium]] §6。

## 怎么做

`FactorGraph` 保持不可变；编辑造一个新的。`GraphBuilder(g)` 把图的节点
与边拷进 builder。builder 的 `variable!`、`factor!` 与 `connect!` 如前添
加；删除操作丢掉节点或边并给剩下的重新编号（`_keep!`）；`replace_factor!`
交换一个节点的因子对象、并丢弃新因子没有的通道上的边。节点与边全程按名字
识别、所以 id 可以随意变。盘子被拒绝：其副本记录持有 id。

`transfer(s, g_old, g_new)` 为新图造一个 store、并拷贝两图中因子名、通
道与变量名都相同的边的每个消息（两个方向）、以及两者都有变量的 pin。它
不决定哪些消息仍是对的：编辑旁它们只是热启动、调度会替换。

这是重建并携带的设计。动态图分析中的替代（只增的增长加删除掩码）会保持
id 稳定并避免拷贝；这里一次编辑花一遍图的扫描、在搜索示例中相对拟合可忽
略。

## 测试

- Lenticulum `test/structure_edits.jl`：以编辑给加性接线加一个开关（和
  节点换成多一个通道的、加上一个开关及其变量）给出直接建的带一个开关的
  图：按名字同样的节点与边、同样的精确自由能（全部因子在一个聚类中）到
  $10^{-14}$；移除一个也是。`disconnect!` 与各拒绝。加开关后、传输的
  store 保留每个旧消息、从它的环状顺序调度到达冷启动的不动点（边际均值
  到 $10^{-8}$）。这个小图上它与冷启动一样花 4 轮；pin 按名字存活。
- Mycelium `test/edits.jl`：带重新编号的删除、幸存消息的 `transfer`、
  替换因子保持其边、断开与重连、各拒绝。

## 它做不到什么

- 盘子、及盘子副本的编辑。
- 选择丢哪些消息：`transfer` 保留每条共享边的消息。
- 移动与评分：搜索、其移动与 BIC 在示例中、不在 Mycelium。

## 评审（Gemini 经 `agy`、2026-11-03）

成立并修复：`transfer` 曾只按名字匹配边、所以一个变量被删并以同名但另一
维数重新加会收到旧消息与 pin；变量的空间现在是键的一部分（已测）。非缺
陷：`replace_factor!` 的默认值（一个节点的 `freeze`、`rule` 与 `params`
从不是 `nothing`）、与共享的消息对象（消息不原地改变）。

LP-113 ML-H6。当编辑使一条边单向时、transfer 可能把旧消息拷进禁止的方
向。新的极性现在独立地门控每次拷贝、于是该槽保持其新 store 的值。
`LP-113 ML-H6` 在每次极性改变后比较两个方向。

替换因子在编辑节点或移除边之前验证 freeze 语法。
