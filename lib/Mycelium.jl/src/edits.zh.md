#implementation

> 结构编辑：把已构建的图打开为构建器（`GraphBuilder(g)`），按名称修改（`variable!`、`factor!`、`connect!`、`remove_factor!`、`remove_variable!`、`disconnect!`、`replace_factor!`）后重新构建；`transfer` 迁移两个图共享边的消息。以图的精确自由能为评分标准，通过这种方式对开关接线进行贪心搜索，可以找到生成结构（`examples/structure_edits.md`）。

> 来源：本仓库原创。代码：`edits.jl`；测试：`../test/edits.jl`、Lenticulum `test/structure_edits.jl`；示例：Lenticulum `examples/structure_edits.jl`
>
> 理论（CT-ML wiki）：[Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

实现：[[L-SPEC-010 Structure Edits]]、[[Extending Mycelium]] §6。

## 怎么做

`FactorGraph` 保持不可变，编辑会创建一个新图。`GraphBuilder(g)` 把图的节点和边复制到构建器。构建器的 `variable!`、`factor!` 和 `connect!` 与之前一样用于添加；删除操作会移除节点或边，并对剩余对象重新编号（`_keep!`）；`replace_factor!` 替换节点的因子对象，并删除新因子不具有的通道上的边。节点和边始终按名称识别，因此标识符可以改变。系统会拒绝盘子，因为其副本记录中保存有标识符。

`transfer(s, g_old, g_new)` 为新图创建存储区，并复制两个图中因子名称、通道和变量名称都相同的边上的所有消息（两个方向），以及两个图共有变量的固定取值。它不判断哪些消息仍然正确：编辑附近的消息只作为热启动，随后会由调度替换。

这是先重建再迁移消息的设计。动态图分析中的另一种方案（仅通过追加来增长，并用删除掩码标记删除）则可保持标识符稳定并避免复制；这里的每次编辑都需要遍历一次图，但与拟合相比，这点开销在搜索示例中可以忽略。

## 测试

- Lenticulum `test/structure_edits.jl`：通过编辑向加性接线添加一个开关（将和节点替换为多一个通道的节点，并添加一个开关及其变量），得到的图与直接构建的图相同，后者比原图多一个开关。按名称比较，节点和边相同，精确自由能（所有因子位于一个聚类中）一致到 $10^{-14}$；删除一个开关时也如此。还测试了 `disconnect!` 和各种拒绝情形。添加开关后，迁移的存储区保留所有旧消息，从该存储区出发的环状顺序调度会到达与冷启动相同的不动点（边际均值一致到 $10^{-8}$）。在这个小图上，两种启动都需要 4 轮；固定取值按变量名保留。
- Mycelium `test/edits.jl`：测试带重新编号的删除、幸存消息的 `transfer`、替换因子后保留其边、断开与重连，以及各种拒绝情形。

## 它做不到什么

- 盘子，以及盘子副本的编辑。
- 选择要丢弃哪些消息：`transfer` 保留每条共享边的消息。在树上，[[incremental]] 会做这种选择。
- 移动和评分：搜索、移动和 BIC 都在示例中，不在 Mycelium 中。

## 评审（Gemini 经 `agy`、2026-11-03）

该问题属实，现已修复：`transfer` 过去只按名称匹配边，因此，如果一个变量被删除后以相同名称但不同维数重新添加，会收到旧消息和旧的固定取值；现在变量的空间也已加入键中（已测试）。并非缺陷：`replace_factor!` 的默认值（节点的 `freeze`、`rule` 和 `params` 从不为 `nothing`），以及共享的消息对象（消息不会原地修改）。

LP-113 ML-H6。当编辑把一条边改为单向时，`transfer` 可能会把旧消息复制到禁止的方向。现在，新的极性会独立限制每次复制，因此该槽会保留全新存储区原有的值。`LP-113 ML-H6` 在每次极性更改后比较两个方向。

替换因子时，会先验证 `freeze` 语法，再编辑节点或移除边。
