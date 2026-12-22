# PROVENANCE — gen-A 原始来源与当前改造

## 可核验的原始来源

`mace_sc_gen_a_impl.inc` 的数学实现源自贡献前源仓 `https://gitcode.com/guanwenting/mace-off.git` 的初始提交。以下路径是该源仓的历史路径，不是目标仓目录：

```text
406eaa7f50420168794dbb52fa025594a0669afe
operators/mace_symmetric_contraction/op_kernel/mace_sc_gen_a_kernel.asc
```

该版本 SHA-256 为：

```text
23ea74822f0bfbdbec724fdda16608446ac7c833224bfb7cfa34fc2237ea05a5
```

已用 `git show 406eaa7:... | sha256sum` 复核一致。

## 不再成立的旧声明

旧文档曾同时声称 gen-A 和 `mace_symmetric_contraction_tiling.h` 都是“字节级拷贝且锚定一致”。tiling 文件的历史哈希记录 `3630261f…97816` 无法与当前 Git 对象对应，因此该声明已撤销，不再把未核验的历史快照当作精确来源证明。

## 当前改造

- gen-A 从 `.asc` 单 kernel 文件改为可复用 `.inc` 实现，保留原数学流程。
- 命名空间改为 `mace_symmetric_contraction`，正式 OPC 与 Torch direct launch 分离。
- `MaceScTilingData` 改名为 `MaceScKernelTiling`，避免与 msopgen 自动生成的类型重名；字段布局保持 `blockNum/node0/validNodes/mc/pad0/pad1`。
- include 路径改到 `md/common/`，并统一 CANN OSL v2 头。
- 新增公开 `MaceScSparseCg` OpDef 与多阶段 ACLNN wrapper；内部复用 `MaceScGenA`、`MaceScSparseMm`、`MaceScTail2` executor，`A_t/out2` 仅位于公开 workspace。

当前文件 SHA-256：

```text
9f6e906f36333313c2f609db03900b25b3437a3f6c749bd13f3b42e851e782e0  mace_sc_gen_a_impl.inc
7af7557ebf55794af6d3611d73f670e8d9736d24e8a43763982642ec04190189  mace_symmetric_contraction_tiling.h
```

这些值对应当前整理后的文件，旧拷贝时哈希仅用于原始来源对照，不能冒充当前内容。

## 验证

本机 CANN 8.5.2、`ascend910_93` 配置下，内部 gen-A 及公开三阶段 `MaceScSparseCg` 均已完成真实 device 编译和 ACLNN 数值 smoke。公开 513 节点用例覆盖完整/尾 chunk 与 pad8 表，完整 custom OPP `.run` 已生成并在隔离安装后通过。新版 `Ascend910C` 尚需配套工具链复验。
