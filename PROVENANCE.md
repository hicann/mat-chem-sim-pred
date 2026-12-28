<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# 来源与改造记录

## 原始自定义算子

本目录的算法和 Ascend C 实现来源于同一本地 MatterGen NPU 工程的 `operators/`。这些文件是迁移工程中的自定义实现，不是从目标仓或其他公开算子仓复制的二进制。原始工程记录的 MatterGen 语义参考为 `https://github.com/microsoft/mattergen` v1.0.3，本地参考提交 `9242366`；完整上游源码未复制到本贡献目录。

下表 SHA-256 对应**改造前原文件**，用于追溯拆分和正式化来源，不代表当前文件哈希：

| 原路径（相对原 MatterGen 工程） | SHA-256 | 当前用途 |
| --- | --- | --- |
| `operators/graph_build_fused/op_kernel/graph_build_fused_kernel.asc` | `1a13e8658640d6b334172fcb99015e40298b2278894f8842f35e0af59e0d3229` | 拆分为 reorder/sorted-csr-triplet-enumerate 内部 device 阶段；get-triplets 仅作历史来源 |
| `operators/graph_build_fused/op_kernel/graph_build_fused_tiling.h` | `273e8e5f74a23a636e29d7870b9207e5e9b9aa4d1d96b69239de624eae2c121b` | 常量、shape 和 tiling 契约 |
| `operators/graph_build_fused/op_extension/graph_build_fused_torch.cpp` | `444e19c67e483e92df68a6b8c046ffb72ed382196099951e286fdb68b326673c` | 本次保留的 reorder、sorted-csr 两个 Torch 接口及 direct integration |
| `operators/graph_build_fused/op_extension/register.cpp` | `06e79de7c53bbdc82c198fee8443098c96bc1ca18197c171a6735eb44bf67ecd` | 原公开 Torch schema；排除 edge-embedding 实验接口 |
| `operators/graph_build_fused/scripts/golden.py` | `1a4766e349fc5e099f4c0fad9d152296fff00b1e51efde6aa51a884ac7b655c9` | 独立图构造 reference 语义 |
| `operators/ragged_dense_scatter/op_kernel/ragged_dense_scatter_kernel.asc` | `85f6322cac2dd5801a1da5b1ec28e5fa348e0cbea14eb5dde1df774c30fd46b8` | zero/copy/gather-copy 内部 device 阶段 |
| `operators/ragged_dense_scatter/op_kernel/ragged_dense_scatter_tiling.h` | `ebbb11e5aca34248e33a29683f4c9c3c99b3be70c72afa05ff69de8f6e5b2b11` | UB、grid 和 tiling 常量 |
| `operators/ragged_dense_scatter/op_extension/ragged_dense_scatter_torch.cpp` | `86948132a765a2f1ea4ae52dffeb3539acfdc49a846415e09c97a42bb92afe22` | 两个原 Torch 接口及 direct integration |
| `operators/ragged_dense_scatter/op_extension/register.cpp` | `7411abf5fcc9be4bddc0982484ea9f391a4f1ae784a938ffef1327b79bfcb162` | 两个原公开 Torch schema |
| `operators/ragged_dense_scatter/scripts/golden.py` | `b8b66373b538d7ace8b264e2d093c83036f4262fdd2751b7d7baf6a3c05238da` | 独立 ragged/gather reference 语义 |

## 正式化改造

在原 direct-invoke 实现之上进行了以下结构性调整：

1. 按当前 safe4 的 4 个公开 Torch 接口保留 4 个独立目录，而不是按内部 `.asc` 文件数量公开算子。历史迁移曾包含 `mattergen_get_triplets`；其自建 CSR 顺序不保证与原生下游浮点归约位级一致，已于 2026-12-28 移出当前交付范围。
2. 增加 OpDef、InferShape、Tiling、msopgen、公开 ACLNN、安装导出控制和独立 smoke。
3. prep/write、zero/copy 保留为内部阶段；中间 tensor 和阶段 scratch 进入公开 workspace。
4. 动态数据相关输出在 ACLNN 层采用容量和实际计数；原 Torch exact-shape 调用不由调用方手工拼阶段。
5. 大型 `.pt`、预编译 `.so`、模型、CIF/EXTXYZ、日志、build、`.venv` 和 outputs 均未进入本目录。
6. `edge_embedding_fused` 因原工程已默认禁用且整网负收益而未迁移。
7. 根据目标仓最新贡献指南补充非空张量地址校验、device 分配与 tiling 容量防护、reorder 全输出位级 smoke、四条合成输入性能入口，以及最新主分支清单和独立正确性基准说明。
8. 根据 `operator_standard.md` 将实际 `Ascend910_9392` 登记到 `MATCHEM_SOCS`，最终包统一使用 `aclnn` framework。四个 Host/kernel CMake 同时兼容 tf 与 aclnn，后者显式链接二进制注册资源并安装全部 device kernel；公共 `scripts/package_opp.sh` 负责 aclnn 的 kernel 构建顺序和临时 CANN CPack 骨架。另同步 msopgen 覆盖统计、打包安装记录和 SOC 验证边界。

当前文件的最终 SHA-256 应在对应 PR 提交前重新生成；不要用本表的原哈希代替新文件哈希或上游 SCA 结果。

## 构建与测试模板复用

以下模板来自本地 `mace_off_901c_v2` 的 CANN OSL v2 参考实现，已泛化命名空间和算子前缀：

| 原路径 | 原 SHA-256 | 当前路径 |
| --- | --- | --- |
| `cmake/MaceTorchExtension.cmake` | `ecf02c997a1a0a1bd42e4d6364688fb711c407ea79d31004395a35c995e3f16e` | `cmake/MattergenTorchExtension.cmake` |
| `md/common/acl_smoke_utils.h` | `1dbad61997920cb79ee3c5bd10f44d41149fe6cb60a15faf06a6bee26ca5310e` | `md/common/mattergen_acl_smoke_utils.h` |
| `md/common/op_host_utils.h` | `daec3609d19626f0a010225cf61212c039b4b74d5578c7e78d4c3fd6d011d2ab` | `md/common/mattergen_op_host_utils.h` |

多阶段 ACLNN、workspace 和自包含 Host 构建还参考了 `md/mace_sma_bwd/`；动态容量与计数参考了 `md/mace_pbc_radius_neighbor_list/`。这些是结构和构建模式复用，不表示 MatterGen 与 MACE 的数学实现或公开语义相同。
