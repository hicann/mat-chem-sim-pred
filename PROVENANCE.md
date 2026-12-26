<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# 来源与改造记录

## 公共基础范围

本文件当前只记录 MatterGen 公共构建、Host、workspace 和 ACLNN smoke 支持的来源。两个算子模块的原始算法文件哈希和正式化改造关系分别随对应模块 PR 补充，本公共 PR 不提前声明其公开接口或性能。

MatterGen 语义参考为 `https://github.com/microsoft/mattergen` v1.0.3，本地参考提交 `9242366`。公共基础不包含完整上游模型源码、权重或预编译库。

## 构建与测试模板复用

以下模板来自本地 `mace_off_901c_v2` 的 CANN OSL v2 参考实现，已泛化命名空间和算子前缀：

| 原路径 | 原 SHA-256 | 当前路径 |
| --- | --- | --- |
| `cmake/MaceTorchExtension.cmake` | `ecf02c997a1a0a1bd42e4d6364688fb711c407ea79d31004395a35c995e3f16e` | `cmake/MattergenTorchExtension.cmake` |
| `md/common/acl_smoke_utils.h` | `1dbad61997920cb79ee3c5bd10f44d41149fe6cb60a15faf06a6bee26ca5310e` | `md/common/mattergen_acl_smoke_utils.h` |
| `md/common/op_host_utils.h` | `daec3609d19626f0a010225cf61212c039b4b74d5578c7e78d4c3fd6d011d2ab` | `md/common/mattergen_op_host_utils.h` |

多阶段 ACLNN、workspace 和自包含 Host 构建还参考了 `md/mace_sma_bwd/`；动态容量与计数参考了 `md/mace_pbc_radius_neighbor_list/`。这些是结构和构建模式复用，不表示 MatterGen 与 MACE 的数学实现或公开语义相同。

## 公共打包改造

公共 `scripts/package_opp.sh` 为 aclnn 模板补充 kernel 构建顺序和临时 CANN CPack 骨架，只复用打包脚本与安装配置；实际 Host、kernel、公开 API 和 manifest framework 仍由后续算子模块提供。`Ascend910_9392` 作为实际验证目标登记到 `MATCHEM_SOCS`，不代表其他 SOC 已验证。

当前文件的最终 SHA-256 应在对应模块 PR 提交前生成；不得用原模板哈希代替新文件哈希或上游 SCA 结果。
