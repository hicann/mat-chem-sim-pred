<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# 第三方与外部依赖说明

## MatterGen

- 项目：`microsoft/mattergen`，`https://github.com/microsoft/mattergen`。
- 原工程使用版本：v1.0.3，本地参考提交 `9242366`。
- 许可证：MIT；原工程保留其 `LICENSE` 和 `NOTICE`。
- 本贡献目录的用途：仅作为 GemNet 数学语义和原 `torch.ops.npu` 集成场景的参考。完整 MatterGen 源码、模型、权重、配置、采样器和上游测试均未复制到本目录。

配置路径或语义引用本身不改变模型、权重或上游代码的授权；若后续加入任何上游源码或真实模型 fixture，必须单独补充来源、许可证和再分发审核。

## PyTorch 与 torch-npu

`op_extension/` 以源码形式引用 PyTorch/torch-npu 的头文件和公开集成接口。PyTorch、torch-npu 及其传递依赖由用户从正式渠道安装，本目录不分发其源码、wheel 或动态库。具体版本约束和已验证组合见各算子 README 与 `docs/test_report.md`。

## CANN / Ascend C

Host、kernel、ACLNN 和 OPP 构建依赖用户安装的 CANN 工具链。CANN 头文件、运行库、编译器和工具不随本目录分发。新增及实质修改的交付源码使用目标仓要求的 CANN OSL v2 头。

## 本地 MACE 参考模板

公共构建、ACL smoke 工具和多阶段 Host/kernel 组织参考了本地 `mace_off_901c_v2` 的 CANN OSL v2 实现。原文件哈希、当前路径和改造关系见 `PROVENANCE.md`。没有复制 MACE 模型、权重、MACE 上游源码或 wheel。

## 根级许可证边界

本说明不是对整个贡献目录许可证的替代选择，也不把 MIT、Apache 或第三方组件许可证自动推广到原创代码。合入时遵循目标仓根级许可证和贡献者协议；若本目录单独发布，项目所有者需另行明确原创部分的根级许可证。
