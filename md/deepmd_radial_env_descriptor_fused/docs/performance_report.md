# `deepmd_radial_env_descriptor_fused` 性能报告口径

性能数据统一记录在 [test_report.md](test_report.md) 与 `docs/evidence/deepmd_radial_env_descriptor_fused_results.json`，本页只说明口径与限制，不复制表格。

## 数据来源与环境

- 证据文件：`docs/evidence/deepmd_radial_env_descriptor_fused_results.json`。
- 对比基线：PyTorch Eager 与 TorchAir，取两者较小值作为 `min` 基线。
- NPU 实现：`aclnnDeepmdRadialEnvDescriptorFused`。
- 记录硬件：Huawei Ascend 910B3（`ai_core-ascend910b`，40 AI Cores）。
- 记录 CANN 版本：9.0.0（evidence JSON 的 `cann_version`）。

## 计时口径（来自 benchmark 源码）

- 每组 case 先做 5 次 warmup，再计时 20 次；排序后去掉最低 2 个和最高 2 个样本，对中间 16 个样本取均值。
- 计时包含 `GetWorkspaceSize`、workspace 的 `aclrtMalloc`/`aclrtFree`、算子 launch 与 `aclrtSynchronizeStream`。
- 输入/输出的 Host↔Device 拷贝在计时循环之前完成，不计入。
- **PyTorch Eager / TorchAir 基线是 benchmark 源码中的硬编码常量**（与 evidence JSON 一致），benchmark 运行时不执行 PyTorch，因此不是同场实测对比。

## 当前缺口

历史记录仍缺少以下信息，暂不满足仓库对正式性能数据的要求：

1. 驱动版本与 Host Python/PyTorch 运行时版本；
2. PyTorch Eager / TorchAir 基线的原始测量脚本、输入 dtype/布局与测量环境；
3. 精度验证只覆盖固定常量输入的前 4096 个元素，缺少随机输入与多 dtype 覆盖；
4. 缺少独立复测记录。

## 复测要求

恢复纳入构建前，应按 [AGENTS.md](../../../AGENTS.md) 第 5 节补齐：

- 同条件前后对比（未融合基线 vs 融合算子，同一进程内实测）；
- 明确的计时口径与重复次数；
- 硬件、CANN、SOC_VERSION、输入规模、dtype；
- 精度指标：`max_abs_err`、`max_rel_err`、`mismatch_count`、`nan_count`。

在补齐前，evidence JSON / test_report 中的加速比仅作为历史记录，不得用于版本间横向比较或对外性能承诺。
