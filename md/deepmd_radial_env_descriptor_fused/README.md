# `deepmd_radial_env_descriptor_fused` (`aclnnDeepmdRadialEnvDescriptorFused`)

## 1. 当前状态

本算子登记在 `md/` 分子与材料模拟算子族下，**暂缓常规构建**（见 [docs/zh/op_list.md](../../docs/zh/op_list.md) 与 `cmake/variables.cmake` 的 `MATCHEM_SKIP_OPERATORS`）。算子原型、Kernel、Host 校验、参考实现和测试脚本已入库，但尚未恢复纳入 CI，也没有经过完整的实机验收。

## 2. 功能与数学定义

本算子做的是**逐元素指数混合**，不是完整的 DeepMD SeA 径向-角向环境描述子：

```text
out = rel_coord + env_scale * exp(rel_coord * radial_weight / nbr_count)
```

三个输入张量 `rel_coord`、`radial_weight`、`env_scale` 必须同 shape，Kernel 对每个元素独立计算，不做邻域聚合、径向基展开、球谐函数或光滑余弦截断。

> 早期文档曾把本算子描述为 “DeepMD-kit SeA Smooth Cosine Cutoff & Radial-Angular Environment Descriptor”。该描述与 `op_kernel/deepmd_radial_env_descriptor_fused_kernel.cpp` 和 `reference/reference.py` 的实际实现不符，已在本目录文档中更正。若要作为 DeepMD SeA 描述子使用，需要后续补齐截断、径向/角向基与邻域归约逻辑。

## 3. 输入输出

| 名称 | 输入/输出 | 类型 | 格式 | 说明 |
|---|---|---|---|---|
| `rel_coord` | 输入 | FLOAT32 | ND | 必选，至少 2 维；与另外两个输入同 shape |
| `radial_weight` | 输入 | FLOAT32 | ND | 必选，与 `rel_coord` 同 shape |
| `env_scale` | 输入 | FLOAT32 | ND | 必选，与 `rel_coord` 同 shape |
| `out` | 输出 | FLOAT32 | ND | 与 `rel_coord` 同 shape |
| `nbr_count` | 属性 | INT | - | 可选，默认 64；作为指数缩放因子，建议取正整数 |

约束：

- 三个输入必须同为 FLOAT32、ND 格式且 shape 完全一致；参考实现还要求 `ndim >= 2`。
- `nbr_count` 建议大于 0。当前 Kernel 在 `nbr_count <= 0` 时回退到 64，而参考实现回退到 1，边界行为尚不一致（见 [known_limitations.md](docs/known_limitations.md)）。

## 4. 构建与测试

本算子暂不参与 `bash build.sh` 的常规构建，推荐使用打包门禁脚本验证：

```bash
# Python 参考单测（无需 NPU）
python3 -m unittest discover -s md/deepmd_radial_env_descriptor_fused/tests -p "test_*.py" -v

# 打包 + 实机门禁（需要 CANN/NPU 环境）
bash md/deepmd_radial_env_descriptor_fused/tests/run_packaged_gate.sh \
    /tmp/work_deepmd_radial_env_descriptor_fused 0
```

门禁脚本使用 `msopgen` 生成 aclnn 工程，编译 Host/Kernel，并运行参考单测与实机用例；脚本会输出 `=== ALL GATE CHECKS PASSED SUCCESSFULLY ===` 表示通过。

## 5. 性能与精度

性能与精度的单一事实来源是 [docs/evidence/deepmd_radial_env_descriptor_fused_results.json](docs/evidence/deepmd_radial_env_descriptor_fused_results.json)，整理说明见 [docs/test_report.md](docs/test_report.md)。本 README 不复制表格，只给出结论与限制：

- 环境：Huawei Ascend 910B3（`ascend910b`，40 AI Cores），CANN 9.0.0。
- evidence JSON 记录四组 shape 的 Custom ACLNN 耗时为 0.0242–0.0627 ms，相对 `min(Eager, TorchAir)` 的加速为 4.42x–48.79x，`max_abs_err` 为 0.0。
- 注意：benchmark 源码中的 PyTorch Eager / TorchAir 基线是硬编码常量，不是运行时同场实测；精度只在固定常量输入的前 4096 个元素上检查。驱动版本、Host Python/PyTorch 运行时版本未记录，因此这些数字只作为历史参考，**不作为正式性能结论**；恢复构建前需要按仓库性能材料规范复测。

## 6. 已知限制

完整列表见 [docs/known_limitations.md](docs/known_limitations.md)，核心限制包括：

- 当前实现不是 DeepMD SeA 描述子，只支持逐元素指数混合。
- `nbr_count <= 0` 时 Kernel 与参考实现回退值不一致。
- 暂缓常规构建，未纳入 CI；实机门禁依赖外部 CANN/NPU 环境。
- 仅配置 `ascend910b` 与 FP32 ND 布局。

## 7. 文档索引

| 文档 | 内容 |
|---|---|
| [docs/design.md](docs/design.md) | 实际计算流程、Kernel 分核与 tiling 设计 |
| [docs/test_report.md](docs/test_report.md) | 性能/精度数据与门禁命令（单一事实来源） |
| [docs/performance_report.md](docs/performance_report.md) | 性能数据的口径与环境限制说明 |
| [docs/cross_platform_gpu_npu_analysis.md](docs/cross_platform_gpu_npu_analysis.md) | GPU 基线与 NPU 实现边界 |
| [docs/model_integration.md](docs/model_integration.md) | 模型接入注意事项 |
| [docs/known_limitations.md](docs/known_limitations.md) | 已知限制 |
| [docs/upstream_dedup.md](docs/upstream_dedup.md) | 上游算子去重结论 |
