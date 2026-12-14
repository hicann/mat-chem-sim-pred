# `deepmd_radial_env_descriptor_fused` 已知限制

## 功能范围

- **不是 DeepMD SeA 描述子**：当前只做 `out = rel_coord + env_scale * exp(rel_coord * radial_weight / nbr_count)` 的逐元素计算，没有光滑余弦截断、径向基、角向项或邻居归约。
- **只支持前向**：没有反向传播实现。
- **固定公式**：指数缩放只由 `nbr_count` 控制，不支持其他截断或归一化策略。

## 边界行为

- `nbr_count <= 0` 时，Kernel 回退到 64（`attrParam > 0 ? attrParam : 64`），参考实现回退到 1（`max(nbr_count, 1)`），两者不一致。接入时应保证 `nbr_count > 0`。
- 参考实现要求 `ndim >= 2`；Host/Kernel 侧主要按展平后的一维长度处理，上游应保证三个输入的 shape 完全一致（且参考实现要求至少 2 维）。

## 平台与构建

- 仅配置 `ascend910b`，仅验证 FLOAT32 / ND。
- 算子登记在 `MATCHEM_SKIP_OPERATORS`，不参与常规构建与 CI；门禁脚本需要手动在 CANN/NPU 环境执行。
- 性能记录包含 CANN 9.0.0 与 benchmark 源码中的计时方式，但缺少驱动版本、Host Python/PyTorch 运行时版本；PyTorch Eager/TorchAir 基线是 benchmark 中的硬编码常量而非同场实测，精度只检查固定常量输入的前 4096 个元素。当前数字仅作历史参考。

## 文档

- 历史版本曾把该算子描述为完整的 DeepMD SeA 描述子，并给出与 `test_report.md` 冲突的加速比；相关内容已清理，后续以本目录当前文档为准。
