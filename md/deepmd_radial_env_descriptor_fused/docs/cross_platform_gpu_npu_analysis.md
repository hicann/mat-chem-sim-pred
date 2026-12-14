# `deepmd_radial_env_descriptor_fused` 跨平台说明

## 1. 平台覆盖

- **NPU**：Ascend C Kernel，配置目标为 `ascend910b`；Host 侧通过 aclnn 接口调用。
- **GPU / CPU**：本仓库没有提供 CUDA 或 CPU Kernel。性能表中的 “PyTorch Eager / TorchAir” 是 benchmark 源码中按同一逐元素公式给出的硬编码对照常量（不是运行时实测），也不是本项目维护的 GPU 实现；完整数据见 `docs/evidence/deepmd_radial_env_descriptor_fused_results.json` 与 `docs/test_report.md`。

## 2. 语义边界

该算子当前只实现：

```text
out = rel_coord + env_scale * exp(rel_coord * radial_weight / nbr_count)
```

它没有实现 DeepMD SeA 描述子的光滑余弦截断、径向基、角向项与邻居归约。因此：

- 在 NPU 上得到的 `out` 与 PyTorch 同公式结果可对齐；
- 但不能把该结果与 DeepMD-kit 的 SeA 描述子输出做等价性比较；
- 跨平台替换时，应把“逐元素指数混合”作为独立算子看待，而不是 DeepMD 描述子。

## 3. 数据与限制

- 性能记录为 Ascend 910B3 + CANN 9.0.0（见 evidence JSON）；缺少驱动版本与 Host Python/PyTorch 运行时版本，且 PyTorch 基线为硬编码常量，不能做跨平台横向比较。
- 算子仅支持 FLOAT32 / ND / `ascend910b`；其他 dtype、格式或 SOC 未验证。
- `nbr_count <= 0` 时 Kernel 与参考实现的回退值不同，跨平台复现时必须保证 `nbr_count > 0`。
