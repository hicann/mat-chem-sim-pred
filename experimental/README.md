# experimental — 未成熟能力与 Python 参考实现

本目录收纳**还不是正式 Ascend C 算子**的内容：模型原型、Python 参考实现与规划中的验证代码。
默认不参与 Ascend C 算子计数、不进入发布包，其中可测试的 Python 项目在 `cmake/variables.cmake` 的 `MATCHEM_PYTHON_OPERATORS` 单独登记。

## 准入

- 有明确工业问题、输入输出和验证方式，但还没有稳定的 aclnn / Host API；
- 或者是从论文 / 上游模型迁移过来的参考实现，尚未做 Ascend C NPU 适配；
- 目录内应提供 `README.md` 写清目的、当前状态与验证命令。

## 准出（毕业为正式算子）

同时满足以下条件后可迁出到对应一级算子族：

1. 独立目录、独立 Host API、独立 kernel 入口；
2. 有独立正确性基准（reference、共享模块、golden 或测试内预期值）与事先声明的精度阈值；
3. 有 `tests/`，并在 CI 中可发现、可运行且包含真实断言；
4. `README.md` 与交付说明齐备（按 [CONTRIBUTING.md](../CONTRIBUTING.md) 执行）；
5. 纳入构建的 Ascend C 算子提供 `msopgen/*.json`，并在 `cmake/variables.cmake` 登记的算子族落位。

## 当前内容

以下命令在仓库根目录执行，运行的是 Python 测试，不构建 Ascend C 算子。DAO 目前不在 NPU CI 清单中。

| 内容 | 说明 | 运行方式 |
|---|---|---|
| `dao/` | 材料性质预测的 PyPTO 算子及 NumPy 参考实现（完整验证需匹配 PyPTO、CANN 与 NPU 环境） | `bash build.sh --python experimental/dao` |
| `small_data/` | GP 回归 + 贝叶斯优化参考实现 | `bash build.sh --python experimental/small_data` |
| `matrca/` | 材料性能根因分析（SHAP 归因 + PC 因果发现 + 约束反事实）PyTorch 参考实现 | `bash build.sh --python experimental/matrca` |
| `MaterialPropertyPrediction.md` | 材料性质预测与结构生成的方向综述 | 阅读 |
