# experimental — Python 参考实现

这里维护 DAO、SmallData 和 MatRCA 的 Python 参考实现。DAO 的完整验证需要匹配的 PyPTO、CANN 和 NPU 环境。

## 当前内容

| 内容 | 说明 | 运行方式 |
|---|---|---|
| `dao/` | 材料性质预测的 PyPTO 算子及 NumPy 参考实现 | `bash build.sh --python experimental/dao` |
| `small_data/` | GP 回归 + 贝叶斯优化参考实现 | `bash build.sh --python experimental/small_data` |
| `matrca/` | 材料性能根因分析（SHAP 归因 + PC 因果发现 + 约束反事实）PyTorch 参考实现 | `bash build.sh --python experimental/matrca` |
| `MaterialPropertyPrediction.md` | 材料性质预测与结构生成的方向综述 | 阅读 |
