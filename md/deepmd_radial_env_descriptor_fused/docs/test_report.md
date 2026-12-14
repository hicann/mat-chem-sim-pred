# `deepmd_radial_env_descriptor_fused` 测试与性能报告

## 1. 测试对象与语义

被测算子：`aclnnDeepmdRadialEnvDescriptorFused`（Ascend C，`ascend910b`）。

实际计算式：

```text
out = rel_coord + env_scale * exp(rel_coord * radial_weight / nbr_count)
```

因此本报告验证的是逐元素指数混合，不是完整 DeepMD SeA 径向-角向环境描述子；两者不能互相替换。

## 2. 环境与性能数据

**数据来源**：`docs/evidence/deepmd_radial_env_descriptor_fused_results.json`（本模块唯一保留的性能证据文件）。

| 项目 | 记录值 |
|---|---|
| 硬件 | Huawei Ascend 910B3（`ai_core-ascend910b`，40 AI Cores） |
| CANN 版本 | 9.0.0（见 evidence JSON 的 `cann_version`） |
| 驱动版本 / Host Python / PyTorch 运行时版本 | 未记录 |

| Workload Shape | PyTorch Eager | TorchAir | min(Eager, TorchAir) | Custom ACLNN | Speedup vs min | max_abs_err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeepMD-CuBulk (1024, 64, 32)` | 0.1069 ms | 0.2799 ms | 0.1069 ms | **0.0242 ms** | **4.42x** | 0.00e+00 |
| `DeepMD-H2O-64 (2048, 96, 32)` | 0.1765 ms | 0.2964 ms | 0.1765 ms | **0.0315 ms** | **5.60x** | 0.00e+00 |
| `DeepMD-HEA-Alloy (4096, 128, 32)` | 0.7717 ms | 0.9026 ms | 0.7717 ms | **0.0429 ms** | **17.99x** | 0.00e+00 |
| `DeepMD-ProteinSolv (8192, 128, 64)` | 3.0591 ms | 3.1539 ms | 3.0591 ms | **0.0627 ms** | **48.79x** | 0.00e+00 |

> 历史文档中无证据来源的加速比与 Peak HBM 列已删除；本表按 evidence JSON 重填。

### 计时与精度口径（来自 `tests/benchmark_deepmd_radial_env_descriptor_fused_aclnn.cpp`）

- **PyTorch 基线**：`PyTorch Eager` / `TorchAir` 列是 benchmark 源码中的硬编码常量（与 evidence JSON 一致），benchmark 运行时并不执行 PyTorch；因此本表不是同一次运行内的融合算子 vs PyTorch 实测对比。
- **计时范围**：每组 case 先做 5 次 warmup，再计时 20 次；排序后去掉最低 2 个和最高 2 个样本，对中间 16 个样本取均值。
- **计入项**：`GetWorkspaceSize`、workspace 的 `aclrtMalloc`/`aclrtFree`、算子 launch 与 `aclrtSynchronizeStream`。
- **不计入项**：输入/输出的 Host↔Device 拷贝在计时循环之前完成，不计入。
- **精度覆盖**：`max_abs_err` 只检查输出前 4096 个元素，输入为固定常量（0.15 / 0.30 / 0.45），不代表任意输入下的精度。

## 3. 参考实现与单元测试

参考实现：`reference/reference.py`，与 Kernel 使用同一逐元素公式。

现有 Python 单测（`tests/test_deepmd_radial_env_descriptor_fused_reference.py`）覆盖：

| 用例 | 输入 | 断言 |
|---|---|---|
| `test_zero_input` | 全零 `(2, 16, 8)` | 输出 shape 不变且全部有限 |
| `test_basic_computation` | 常数 `(2, 16, 8)` | 输出 shape 不变且全部有限 |
| `test_invalid_shape_detection` | 一维错误 shape | 抛出 `ValueError` |

```bash
python3 -m unittest discover -s md/deepmd_radial_env_descriptor_fused/tests -p "test_*.py" -v
```

## 4. 实机门禁

```bash
bash md/deepmd_radial_env_descriptor_fused/tests/run_packaged_gate.sh \
    /tmp/work_deepmd_radial_env_descriptor_fused 0
```

脚本会生成 aclnn 工程、编译 Host/Kernel，并运行 `tests/benchmark_deepmd_radial_env_descriptor_fused_aclnn.cpp` 与示例程序；成功时输出：

```text
=== ALL GATE CHECKS PASSED SUCCESSFULLY ===
```

当前算子仍登记在 `MATCHEM_SKIP_OPERATORS`，该门禁需要手动在具备 CANN/NPU 的环境执行，未接入 CI。
