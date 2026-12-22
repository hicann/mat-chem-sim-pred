<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# Test Report

以下为历史验证结果。表中命令在[算子目录](../README.md)执行，不代表当前版本已复测。

验证日期：2026-12-15。设备：Ascend 910B（`Ascend910_9362`）。构建目标：`Ascend910B1`。
CANN：9.0.0。torch / torch_npu：2.9.0。MACE：mace-torch 0.3.17（仅 NPU benchmark 使用）。

| 门禁 | 命令 | 结果 |
|---|---|---|
| 独立 CMake / Ascend C 构建 | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend910B1 && cmake --build build -j 8` | PASS |
| ACL smoke（ctest） | `ctest --test-dir build --output-on-failure` | PASS，1/1；`R=8, nElem=1, dOut=1` 与 `R=5, nElem=2, dOut=3` 两组 mismatch=0，max_abs_err ≤ 4e-5；非法参数（workspace 过小、空指针）返回 `ACL_ERROR_INVALID_PARAM` |
| x86 Python 测试 | `python -m pytest tests -q` | PASS，21/21（reference 16 项、dispatch 5 项） |
| NPU 对拍 reference | `python tests/smoke_torch_binding_npu.py build 0` | PASS，32/32（2 组规格 × 16 种行数，含 1、2、7、9、15、17、63、65、127、129）；最大相对误差 1.5e-6，nan=0；非连续输入被拒绝 |
| 与 MACE torch 回退对拍（算子级） | `python tests/benchmark_mace_symcon_fused.py build 0` | PASS，4/4；out / grad_x 最大绝对误差 ≤ 9.5e-6 |

产物：`tests/runtime_smoke.json`、`tests/benchmark_mace_symcon_fused.json`。

## 过程中发现并修复的问题

- **单项式顺序**：重构时把三个次数的枚举嵌套在了一起，与系数张量的顺序（先全部一次项、再二次项、
  最后三次项）不一致。NPU 对拍从 1 行起全部失败，定位后改了内核的枚举器和 ACL smoke 的期望值。
  ACL smoke 最初的期望值用了和错误枚举器相同的顺序，所以单独跑是"通过"的。
- **reference 的 tile 轴**：前向 / 反向的 einsum 最初把系数张量的 tile 轴当成了独立求和的下标，
  多行时每个输出行混入了同一 tile 其他行的系数；改为与行一一对应。
- **带元素轴的 U 矩阵**：einsum 里用省略号表示可选的元素轴与输出下标冲突，改为按有无元素轴生成下标。
- **reference 与 MACE 的形状约定**：`d_out=1` 的 U 矩阵不带 `w` 轴，三个次数的特征数各不相同，
  `build_plan` 已按此处理并有测试覆盖。

## 历史验证范围与未运行项

- 报告当时从仓库根目录运行单算子构建（`bash build.sh md/mace_symcon_fused`）和仓库契约测试（`python -m pytest tests/ut -q`，42/42）通过；并非全仓聚合构建结果。
- x86 CI 镜像、Ascend 910C / 950、OPP 打包与 GE 图模式没有运行。
- `float16` / `bfloat16` 不在支持范围内，没有测试。
- 上游 CodeCheck 没有在本机运行；源码已按 pre-commit 的 clang-format 样式和 `ruff format` 格式化并通过校验，
  codespell 也已通过。
