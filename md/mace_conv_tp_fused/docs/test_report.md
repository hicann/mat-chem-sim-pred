<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# Test Report

以下为历史验证结果。表中命令在[算子目录](../README.md)执行，不代表当前版本已复测。

验证日期：2026-12-15。设备：Ascend 910B（`Ascend910_9362`）。构建目标：`Ascend910B1`。
CANN：9.0.0。torch / torch_npu：2.9.0。e3nn：0.4.4（仅 NPU 脚本使用）。

| 门禁 | 命令 | 结果 |
|---|---|---|
| 独立 CMake / Ascend C 构建 | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend910B1 && cmake --build build -j 8` | PASS |
| ACL smoke（ctest） | `ctest --test-dir build --output-on-failure` | PASS，1/1；`d_in=1,d_out=1` 与 `d_in=3,d_out=3` 两组 mismatch=0，max_abs_err ≤ 7.4e-7；非法参数（workspace 过小、空指针）返回 `ACL_ERROR_INVALID_PARAM` |
| x86 Python 测试 | `python -m pytest tests -q` | PASS，21/21（reference 8 项、dispatch 5 项、规格拒绝 8 项） |
| NPU 对拍 reference | `python tests/smoke_torch_binding_npu.py build 0` | PASS，52/52（4 组规格 × 13 种边数，含 1、2、3、5、7、9、63、65、127）；最大相对误差 1.39e-7，nan=0；非连续输入被拒绝 |
| 与 e3nn 对拍（算子级） | `python tests/benchmark_mace_conv_tp_fused.py build 0` | PASS，4/4；out / grad_x / grad_y / grad_w 最大绝对误差 ≤ 2.3e-5 |
| e3nn 与融合算子交替、不同步 | 同一进程内 `eager, fused, eager, fused, eager, fused`，E=109,980 | PASS，两组规格各 6 步 |

产物：`tests/runtime_smoke.json`、`tests/benchmark_mace_conv_tp_fused.json`。

## 过程中发现并修复的问题

- **tiling 拷贝顺序**：Host 侧最初用阻塞式 `aclrtMemcpy` 写工作区。e3nn 的核还在队列里时紧接着调用
  融合算子，会出现 `CCU instruction address check error`；改为 `aclrtMemcpyAsync` 排入调用方 stream
  后，上表的交替测试通过。
- **reference 的 `grad_yt`**：最初把 einsum 下标写成 `"euj,eum->emj"`，输出轴对应反了，
  `d_out > 1` 的块与有限差分不符；改为 `"eum,euj->emj"` 后通过。
- **CodeCheck 清单**：上游 CodeCheck 第一次给出 55 条未解决项（编码规范、重复代码、函数过大、命名等）。
  据此做了结构调整：kernel 的公共部分抽成基类、两个 `Compute` 拆小、Host 入口去重、torch binding 的
  算子参数从 11–12 个减到 6 个、`Plan.C` 改名 `contraction`、脚本改用 `logging`。重构后在本机做了
  重复块与函数长度的粗查，但 CodeCheck 本身只能在 CI 上复验。

## 未运行项

- x86 CI 镜像、Ascend 910C / 950、OPP 打包与 GE 图模式没有运行。
- `float16` / `bfloat16` 不在支持范围内，没有测试。
- codespell 没有在本机运行；clang-format（pre-commit 的内联样式）和 `ruff format` 已在本机通过校验。
