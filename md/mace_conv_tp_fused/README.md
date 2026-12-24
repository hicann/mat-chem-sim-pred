<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# MaceConvTpFused

`MaceConvTpFused` 是 MACE / NequIP 等等变机器学习势推理里计算量最大的算子之一：e3nn
`TensorProduct`（连接方式 `uvu`、外部权重）的前向和反向融合 kernel。它把"按路径取输入块 →
与边属性的 Clebsch-Gordan 收缩结果相乘 → 乘外部权重 → 写回输出块"整段放进一个 Ascend C
kernel，替换 e3nn 在 NPU 上逐算子 eager 执行时产生的上百个小算子。

MACE-OFF24_medium 的两个 `conv_tp` 都在支持范围内：`interaction 0`（4 条路径，输出 2048 维）
和 `interaction 1`（10 条路径，输出 5120 维）。

## 契约

```text
x         float32 [E, dimIn1]           节点特征（按 irrep 交错存放）
yt        float32 [E, ytLen]            边属性与 Clebsch-Gordan 系数矩阵的收缩
w         float32 [E, nPaths, 128]      每条边、每条路径的外部权重
plan      int32   [128]                 算子计划表（非负值，按 uint32 读取）
idx       int32   [nIdx]                Gather 用的字节偏移表
out       float32 [E, dimOut]
grad_x    float32 [E, dimIn1]           反向输出
grad_w    float32 [E, nPaths, 128]
grad_yt   float32 [E, ytLen]
```

数学定义、计划表格式和实现策略见 [docs/algorithm.md](docs/algorithm.md)，Host API 见
[docs/api_reference.md](docs/api_reference.md)。

### 支持范围

| 项 | 范围 |
|---|---|
| dtype | float32 |
| multiplicity | 128（输入块、输出块都是） |
| 输入 irrep 维数 `d_in` | 1、3 |
| 输出 irrep 维数 `d_out` | 1、3、5、7 |
| 输入块 / 输出块（路径）数 | ≤ 2 / ≤ 16，每个输出块恰好一条路径 |
| 边属性 | 每个 irrep 一份（mul = 1），维数 1、3、5、7 |

超出范围时 `reference.build_plan` 抛出 `ValueError`，`integration.fused_conv_tp` 返回 `None`，
调用方保留 e3nn 实现。

## 构建与测试

本算子纳入[常规构建](../README.md)。以下命令在 `md/mace_conv_tp_fused/` 中执行。精度和性能数字来自随附 JSON 的历史测量，不代表当前环境已复测。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend910B1
cmake --build build -j 2
ctest --test-dir build --output-on-failure  # ACL smoke，需 NPU 设备 0

python -m pytest tests -q                                         # x86：reference 与 dispatch
python tests/smoke_torch_binding_npu.py build 0                   # NPU：融合算子对拍 reference
python tests/benchmark_mace_conv_tp_fused.py build 0              # NPU：与 e3nn 的性能对比
```

后两个脚本依赖 `torch`、`torch_npu` 和 `e3nn`，文件名不以 `test_` 开头，x86 的 reference 作业不会导入它们。

## 精度

与 NumPy reference（fp64）对比的相对误差预算沿用仓库阈值：能量类输出（`out`）1e-4，
力类梯度（`grad_x`、`grad_w`、`grad_yt`）1e-3。实测最大相对误差 1.4e-7（`tests/runtime_smoke.json`），
与 e3nn eager 的最大绝对误差 2.3e-5（`tests/benchmark_mace_conv_tp_fused.json`）。

## 性能

新增功能首次适配。在 Ascend 910B、CANN 9.0.0、torch / torch_npu 2.9.0、float32 上，
输入已在设备上的前向 + 反向整段墙钟（10 次取中位数，不含 H2D/D2H）：

| 规格 | 边数 E | e3nn eager | 融合算子 | 加速比 |
|---|---:|---:|---:|---:|
| interaction 0 | 54,986 | 13.736 ms | 3.887 ms | 3.53x |
| interaction 0 | 109,980 | 27.712 ms | 7.381 ms | 3.75x |
| interaction 1 | 54,986 | 78.454 ms | 12.880 ms | 6.09x |
| interaction 1 | 109,980 | 154.610 ms | 25.387 ms | 6.09x |

口径、命令和未测项见 [docs/benchmark.md](docs/benchmark.md)。

## 目录

```text
mace_conv_tp_fused/
├── CMakeLists.txt
├── mace_conv_tp_fused_tiling.h     # host 与 kernel 共用的常量、计划表格式、tiling 结构
├── op_host/                        # aclnn Host API、参数校验、tiling、算子定义
├── op_kernel/                      # 前向 / 反向 Ascend C kernel
├── reference/reference.py          # NumPy 正确性基准与计划表构造
├── integration/                    # dispatch 守卫、ctypes torch binding、e3nn 适配
├── msopgen/                        # 同一 JSON 中的前向、反向原型
├── opp/                            # 独立 ACLNN 打包入口和安装后数值测试
└── tests/                          # x86 Python 测试、ACL smoke（tests/acl_smoke）、NPU smoke、benchmark
```

## 独立 ACLNN 包

在仓库根目录执行 `bash scripts/package_opp.sh --soc=Ascend910B --framework=aclnn md/mace_conv_tp_fused`。
安装后按 `opp/test_aclnn_mace_conv_tp_fused.cpp` 调用前向和反向，测试会检查输出及 `grad_x`、`grad_w`、`grad_yt`。
打包接口使用 `aclTensor` 和执行器，符号名与直接调用的 Host API 相同但 ABI 不同；不要在同一程序混用两个库或头文件。

## 已知限制

- 只在 Ascend 910B（`Ascend910B1`）、CANN 9.0.0、torch_npu 2.9.0 上验证；未在 910C / 950 上构建。
- ctypes 绑定仍走直接调用路径；独立 ACLNN 包的数值测试不覆盖 GE 图模式。
- 边属性与 Clebsch-Gordan 系数矩阵的收缩留在调用方（一次小 matmul），不在 kernel 内。
- 端到端 MACE 模型的收益没有在本目录内测量，这里只报告算子级数据。

## 第三方内容

Clebsch-Gordan 系数采用 e3nn（MIT，<https://github.com/e3nn/e3nn>）的实球谐约定，
`integration/e3nn_adapter.py` 在运行时从其公开接口 `e3nn.o3.wigner_3j` 读取，没有复制其代码。
`reference/reference.py` 不依赖 e3nn。
