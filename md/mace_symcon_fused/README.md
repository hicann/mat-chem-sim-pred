<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# MaceSymconFused

`MaceSymconFused` 是 MACE 乘积基对称收缩（correlation 3）的前向和反向融合 Ascend C kernel。
每个 `Contraction` 都是节点特征的三次多项式（968 个单项式）；内核把"读入一个元素的 16 个分量
→ 重建单项式 → 与系数相乘累加"整段放进一个 kernel，替换 MACE 在 NPU 上纯 torch 回退时逐算子
执行的上千个小算子。

MACE-OFF24_medium 的两个 `symmetric_contractions` 都在支持范围内：`products.0`（`128x0e` 和
`128x1o` 两个 Contraction）与 `products.1`（一个 `128x0e`）。

## 契约

```text
xt        float32 [16, R, 128]              分量优先的节点特征，行按元素排序
eoff      int32   [nElem + 1]               每个元素的行范围
a         float32 [nElem, dOut, 968, 8, 128] 系数张量（单项式顺序，已按 tile 的 8 行展开）
out       float32 [R, dOut, 128]            前向输出
grad_out  float32 [R, dOut, 128]            上游梯度（反向输入）
grad_xt   float32 [16, R, 128]              反向输出，与 xt 同布局
```

数学定义、系数张量的构造和实现策略见 [docs/algorithm.md](docs/algorithm.md)，Host API 见
[docs/api_reference.md](docs/api_reference.md)。

### 支持范围

| 项 | 范围 |
|---|---|
| dtype | float32 |
| 通道数 | 128 |
| 每通道输入分量数 | 16 |
| correlation | 3 |
| 输出分量数 `d_out` | 1、3 |
| 元素数 `n_elem` | 1 到 63 |

超出范围分两个时机，行为不同：

- **计划期**（correlation、元素数 `n_elem`、输出分量数 `d_out`，以及 U 矩阵和权重的形状）：
  `reference.build_plan` 抛出 `ValueError`，`integration.fused_symcon` 记录日志并返回 `None`，
  调用方保留 MACE 的 torch 回退。
- **运行期**（dtype、通道数、每通道输入分量数、连续布局、NPU 设备）：`integration.FusedSymcon.forward`
  按张量逐次检查，不满足时抛出 `TypeError`，不会静默回退；需要回退的调用方要自己捕获。

## 构建与测试

本算子纳入[常规构建](../README.md)。以下命令在 `md/mace_symcon_fused/` 中执行。精度和性能数字来自随附 JSON 的历史测量，不代表当前环境已复测。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend910B1
cmake --build build -j 2
ctest --test-dir build --output-on-failure  # ACL smoke，需 NPU 设备 0

python -m pytest tests -q                                         # x86：reference 与 dispatch
python tests/smoke_torch_binding_npu.py build 0                   # NPU：融合算子对拍 reference
python tests/benchmark_mace_symcon_fused.py build 0               # NPU：与 MACE torch 回退的性能对比
```

后两个脚本依赖 `torch`、`torch_npu` 和 `mace`，文件名不以 `test_` 开头，x86 的 reference 作业不会导入它们。

## 精度

与 NumPy reference（fp64）对比的相对误差预算沿用仓库阈值：能量类输出（`out`）1e-4，
力类梯度（`grad_xt`）1e-3。实测最大相对误差 1.5e-6（`tests/runtime_smoke.json`），
与 MACE torch 回退的最大绝对误差 9.5e-6（`tests/benchmark_mace_symcon_fused.json`）。

## 性能

新增功能首次适配。在 Ascend 910B、CANN 9.0.0、torch / torch_npu 2.9.0、float32 上，
输入已在设备上的前向 + 反向整段墙钟（10 次取中位数，不含 H2D/D2H）：

| 规格 | 行数 R | MACE torch 回退 | 融合算子 | 加速比 |
|---|---:|---:|---:|---:|
| products_0（两个 Contraction） | 1,272 | 53.469 ms | 11.896 ms | 4.49x |
| products_0（两个 Contraction） | 3,072 | 141.555 ms | 25.289 ms | 5.60x |
| products_1（一个 Contraction） | 1,272 | 14.323 ms | 3.232 ms | 4.43x |
| products_1（一个 Contraction） | 3,072 | 38.264 ms | 6.713 ms | 5.70x |

基线是 MACE `SymmetricContraction` 的纯 torch 回退（随机初始化权重、相同的 irreps）在同一台 NPU 上
eager 执行。口径、命令和未测项见 [docs/benchmark.md](docs/benchmark.md)。

## 目录

```text
mace_symcon_fused/
├── CMakeLists.txt
├── mace_symcon_fused_tiling.h     # host 与 kernel 共用的常量、tiling 结构
├── op_host/                       # aclnn Host API、参数校验、tiling、算子定义
├── op_kernel/                     # 前向 / 反向 Ascend C kernel
├── reference/reference.py         # NumPy 正确性基准：系数张量、前向、反向
├── integration/                   # dispatch 守卫、ctypes torch binding、MACE 适配
├── msopgen/                       # 同一 JSON 中的前向、反向原型
├── opp/                           # 独立 ACLNN 打包入口和安装后数值测试
└── tests/                         # x86 Python 测试、ACL smoke（tests/acl_smoke）、NPU smoke、benchmark
```

## 独立 ACLNN 包

在仓库根目录执行 `bash scripts/package_opp.sh --soc=Ascend910B --framework=aclnn md/mace_symcon_fused`。
安装后按 `opp/test_aclnn_mace_symcon_fused.cpp` 调用前向和反向，测试会检查多项式输出及 `grad_xt`。
打包接口使用 `aclTensor` 和执行器，符号名与直接调用的 Host API 相同但 ABI 不同；不要在同一程序混用两个库或头文件。

## 已知限制

- 只在 Ascend 910B（`Ascend910B1`）、CANN 9.0.0、torch_npu 2.9.0 上验证；未在 910C / 950 上构建。
- ctypes 绑定仍走直接调用路径；独立 ACLNN 包的数值测试不覆盖 GE 图模式。
- 系数张量按 tile 的 8 行预先展开，元素数为 `nElem`、输出分量数为 `dOut` 时占
  `nElem × dOut × 968 × 8 × 128 × 4` 字节（MACE-OFF24 的 `1o` Contraction 约 119 MB），常驻显存。
- 行必须按元素排序；排序和布局变换在调用方（`integration/module.py`），不在 kernel 内。
- 端到端 MACE 模型的收益没有在本目录内测量，这里只报告算子级数据。

## 第三方内容

U 矩阵和权重来自 MACE（MIT，<https://github.com/ACEsuit/mace>），`integration/module.py` 在运行时从
`SymmetricContraction` 模块读取，没有复制其代码。`reference/reference.py` 不依赖 MACE。
