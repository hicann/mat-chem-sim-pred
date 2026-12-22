<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# MaceScatterMulAdd

MACE-OFF `uvu` 消息乘法与 receiver CSR 聚合前向算子。正式 CANN 接口接收已经构造好的 CSR，避免依赖 PyTorch 的 `sort/searchsorted`；现有 Torch integration 可以先从 `edge_index` 构造 CSR，再复用同一 device kernel。

## 数学定义

对每个接收者 `dst`，按其 CSR 段内的边序累加：

```text
out[dst, off_B + u*d_B + m] +=
    node_feats[sender(e), u] * tp_weights[e, 96*B + u] * edge_attrs[e, yoff_B + m]
```

块表 `(B, d_B, off_B, yoff_B)` 为 `(0,1,0,0)`、`(1,3,96,1)`、`(2,5,384,4)`、`(3,7,864,9)`。不使用归一化因子，不进行 atomic 累加。

## ACLNN 接口

```cpp
aclnnMaceScatterMulAddGetWorkspaceSize(
    nodeFeats, edgeAttrs, tpWeights, offsets, csrE, csrSnd, perm, out,
    &workspaceSize, &executor);
aclnnMaceScatterMulAdd(workspace, workspaceSize, executor, stream);
```

| 参数 | dtype | shape/约束 |
|---|---|---|
| `nodeFeats` | float32 | `[N,96]` |
| `edgeAttrs` | float32 | `[E,16]` |
| `tpWeights` | float32 | `[E,384]` |
| `offsets` | int32 | `[N+1]`，单调，`offsets[0]=0`、`offsets[N]=E` |
| `csrE` | int32 | `[E]`，按 receiver 稳定分组的边编号 |
| `csrSnd` | int32 | `[E]`，`csrSnd[i] = sender(csrE[i])` |
| `perm` | int32 | `[1536]`，固定输出置换字节偏移表 |
| `out` | float32 | `[N,1536]` |

`1 <= N <= 500000`、`0 <= E <= INT32_MAX`。直接 ACLNN 拒绝 `N=0`，避免下发非法的零 blockDim；Torch integration 对空节点或空边输入执行早退。CSR 逻辑 shape 是上述长度，但底层 Device 分配必须满足 kernel 的对齐读 padding：`offsets` 至少 `alignUp(N+8,8)` 个元素，`csrE/csrSnd` 至少 `alignUp(E,8)` 个元素；ACL tensor shape 仍使用逻辑长度。`perm` 由 `tests/test_mace_scatter_mul_add.py` 和 ACL smoke 中的同一公开公式构造。

当前不需要额外 workspace。非连续输入和 CSR padding 的物化由 Torch integration 处理；直接 ACLNN 调用方必须提供满足上述契约的连续 ND buffer。

## 构建与测试

本算子纳入[常规构建](../README.md)。以下命令从仓库根目录开始。下文的真机结果为历史记录，计时条件与可选 Torch 构建见[性能报告](../benchmark.md)。

```bash
# 独立 Host/kernel 构建与 C++ reference UT
cd md/mace_scatter_mul_add
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure

# CPU reference
python -m pytest tests/test_mace_scatter_mul_add.py -q

# 在 mat-chem-sim-pred 根目录使用默认完整模板生成/构建 custom OPP
cd ../..
bash build.sh --package --package-require-all --soc=ascend910_93 \
  --package-out=build_out/opp_91093 md/mace_scatter_mul_add

# 隔离安装，并对安装后的 ACLNN 库编译和运行 smoke；0 为逻辑设备号
bash scripts/verify_opp_package.sh build_out/opp_91093 build_out/opp_install_91093 0
```

`examples/test_aclnn_mace_scatter_mul_add.cpp` 覆盖 ACL 初始化、Device/Stream、H2D、GetWorkspaceSize、ACLNN 执行、同步、D2H、CPU reference、非法 perm shape 和资源释放。Torch NPU 脚本为 `tests/smoke_torch_binding_npu.py`，不会被 x86 pytest 自动收集。

## 精度与平台

ACL smoke 使用 `max_abs_err <= 1e-4`，同时报告 `max_abs_err`、`max_rel_err`、`mismatch_count` 和 `nan_count`。随机/边界输入由 CPU reference 与 Torch NPU 脚本继续验证。

声明 `ascend910b`、`ascend910_93` 和 `ascend910c` 配置。当前本地验证使用 CANN 8.5.2 的 `ascend910_93` 兼容配置；目标仓新版 `Ascend910C` 命名和 `.run` 打包仍需在配套工具链中复验，详见 `docs/test_report.md`。

## 性能

本轮在 `N=49972、E=924148`、输入常驻、预热 3 次和计时 10 次的口径下，融合前向为 **12.28 ms/layer**，同输入同口径 eager 链为 **89.06 ms/layer**，比值 **7.25×**。环境为 aarch64、CANN 8.5.2、PyTorch 2.10.0、torch-npu 2.10.0.post4；计时段包含公开前向和 CSR 构建，不包含输入生成、H2D、D2H 或 reference。复现命令为 `python3 tests/smoke_torch_binding_npu.py --perf`。
