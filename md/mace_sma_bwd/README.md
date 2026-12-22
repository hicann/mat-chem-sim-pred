<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# MaceSmaBwd

MACE 消息链 scatter 融合反传。公开接口保持原来的 10 个输入、3 个输出：输入 `grad_out/node_feats/edge_attrs/tp_weights`、receiver/sender CSR 和 `inv_perm`，一次调用返回 `grad_node_feats[N,96]`、`grad_w[E,384]`、`grad_y[E,16]`。

## 内部实现

- `MaceSmaBwdEdge` 逐边生成 `grad_w`、中间 `gxe[E,96]` 和 `grad_y`。
- `MaceSmaBwdSender` 在同一 stream 上消费 `gxe`，生成 `grad_node_feats`。
- `gxe` 和阶段 workspace 只占用公开调用的 workspace，不作为公开输入或输出。
- 公开 ACLNN 使用 `UniqueExecutor` 保存参数并组合内部 executor，不使用网格级 `SyncAll`。
- 动态库只导出 `aclnnMaceSmaBwdGetWorkspaceSize` 和 `aclnnMaceSmaBwd`；内部阶段不是公开 ACLNN API。

## 构建与验证

本算子纳入[常规构建](../README.md)。以下命令在 `md/mace_sma_bwd/` 中执行。下文的真机结果为历史记录，计时条件与可选 Torch 构建见[性能报告](../benchmark.md)。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
python -m pytest tests/test_mace_sma_bwd.py -q
```

`examples/test_aclnn_mace_sma_bwd.cpp` 使用 `N=2、E=3` 的独立 double reference，一次公开调用同时校验三组梯度，并检查错误 `inv_perm` shape 和不足 workspace 均被拒绝；另有 `N=0、E=0` 零 workspace 真机用例。当前验证范围为公开 ACLNN 组合接口；公开 OpDef 的图模式直调不在已验证能力内。公开目录重建 Torch integration 后，既有 119 次 NPU 调用回归全部通过，覆盖 CSR 复用、full-pool、确定性和 50 连调。完整 custom OPP `.run` 已生成，并在隔离安装后通过同一公开 ACLNN smoke。

## 平台与性能

声明 `ascend910b`、`ascend910_93`、`ascend910c` 配置，不代表各 SOC 均已验证。本机使用 CANN 8.5.2 的 `ascend910_93` 完成编译、custom OPP 打包、隔离安装和 ACLNN 真机验证；新版 `Ascend910C` 需在目标仓配套工具链复验。full-pool `N=49972、E=924148` 下，CSR 自建/复用反传实测为 **29.19/26.00 ms/layer**，Scatter forward + SMA backward、CSR 复用为 **38.18 ms/layer**。输入常驻，预热 3 次、计时 10 次；计时段包含 edge → sender，组合路径还包含 Scatter forward，不包含输入生成、H2D、D2H 或 reference。环境为 aarch64、PyTorch 2.10.0、torch-npu 2.10.0.post4。
