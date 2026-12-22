<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# MaceScBwd

MACE symmetric contraction 的稀疏融合反向。公开接口保持原来的 12 个自然布局输入和 1 个输出：`grad_out/x/z1/z2/z3/u1`、`tab_j/tab_p/tab_v/tab2_k/tab2_p/tab2_v`，返回 `gxt[16,N*96]`。恢复 `grad_x[N,96,16]` 使用：

```python
grad_x = gxt.view(16, N, 96).permute(1, 2, 0).contiguous()
```

## 内部实现

公开 ACLNN 使用 `UniqueExecutor` 保存公开张量，并在同一 stream 上依次执行：

1. `MaceScBwdPrepare`：转换 `x/z1/z2` 布局并物化 pad8 稀疏表；
2. `MaceScBwdA`：生成内部 `T2/T3`；
3. `MaceScBwdB`：合并 out2、T1、T2、T3，写出 `gxt`。

布局转换结果、pad 表、T2/T3 和阶段 workspace 全部位于公开调用的 64B 对齐 workspace 中，不作为公开输入或输出。动态库只导出 `aclnnMaceScBwdGetWorkspaceSize` 和 `aclnnMaceScBwd`。公开 formal `MaceScBwd` 的图模式 tiling 明确返回失败，完整语义由公开 ACLNN 多阶段路径提供。

## 构建与验证

本算子纳入[常规构建](../README.md)。以下命令在 `md/mace_sc_bwd/` 中执行。下文的真机结果为历史记录，计时条件见[性能报告](../benchmark.md)。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
python -m pytest tests/test_mace_sc_bwd.py -q

# 本地 Torch integration 与完整 NPU 回归
cmake -S . -B build -DMACE_BUILD_TORCH=ON -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$(command -v python)"
cmake --build build -j2
MACE_MODEL_PATH=/path/to/authorized.model python scripts/test_torch.py
```

公开 ACLNN smoke 使用自然布局和未 pad 表项，以独立 double CPU reference 校验 `gxt`，并检查错误 shape 和短 workspace。真机结果为 `max_abs_err=5.82077e-11`、`max_rel_err=6.06329e-07`、mismatch=0、NaN=0，workspace 为 57,984 字节。完整 custom OPP `.run` 已生成，并在隔离安装后通过该公开 smoke。

公开目录重建 Torch integration 后，16 组、68 次 NPU 调用全部通过，覆盖真实权重、随机稀疏表、非连续输入、N=49972 full-pool 和 50 连调，最大相对误差 `1.39e-07`。真实权重仅从 `MACE_MODEL_PATH` 指定的仓外授权路径读取。

## 平台与性能

声明 `ascend910b`、`ascend910_93`、`ascend910c` 配置，不代表各 SOC 均已验证。本机使用 CANN 8.5.2 的 `ascend910_93` 完成编译、打包、隔离安装和真机验证；`Ascend910C` 仍需在配套工具链复验。`N=49972、McA=640、McB=896` 实测为 **17.15 ms/call**，包含公开 Torch 调用、输入转置和 Prepare → A → B。输入和稀疏表常驻，预热 3 次、计时 20 次，不包含输入生成、H2D、D2H 或 reference。环境为 aarch64、PyTorch 2.10.0、torch-npu 2.10.0.post4。
