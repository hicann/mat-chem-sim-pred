<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# MaceScSparseCg

MACE symmetric contraction 的稀疏 CG 融合算子。公开接口保持原来的 11 个输入和 1 个输出：输入 `x/xt/xtm/z1/z2/z3/u1` 与 `tabfJ/tabfV/tabfW/tabfVal`，返回 `out[N,96]`。节点按最多 512 个一组分块处理，公开调用顺序和数值语义不变。

## 内部实现

1. `MaceScGenA` 生成内部 `A_t[384,96*q]`。
2. `MaceScSparseMm` 生成内部 `out2[16,96*q]`。
3. `MaceScTail2` 完成最终收缩和全部线性项，写出公开 `out`。

`A_t`、`out2`、对齐表和阶段 workspace 全部位于公开 workspace，并在 chunk 间复用。公开 ACLNN 使用 `UniqueExecutor` 组合内部 executor，不暴露阶段 tensor；动态库只导出 `aclnnMaceScSparseCgGetWorkspaceSize` 和 `aclnnMaceScSparseCg`。`N=0` 返回零 workspace，不启动 kernel。

## 构建与验证

本算子纳入[常规构建](../README.md)。以下命令在 `md/mace_sc_sparse_cg/` 中执行。下文的真机结果为历史记录，计时条件与可选 Torch 构建见[性能报告](../benchmark.md)。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
python -m pytest tests/test_mace_sc_sparse_cg.py -q
```

公开 smoke 使用 513 个节点覆盖完整 chunk 和尾 chunk，并用 5 个原始表项覆盖 pad8 对齐物化。独立 CPU reference 的结果为 `max_abs_err=3.63798e-12`、mismatch=0、NaN=0；非法 shape 和短 workspace 均被拒绝。完整 custom OPP `.run` 已生成，并在隔离安装后通过公开 ACLNN 真机 smoke。公开 OpDef 图模式直调不在已验证能力内。公开目录重建 Torch integration 后，18 组、135 次 NPU 调用全部通过，最大相对误差 `2.03e-07`。

`op_kernel/PROVENANCE.md` 记录 gen-A 的原始来源和当前改造差异。

## 平台与性能

声明 `ascend910b`、`ascend910_93`、`ascend910c` 配置，不代表各 SOC 均已验证。本机使用 CANN 8.5.2 的 `ascend910_93` 完成编译、打包、隔离安装和真机验证；`Ascend910C` 仍需在配套工具链复验。`N=49972、VT=768` 的 gen-A → sparse-mm → tail2 全链实测为 **21.28 ms/call**。`xt/xtm` 和稀疏表在计时前已常驻，预热 3 次、计时 20 次；不包含布局或稀疏表创建、输入生成、H2D、D2H 或 reference。环境为 aarch64、PyTorch 2.10.0、torch-npu 2.10.0.post4。
