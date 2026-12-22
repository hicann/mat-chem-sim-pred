<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# MacePbcRadiusNeighborList

PBC 半径近邻列表。公开接口保持原语义：输入 `positions[N,3]`、`ptr[B+1]`、`cell[B,3,3]`、`shifts[S,3]` 和 `cutoff/e_max/max_graph_n` 属性，输出 `edge_index[2,e_max]`、平面 `unit_shifts[3,e_max]`、`num_edges_per_graph[B]` 与 `num_edges_total`。

## 内部实现

1. `MacePbcRadiusNlMask` 生成邻接位图和行计数。
2. `MacePbcRadiusNlEmit` 在同一 stream 上发射边、边数和内部 SID。
3. `MacePbcRadiusNlExpand` 将 SID 展开为最终 `unit_shifts`。

公开 ACLNN 使用 `UniqueExecutor` 保存输入、输出和属性，顺序组合三个阶段。mask、rowCounts、rowGraph、SID scratch 及阶段 workspace 全部位于公开 workspace，不增加公开 tensor。动态库只导出 `aclnnMacePbcRadiusNeighborListGetWorkspaceSize` 和 `aclnnMacePbcRadiusNeighborList`。Torch direct integration 同样执行三次 launch，不使用网格级 `SyncAll`。

## 构建与验证

本算子纳入[常规构建](../README.md)。以下命令在 `md/mace_pbc_radius_neighbor_list/` 中执行。下文的真机结果为历史记录，计时条件与可选 Torch 构建见[性能报告](../benchmark.md)。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
python -m pytest tests/test_mace_pbc_radius_neighbor_list.py -q
```

公开 ACLNN smoke 使用两个 graph 的独立 CPU reference，覆盖非零周期自镜像边、边顺序和计数，并拒绝错误输出容量、短 workspace 和空 workspace。完整 custom OPP `.run` 已生成，并在隔离安装后通过公开 ACLNN 真机 smoke；原 Torch direct 也在两个 graph、四条边、连续两次调用下与独立 golden 一致。公开 OpDef 图模式直调不在已验证能力内。

## 平台与性能

声明 `ascend910b`、`ascend910_93`、`ascend910c` 配置，不代表各 SOC 均已验证。本机使用 CANN 8.5.2 的 `ascend910_93` 完成验证；`Ascend910C` 仍需在配套工具链复验。两图共 512 节点、27 个 shift 的实测为 **0.200 ms/call**，预热 3 次、计时 20 次；范围包含公开 Torch 调用、mask → emit → expand 和输出分配，不包含输入生成、H2D、D2H 或 reference。

原始实现、外部语义参考及第三方许可证说明见 [PROVENANCE](docs/PROVENANCE.md)。
