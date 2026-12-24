# graph — 图学习算子族

这些 Ascend C 算子用于 PyTorch Geometric 等框架中的稀疏图计算。一次 Host API 调用可调度多个 kernel，例如 APPNP 的迭代传播。

## 范围

服务阶段：研发阶段的图模型验证和生产阶段的图推理。

20 个算子中有 18 个纳入[常规构建](../cmake/variables.cmake)。APPNP 和 EdgePooling 暂缓构建，两者的 NPU 测试记录不反映当前构建状态。

| 任务 | 常规构建 | 暂缓构建 |
|---|---|---|
| 消息传递与传播 | [GraphSAGE](csr_sage_mean_root_relu_fused/README.md)、[LightGCN](csr_lightgcn_k2_weighted_sum_fused/README.md)、[Signed GCN](csr_signed_cross_mean_pack_fused/README.md)、[ARMA](csr_arma_stack_propagate_fused/README.md)、[GCNII](csr_gcn2_residual_propagate_fused/README.md)、[FiLM](csr_film_modulated_mean_fused/README.md) | [APPNP](csr_appnp_propagate_fused/README.md) |
| 谱基 | [TAGCN](csr_tagcn_basis_k3_fused/README.md)、[ChebNet](csr_chebyshev_basis_k3_fused/README.md) | — |
| 注意力与加权聚合 | [GAT](csr_gat_attention_aggregate_fused/README.md)、[GATv2](csr_gatv2_dynamic_attention_aggregate_fused/README.md)、[AGNN](csr_agnn_cosine_attention_aggregate_fused/README.md)、[SuperGAT](csr_supergat_dot_attention_aggregate_fused/README.md)、[GENConv](csr_genconv_softmax_aggregate_fused/README.md)、[Hypergraph](csr_hypergraph_attention_two_stage_propagate_fused/README.md)、[Graph Transformer](csr_transformer_dot_attention_aggregate_fused/README.md)、[Point Transformer](csr_point_transformer_attention_aggregate_fused/README.md) | — |
| 图池化 | [AttentionalAggregation](attentional_aggregation_fused/README.md)、[SortAggregation](sort_aggregation_topk_fused/README.md) | [EdgePooling](edgepool_sorted_rank_contract_fused/README.md) |

点云与分子几何（FPS、BallQuery、PPF、DimeNet、GemNet）在
[`geometry/`](../geometry/README.md)。

不在本族范围：过程控制、时序预测、分子动力学力场。

## 目录约定

```text
graph/
├── README.md                 # 本页
├── attention_*_common.h      # 族内共享：注意力打分/softmax/聚合
├── graph_message_*_common.h  # 族内共享：CSR 消息传递
├── spectral_*_common.*       # 族内共享：谱基与 benchmark
└── <op>/                     # 每个算子：CMakeLists + op_host + op_kernel + tests + reference
```

共享头只服务本族；出现第二个族的使用方时提升到顶层 `common/`。

## 构建与测试

从仓库根目录执行。仅运行 Python 参考测试时，使用第一条命令；编译及 CTest 需要 CANN。

```bash
python -m pytest graph/csr_sage_mean_root_relu_fused/tests/test_csr_sage_mean_root_relu_fused.py -q
bash build.sh --ops=csr_sage_mean_root_relu_fused --test
```

顶层聚合（需 CANN）：

```bash
cmake -S . -B build -DMATCHEM_OP=graph/csr_sage_mean_root_relu_fused
cmake --build build -j
```

### OPP 与直接启动接口

常规构建的算子在 `msopgen/` 定义原型，在 `opp/` 提供打包专用的推理、tiling、设备入口和 ACLNN 数值示例。用仓库打包脚本组装工程；不要将 `opp/` 直接加入原算子的 CMake 目标。安装包的 ACLNN 接口使用 `aclTensor` 和 `aclOpExecutor`，与原始设备指针启动接口同名但签名不同，不能在同一个程序中混用。可在仓库根目录运行 `python -m pytest graph/test_msopgen_contract.py -q` 检查原型与入口。

OPP 接口从 ND 张量形状推导尺寸。调用前仍需按各算子的 API 文档验证 CSR 偏移、索引、行长度上限以及浮点值条件；不能只依赖形状推理。SuperGAT、Point Transformer 和 Hypergraph 的浮点张量必须使用同一种精度。Hypergraph 和 SuperGAT 必须传 `negative_slope`。

ChebNet、TAGCN、LightGCN、Hypergraph 的打包入口在单个 block 内顺序执行相互依赖的阶段，避免跨核读取尚未完成的中间结果。原多次启动实现的性能数据不适用于这些 OPP 入口。各算子的 `opp/test_aclnn_<目录名>.cpp` 使用固定 FP32 输入，按绝对误差 `1e-5` 逐元素比较；它不代表其他精度或全规模性能验证。

逐算子说明与状态见 [docs/zh/op_list.md](../docs/zh/op_list.md)。
