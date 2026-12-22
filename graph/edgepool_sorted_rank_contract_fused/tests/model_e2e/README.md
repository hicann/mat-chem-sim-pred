# PROTEINS model value gate

`train_edgepool_proteins.py` creates a fixed-seed local checkpoint for a
`GraphConv -> EdgePooling -> GraphConv -> global mean -> Linear` classifier on
the real PyG PROTEINS dataset. The split is a deterministic random 80/20 split,
not the class-skewed contiguous dataset suffix. The local reproduction artifact
remains at its
[original repository path](../../../../prediction/ProcessControl/NonTemporalPrediction/edgepool_sorted_rank_contract_fused/tests/model_e2e/edgepool_proteins_20260902.pt).
Pass that file to `--checkpoint` when evaluating or benchmarking the trained model.

`benchmark_edgepool_proteins_cpu_npu_e2e.py` compares the complete trained
model on one node202 host: CPU PyG with a thread sweep, maintained PyG NPU,
optimized equivalent resident NPU, custom resident NPU, and custom host-to-host
including dynamic graph H2D and logits D2H. It also verifies exact cluster,
pooled feature, coalesced edge, batch, logit, prediction, and task behavior.

The node202 artifact `edgepool_proteins_cpu_npu_e2e_node202_20260902.json`
contains B16/B32/B128 results. Custom reduces the strongest resident baseline
by `13.34%/21.39%/29.75%` and is `12.77x/25.50x/41.05x` faster than CPU in the
host-to-host boundary. The separate [223-graph task regression](edgepool_full_223_task_regression_20260902.json)
records 74.8879% accuracy on CPU, resident NPU and custom NPU, with exact
resident/custom prediction agreement. The timings above cover only B16/B32/B128.
