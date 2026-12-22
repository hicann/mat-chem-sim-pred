# geometry — 点云与分子几何算子族

把 PointNet++、DimeNet、GemNet 等上游模型里“框架不支持或需要多次
kernel launch”的几何算子，下沉为单个 Ascend C kernel。

## 范围

服务阶段：研发阶段的几何建模，以及生产阶段的点云与分子推理。

6 个算子中有 5 个纳入[常规构建](../cmake/variables.cmake)。GemNet 四元组几何暂缓构建，文档中的 NPU 测试结果是历史记录。

- 点云邻域与采样：[FarthestPointSampling](farthest_point_sampling_fused/README.md)、[BallQuery](point_ball_query_fused/README.md)。
- 点对特征：[PPF（Point Pair Feature）](ppf_point_pair_features_fused/README.md)。
- 分子图多体几何：DimeNet [三元组枚举](dimenet_triplet_enumerate_fused/README.md)与[角度](dimenet_triplet_angle_fused/README.md)、[GemNet 四元组几何](gemnet_quadruplet_geometry_fused/README.md)。

图传播、图注意力与图池化见 [`graph/`](../graph/README.md)，包括采用 CSR 消息传递的 [Point Transformer](../graph/csr_point_transformer_attention_aggregate_fused/README.md)。

不在本族范围：过程控制、时序预测、分子动力学力场。

## 目录约定

```text
geometry/
├── README.md                       # 本页
├── geometry_math.h                 # 族内共享：向量/距离/角度
├── pointnet2_geometry_*common.*    # 族内共享：点云邻域与 benchmark
├── acl_smoke_helpers.h             # 族内共享：ACL 冒烟测试
└── <op>/                           # 每个算子：CMakeLists + op_host + op_kernel + tests + reference
```

共享头只服务本族；出现第二个族的使用方时提升到顶层 `common/`。

## 构建与测试

从仓库根目录执行。仅运行 Python 参考测试时，使用第一条命令；编译及 CTest 需要 CANN。

```bash
python -m pytest geometry/farthest_point_sampling_fused/tests/test_farthest_point_sampling_fused.py -q
bash build.sh --ops=farthest_point_sampling_fused --test
```

顶层聚合（需 CANN）：

```bash
cmake -S . -B build -DMATCHEM_OP=geometry/farthest_point_sampling_fused
cmake --build build -j
```

逐算子说明与状态见 [docs/zh/op_list.md](../docs/zh/op_list.md)。
