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

### OPP 打包与直接调用

5 个常规算子的 `msopgen/` 定义张量和属性顺序；`opp/op_host/` 负责输出推断、尺寸校验和 tiling，
`opp/op_kernel/` 从 tiling 恢复参数，调用原有 kernel 实现。DimeNet 的生成文件和设备入口使用
`dime_net_` 前缀，源码目录仍为 `dimenet_`。暂缓的 GemNet 不在此路径中。

```bash
python -m pytest geometry/common/test_geometry_opp.py -q
bash build.sh geometry/farthest_point_sampling_fused --package --framework=aclnn --package-require-all --soc=Ascend910B1
```

第一条命令只核对协议和参数传递顺序，不代替 CANN 编译或设备数值测试。安装包使用生成的 ACLNN
张量接口，以安装后的头文件为准；常规 CMake 构建中的 `*_host.h` 是裸指针直接调用接口，
两者即使符号同名也不能混用。直接调用用来存储 tiling 的工作区不计入 OPP 的用户工作区。

安装后加载 CANN 与对应厂商的 `set_env.bash`，将 `VENDOR` 指向包含 `op_api/` 的厂商目录。
在仓库根目录逐个验证，示例使用逻辑设备 0。整数逐元素精确匹配；角度和点对特征要求全部有限且绝对误差不超过 `1e-6`。

```bash
name=farthest_point_sampling_fused
g++ -std=c++17 "geometry/$name/opp/test_aclnn_$name.cpp" \
    -I"$VENDOR/op_api/include" -I"$ASCEND_HOME_PATH/include" \
    -L"$VENDOR/op_api/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -lcust_opapi -lnnopbase -lascendcl -o "/tmp/test_aclnn_$name"
LD_LIBRARY_PATH="$VENDOR/op_api/lib:$LD_LIBRARY_PATH" "/tmp/test_aclnn_$name"
```
