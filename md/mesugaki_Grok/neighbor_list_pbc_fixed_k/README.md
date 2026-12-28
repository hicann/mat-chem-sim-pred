# NeighborListPbcFixedK

周期边界条件（PBC）下的定长 `K` 最近邻构图 Ascend C 算子，面向 MACE-MP-0、MatterSim、SevenNet、CHGNet 等机器学习势函数（MLIP）的分子动力学推理循环。

## 功能与算法

对批量原子坐标 `pos[B, N, 3]` 与晶胞基矢 `box[B, 3, 3]`（行主序），执行以下计算：

1. 计算晶胞逆矩阵与分数坐标 `frac = pos · box⁻¹`；
2. 采用单次四舍六入五成双最小镜像约定 `Δf = (f_j − f_i) − round(f_j − f_i)`，还原笛卡尔位移 `dvec = Δf · box` 与距离 `d = ‖dvec‖`；
3. 剔除自环并按严格截断条件 `d < r_cut` 过滤；
4. 按 `(d, j)` 升序选取前 `K` 个邻居，空槽位填 `idx = -1`、`dist = +inf`，并输出有效邻居数 `num[B, N]`。

Kernel 侧按规模自适应分派五条纯 Vector（AIV）路径：`N = 1` 单原子快路径、`N <= 32` 轻量全对路径、`N <= 128` 与 `N <= 1024` 分块路径，以及 `N > 1024` 的空间网格 Cell-List 27 邻胞并行构建与搜索路径。

## 接口与约束

| 类型 | 名称 | 形状 | dtype | 说明 |
| --- | --- | --- | --- | --- |
| 输入 | `pos` | `[B, N, 3]` | `float32` | 笛卡尔坐标（Å） |
| 输入 | `box` | `[B, 3, 3]` | `float32` | 晶胞基矢，行主序 |
| 输出 | `idx` | `[B, N, K]` | `int32` | 邻居索引，空槽为 `-1` |
| 输出 | `dist` | `[B, N, K]` | `float32` | 最小镜像距离，空槽为 `+inf` |
| 输出 | `num` | `[B, N]` | `int32` | 实际邻居数（`<= K`） |
| 属性 | `r_cut` | 标量 | `float` | 截断半径，范围 `[3.0, 8.0]`，默认 `5.0` |
| 属性 | `K` | 标量 | `int` | 邻域容量，范围 `[1, 128]`，默认 `64` |

- 规模约束：`B ∈ [1, 4096]`、`N ∈ [1, 100000]`、`K ∈ [1, 128]`、`B · N · K <= 2^31 - 1`。
- `op_host/neighbor_list_pbc_fixed_k_host.h` 提供直接拉起式 C ABI（`aclnnNeighborListPbcFixedK`），并非两段式 `aclTensor`/workspace 接口；调用方负责设备内存生命周期与布局合法性。
- 精度判据：`idx` 与 `num` 逐位一致；非空槽 `dist` 的 Frobenius 相对误差 `<= 1e-5` 且逐元素误差 `<= 1e-6 * max(1, ||g||_inf) + 1e-6 * |g_i|`。

## 构建与测试

```bash
# 从仓库根目录执行（需加载 CANN Toolkit 环境）
bash build.sh md/mesugaki_Grok/neighbor_list_pbc_fixed_k --soc=Ascend910B1 --test

# 运行纯 NumPy 参考测试（无需 CANN / NPU）
python -m pytest -q md/mesugaki_Grok/neighbor_list_pbc_fixed_k/tests/test_neighbor_list_pbc_fixed_k.py
```

## 验证记录与说明

- **已验证项**：
  - 赛事评测实卡（Ascend 910B4，CANN 9.0.0）：全部 15 组官方精度、边界、三斜晶胞、截断与 `N = 100000` 规模用例通过（来源：第二届石油和化工行业人工智能创新大赛算子赛道 `NeighborListPbcFixedK` 获奖版本）。
  - 本仓形态验证：已在 WSL Linux + CANN 9.0.0 下通过 `bash build.sh md/mesugaki_Grok/neighbor_list_pbc_fixed_k --soc=Ascend910B1 --test`（Ascend C 设备库、Host 库、`op_def` 库编译及 CTest Host 参数校验单测）与 `pytest` NumPy 参考单测。
- **未验证项（待真机环境补充）**：
  - 本仓 `scripts/package_opp.sh` 独立 `.run` 算子包安装冒烟及 `examples/test_aclnn_neighbor_list_pbc_fixed_k.cpp` 在当前物理 NPU 上的独立复跑尚未在本机（无实体 NPU 卡）执行。
