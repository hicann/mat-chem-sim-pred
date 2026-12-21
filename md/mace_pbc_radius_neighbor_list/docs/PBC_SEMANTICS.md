# PBC 语义规格（v2 算子 mace_pbc_radius_neighbor_list 的语义基准）

> 语义于 2026-11-28 通过小体系性质测试锁定。当前随贡献提供的独立基准为 `tests/golden_torch.py`；matscipy 仅作为可选外部交叉验证，不随贡献分发其源码、虚拟环境或历史研发脚本。

## 1. 核心契约（边判定与 S 符号）

边 (i, j, S) 存在 ⟺ `D = positions[j] − positions[i] + S·cell` 且 `|D| < cutoff`（**严格小于**）。

S 为整数位移向量（int，3 分量），**加在 j 上**。实测（cell=diag(10,10,10)，原子
0 在 (0.5,…)，原子 1 在 (9.5,…)，cutoff=2）：

```text
i=0 j=1 S=(-1, 0, 0) → D=(-1, 0, 0)   |D|=1.0   ✓
i=1 j=0 S=(+1, 0, 0) → D=(+1, 0, 0)   |D|=1.0   ✓
```

有序对语义（与 v1 相同）：(i,j) 与 (j,i) 是两条边，各自有独立的 S
（互为相反数，仅当 i,j 对称时）。

## 2. 自边（i == j）规则

- **不输出** `i == j 且 S == (0,0,0)` 的自零边（matscipy C 层过滤，实测 cell=6Å
  cutoff=5 单原子：输出为空；枚举校验证实所有 (k,k,(0,0,0)) 全部缺席）。
- **保留** `i == j 且 S ≠ 0` 的跨镜像自边（实测 cell=diag(4,4,4)、cutoff=5、单原子
  → 输出 6 条：(0,0,(±1,0,0)), (0,0,(0,±1,0)), (0,0,(0,0,±1))，镜像距离 4 < 5）。

这正是 mace `get_neighborhood(true_self_interaction=False)` 的目标形态：matscipy
路径下 mace 的 `true_self_edge` 过滤（`i==j 且 S==0`）是**无操作**（matscipy 本来就
不产自零边），跨镜像自边两侧都保留。**v2 算子直接实现该终态**：无自零边、保留跨
镜像自边。

## 3. 输出顺序

matscipy：`i` 升序（文档承诺），**j 无序**（文档明示 "not guaranteed"；实测随机
20 原子 cutoff=4：i 非降序 ✓，同 i 内 j 非升序 ✗）。

v2 算子输出确定性边序（自有契约）：图内 `(i asc, S 字典序, j asc)`，图间按图序
（mask 按 (行 i, shift 段 s, 图内局部列 j) 布局，发射按段序天然产出）。golden 的
`np.lexsort((j, Sz, Sy, Sx, i))` 键（主键 i → Sx → Sy → Sz → j）与此序一致。
**交叉验证必须两侧各自 lexsort 后 array_equal**（matscipy 不保证 j 序）。

## 4. 坐标 prewrapped 前提（重要）

matscipy **不 wrap 输入坐标**：S 语义是"使 |D| 最小的整数位移"（相对原始坐标）。
实测（cell=diag(10,10,10)，原子 1 分别在 9.5 / 19.5 / 29.5）：

```text
pos1=9.5  → (0,1) S=(-1,0,0)
pos1=19.5 → (0,1) S=(-2,0,0)
pos1=29.5 → (0,1) S=(-3,0,0)
```

因此 **v2 算子要求输入 positions 已 wrap 进晶胞**（分数坐标 ∈ [0,1)，对应
nvalchemiops 的 `PREWRAPPED` 模式）。此时：

- S 的完备枚举范围由晶面间距决定（见 §5），不会出现 |S| 超界的平局；
- 与 matscipy（喂同样 wrapped 坐标）的 S 逐条一致。

集成层保证：ASE 读 CIF 的 fract ∈ [0,1) → 笛卡尔坐标天然 wrapped；
调用方如构造未 wrap 坐标，须先 `atoms.wrap()`。

## 5. 镜像枚举范围

每方向所需镜像数（prewrapped 前提下）：

```text
d_i  = 1 / |g_i|           （晶面间距；g_i = inv(cell) 的第 i 列，不带 2π 约定）
n_i  = ceil(cutoff / d_i)   （仅对 pbc=True 的方向；pbc=False 方向 S 分量恒 0）
```

实测三斜 cell=[[11,1.2,0.4],[0.3,14,0.9],[0.8,0.2,13]]：d=[10.93, 13.88, 12.93]，
cutoff=5.5 → n=[1,1,1]（27 个 S）；±2 全枚举校验 matscipy 无非平凡漏边（仅自零边
缺席，见 §2）。

**整批取最坏上界**：batched 多图共用一张全局 shift 表
`shifts ∈ ∏_i [−n_i, +n_i]`（n_i 取全批最大），单图实际多余镜像因距离判定自然
落空。XAFQIH（三斜 12×16×14 Å、cutoff=5）→ n=[1,1,1] → 27 shifts。

## 6. 部分 pbc

实测 pbc=(True,False,False)：S_y、S_z 恒 0 ✓。v2 接口 pbc 为全局 (3,) bool；
不同 pbc 的图由集成层分桶调用。

## 7. 精度口径

- matscipy C 实现用 fp64 坐标/cell 判定；
- v2 算子输入 fp32 positions + fp32 cell（NPU fp64 受限，与 v1 同口径）；
- golden（tests/golden_torch.py）用 fp64 判定做权威基准；
- 已知风险：d² 恰在 cutoff² ±1e-6 的边界原子对可能边缘翻转（v1 同风险，实测
  0 容差通过；fuzz 与 XAFQIH 实测再验证）。

## 8. 与外部 nvalchemiops 的对照

外部 nvalchemiops 参考实现支持 `_PBCMode.NONE/PREWRAPPED/WRAP_ON_ENTRY`、per-neighbor `vec3i` shift、half-shell 枚举 + 对称回填和 dual-cutoff；这些源码不随本贡献分发。v2 对齐其 PREWRAPPED 语义，但输出布局沿用 compact `edge_index (2, E_max)`（非稠密邻居矩阵），排序契约对齐 matscipy/golden（§3）。
