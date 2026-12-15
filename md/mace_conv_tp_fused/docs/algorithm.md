<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# Algorithm

## 数学定义

算子是 e3nn `TensorProduct` 在连接方式 `uvu`、外部权重下的形式。记边的条数为 `E`，输入、输出
irrep 块的 multiplicity 都是 `U = 128`。对第 `k` 个输出块（唯一一条路径 `p`），设它的输入块在
`x` 中的起始偏移为 `a0`、维数为 `d_in`，输出块在 `out` 中的起始偏移为 `c0`、维数为 `d_out`，
该块在 `yt` 中的起始偏移为 `y0`：

```text
fwd:  out[e, c0 + u*d_out + m] = W[e, p, u] * sum_{j<d_in} X[e, a0 + u*d_in + j] * Yt[e, y0 + m*d_in + j]

bwd:  grad_W[e, p, u]          = sum_m G[e, c0 + u*d_out + m] * sum_j X[e, a0 + u*d_in + j] * Yt[e, y0 + m*d_in + j]
      grad_X[e, a0 + u*d_in + j] = sum_m W[e, p, u] * Yt[e, y0 + m*d_in + j] * G[e, c0 + u*d_out + m]
      grad_Yt[e, y0 + m*d_in + j] = sum_u W[e, p, u] * X[e, a0 + u*d_in + j] * G[e, c0 + u*d_out + m]
```

`G` 是 `out` 的上游梯度。`Yt` 是边属性 `y`（每个 irrep 一份）与该路径 Clebsch-Gordan 系数的收缩：

```text
Yt[e, y0 + m*d_in + j] = sum_b y[e, b] * CG[m, j, b]
```

`CG[m, j, b] = <l1 j; l2 b | l3 m>` 是实 Clebsch-Gordan 系数，约定与 e3nn 一致，即
`e3nn.o3.wigner_3j(l1, l2, l3) * sqrt(2*l3 + 1)` 由 `[m1, m2, m3]` 转置为 `[m3, m1, m2]`。
`reference.build_plan` 把各块的系数拼成系数矩阵 `contraction`（形状 `[dimIn2, ytLen]`），调用方用边属性
与它相乘得到 `Yt`、用 `grad_Yt` 与它的转置相乘得到 `grad_y`；这两步是普通 matmul，不在 kernel 内。

## 计划表与索引表

每个张量积的静态结构在 `reference.build_plan` 里一次算好，放进两个设备表：

- `plan`（128 个 uint32）：`0..9` 是 `nPaths, nBlocks, nIn1, dimIn1, dimOut, ytLen, mul, nIdx,
  nBcast, kPad`；`10..` 每个输入块 `{xOff, dIn}`；`14..` 每个输出块 `{dOut, outOff, inBlk, wOff,
  ytOff, pathIdx, bcastOff}`。kernel 启动时读一次。
- `idx`（uint32 字节偏移，Gather 的偏移向量）：`A` 表把 `(m, u)` 平面布局转成 e3nn 的 `(u, m)`
  交错布局，`B` 表是它的逆；`X` 表按 `j` 取 `X[u*d_in + j]`；广播表把每个 `(系数, 边)` 标量
  重复两次，供两轮 `Brcb` 展开成 128 份；最后是两张 `grad_Yt` 行表，把每个边的两个 64 通道
  部分和收拢成一行。

`nIdx` 恒为 8 的倍数，kernel 按 8 的倍数整块搬运。

## NPU 实现策略

- **tile 与向量宽度**：一个 tile 是 4 条边，向量指令的通道是 `(边, u)` 共 512 个连续 float。
  在 Ascend 910B 上每条向量指令约有 26 周期的固定开销，512 元素指令的单位元素成本约为 128
  元素指令的 1/2.5，所以通道尽量做宽而不是每个 `(m, j)` 一条 128 元素的指令。
- **系数广播**：`Yt` 的每个标量先 `Gather` 到暂存区，再两轮 `Brcb`（8 → 64 → 512）展开，
  之后每个 `m` 的乘法都是连续的 512 元素指令。
- **块内布局**：UB 里输出块的布局是 `(m, 边, u)`，写回前用带步长的 `DataCopy` 转成
  `(边, m, u)`，再按 `A` 表 `Gather` 成 e3nn 的 `(边, u, m)` 交错布局。
- **反向的三个梯度**：`grad_W` 累加 `(g * t)`；`grad_X` 累加到 `(j, 边, u)` 平面缓冲后转置回
  交错布局；`grad_Yt` 用一次 `WholeReduceSum` 得到 8 个 64 通道部分和（每条边两个），最后按行表
  `Gather` 并相加。`grad_W` 走队列而不是 TBuf，避免上一个块的写出与下一个块的清零竞争。
- **多核**：边按 tile 均分到 `blockNum = min(E, 向量核数)` 个核上，每个核处理一段连续的边。

## 边界条件与自检

- `E` 不是 4 的倍数：最后一个 tile 只处理剩余的边，读写都按实际条数。
- `E < blockNum`：多余的核直接返回。
- **几何一致性**：计划表在设备上，Host API 只能校验调用方给的尺寸。kernel 读出计划表头后，
  把 `mul, dimIn1, dimOut, nPaths, ytLen, nIdx` 与 tiling 逐项比较，不一致时不做任何计算。
- **tiling 的拷贝顺序**：tiling 经 `aclrtMemcpyAsync` 排入调用方的 stream。阻塞式拷贝会立刻写进
  工作区，而调用方（如 PyTorch 的缓存分配器）可能把仍在被队列中算子使用的内存交给我们，
  覆盖后表现为向量核异常；异步拷贝排在那些算子之后，源端用锁页内存并由 event 保护复用。

## 精度

reference 用 fp64 计算；kernel 是 fp32。最长的累加是 128 个乘积之和，fp32 相对误差在 1e-6 量级，
实测与 reference 的最大相对误差 1.4e-7。
