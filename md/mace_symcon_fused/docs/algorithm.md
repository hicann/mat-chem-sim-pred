<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# Algorithm

## 数学定义

MACE 乘积基的一个 `Contraction`（correlation 3）把每通道 16 维的节点特征 `x` 映射为 `d_out` 个
输出分量。对行 `r`（元素 `e`）、通道 `c`、输出分量 `w`：

```text
out[r, c, w] = sum_x A1[e, w, x, c] x[r, c, x]
             + sum_{x<=y} A2s[e, w, (x, y), c] x[r, c, x] x[r, c, y]
             + sum_{x<=y<=i} A3s[e, w, (x, y, i), c] x[r, c, x] x[r, c, y] x[r, c, i]
```

反向对每个单项式先合并输出分量：`B[t] = sum_w g[r, c, w] * A[e, w, t, c]`，再把 `B[t]` 乘以单项式
对其余因子的乘积，累加到该单项式各个分量上：

```text
grad_x[r, c, x] += B[t]                          一次项
grad_x[r, c, x] += B[t] * x[r, c, y]             二次项 (x, y)：两个分量各一项
grad_x[r, c, x] += B[t] * x[r, c, y] * x[r, c, i] 三次项 (x, y, i)：三个分量各一项
```

## 系数张量

系数由 `Contraction` 的 U 矩阵和权重一次性算出（fp64，再转 fp32），`reference.build_plan`：

```text
A1[e, c, w, x]     = sum_k U1[w, x, k]     W1[e, k, c]
A2[e, c, w, x, y]  = sum_k U2[w, x, y, k]  W2[e, k, c]
A3[e, c, w, x, y, i] = sum_k U3[w, x, y, i, k] W3[e, k, c]
A2s[(x, y)]    = A2[x, y] + A2[y, x]            (x < y)
A3s[(x, y, i)] = A3 在 (x, y, i) 各排列上的和
```

U 矩阵本身不对称，但单项式对称，所以只对系数按排列求和。三个次数的特征数 `k` 各不相同
（MACE-OFF24 的 `0e` 是 1 / 4 / 23，`1o` 是 1 / 6 / 51），权重必须与各自次数的 `k` 对应；单输出分量的
Contraction 存 U 矩阵时不带 `w` 轴。

单项式顺序是 **先 16 个一次项，再 136 个二次项（`x <= y`），最后 816 个三次项（`x <= y <= i`）**，
系数张量 `a` 的第 2 维按这个顺序存放。内核与 reference 必须用同一顺序。

`a` 的形状是 `(nElem, dOut, 968, 8, 128)`：最后两维是内核一次搬运的 1024 个 float（8 行 × 128 通道），
每个系数已按 tile 内的 8 个行位置重复。

## NPU 实现策略

- **tile 与向量宽度**：一个 tile 是 8 行，向量通道是 `(行, 通道)` 共 1024 个连续 float。同一元素的行
  连续存放，`eoff` 给出每个元素的行范围。
- **前向**：读入 tile 的 16 个分量后，逐个输出分量 `w` 维护一个累加器；对每个单项式 `t` 读入
  `a[e, w, t]`（一次 1024 float 的搬运），与单项式相乘后累加。`x_a x_b` 在同一对 `(a, b)` 的所有三次项
  之间复用。tile 缓冲是 TBuf，搬运与向量运算的顺序用显式事件保证。
- **反向**：读入 `grad_out` 的 `d_out` 个分量后，对每个单项式算出 `B[t]`，再按上面的规则散射到
  `grad_x` 的 16 个分量。系数经队列读取，输出经队列写回。
- **多核**：tile 按行号均分到 `blockNum = min(tile 数, 向量核数)` 个核上，每个核处理一段连续的行；
  元素边界把每个核的区间再切细。

## 边界条件

- 元素行数不是 8 的倍数：最后一个 tile 只处理剩余的行，系数用行在 tile 内的位置。
- 元素的行数为 0：`eoff` 中相邻两项相等，内核不处理。
- `eoff` 在设备上，Host API 只校验 `numRows`、`nElem`、`dOut` 的取值范围；内核把每个元素的行范围
  截断到本核的区间内，`eoff` 不单调或越界时不会越过 `numRows`。

## 精度

reference 用 fp64 计算；kernel 是 fp32。累加 968 项、每项系数与输入同量级，fp32 相对误差在 1e-6 量级，
实测与 reference 的最大相对误差 1.5e-6。
