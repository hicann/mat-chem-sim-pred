# Algorithm — Toto2QuantileSort9Fused

## 数学定义

令输入为 `X[k, g]`，`k = 0..8`，`g = 0..groups-1`。对每个固定 `g`，在分位维做比较交换，使输出 `Y[:, g]` 满足：

```text
Y[0,g] ≤ Y[1,g] ≤ … ≤ Y[8,g]
```

实现为长度 9 的**奇偶排序网络**（odd-even transposition）：对 `phase = 0 .. 9`（含一次冗余相位以避免向量管线末对风险），在奇数/偶数相邻对上执行 `min/max` 交换。

语义对齐 PyTorch：`values.sort(dim=0).values`（有限 FP32）。

## 边界条件

- `K` **固定为 9**；其他长度不在契约内。
- `groups` 为正且 `≤ 2^31`。
- NaN / Inf 排序序**未**作为正式契约（与框架 NaN 策略差异不保证）。
- 每次调用无跨调用状态。

## NPU 实现策略

- 以 `tile=128` 对 `groups` 分块；多 block 轮转 tile。
- 每 tile 将 9 行载入 UB，向量 `Min`/`Max` 做相邻交换，写回 GM。
- FP32 only。

## 参考实现

`reference/reference.py` 使用逐 group 的 `numpy.sort(..., axis=0)`，与 eager `sort(dim=0)` 同语义。
