# Algorithm — CusumAlarmBatchFused

## 数学定义

对每个 batch 通道 `b`，令输入序列为 `x[b, t]`，基线 `μ[b]`，漂移容忍 `k[b]`，阈值 `h[b]`。初始化：

```text
S+_0 = 0
S-_0 = 0
```

对 `t = 0 .. T-1`：

```text
d_t     = x[b,t] - μ[b]
S+_t    = max(0, S+_{t-1} + d_t - k[b])
S-_t    = max(0, S-_{t-1} - d_t - k[b])
alarm_t = 1  if (S+_t > h[b] or S-_t > h[b]) else 0
```

若 `reset_on_alarm = 1` 且 `alarm_t = 1`，则在写出本步 `S±_t` 之后将内部状态清零，再进入 `t+1`：

```text
S+ ← 0,  S- ← 0
```

输出张量在时刻 `t` 记录的是报警判定**当时**的 `S±_t`（复位发生在写回之后）。

## 边界条件

- `B、T` 为正整数且 ≤ `INT32_MAX`。
- `reset_on_alarm ∈ {0,1}`。
- 每次 Host 调用从零状态开始；不保持跨调用持久 CUSUM 状态。
- 输入含 NaN/Inf 时行为未作为正式契约保证（见 known_limitations）。

## NPU 实现策略

- 按 `blockIdx` 在 batch 维轮转并行；同一 batch 内对时间维顺序扫描。
- 时间维按 chunk=1024 从 GM 搬到 UB，在 UB 内标量递推后写回 `sPos/sNeg/alarms`。
- FP32 only；固定 chunk 缓冲，避免按 `T` 动态放大 UB。

## 参考实现

语义以 `reference/reference.py` 与 `tests/validate_benchmark.py::run_pytorch_reference` 为准，须与本页公式一致。
