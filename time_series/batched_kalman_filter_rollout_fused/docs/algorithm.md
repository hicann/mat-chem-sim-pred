# Algorithm — BatchedKalmanFilterRolloutFused

## 数学定义

线性高斯状态空间，对每个 batch `b`、时间步 `t = 0 .. T-1`：

**Predict**

```text
x̂_t|t-1 = F x_{t-1} + B u_t     (若 Du=0 则省略 B u 项)
P_t|t-1  = F P_{t-1} Fᵀ + Q
```

**Innovation**

```text
y_t = z_t - H x̂_t|t-1
S_t = H P_t|t-1 Hᵀ + R
```

**Gain**

```text
S̃_t = S_t + ε I ,   ε = 1e-6
K_t = P_t|t-1 Hᵀ S̃_t⁻¹
```

一维直接对 `S+ε` 求倒数；二维对 `S+εI` 缩放后计算逆，避免旧版固定行列式下限造成的小尺度错误。计算使用 FP32，输入应为有限值且协方差矩阵对称半正定；极端条件数和非有限值未保证。

**Update**

```text
x_t = x̂_t|t-1 + K_t y_t
A_t = I - K_t H
P_t = A_t P_t|t-1 A_tᵀ + K_t (R + ε I) K_tᵀ
```

输出在时刻 `t` 写入 `xOut[b,t,:]` 与 `POut[b,t,:,:]`。`t=0` 的 predict 使用输入 `x0/P0`。

## 边界条件

- `1 ≤ Dx ≤ 4`，`1 ≤ Dz ≤ 2`，`0 ≤ Du ≤ 2`；`B,T` 为正且 ≤ `INT32_MAX`。
- `F,H,Q,R`（及可选 `B`）在 batch 间共享；初值按 batch。
- 每次 Host 调用独立；无跨调用持久状态。
- NaN/Inf 输入未作为正式契约保证。

## NPU 实现策略

- 按 `blockIdx` 在 batch 维轮转；同一 batch 内时间顺序扫描。
- 系统矩阵与逐步状态驻留 UB；小维矩阵乘/求逆在标量路径完成。
- FP32 only；固定小维上限，避免按 `Dx` 动态放大 UB。

## 参考实现

CPU 原型参考：`reference/reference.py`。独立精度测试采用 FP64 `numpy.linalg.solve` 并直接用 `P_pred-K P_pred`（测试中 H=I）对照；性能基线使用相同正则化与 Joseph 更新的 PyTorch eager。有限测试不保证任意尺度的病态输入。
