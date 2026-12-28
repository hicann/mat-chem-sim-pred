# SgemmFp16Cube

基于 Dekker 高低半精度拆分（`3× FP16 Cube + FP32 累加`）实现单精度语义批量矩阵乘的 Ascend C 算子，面向科学仿真前处理、单元矩阵装配与物理代理模型的高吞吐高精度线性计算。

## 功能与算法

对逻辑形状 `[B, M, K]` 与 `[B, K, N]` 的单精度矩阵 `A`、`B`（支持全部 4 种逻辑转置组合 `nn/nt/tn/tt` 与非对称指数缩放 `s_a, s_b ∈ [0, 11]`）：

1. 预缩放：`A' = A · 2^{s_a}`、`B' = B · 2^{s_b}`，避免 `1e-4` 量级残差跌入 FP16 次正规区；
2. Dekker 拆分：`a_H = f16(A')`、`a_L = f16(A' - f32(a_H))`（`B` 同理）；
3. 三次 FP16 Cube 矩阵乘并以 FP32 累加：`S = a_H b_H + a_H b_L + a_L b_H`；
4. 指数缩回：`C = S · 2^{-(s_a + s_b)}`。

Kernel 侧按矩阵形态多级调度：极小/单 `K=1` 路径使用纯 AIV，中小规模采用 `MIX_AIC_1_1` / `MIX_AIC_1_2` 私有/协同 L1 常驻分块，大规模支持 Split-K、Stream-K 与双缓冲 K-Stripe 流水线。

## 接口与约束

| 类型 | 名称 | 形状 | dtype | 说明 |
| --- | --- | --- | --- | --- |
| 输入 | `A` | `[B, M, K]` 或 `[B, K, M]`（`transpose_a=true`） | `float32` | 左矩阵 |
| 输入 | `B` | `[B, K, N]` 或 `[B, N, K]`（`transpose_b=true`） | `float32` | 右矩阵 |
| 输出 | `C` | `[B, M, N]` | `float32` | 输出矩阵 |
| 属性 | `s_a`, `s_b` | 标量 | `int` | 缩放指数 `[0, 11]`，默认 `11` |
| 属性 | `transpose_a`, `transpose_b` | 标量 | `bool` | 逻辑转置开关，默认 `false` |

- 规模约束：`B ∈ [1, 32]`、`M, N, K ∈ [1, 4096]`（支持非 16 对齐尾块）、`B·M·N <= 2²⁸`、`B(MK+KN+MN) <= 3·2²⁸`。
- 精度判据：相对 float64 基准 `||C - C_64||_F / ||C_64||_F <= 4·sqrt(K)·2^-24`。

## 构建与测试

```bash
bash build.sh pde/mesugaki_Grok/sgemm_fp16_cube --soc=Ascend910B1 --test
python -m pytest -q pde/mesugaki_Grok/sgemm_fp16_cube/tests/test_sgemm_fp16_cube.py
```

## 验证记录与说明

- **已验证项**：
  - 赛事评测实卡（Ascend 910B4，CANN 9.0.0）：全部 19 组官方评测用例通过，覆盖 `1×1×1` 拆分算术、非对齐尾块（`177×13×1000`）、`1e-4` 极小量级、`s_a=s_b=0` 累加器校验、`K=1/4096` 极限对照、四种转置组合 `nn/nt/tn/tt`、非对称缩放与 `1024³` 批量规模（来源：第二届石油和化工行业人工智能创新大赛算子赛道 `SgemmFp16Cube` 获奖版本）。
  - 本仓形态验证：已在 WSL Linux + CANN 9.0.0 下通过 `bash build.sh pde/mesugaki_Grok/sgemm_fp16_cube --soc=Ascend910B1 --test` 与 `pytest` NumPy 参考单测。
- **未验证项（待真机环境补充）**：
  - 本仓 OPP `.run` 独立安装冒烟与 `examples/test_aclnn_sgemm_fp16_cube.cpp` 真机复跑尚未在无卡本机执行。
