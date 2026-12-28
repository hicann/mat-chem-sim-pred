# CgTensorProduct

多路径 Clebsch-Gordan 等变张量积缩并 Ascend C 算子，面向 MACE、NequIP、EquiformerV2、SevenNet 等 SO(3) 等变图神经网络的核心张量积层。

## 功能与算法

对批量特征 `a[B, N, 2l_1+1]`、`b[B, N, 2l_2+1]`、耦合权重 `W[P, 2L_o+1, 2l_1+1, 2l_2+1]` 及路径表 `path[P, 4]`（每行 `(l_out, offset_a, offset_b, offset_out)`），在单次 Kernel 内完成：

- 单路径缩并：`out^(p)[i, m_out] = Σ_{m1, m2} W^(p)[m_out, m1, m2] · a[i, m1] · b[i, m2]`；
- 同 `l_out` 多路径累加至同一输出偏移区间，输出总宽为 `Σ_{l_out ∈ S} (2l_out + 1)`；
- `P = 0` 时支持空输出 `[B, N, 0]`。

Kernel 侧融合了小批量纯 Vector（AIV）专用路径与大规模 AIC Cube + AIV 混合（`MIX_AIC_1_2`）分块矩阵乘路径，对大批量高阶缩并将同一输出组打包至 Cube 计算单元并保持全量精度。

## 接口与约束

| 类型 | 名称 | 形状 | dtype | 说明 |
| --- | --- | --- | --- | --- |
| 输入 | `a` | `[B, N, 2l_1+1]` | `float32` | 左输入特征 |
| 输入 | `b` | `[B, N, 2l_2+1]` | `float32` | 右输入特征 |
| 输入 | `W` | `[P, 2L_o+1, 2l_1+1, 2l_2+1]` | `float32` | 吸收 CG 系数的路径权重 |
| 输入 | `path` | `[P, 4]` | `int32` | 路径表 `(l_out, offset_a, offset_b, offset_out)` |
| 输出 | `out` | `[B, N, Σ(2l_out+1)]` | `float32` | 按 `l_out` 升序分组的缩并输出 |
| 属性 | `l_1`, `l_2` | 标量 | `int` | 全局角量子数，取值 `[0, 3]` |

- 规模约束：`B · N <= 10^6`、`P ∈ [0, 128]`、`l_1, l_2 ∈ [0, 3]`、`l_out ∈ [0, min(l_1 + l_2, 4)]`。
- 精度判据：Frobenius 相对误差 `<= 1e-5` 且逐元素误差 `<= 1e-6 * max(1, ||g||_inf) + 1e-6 * |g_i|`。

## 构建与测试

```bash
# 从仓库根目录执行（需加载 CANN Toolkit 环境）
bash build.sh md/mesugaki_Grok/cg_tensor_product --soc=Ascend910B1 --test

# 运行纯 NumPy 参考测试（无需 CANN / NPU）
python -m pytest -q md/mesugaki_Grok/cg_tensor_product/tests/test_cg_tensor_product.py
```

## 验证记录与说明

- **已验证项**：
  - 赛事评测实卡（Ascend 910B4，CANN 9.0.0）：全部 15 组官方用例通过，覆盖标量路径、空路径、同 `l_out` 累加、不连续 `l_out`、非 2 幂与大规模 `P = 128, l_1 = l_2 = 3` 评测（来源：第二届石油和化工行业人工智能创新大赛算子赛道 `CGTensorProduct` 获奖版本）。
  - 本仓形态验证：已在 WSL Linux + CANN 9.0.0 下通过 `bash build.sh md/mesugaki_Grok/cg_tensor_product --soc=Ascend910B1 --test` 与 `pytest` NumPy 参考单测。
- **未验证项（待真机环境补充）**：
  - 本仓 OPP `.run` 独立安装冒烟与 `examples/test_aclnn_cg_tensor_product.cpp` 真机复跑尚未在无卡本机执行。
