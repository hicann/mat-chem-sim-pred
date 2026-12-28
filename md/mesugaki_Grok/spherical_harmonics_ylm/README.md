# SphericalHarmonicsYlm

实球谐函数（Real Spherical Harmonics）批量求值 Ascend C 算子，面向 MACE、NequIP、EquiformerV2 等 SO(3) 等变图神经网络的方向特征编码层。

## 功能与算法

输入单位方向向量 `direction[B, N, K, 3]`，输出 `l = 0 .. lmax`（每阶内 `m = -l .. +l` 升序展平）的实球谐基 `ylm[B, N, K, (lmax + 1)^2]`：

- 归一化约定：`∫ |Y_lm|² dΩ = 1`，**不含** Condon-Shortley 相位 `(-1)^m`；
- `Y_00 = 1 / (2√π)`，`m = 0` 取 `N_l0 · P_l^0(z)`，`m > 0` 取 `√2 · N_lm · P_l^m(z) · cos(mφ)`，`m < 0` 取 `√2 · N_l|m| · P_l^|m|(z) · sin(|m|φ)`；
- 极点（`x = y = 0`）下 `m != 0` 分量精确为 0，无除零/NaN。

Kernel 侧按 `lmax` 与规模分派多档纯 Vector（AIV）向量化路径（单行/极小块/中块 32B 对齐零冗余负载/大块双缓冲流式以及非对齐安全路径）。

## 接口与约束

| 类型 | 名称 | 形状 | dtype | 说明 |
| --- | --- | --- | --- | --- |
| 输入 | `direction` | `[B, N, K, 3]` | `float32` | 单位方向向量（`‖dir‖ ≈ 1`） |
| 输出 | `ylm` | `[B, N, K, (lmax+1)²]` | `float32` | 实球谐基，按 `(l, m)` 升序平铺 |
| 属性 | `lmax` | 标量 | `int` | 最大角量子数，取值 `{0, 1, 2, 3, 4}`，默认 `3` |

- 规模约束：`B ∈ [1, 1024]`、`N ∈ [1, 10000]`、`K ∈ [1, 128]`、`B · N · K <= 2^22` 且 `B · N · K · (lmax + 1)^2 <= 2^25`。
- `op_host/spherical_harmonics_ylm_host.h` 提供直接拉起式 C ABI（`aclnnSphericalHarmonicsYlm`）。
- 精度判据：Frobenius 相对误差 `<= 1e-5`、逐元素 `<= 1e-6 * max(1, ||g||_inf) + 1e-6 * |g_i|`，并满足球谐平方和恒等式与 Gauss-Legendre 正交性不变式。

## 构建与测试

```bash
# 从仓库根目录执行（需加载 CANN Toolkit 环境）
bash build.sh md/mesugaki_Grok/spherical_harmonics_ylm --soc=Ascend910B1 --test

# 运行纯 NumPy 参考测试（无需 CANN / NPU）
python -m pytest -q md/mesugaki_Grok/spherical_harmonics_ylm/tests/test_spherical_harmonics_ylm.py
```

## 验证记录与说明

- **已验证项**：
  - 赛事评测实卡（Ascend 910B4，CANN 9.0.0）：全部 15 组官方用例通过，含极点/近极点、通道顺序、Gauss-Legendre 正交性与 `lmax = 4` 大规模评测（来源：第二届石油和化工行业人工智能创新大赛算子赛道 `SphericalHarmonicsYlm` 获奖版本）。
  - 本仓形态验证：已在 WSL Linux + CANN 9.0.0 下通过 `bash build.sh md/mesugaki_Grok/spherical_harmonics_ylm --soc=Ascend910B1 --test` 与 `pytest` NumPy 参考单测。
- **未验证项（待真机环境补充）**：
  - 本仓 OPP `.run` 独立安装冒烟与 `examples/test_aclnn_spherical_harmonics_ylm.cpp` 真机复跑尚未在无卡本机执行。
