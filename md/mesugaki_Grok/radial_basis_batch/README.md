# RadialBasisBatch

贝塞尔径向基函数（Bessel Radial Basis）与多项式平滑截断包络融合 Ascend C 算子，面向 MACE、NequIP 等分子动力学机器学习势函数。

## 功能与算法

对批量邻居距离 `d[B, N, K]` 与邻居索引 `idx[B, N, K]`，在单次 Kernel 访存内完成：

- 下界钳位与极限处理：`r = max(d, r_min)`，`r -> r_min` 时直接取解析极限 `φ_n(r_min) = sqrt(2/(r_c - r_min)) · nπ / (r_c - r_min)`；
- 贝塞尔基函数：`φ_n(r) = sqrt(2/(r_c - r_min)) · sin(nπ(r - r_min)/(r_c - r_min)) / (r - r_min)`（`n = 1..N_b`）；
- 多项式截断包络：`E(r) = (1 - r / r_c)^p`（`p ∈ {4, 5}`）；
- `r >= r_c` 或 `idx == -1` 空槽位精确输出 `0`。

Kernel 侧基于纯 Vector（AIV）四次极小极大有理/多项式因式分解高精度求值 `sinc`/`cos`，按规模与 `N_b` 分派多档对齐/通用路径，并在大输出场景动态启用 L2CacheAlter 策略降低写回停顿。

## 接口与约束

| 类型 | 名称 | 形状 | dtype | 说明 |
| --- | --- | --- | --- | --- |
| 输入 | `d` | `[B, N, K]` | `float32` / `float16` | 最小镜像距离 |
| 输入 | `idx` | `[B, N, K]` | `int32` | 邻居索引，`-1` 表示空槽 |
| 输出 | `rbf` | `[B, N, K, N_b]` | 同 `d` | 径向基与包络乘积 |
| 属性 | `r_c` | 标量 | `float` | 截断半径，范围 `[3.0, 8.0]`，默认 `5.0` |
| 属性 | `r_min` | 标量 | `float` | 下界半径，范围 `[0.5, 2.0]`，默认 `0.5` |
| 属性 | `N_b` | 标量 | `int` | 基函数数量，范围 `[1, 16]`，默认 `8` |
| 属性 | `p` | 标量 | `int` | 包络阶数，取值 `{4, 5}`，默认 `5` |

- 规模约束：`B · N · K <= 6.4e7`、`K <= 128`、`B · N · K · N_b <= 2^28`、`r_c - r_min >= 1.0`。
- 精度判据：`float32` Frobenius 相对误差 `<= 1e-5`（`float16` `<= 1e-3`），空槽与超截断精确为 0。

## 构建与测试

```bash
# 从仓库根目录执行（需加载 CANN Toolkit 环境）
bash build.sh md/mesugaki_Grok/radial_basis_batch --soc=Ascend910B1 --test

# 运行纯 NumPy 参考测试（无需 CANN / NPU）
python -m pytest -q md/mesugaki_Grok/radial_basis_batch/tests/test_radial_basis_batch.py
```

## 验证记录与说明

- **已验证项**：
  - 赛事评测实卡（Ascend 910B4，CANN 9.0.0）：全部 15 组官方用例通过，覆盖 `float32`/`float16`、`p = 4/5`、`r_min` 极限与钳位、空槽、包络连续性及大规模性能用例（来源：第二届石油和化工行业人工智能创新大赛算子赛道 `RadialBasisBatch` 获奖版本）。
  - 本仓形态验证：已在 WSL Linux + CANN 9.0.0 下通过 `bash build.sh md/mesugaki_Grok/radial_basis_batch --soc=Ascend910B1 --test` 与 `pytest` NumPy 参考单测。
- **未验证项（待真机环境补充）**：
  - 本仓 OPP `.run` 独立安装冒烟与 `examples/test_aclnn_radial_basis_batch.cpp` 真机复跑尚未在无卡本机执行。
