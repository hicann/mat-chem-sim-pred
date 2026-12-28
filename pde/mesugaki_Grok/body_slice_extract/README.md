# BodySliceExtract

三维体数据步进分块抽取 Ascend C 算子，面向地震体数据分块推理、工业 CT 重建与三维谱变换前处理，支持负起点规范化、负步长、`crop`/`pad` 越界语义与 `float32`/`float16` 位精确搬运。

## 功能与算法

对四维体数据 `x[B, D0, D1, D2]` 与逐样本切片描述符 `starts[B, 3]`、`sizes[B, 3]`、`steps[B, 3]`：

- 每轴负起点先执行一次规范化：`s < 0 -> s + D`；
- 下标序列为 `i_k = s + k · step`（`step < 0` 时按递减顺序取数且不反转输出轴序）；
- `mode = "crop"` 仅保留 `[0, D)` 内有效下标（全越界或 `size = 0` 返回空张量）；`mode = "pad"` 保持请求形状并以 `pad_value` 填充越界位；
- Kernel 侧按连续度、对齐度和 L2 工作集大小在 1D Bulk DMA、2D Plane/Row SWP DMA、向量掩码 `vor`/`vreducev2` 与通用路径之间分级调度。

## 接口与约束

| 类型 | 名称 | 形状 | dtype | 说明 |
| --- | --- | --- | --- | --- |
| 输入 | `x` | `[B, D0, D1, D2]` | `float32` / `float16` | 原始体数据 |
| 输入 | `starts`, `sizes`, `steps` | `[B, 3]` | `int32` | 起点、大小与非零步长 |
| 输出 | `y` | `[B, S0, S1, S2]` | 同 `x` | 抽取块 |
| 属性 | `mode`, `pad_value` | 标量 | `string`, `float` | `mode ∈ {"pad", "crop"}`，默认 `"pad"`、`0.0` |

- 规模约束：`B ∈ [1, 8]`、`D <= 65536`、`S <= 512`、`|step| ∈ [1, 64]`、`B·D0·D1·D2 <= 2²⁸`。
- 精度判据：纯搬运与常量填充，逐元素位精确（NaN 原样搬运）。

## 构建与测试

```bash
bash build.sh pde/mesugaki_Grok/body_slice_extract --soc=Ascend910B1 --test
python -m pytest -q pde/mesugaki_Grok/body_slice_extract/tests/test_body_slice_extract.py
```

## 验证记录与说明

- **已验证项**：
  - 赛事评测实卡（Ascend 910B4，CANN 9.0.0）：全部 15 组官方用例通过，覆盖负索引、负步长、`crop`/`pad` 越界、零尺寸/空输出、跨步、`NaN`、FP16 与多块大体积抽取（来源：第二届石油和化工行业人工智能创新大赛算子赛道 `BodySliceExtract` 获奖版本）。
  - 本仓形态验证：已在 WSL Linux + CANN 9.0.0 下通过 `bash build.sh pde/mesugaki_Grok/body_slice_extract --soc=Ascend910B1 --test` 与 `pytest` NumPy 参考单测。
- **未验证项（待真机环境补充）**：
  - 本仓 OPP `.run` 独立安装冒烟与 `examples/test_aclnn_body_slice_extract.cpp` 真机复跑尚未在无卡本机执行。
