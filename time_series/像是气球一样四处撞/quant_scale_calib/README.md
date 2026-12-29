<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# QuantScaleCalib (`time_series/像是气球一样四处撞/quant_scale_calib`)

## 功能说明

`QuantScaleCalib` 面向时序基座模型、振动诊断与流程工业软测量模型的后训练整型部署（PTQ），在单次核内完成逐通道统计归约、缩放因子 `scale` 与零点 `zp` 标定，以及 `float32 -> int8` 饱和四舍六入五成双编码。

- **输入**：
  - `x[..., C]`：`float32`（`ND`，`ndim >= 1`，最后一维为通道维 `1 <= C <= 8192`，总元素数 `<= 2^26`）。
- **输出**：
  - `scale[C]`：`float32`，每通道正有限缩放因子。
  - `zp[C]`：`int32`，每通道零点（`mode 0/2/3` 恒为 `0`，`mode 1` 按区间扩展到零推导并夹取到 `[qmin, qmax]`）。
  - `q[..., C]`：`int8`，与 `x` 同形状的整型量化编码；`NaN` 位置固定编码为 `0`，全 `NaN` 通道输出 `scale = 1, zp = 0, q = 0`。
- **属性**：
  - `mode`（`int`，默认 `0`）：`0` 极值对称、`1` 极值非对称（区间扩展到零）、`2` 精确线性插值双侧分位数对称、`3` 2 的整数次幂对称。
  - `qmin`（`int`，默认 `-128`）、`qmax`（`int`，默认 `127`）：整型量化范围（`-128 <= qmin < qmax <= 127` 且 `qmax >= 1`）。
  - `percentile`（`float`，默认 `99.99`）：`mode = 2` 的双侧裁剪百分位，取值 `[50, 100)`。

## 实现与优化要点

- **纯 AIV 核与双路由**（`KERNEL_TYPE_AIV_ONLY`）：
  - `kPathWide64`：当 `C >= 64`、`C % 64 == 0` 且 `mode != 2` 时，按 64 通道块（64B `int8` 行对齐，无跨核 cacheline 伪共享）多核并行完成 UB 分块统计与量化写回。
  - `kPathGeneral`：通用路径按 `1024` 通道分片控制片上 UB 占用在 `64 KiB` 内，支持任意非对齐通道、`NaN` 过滤、四舍六入五成双编码及 `mode = 2` 精确 32 位 IEEE 754 位基数顺序统计量选择（无直方图或采样近似）。

## 构建与验证

```bash
# 1. 仓库契约与独立 Python 参考测试（无需 CANN / NPU）
python3 -m pytest tests/ut time_series/像是气球一样四处撞/quant_scale_calib/tests -q

# 2. 常规构建与 CTest
MATCHEM_REQUIRE_CANN=1 bash build.sh time_series/像是气球一样四处撞/quant_scale_calib --soc=Ascend910B1 --test --ut=auto

# 3. OPP 打包与隔离实机冒烟验证
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 --package-out=/tmp/qsc_opp time_series/像是气球一样四处撞/quant_scale_calib
bash scripts/verify_opp_package.sh /tmp/qsc_opp /tmp/qsc_install 0
```

## 实机验证回执（Ascend 910B3 / CANN 9.2.1）

| 检查项 | 结果 | 详情 |
| --- | --- | --- |
| 契约与参考单测 | `72 passed, 1 skipped` | `python3 -m pytest tests/ut time_series/像是气球一样四处撞/quant_scale_calib/tests -q` |
| 常规构建与直接示例 | `passed` | `MATCHEM_REQUIRE_CANN=1 bash build.sh time_series/像是气球一样四处撞/quant_scale_calib --soc=Ascend910B1 --test --ut=auto`；`test_aclnn_quant_scale_calib` 通过 |
| OPP 产包 | `passed` | `quant_scale_calib_custom_opp_ubuntu_aarch64.run`，`sha256=3544f4107c53feae88206d8774dc6c229fc0c7d62576e9063ac3426ab88bac1e` |
| 隔离安装与 ACLNN 冒烟 | `install=passed, smoke=passed` | `verify_opp_package.sh` 在实机 NPU 上验证全部量化标定模式与编码结果通过 |
