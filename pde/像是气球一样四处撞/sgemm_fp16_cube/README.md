<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# SgemmFp16Cube (`pde/像是气球一样四处撞/sgemm_fp16_cube`)

## 功能说明

`SgemmFp16Cube` 在昇腾 Cube 矩阵计算单元上通过 Dekker 双半精度拆分（`a = a_H + a_L`, `b = b_H + b_L`）与三次半精度乘、单精度累加实现单精度语义的批量矩阵乘法 `C = op(A) @ op(B)`，满足误差界 `||C - C_fp64||_F / ||C_fp64||_F <= 4 * sqrt(K) * 2^-24`。

- **输入**：
  - `a`：`float32`（`ND`），`transpose_a=false` 时形状 `[B, M, K]`，`true` 时 `[B, K, M]`。
  - `b`：`float32`（`ND`），`transpose_b=false` 时形状 `[B, K, N]`，`true` 时 `[B, N, K]`。
- **输出**：
  - `c[B, M, N]`：`float32`（`ND`）。
- **属性**：
  - `s_a`、`s_b`（`int`，默认 `11`，范围 `[0, 11]`）：缩放指数 `2^s_a`、`2^s_b`，防止 `1e-4` 输入的低位截断至次正规区间。
  - `transpose_a`、`transpose_b`（`bool`，默认 `false`）：逻辑转置标志。

## 实现与优化要点

- **异构 `KERNEL_TYPE_MIX_AIC_1_2` 流水线**：
  - **Vector 拆分阶段**：两个 AIV 子核并行执行 `A' = A * 2^s_a`, `B' = B * 2^s_b` 并拆分为高位/低位 FP16 张量 `(a_H, a_L)` 与 `(b_H, b_L)`（尾块补零且处理全部四种 `nn/nt/tn/tt` 转置布局）。
  - **Cube 乘加阶段**：通过核内 `mode=2` FFTS 同步唤醒 AIC，依次执行三次原生 FP16 `mad`（`a_H * b_H + a_H * b_L + a_L * b_H`）并在 FP32 L0C 累加器上完成累加，经 Fixpipe 写回 `c`。
  - **Vector 缩回阶段**：再次核内同步后两个 AIV 子核并行乘以 `2^-(s_a + s_b)` 得到最终单精度输出。

## 构建与验证

```bash
# 1. 仓库契约与独立 Python 参考测试（无需 CANN / NPU）
python3 -m pytest tests/ut pde/像是气球一样四处撞/sgemm_fp16_cube/tests -q

# 2. 常规构建与 CTest
MATCHEM_REQUIRE_CANN=1 bash build.sh pde/像是气球一样四处撞/sgemm_fp16_cube --soc=Ascend910B1 --test --ut=auto

# 3. OPP 打包与隔离实机冒烟验证
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 --package-out=/tmp/sgemm_opp pde/像是气球一样四处撞/sgemm_fp16_cube
bash scripts/verify_opp_package.sh /tmp/sgemm_opp /tmp/sgemm_install 0
```

## 验证记录

实机验证环境：Ascend 910B3（`npu-pool`，CANN `9.2.1`）。

- 参考实现与契约单测：`python3 -m pytest tests/ut pde/像是气球一样四处撞/sgemm_fp16_cube/tests -q` -> **74 passed, 1 skipped**
- 常规构建与直调示例：`MATCHEM_REQUIRE_CANN=1 bash build.sh pde/像是气球一样四处撞/sgemm_fp16_cube --soc=Ascend910B1 --test --ut=auto` & `test_aclnn_sgemm_fp16_cube` -> **passed**（`got=1.00024 ref=1.00024 diff=0`）
- OPP 打包：`sgemm_fp16_cube_custom_opp_ubuntu_aarch64.run`（`sha256=c9f1936f944e0156aeb3512a7977c05f8ac565a0cdaa2313e9c2286039bbcc98`）
- 隔离安装与 ACLNN 冒烟：`verify_opp_package.sh` -> **install=passed, smoke=passed**（覆盖 `k1_small`、`scale_1e-4`、`unaligned_tail`、`trans_nn/nt/tn/tt`）
