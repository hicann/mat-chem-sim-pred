<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Fft3dBatchComplex (`pde/像是气球一样四处撞/fft3d_batch_complex`)

## 功能说明

`Fft3dBatchComplex` 对交错复数三维体数据 `x[B, Nx, Ny, Nz, 2]`（`float32`）执行非原地（不修改输入）的正向或逆向离散傅里叶变换，支持 `backward` / `ortho` 归一化、任意轴子集 `axes_mask` 以及非 2 的幂长度（如 `96`, `135`, `243`）。

- **输入**：`x[B, Nx, Ny, Nz, 2]`（`float32`, `ND`），末维为交错实部/虚部。
- **输出**：`y[B, Nx, Ny, Nz, 2]`（`float32`, `ND`），与输入同形状且不与输入缓冲区重叠。
- **属性**：
  - `inverse`（`bool`，默认 `false`）：正向或逆向变换。
  - `norm_mode`（`int`，默认 `0`）：`0` 为 `backward`，`1` 为 `ortho`。
  - `axes_mask`（`int`，默认 `7`）：bit0=`Nx`, bit1=`Ny`, bit2=`Nz`，取值 `[1, 7]`。

## 实现与优化要点

- **2 的幂 Radix-2 Cooley-Tukey + 非 2 的幂 Bluestein Chirp-Z**：纯 AIV 核（`KERNEL_TYPE_AIV_ONLY`）对 2 的幂长度走片上 UB 迭代蝶形 FFT；对非 2 的幂长度（如 `135 = 27x5`, `243 = 3^5`, `48`, `80`, `96`）采用 Bluestein 算法结合精确整数取模 `(k*k) % (2*N)` 与双字 Cody-Waite `pi` 角度归约，绝不使用补零近似。
- **单次合并归一化与输入只读保证**：通过 `y` / `workspace` 乒乓存储多轴中间结果，`x` 全程只读，归一化系数仅在最后一个选中轴执行一次乘法。

## 构建与验证

```bash
# 1. 仓库契约与独立 Python 参考测试（无需 CANN / NPU）
python3 -m pytest tests/ut pde/像是气球一样四处撞/fft3d_batch_complex/tests -q

# 2. 常规构建与 CTest
MATCHEM_REQUIRE_CANN=1 bash build.sh pde/像是气球一样四处撞/fft3d_batch_complex --soc=Ascend910B1 --test --ut=auto

# 3. OPP 打包与隔离实机冒烟验证
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 --package-out=/tmp/fft3d_opp pde/像是气球一样四处撞/fft3d_batch_complex
bash scripts/verify_opp_package.sh /tmp/fft3d_opp /tmp/fft3d_install 0
```

## 实机验证回执（Ascend 910B3 / CANN 9.2.1）

| 检查项 | 结果 | 详情 |
| --- | --- | --- |
| 契约与参考单测 | `71 passed, 1 skipped` | `python3 -m pytest tests/ut pde/像是气球一样四处撞/fft3d_batch_complex/tests -q` |
| 常规构建与直接示例 | `passed` | `MATCHEM_REQUIRE_CANN=1 bash build.sh pde/像是气球一样四处撞/fft3d_batch_complex --soc=Ascend910B1 --test --ut=auto`；`test_aclnn_fft3d_batch_complex` 通过 |
| OPP 产包 | `passed` | `fft3d_batch_complex_custom_opp_ubuntu_aarch64.run`，`sha256=b0e6c26cd7a6bd68a7ca00d0e2e838a84458e69b68102a79258d835aa450e4c8` |
| 隔离安装与 ACLNN 冒烟 | `install=passed, smoke=passed` | `verify_opp_package.sh` 在实机 NPU 上验证 `4x4x4`、`135` 非 2 幂 `ortho`、子集轴逆变换、`1e-4` 小幅值与 `1e3` 大幅值且输入只读全部通过 |
