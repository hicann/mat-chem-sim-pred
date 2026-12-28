<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# fft3d_batch_complex

## 1. 功能与工业应用场景

`Fft3dBatchComplex` 面向三维傅里叶神经算子（3D FNO）、流体/传热谱方法代理求解器与分子动力学 PME 长程静电频域求解，对批量三维复数网格张量 `x[B, Nx, Ny, Nz, 2]`（末维为实部/虚部）沿 `axes_mask` 指定的空间轴子集执行正/逆离散傅里叶变换（支持 `backward` / `forward` / `ortho` 归一化）。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `x` | `[B, Nx, Ny, Nz, 2]` | `float32` | `ND` | 批量 3D 复数输入（`[...,0]=re`, `[...,1]=im`） |
| Attr | `inverse` | scalar | `bool` | — | `false`: 正变换 FFT，`true`: 逆变换 IFFT |
| Attr | `norm_mode` | scalar | `int64` | — | `0`: backward、`1`: forward、`2`: ortho |
| Attr | `axes_mask` | scalar | `int64` | — | 3-bit 轴掩码（bit0=`Nx`, bit1=`Ny`, bit2=`Nz`，`7`=全 3D） |
| Output | `y` | `[B, Nx, Ny, Nz, 2]` | `float32` | `ND` | 变换结果 |

支持芯片：`Ascend910B1` / `Ascend910B` 系列（内部采用 `MIX_AIC_1_1` + `MIX_AIC_1_2` 双 TilingKey，覆盖微规模、4³/8³ 专用核、135 点 PFA、64³ Cube/48×64×80 Slab 与任意素数/合数维通用核）。

## 3. 构建、测试与 OPP 验证

参考基准实现位于 `tests/test_fft3d_batch_complex.py`。在仓根执行：

```bash
op=pde/fft3d_batch_complex
soc=Ascend910B1
export MATCHEM_REQUIRE_CANN=1
bash build.sh "$op" --soc="$soc" --test --ut=required -j4
(cd "$op" && python3 -m pytest tests -q)
work=$(mktemp -d)
bash build.sh --package --package-require-all --framework=tf --soc="$soc" --package-out="$work/pkg" "$op"
bash scripts/verify_opp_package.sh "$work/pkg" "$work/install" 0
```

## 4. 实机验证记录

- 验证环境：Linux aarch64 / Ascend 910B4（device `0`，编译目标 `--soc=Ascend910B1`）/ CANN `9.2.2`
- 仓级门禁：`ruff check --isolated --select E9,F`、`python3 -m compileall -q`、`python3 -m pytest tests/ut -q`（`68 passed, 1 skipped`）通过
- 算子构建与测试：`MATCHEM_REQUIRE_CANN=1 bash build.sh pde/fft3d_batch_complex --clean --soc=Ascend910B1 --test --ut=required -j4` 与 `(cd pde/fft3d_batch_complex && python3 -m pytest tests -q)`（`5 passed`）通过
- OPP 打包与实机烟测：`fft3d_batch_complex_custom_opp_ubuntu_aarch64.run`（SHA-256: `41452dc84e08faf898c03a2af030ed8067d32b86fb1f5aa2a1afdc5e3b6cab94`），`install=passed`、`smoke=passed`（8 组 ACLNN 用例覆盖 `MIX_AIC_1_1` 专核与 `MIX_AIC_1_2` 通用/部分轴正逆变换及 `backward`/`forward`/`ortho` 归一化）
- 未测试芯片：`Ascend910C`、`Ascend950PR_9579`（仅完成 `Ascend910B1` / 910B4 实机验证）
