<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# bucket_pack_mask

## 1. 功能与工业应用场景

`BucketPackMask` 面向工业变长多变量时间序列批量打包与掩码构造：根据每个样本长度 `offsets[b+1] - offsets[b]` 将变长拼接序列 `seqs[L_tot, C]` 按升序桶边界 `boundaries` 归入非空长度桶，打包为规整张量 `packed[G, cap, C]`（空位填 `pad_value`），并同步输出有效位置掩码 `mask[G, cap]`、样本逆映射 `inverse[B]` 及各桶有效长度 `caps[G]`。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `seqs` | `[L_tot, C]` | `float32`, `float16` | `ND` | 拼接后的变长序列 |
| Input | `offsets` | `[B + 1]` | `int32` | `ND` | CSR 风格序列起始偏移 |
| Attr | `boundaries` | `list_int` | `int64[]` | — | 升序桶长度上界 |
| Attr | `pad_value`, `num_groups`, `cap` | scalar | `float`, `int64`, `int64` | — | 填充值、非空桶数 `G` 与桶容量 `cap` |
| Output | `packed` | `[G, cap, C]` | 同 `seqs` | `ND` | 打包后的定长桶张量 |
| Output | `mask` | `[G, cap]` | `uint8` | `ND` | `1` 有效 / `0` 填充 |
| Output | `inverse` | `[B]` | `int32` | `ND` | 样本在打包张量中的起始线性槽位（丢弃为 `-1`） |
| Output | `caps` | `[G]` | `int32` | `ND` | 各非空桶实际填充行数 |

精度要求：纯数据重排/填充，`packed` 满足 `max_abs_err = 0.0`，`mask`/`inverse`/`caps` 精确一致。支持芯片：`Ascend910B1` / `Ascend910B` 系列。

## 3. 构建、测试与 OPP 验证

参考基准实现位于 `tests/test_bucket_pack_mask.py`。在仓根执行：

```bash
op=time_series/bucket_pack_mask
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
- 算子构建与测试：`MATCHEM_REQUIRE_CANN=1 bash build.sh time_series/bucket_pack_mask --clean --soc=Ascend910B1 --test --ut=required -j4` 与 `(cd time_series/bucket_pack_mask && python3 -m pytest tests -q)`（`4 passed`）通过
- OPP 打包与实机烟测：`bucket_pack_mask_custom_opp_ubuntu_aarch64.run`（SHA-256: `04f2b7eeac2679761543608184165ecae85d9f2130bdc356161b2b336496ff7f`），`install=passed`、`smoke=passed`（5 组 ACLNN 零误差用例覆盖 `two_bkt_u32`、`ident_small`、`one_drop_u32`、`multi_bkt_u32` 与通用回退路径，4 个输出张量全量核对）
- 未测试芯片：`Ascend910C`、`Ascend950PR_9579`（仅完成 `Ascend910B1` / 910B4 实机验证）
