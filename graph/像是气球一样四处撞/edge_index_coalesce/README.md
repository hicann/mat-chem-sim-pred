<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# EdgeIndexCoalesce (`graph/像是气球一样四处撞/edge_index_coalesce`)

## 功能说明

`EdgeIndexCoalesce` 将有向边表 `(src, dst)` 及可选边特征 `attr` 按键 `(src, dst)` 的字典序稳定排序去重，输出合并后的边索引 `(out_src, out_dst)`、按原边索引升序累加后的边特征 `out_attr` 以及每条输入边到输出组的逆映射 `inverse`。

- **输入**：
  - `src[K]`、`dst[K]`：`int32`（`ND`），源/目标节点索引（`[0, num_nodes)`）。
  - `attr[K, d]`：`float32`（`ND`），边特征；无特征时可传 `d = 0`。
- **输出**：
  - `out_src[K']`、`out_dst[K']`：`int32`（`ND`），按 `(src, dst)` 字典序升序排列的唯一边。
  - `out_attr[K', d]`：`float32`（`ND`），同组边特征按原索引升序累加。
  - `inverse[K]`：`int32`（`ND`），满足 `out_src[inverse[k]] == src[k]` 且 `out_dst[inverse[k]] == dst[k]`。
- **属性**：
  - `num_nodes`（`int`，必填）：节点上界，范围 `[1, 1048576]`。

## 实现与优化要点

- **零 `num_nodes^2` 稠密表，64 位语义稳定基数排序**：纯 AIV 核（`KERNEL_TYPE_AIV_ONLY`）对 `(src, dst)` 执行 10-bit LSD 稳定基数排序（`num_nodes <= 1024` 仅 2 趟，更大 `num_nodes` 自动扩展至 4 趟覆盖 `2^20` 节点空间），避免 32 位键溢出与 `4.4 TB` 稠密键表。
- **两档路由与严格升序特征归约**：`K <= 4096` 全流程片上 UB 完成排序与逆映射；`K > 4096` 流式走 GM 工作区乒乓缓冲；所有同组特征严格按稳定排序保留的原始输入索引升序累加，完整支持 `K=0`、全唯一、全重复、自环及 `d=0/256`。

## 构建与验证

```bash
# 1. 仓库契约与独立 Python 参考测试（无需 CANN / NPU）
python3 -m pytest tests/ut graph/test_msopgen_contract.py graph/像是气球一样四处撞/edge_index_coalesce/tests -q

# 2. 常规构建与 CTest
MATCHEM_REQUIRE_CANN=1 bash build.sh graph/像是气球一样四处撞/edge_index_coalesce --soc=Ascend910B1 --test --ut=auto

# 3. OPP 打包与隔离实机冒烟验证
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 --package-out=/tmp/eic_opp graph/像是气球一样四处撞/edge_index_coalesce
bash scripts/verify_opp_package.sh /tmp/eic_opp /tmp/eic_install 0
```

## 实机验证回执（Ascend 910B3 / CANN 9.2.1）

| 检查项 | 结果 | 详情 |
| --- | --- | --- |
| 契约与参考单测 | `109 passed, 1 skipped` | `python3 -m pytest tests/ut graph/test_msopgen_contract.py graph/像是气球一样四处撞/edge_index_coalesce/tests -q` |
| 常规构建与直接示例 | `passed` | `MATCHEM_REQUIRE_CANN=1 bash build.sh graph/像是气球一样四处撞/edge_index_coalesce --soc=Ascend910B1 --test --ut=auto`；`test_aclnn_edge_index_coalesce` 通过 |
| OPP 产包 | `passed` | `edge_index_coalesce_custom_opp_ubuntu_aarch64.run`，`sha256=7a09ba7fe5e3c1a0ca775fc50b1077b065468a8bdfc4d0e30186dee69f8632cc` |
| 隔离安装与 ACLNN 冒烟 | `install=passed, smoke=passed` | `verify_opp_package.sh` 在实机 NPU 上验证基础合并、空输入、`num_nodes=2^20` 稀疏键与零属性维全部通过 |
