<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# MACE 算子代表性性能测量（历史记录）

测量日期：2026-12-18。环境为 aarch64、CANN 8.5.2、Python 3.11、PyTorch 2.10.0、torch-npu 2.10.0.post4，使用 `ascend910_93` 兼容配置。以下结果仅描述本次环境，不能外推为 `Ascend910C` 或其他 SOC 的性能结论。

## 计时口径

- 浮点输入和输出为 FP32，索引及稀疏表为 INT32；输入和预先构造的表在计时前常驻 Device。
- 预热和计时之间只在计时边界同步，不包含输入生成、输入 H2D、结果 D2H 或 reference 计算。
- PBC 包含公开 Torch 调用、mask → emit → expand 和输出分配。
- Scatter 包含公开前向及 CSR 构建；其 eager 对照使用相同输入、dtype、计时边界和迭代次数。
- SMA backward 包含完整 edge → sender；组合路径还包含 scatter forward。
- SCG 包含 gen-A → sparse-mm → tail2，不包含 `xt/xtm` 或稀疏表创建。
- SC backward 包含公开 Torch 调用、输入转置和 Prepare → A → B。
- 除 Scatter 外，其余路径没有同口径 eager 基线，只报告基本测量，不计算或宣称加速比。

| 路径 | 代表规模与配置 | 预热 / 计时 | 计时范围 | 本次结果 |
|---|---|---:|---|---:|
| PBC neighbor list | `N=512, graphs=2, shifts=27, e_max=3538432` | 3 / 20 | mask → emit → expand，含输出分配 | **0.200 ms/call** |
| Scatter forward | `N=49972, E=924148` | 3 / 10 | 公开前向及 CSR 构建 | **12.28 ms/layer**；等价 eager 链 **89.06 ms/layer**，同口径比值 **7.25×** |
| SMA backward，CSR 自建 | `N=49972, E=924148` | 3 / 10 | edge → sender 和 CSR 构建 | **29.19 ms/layer** |
| SMA backward，CSR 复用 | 同上 | 3 / 10 | edge → sender | **26.00 ms/layer** |
| Scatter forward + SMA backward，CSR 复用 | 同上 | 3 / 10 | Scatter 前向和 SMA 反向 | **38.18 ms/layer** |
| SCG forward | `N=49972, VT=768` | 3 / 20 | gen-A → sparse-mm → tail2 | **21.28 ms/call** |
| SC backward | `N=49972, McA=640, McB=896` | 3 / 20 | 输入转置和 Prepare → A → B | **17.15 ms/call** |

## 复现命令

从仓库根目录执行。先激活匹配的 CANN/PyTorch/torch-npu 环境；常规构建默认关闭 Torch 集成，需要为以下五个目录分别启用：

```bash
for op in mace_pbc_radius_neighbor_list mace_scatter_mul_add mace_sma_bwd mace_sc_sparse_cg mace_sc_bwd; do
  cmake -S "md/$op" -B "md/$op/build" \
    -DMACE_BUILD_TORCH=ON -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$(command -v python)" || break
  cmake --build "md/$op/build" -j2 || break
done
```

再分别执行正确性和性能脚本：

```bash
python md/mace_pbc_radius_neighbor_list/scripts/test_torch.py
python md/mace_pbc_radius_neighbor_list/scripts/test_torch.py --perf

python md/mace_scatter_mul_add/tests/smoke_torch_binding_npu.py --perf
python md/mace_sma_bwd/scripts/test_torch.py --perf

export MACE_MODEL_PATH=/path/to/authorized/MACE-OFF23_small.model
python md/mace_sc_sparse_cg/scripts/test_torch.py
python md/mace_sc_sparse_cg/scripts/test_torch.py --mode perf
python md/mace_sc_bwd/scripts/test_torch.py
python md/mace_sc_bwd/scripts/test_torch.py --perf
```

Scatter 性能脚本同时执行正确性检查；SCG 和 SC backward 的性能模式只计时。SMA 的 forward + backward 测量还需要按 Scatter README 单独构建其 integration。真实模型只从仓外授权路径读取；模型、CIF、运行日志和历史原始性能 JSON 不属于交付内容。
