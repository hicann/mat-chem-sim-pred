<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# MatterGen/GemNet 基本性能测量

> 当前范围（2026-12-28）：正式交付已调整为 safe4，`mattergen_get_triplets` 不属于当前公开算子。下文数据均保留为移除前的历史测量，不构成 safe4 移除后的重新验证；当前复现命令仅包含其余 4 个工程。

## 历史测量结果

首次测量日期：2026-12-23。性能测量时的代码为目标仓基线 `f896c448d8988dd0cedfc4c98d6b2000583de68c` 加当时的 5 个 MatterGen 变更目录；后续同步到 `f328d1ab8b5546af8f11ec5183351aa2cde7dcf9`，当前范围已在此基础上调整为 safe4。`mattergen_sorted_csr_triplet_enumerate` 在命名调整后于 2026-12-24 复测并更新下表，其余三项仍为 2026-12-23 的结果。环境为 Linux aarch64、CANN 8.5.2、驱动/npu-smi 25.5.1、`Ascend910_9392`、Python 3.11.18、PyTorch 2.10.0+cpu、torch-npu 2.10.0.post4，使用逻辑设备 0 和 `TASK_QUEUE_ENABLE=2`。

下表是**新增功能/首次适配的代表性基本测量**，不是正式性能发布。每个用例先与独立 golden 对拍，预热 5 次，再连续调用 20 次；结果为 host wall time 的算术平均值。没有设置同口径 eager/CPU 基线，不计算或宣称加速比。

| 公开 Torch 接口 | 合成输入规模与 dtype | seed | `resident_e2e` |
| --- | --- | ---: | ---: |
| `reorder_symmetric_edges_fused` | `E=4096, images=64`；边索引 int64，边属性 FP32 | 7077 | **0.7955 ms/call** |
| `sorted_triplets_fused` | `q_count=2048, rows=64`；CSR/query int64 | 9200 | **2.3887 ms/call** |
| `ragged_dense_scatter` | `T=2048, E=64, K=32, C=64`；随机唯一全密度目标，src FP32 | 20261222 | **0.06870 ms/call** |
| `gather_ragged_dense` | `T=2048, E=64, K=32, C=64`；随机全密度目标，src FP32 | 20261222 | **0.07763 ms/call** |

这些数值只覆盖上述合成输入和本机环境，不能外推到其他 SOC、输入规模或端到端 MatterGen 模型。

## 计时口径

- 计时范围为 `resident_e2e`：输入已在 Device，使用 `time.perf_counter()` 统计连续公开 `torch.ops.npu` 调用，并在计时首尾执行 `torch.npu.synchronize()`。
- 区间包含输出分配、公开 Torch 封装、direct kernels；两个动态图构造算子还包含其内部的设备实际计数 host readback。ragged/gather 不在计时循环内回读输出。
- 输入生成、输入 H2D、golden/reference、正确性结果 D2H 和预热均在计时区间外。每次性能运行先用同一输入完成至少一次正确性对拍。
- 本轮未分别测量 `kernel/event_compute`、`cold_e2e` 或公开 ACLNN/OPP 性能，不把 Torch direct 数据写成这些口径的结论。
- `--perf` 只执行代表性用例的对拍与计时；完整正确性回归仍通过不带 `--perf` 的默认入口运行。

## 复现命令

先激活匹配的 CANN/PyTorch/torch-npu 环境，从目标仓根目录执行。构建目录位于仓外，不需要模型、`.pt`、历史日志或预编译库：

```bash
ops=(
  mattergen_reorder_symmetric_edges
  mattergen_sorted_csr_triplet_enumerate
  mattergen_ragged_dense_scatter
  mattergen_gather_ragged_dense
)
for op in "${ops[@]}"; do
  cmake -S "md/$op" -B "/tmp/mattergen-torch-$op" \
    -DMATTERGEN_BUILD_TORCH=ON -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$(command -v python)" || break
  cmake --build "/tmp/mattergen-torch-$op" -j2 || break
done

export ASCEND_RT_VISIBLE_DEVICES=0 TASK_QUEUE_ENABLE=2
for op in "${ops[@]}"; do
  python "md/$op/scripts/test_torch.py" \
    --lib "/tmp/mattergen-torch-$op/lib${op}_ops.so" || break
  python "md/$op/scripts/test_torch.py" \
    --lib "/tmp/mattergen-torch-$op/lib${op}_ops.so" \
    --perf --warmup 5 --iterations 20 || break
done
```

性能模式输出单行 JSON，包含 `op`、`shapes`、`config`、`dtype`、`warmup`、`iterations`、`timing` 和 `ms_per_call`，便于复核原始结果。

## 原工程历史记录

以下数据仅用于说明优化动机，来自原 direct-invoke 工程的 README；输入、代码版本和计时边界与上表不完全相同，不与本轮结果计算加速比：

| 原接口 | 原记录的代表形状 | 原环境结果 | 注意事项 |
| --- | --- | --- | --- |
| `reorder_symmetric_edges_fused` | 4 样本，E≈2450 | 3.17 ms → 0.46 ms | 原 Ascend 910C direct-invoke 微基准 |
| `get_triplets_fused` | T≈120k | 5.12 ms → 0.38 ms | 组内顺序变化可影响后续浮点归约 |
| `ragged_dense_scatter` | 102638×7，E=2096，K=54 | 0.579 ms → 0.051 ms | FP32，同形状 device-synced A/B |
| `ragged_dense_scatter` | 102638×64，E=2096，K=54 | 0.559 ms → 0.058 ms | FP32，同形状 device-synced A/B |
| `gather_ragged_dense` | `[E,64] -> [E,K,64]` 热点 | 0.631 ms → 0.098 ms | 与原 index + ragged 路径比较，限对齐 FP32 |

原工程 `.pt`、日志、模型和预编译库不属于本贡献目录。其他 SOC、公开图模式和正式 ACLNN/OPP 性能仍未测量。
