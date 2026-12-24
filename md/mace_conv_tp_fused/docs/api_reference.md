<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# API Reference

## Host API

```cpp
uint64_t aclnnMaceConvTpFusedForwardGetWorkspaceSize(
    int64_t numEdges, int64_t dimIn1, int64_t dimOut,
    int64_t nPaths, int64_t ytLen, int64_t nIdx);

int32_t aclnnMaceConvTpFusedForward(
    void* x, void* yt, void* w, void* plan, void* idx, void* out,
    int64_t numEdges, int64_t dimIn1, int64_t dimOut,
    int64_t nPaths, int64_t ytLen, int64_t nIdx,
    void* workspace, uint64_t workspaceSize, void* stream);

uint64_t aclnnMaceConvTpFusedBackwardGetWorkspaceSize(
    int64_t numEdges, int64_t dimIn1, int64_t dimOut,
    int64_t nPaths, int64_t ytLen, int64_t nIdx);

int32_t aclnnMaceConvTpFusedBackward(
    void* gradOut, void* x, void* yt, void* w, void* plan, void* idx,
    void* gradX, void* gradW, void* gradYt,
    int64_t numEdges, int64_t dimIn1, int64_t dimOut,
    int64_t nPaths, int64_t ytLen, int64_t nIdx,
    void* workspace, uint64_t workspaceSize, void* stream);
```

所有数据张量都是设备上的连续内存：

| 张量 | dtype | 元素数 |
|---|---|---|
| `x` / `gradX` | float32 | `numEdges * dimIn1` |
| `yt` / `gradYt` | float32 | `numEdges * ytLen` |
| `w` / `gradW` | float32 | `numEdges * nPaths * 128` |
| `out` / `gradOut` | float32 | `numEdges * dimOut` |
| `plan` | uint32 | 128 |
| `idx` | uint32 | `nIdx`（8 的倍数） |

`plan` 和 `idx` 的值都非负，PyTorch 绑定里以 `torch.int32` 张量传入，kernel 按无符号字读取。

- **workspace**：`GetWorkspaceSize` 返回 64 字节（32 字节对齐的 tiling）。调用方必须保证
  workspace 在 stream 同步之前不被释放或改写。
- **返回值**：成功返回 `ACL_SUCCESS`（0），否则返回 ACL 错误码。
- **错误条件**（`ACL_ERROR_INVALID_PARAM`）：`stream` 或 `workspace` 为空；`workspaceSize` 小于
  `GetWorkspaceSize` 的返回值；任一指针为空、互相别名或与 workspace 相同；
  `numEdges` 不在 `[1, INT32_MAX]`；`dimIn1` 不在 `[128, 768]`、`dimOut` 不在 `[128, 14336]`、
  `nPaths` 不在 `[1, 16]`、`ytLen` 不在 `[1, 336]`、`nIdx` 不等于 `4736 + 8 * ytLen + 8 * ceil(ytLen / 8) * 8`。
  tiling 暂存或拷贝失败时返回相应的 ACL 错误码。

`plan` 和 `idx` 必须由同一份 `reference.build_plan` 生成。kernel 在初始化工作缓冲区前核对计划表头、块描述和 Gather 偏移的范围，不一致时不写输出；设备上的拒绝不等同于 Host 返回错误码。

## PyTorch 绑定

`integration/torch_binding.py` 用 ctypes 加载 `libmace_conv_tp_fused_host.so`，注册两个自定义算子：

```python
cann_prediction::mace_conv_tp_fused_forward(x, yt, w, plan, idx, dim_out) -> Tensor
cann_prediction::mace_conv_tp_fused_backward(grad_out, x, yt, w, plan, idx) -> (Tensor, Tensor, Tensor)
```

先调用 `torch_binding.configure(build_dir)`。算子在 `torch.npu.current_stream()` 上发射，输入、输出和
workspace 都 `record_stream` 到该 stream。Host API 需要的六个尺寸从张量形状推导，只有 `dim_out` 由调用方
传入。绑定会拒绝非 NPU、非连续、dtype 或形状不一致的张量。

## e3nn 适配

`integration/module.py` 提供 `FusedConvTP`（与 e3nn `TensorProduct` 同签名：`()(x, y, weights)`）：

```python
from integration.module import replace_conv_tps

n = replace_conv_tps(model, "npu:0")  # 把模型里所有 conv_tp 换成融合算子
```

- `fused_conv_tp(tp, device)`：从 e3nn 模块读出 irreps 和路径，取 e3nn 的 Clebsch-Gordan 系数构造
  计划表；不支持时记录日志并返回 `None`。
- `replace_conv_tps(model, device)`：替换所有名为 `conv_tp` 且带 `instructions` 的子模块，返回替换数。
- `dispatch.supports(...)` 守卫要求 NPU、float32、连续、形状与计划表一致，否则 `FusedConvTP.forward`
  抛出 `TypeError`，由调用方回退到 e3nn。
