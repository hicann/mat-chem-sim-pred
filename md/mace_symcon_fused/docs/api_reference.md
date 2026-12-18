<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# API Reference

## Host API

```cpp
uint64_t aclnnMaceSymconFusedForwardGetWorkspaceSize(int64_t numRows, int64_t nElem, int64_t dOut);

int32_t aclnnMaceSymconFusedForward(
    void* xt, void* eoff, void* a, void* out,
    int64_t numRows, int64_t nElem, int64_t dOut,
    void* workspace, uint64_t workspaceSize, void* stream);

uint64_t aclnnMaceSymconFusedBackwardGetWorkspaceSize(int64_t numRows, int64_t nElem, int64_t dOut);

int32_t aclnnMaceSymconFusedBackward(
    void* xt, void* gradOut, void* eoff, void* a, void* gradXt,
    int64_t numRows, int64_t nElem, int64_t dOut,
    void* workspace, uint64_t workspaceSize, void* stream);
```

所有数据张量都是设备上的连续内存：

| 张量 | dtype | 元素数 |
|---|---|---|
| `xt` / `gradXt` | float32 | `16 * numRows * 128` |
| `eoff` | int32 | `nElem + 1` |
| `a` | float32 | `nElem * dOut * 968 * 8 * 128` |
| `out` / `gradOut` | float32 | `numRows * dOut * 128` |

- **workspace**：`GetWorkspaceSize` 返回 64 字节（32 字节对齐的 tiling）。调用方必须保证
  workspace 在 stream 同步之前不被释放或改写。
- **返回值**：成功返回 `ACL_SUCCESS`（0），否则返回 ACL 错误码。
- **错误条件**（`ACL_ERROR_INVALID_PARAM`）：`stream` 或 `workspace` 为空；`workspaceSize` 小于
  `GetWorkspaceSize` 的返回值；任一指针为空、互相别名或与 workspace 相同；`numRows` 不在
  `[1, INT32_MAX]`、`nElem` 不在 `[1, 63]`、`dOut` 不是 1 或 3。tiling 暂存或拷贝失败时返回相应的
  ACL 错误码。

`eoff` 的内容（每个元素的行范围）只能由内核读取，它必须从 0 单调递增到 `numRows`。

## PyTorch 绑定

`integration/torch_binding.py` 用 ctypes 加载 `libmace_symcon_fused_host.so`，注册两个自定义算子：

```python
cann_prediction::mace_symcon_fused_forward(xt, eoff, a) -> Tensor
cann_prediction::mace_symcon_fused_backward(xt, grad_out, eoff, a) -> Tensor
```

先调用 `torch_binding.configure(build_dir)`。Host API 需要的尺寸从张量形状推导。算子在
`torch.npu.current_stream()` 上发射，输入、输出和 workspace 都 `record_stream` 到该 stream。绑定会拒绝
非 NPU、非连续、dtype 或形状不符的张量。

## MACE 适配

`integration/module.py` 提供 `FusedSymcon`（与 MACE `SymmetricContraction` 同签名：`()(x, y)`）：

```python
from integration.module import replace_symcons

n = replace_symcons(model, "npu:0")  # 替换所有 EquivariantProductBasisBlock 的对称收缩
```

- `plan_from_contraction(contraction)`：从 MACE `Contraction` 读 U 矩阵和权重，构造系数张量
  （在 CPU 上用 fp64 计算，再转 fp32）。
- `fused_symcon(sc, device)`：为一个 `SymmetricContraction` 返回 `FusedSymcon`；不支持时记录日志并返回 `None`。
- `replace_symcons(model, device)`：替换所有 `EquivariantProductBasisBlock.symmetric_contractions`，
  返回替换数。
- `FusedSymcon.forward` 内部按 `y`（one-hot 节点属性）把行按元素排序、按分量优先重排，调用融合算子，
  再按原顺序还原；反向同理。排序每次前向做一次，结果随计算图保存，供反向使用。
- `dispatch.supports(...)` 守卫要求 NPU、float32、连续、形状符合契约，否则 `FusedSymcon.forward`
  抛出 `TypeError`，由调用方回退到 MACE。
