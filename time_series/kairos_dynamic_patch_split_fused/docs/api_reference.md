# API Reference — `KairosDynamicPatchSplitFused`

## Public Symbols

| Role | Symbol |
| :--- | :--- |
| OpDef Class (`msopgen`) | `KairosDynamicPatchSplitFused` |
| Host Direct-Launch C ABI | `aclnnKairosDynamicPatchSplitFused` |
| Ascend C Kernel Entry | `kairos_dynamic_patch_split_fused_kernel` |
| Tiling POD | `KairosDynamicPatchSplitFusedTiling` |

## C ABI Signature

```cpp
#include "kairos_dynamic_patch_split_fused_host.h"

extern "C" int32_t aclnnKairosDynamicPatchSplitFused(
    void* x,
    void* mask,
    void* size,
    void* weights,
    void* indices,
    void* to_divide,
    void* x_output,
    void* mask_output,
    void* size_output,
    void* weights_output,
    void* indices_output,
    int64_t batch,
    int64_t input_patches,
    int64_t output_patches,
    int64_t patch_size,
    int64_t experts,
    void* stream);
```

## Tensor Specification

| Name | Direction | Dtype | Shape | Layout |
| :--- | :--- | :--- | :--- | :--- |
| `x` | Input | `float32` | `[B, P_in, S]` | `ND` (contiguous) |
| `mask` | Input | `float32` | `[B, P_in, S]` | `ND` (contiguous) |
| `size` | Input | `int64` | `[B, P_in]` | `ND` (contiguous) |
| `weights` | Input | `float32` | `[B, P_in, E]` | `ND` (contiguous) |
| `indices` | Input | `int64` | `[B, P_in, E]` | `ND` (contiguous) |
| `to_divide` | Input | `uint8` | `[B, P_in]` | `ND` (contiguous) |
| `x_output` | Output | `float32` | `[B, P_out, S]` | `ND` (contiguous) |
| `mask_output` | Output | `float32` | `[B, P_out, S]` | `ND` (contiguous) |
| `size_output` | Output | `int64` | `[B, P_out]` | `ND` (contiguous) |
| `weights_output` | Output | `float32` | `[B, P_out, E]` | `ND` (contiguous) |
| `indices_output` | Output | `int64` | `[B, P_out, E]` | `ND` (contiguous) |

## Error Conditions

| Condition | Return Code |
| :--- | :--- |
| Any input/output pointer or `stream` is `nullptr` | `ACL_ERROR_INVALID_PARAM` |
| `B ∉ [1, 4096]`, `P_in ∉ [1, 512]`, or `P_out ∉ [P_in, 2 * P_in]` | `ACL_ERROR_INVALID_PARAM` |
| `S ∉ [8, 256]`, `S % 8 != 0`, or `E ∉ [1, 8]` | `ACL_ERROR_INVALID_PARAM` |
| `B * P_out * S > INT32_MAX` | `ACL_ERROR_INVALID_PARAM` |
