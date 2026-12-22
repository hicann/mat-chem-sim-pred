# API Reference — `KairosPatchMetadataExpandFused`

## Public Symbols

| Role | Symbol |
| :--- | :--- |
| OpDef Class (`msopgen`) | `KairosPatchMetadataExpandFused` |
| Host Direct-Launch C ABI | `aclnnKairosPatchMetadataExpandFused` |
| Ascend C Kernel Entry | `kairos_patch_metadata_expand_fused_kernel` |
| Tiling POD | `KairosPatchMetadataExpandFusedTiling` |

## C ABI Signature

```cpp
#include "kairos_patch_metadata_expand_fused_host.h"

extern "C" int32_t aclnnKairosPatchMetadataExpandFused(
    void* parent_mapping,
    void* position_mapping,
    void* routing_levels,
    void* to_divide,
    void* output_parent,
    void* output_position,
    void* output_routing,
    int64_t batch,
    int64_t input_patches,
    int64_t output_patches,
    void* stream);
```

## Tensor Specification

| Name | Direction | Dtype | Shape | Layout |
| :--- | :--- | :--- | :--- | :--- |
| `parent_mapping` | Input | `int64` | `[B, P_in]` | `ND` (dense contiguous) |
| `position_mapping` | Input | `int64` | `[B, P_in, 2]` | `ND` (dense contiguous) |
| `routing_levels` | Input | `int64` | `[B, P_in]` | `ND` (dense contiguous) |
| `to_divide` | Input | `uint8` | `[B, P_in]` | `ND` (dense contiguous) |
| `output_parent` | Output | `int64` | `[B, P_out]` | `ND` (dense contiguous) |
| `output_position` | Output | `int64` | `[B, P_out, 2]` | `ND` (dense contiguous) |
| `output_routing` | Output | `int64` | `[B, P_out]` | `ND` (dense contiguous) |

## Error Conditions

| Condition | Return Code |
| :--- | :--- |
| Any input/output pointer or `stream` is `nullptr` | `ACL_ERROR_INVALID_PARAM` |
| `B ∉ [1, 4096]` or `P_in ∉ [1, 256]` | `ACL_ERROR_INVALID_PARAM` |
| `P_out < P_in` or `P_out > min(2 * P_in, 512)` | `ACL_ERROR_INVALID_PARAM` |
| `B * P_out * 2 > INT32_MAX` | `ACL_ERROR_INVALID_PARAM` |
