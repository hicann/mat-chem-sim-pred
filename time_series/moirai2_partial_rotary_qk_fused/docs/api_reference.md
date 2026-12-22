# API Reference — `Moirai2PartialRotaryQkFused`

## Public Symbols

| Role | Symbol |
| :--- | :--- |
| OpDef Class (`msopgen`) | `Moirai2PartialRotaryQkFused` |
| Host Direct-Launch C ABI | `aclnnMoirai2PartialRotaryQkFused` |
| Ascend C Kernel Entry | `moirai2_partial_rotary_qk_fused_kernel` |
| Tiling POD | `Moirai2PartialRotaryQkFusedTiling` |

## C ABI Signature

```cpp
#include "moirai2_partial_rotary_qk_fused_host.h"

extern "C" int32_t aclnnMoirai2PartialRotaryQkFused(
    void* query,
    void* key,
    void* cosine,
    void* sine,
    void* sequence_id,
    void* query_output,
    void* key_output,
    int64_t batch,
    int64_t heads,
    int64_t sequence_length,
    int64_t head_dim,
    int64_t rotary_dim,
    int64_t table_length,
    void* workspace,
    uint64_t workspace_size,
    void* stream);
```

## Tensor & Parameter Specification

| Name | Direction | Dtype | Shape | Layout | Constraints |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `query` | Input | `float32` | `[B, H, L, D]` | `ND` (contiguous) | Non-null |
| `key` | Input | `float32` | `[B, H, L, D]` | `ND` (contiguous) | Non-null |
| `cosine` | Input | `float32` | `[T, R]` | `ND` (contiguous) | Non-null |
| `sine` | Input | `float32` | `[T, R]` | `ND` (contiguous) | Non-null |
| `sequence_id` | Input | `int64` | `[B, L]` | `ND` (contiguous) | Non-null, entries in `[0, T)` |
| `query_output` | Output | `float32` | `[B, H, L, D]` | `ND` (contiguous) | Non-null |
| `key_output` | Output | `float32` | `[B, H, L, D]` | `ND` (contiguous) | Non-null |
| `workspace` | Workspace | `void*` | `[workspace_size]` | — | `0` bytes required (`nullptr` allowed when `workspace_size == 0`) |

## Error Conditions

| Condition | Return Code |
| :--- | :--- |
| Any tensor pointer or `stream` is `nullptr` | `ACL_ERROR_INVALID_PARAM` |
| `workspace_size > 0` while `workspace == nullptr` | `ACL_ERROR_INVALID_PARAM` |
| `B ∉ [1, 65536]`, `H ∉ [1, 256]`, `L ∉ [1, 4096]`, or `T ∉ [1, 65536]` | `ACL_ERROR_INVALID_PARAM` |
| `D ∉ [8, 256]`, `D % 8 != 0`, `R ∉ [8, D]`, or `R % 8 != 0` | `ACL_ERROR_INVALID_PARAM` |
| `B * H * L * D > INT32_MAX` | `ACL_ERROR_INVALID_PARAM` |
