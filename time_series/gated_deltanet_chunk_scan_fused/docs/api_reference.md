# API Reference — `gated_deltanet_chunk_scan_fused`

## 1. C / ACLNN Host Interface

```cpp
extern "C" int32_t aclnnGatedDeltanetChunkScan(
    void* q,           // [B, H, L, D] float32 GM
    void* k,           // [B, H, L, D] float32 GM
    void* v,           // [B, H, L, D] float32 GM
    void* alpha,       // [B, H, L]    float32 GM, in (0, 1]
    void* beta,        // [B, H, L]    float32 GM, in [0, 2]
    void* initState,   // [B, H, D, D] float32 GM
    void* out,         // [B, H, L, D] float32 GM
    void* finalState,  // [B, H, D, D] float32 GM
    int64_t batch_size,
    int64_t num_heads,
    int64_t seq_len,
    int64_t head_dim,
    void* stream);
```

### Error Conditions

Returns `ACL_ERROR_INVALID_PARAM` if any pointer (`q, k, v, alpha, beta, initState, out, finalState, stream`) is `nullptr`, or if dimensions violate `1 <= B <= 256`, `1 <= H <= 32`, `1 <= L <= 4096`, `8 <= D <= 64`, or `D % 8 != 0`. No extra GM workspace is required (`0` bytes).

## 2. PyTorch Custom Op & TorchAir Converter (`torchair_adapter.py`)

```python
out, final_state = torch.ops.matchem.gated_deltanet_scan(
    q, k, v, alpha, beta, init_state
)
```

- Registered via `@torch.library.custom_op("matchem::gated_deltanet_scan", mutates_args=())`.
- Includes `@gated_deltanet_scan.register_fake` meta kernel for zero-graph-break `torch.compile(..., fullgraph=True)` / TorchDynamo tracing.
- `register_torchair_ge_converter()` registers the FX-to-GE converter emitting `GatedDeltanetChunkScanFused` when `torchair` is available.
