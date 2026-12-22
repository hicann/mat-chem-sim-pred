# Moirai 2.0 Joint Q/K Partial Rotary Position Embedding (`moirai2_partial_rotary_qk_fused`)

Fused Ascend C operator for **Moirai 2.0-R-small** (`SalesforceAIResearch/uni2ts`) self-attention partial Rotary Position Embedding (RoPE). Jointly rotates the leading `R = rotary_dim` adjacent pairs of `query` and `key` (`[B, H, L, D]`, FP32) using shared token position IDs `sequence_id` (`[B, L]`, INT64) indexing `cosine` / `sine` tables (`[T, R]`, FP32), while copying the remaining `D - R` tail channels unchanged.

## Documentation

- [Algorithm & Precision Contract](docs/algorithm.md)
- [C ABI & OpDef Reference](docs/api_reference.md)
- [Benchmark Summary](docs/benchmark.md)
- [Test Report](docs/test_report.md)

## Build & Test

```bash
# From the repository root
bash build.sh --soc=Ascend910C time_series/moirai2_partial_rotary_qk_fused
cd time_series/moirai2_partial_rotary_qk_fused
python -m pytest tests -q
```

For CPU tests, skip the build and run only `pytest` from the operator directory. For the NPU benchmark, set `BENCH_LIB_DIR` to the directory containing the legacy `*_kernel.so` and `*_host.so` libraries. The [unified build](../README.md) produces different targets.

```bash
python tests/validate_benchmark.py --build-dir "${BENCH_LIB_DIR:?set BENCH_LIB_DIR}" --enable-torchair \
    --output /tmp/moirai2_partial_rotary_qk_fused_benchmark.json
```
