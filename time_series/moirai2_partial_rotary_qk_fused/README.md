# Moirai 2.0 Joint Q/K Partial Rotary Position Embedding (`moirai2_partial_rotary_qk_fused`)

Fused Ascend C operator for **Moirai 2.0-R-small** (`SalesforceAIResearch/uni2ts`) self-attention partial Rotary Position Embedding (RoPE). Jointly rotates the leading `R = rotary_dim` adjacent pairs of `query` and `key` (`[B, H, L, D]`, FP32) using shared token position IDs `sequence_id` (`[B, L]`, INT64) indexing `cosine` / `sine` tables (`[T, R]`, FP32), while copying the remaining `D - R` tail channels unchanged.

## Documentation

- [Algorithm & Precision Contract](docs/algorithm.md)
- [C ABI & OpDef Reference](docs/api_reference.md)
- [Benchmark Summary](docs/benchmark.md)
- [Test Report](docs/test_report.md)

## Build & Test

```bash
bash build.sh
python -m pytest tests -q
python tests/validate_benchmark.py --build-dir build --enable-torchair \
    --output /tmp/moirai2_partial_rotary_qk_fused_benchmark.json
```

When the Ascend C toolkit is absent on CPU-only machines, `CMakeLists.txt` cleanly skips device compilation while keeping the pure NumPy golden reference test suite runnable.
