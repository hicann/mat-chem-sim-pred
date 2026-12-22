# Kairos Dynamic Multi-Granularity Patch Split & Router Packing (`kairos_dynamic_patch_split_fused`)

Fused Ascend C operator for **Kairos-50M** (`mldi-lab/Kairos_50m`, 50.13M-parameter time-series foundation model) adaptive information-density multi-granularity patching. Replaces the dual per-level `_divide_patches` calls (one for `x`/router metadata and one for `mask`) with a single pass that splits selected patches `[B, P_in, S]` into compact `[B, P_out, S]` tensors while jointly expanding patch sizes `[B, P_out]`, expert routing weights `[B, P_out, E]`, and expert indices `[B, P_out, E]`.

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
    --output /tmp/kairos_dynamic_patch_split_fused_benchmark.json
```

When the Ascend C toolkit is absent on CPU-only machines, `CMakeLists.txt` cleanly skips device compilation while keeping the pure NumPy golden reference test suite runnable.
