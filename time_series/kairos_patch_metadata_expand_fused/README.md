# Kairos Multi-Granularity Patch Metadata Expansion (`kairos_patch_metadata_expand_fused`)

Fused Ascend C operator for **Kairos-50M** (`mldi-lab/Kairos_50m`, 50.13M-parameter time-series foundation model) adaptive patching metadata propagation. Fuses three separate per-level metadata updates — parent block index mapping (`_update_parent_mapping`), temporal position interval splitting (`_update_position_mapping`), and MoE routing-level expansion — into a single bitwise-exact kernel pass.

## Documentation

- [Algorithm & Contiguous Contract](docs/algorithm.md)
- [C ABI & OpDef Reference](docs/api_reference.md)
- [Benchmark Summary](docs/benchmark.md)
- [Test Report](docs/test_report.md)

## Build & Test

```bash
# From the repository root
bash build.sh --soc=Ascend910C time_series/kairos_patch_metadata_expand_fused
cd time_series/kairos_patch_metadata_expand_fused
python -m pytest tests -q
```

For CPU tests, skip the build and run only `pytest` from the operator directory. For the NPU benchmark, set `BENCH_LIB_DIR` to the directory containing the legacy `*_kernel.so` and `*_host.so` libraries. The [unified build](../README.md) produces different targets.

```bash
python tests/validate_benchmark.py --build-dir "${BENCH_LIB_DIR:?set BENCH_LIB_DIR}" --enable-torchair \
    --output /tmp/kairos_patch_metadata_expand_fused_benchmark.json
```
