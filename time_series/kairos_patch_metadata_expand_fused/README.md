# Kairos Multi-Granularity Patch Metadata Expansion (`kairos_patch_metadata_expand_fused`)

Fused Ascend C operator for **Kairos-50M** (`mldi-lab/Kairos_50m`, 50.13M-parameter time-series foundation model) adaptive patching metadata propagation. Fuses three separate per-level metadata updates — parent block index mapping (`_update_parent_mapping`), temporal position interval splitting (`_update_position_mapping`), and MoE routing-level expansion — into a single bitwise-exact kernel pass.

## Documentation

- [Algorithm & Contiguous Contract](docs/algorithm.md)
- [C ABI & OpDef Reference](docs/api_reference.md)
- [Benchmark Summary](docs/benchmark.md)
- [Test Report](docs/test_report.md)

## Build & Test

```bash
bash build.sh
python -m pytest tests -q
python tests/validate_benchmark.py --build-dir build --enable-torchair \
    --output /tmp/kairos_patch_metadata_expand_fused_benchmark.json
```

When the Ascend C toolkit is absent on CPU-only machines, `CMakeLists.txt` cleanly skips device compilation while keeping the pure NumPy golden reference test suite runnable.
