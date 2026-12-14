# Test report

On Windows after migration: `python -m pytest tests -q`: 6 passed, 1 skipped. The skipped modules require PyTorch/NPU where present. `ruff check` and `ruff format --check` are run on this operator directory. Historical device results are described in [benchmark.md](benchmark.md).

No NPU or formal ACLNN integration test has been run on this migrated repository snapshot. This is a review candidate using an experimental direct-launch C ABI, despite the aclnn-prefixed symbol name. It is not the standard two-stage aclTensor/workspace/executor ACLNN interface. The caller is responsible for valid device allocations, dtype, layout, non-overlap and stream lifetime. OpDef/msopgen files are scaffolding and are not linked by this prototype CMake.
