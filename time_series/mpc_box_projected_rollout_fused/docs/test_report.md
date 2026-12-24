# Test report

Windows, Python 3.10: `py -3.10 -m pytest -p no:cacheprovider tests -q`: 10 passed. These include CPU reference checks, an analytic two-step projected gradient case and static agreement between the JSON, OpDef, tiling and device entry points. `ruff check --isolated --select E9,F tests` passed. Historical device results are described in [benchmark.md](benchmark.md).

These CPU results do not establish CANN build or NPU correctness. The [ACLNN smoke](../examples/test_aclnn_mpc_box_projected_rollout_fused.cpp) checks the exact binary-representable plan `[-0.375, -0.25]` and command `[-0.375]` on device. It was not run in the Windows test environment.
