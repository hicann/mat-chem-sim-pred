# Benchmark

Historical 950PR results (2026-10-28): four configurations had maximum absolute error <=2.75e-6 and fused medians 0.068-0.983 ms. Relative to PyTorch eager the speedup was 17.87-97.36x; linalg_inv fell back to CPU. Nine independent FP64 device checks passed.

The historical record is [historical_950.json](evidence/historical_950.json). Timings are host wall-clock medians including synchronization and Python invocation; they are not isolated kernel time, a hard-real-time guarantee, or a complete model benefit. Results correspond to the historical source/build, not a fresh run of this migrated repository snapshot.

The strongest available device-native, graph, same-node CPU and host-to-host baselines have not all been established for this migrated version. No new NPU measurement is claimed in this PR.
