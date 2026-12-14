# Benchmark

Historical 950PR results: B4/H10/Nx2/Nu1/10 iterations, eager 5.554 ms versus fused 0.055 ms, max absolute error 5.96e-8. This is a host-synchronized operator benchmark, not a control-loop latency guarantee.

The historical record is [historical_950.json](evidence/historical_950.json). Timings are host wall-clock medians including synchronization and Python invocation; they are not isolated kernel time, a hard-real-time guarantee, or a complete model benefit. Results correspond to the historical source/build, not a fresh run of this migrated repository snapshot.

The strongest available device-native, graph, same-node CPU and host-to-host baselines have not all been established for this migrated version. No new NPU measurement is claimed in this PR.
