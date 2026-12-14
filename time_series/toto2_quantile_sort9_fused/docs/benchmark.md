# Benchmark

Historical 950PR results (2026-10-28): groups 2688/393216/3833856, fused medians 0.022/0.410/4.124 ms, eager 0.062/1.112/10.806 ms; results were bitwise equal. The fused benchmark reused its output buffer. Ten device boundary cases passed.

The historical record is [historical_950.json](evidence/historical_950.json). Timings are host wall-clock medians including synchronization and Python invocation; they are not isolated kernel time, a hard-real-time guarantee, or a complete model benefit. Results correspond to the historical source/build, not a fresh run of this migrated repository snapshot.

The strongest available device-native, graph, same-node CPU and host-to-host baselines have not all been established for this migrated version. No new NPU measurement is claimed in this PR.
