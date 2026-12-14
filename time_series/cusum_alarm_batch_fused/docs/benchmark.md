# Benchmark

Historical 950PR results (2026-10-28): B/T=16/128, 64/256, 256/512, 1024/1024; fused median 0.025/0.037/0.121/0.728 ms, eager median 9.146/17.505/36.361/73.561 ms. All four maximum absolute differences were zero. 16 device boundary cases passed.

The historical record is [historical_950.json](evidence/historical_950.json). Timings are host wall-clock medians including synchronization and Python invocation; they are not isolated kernel time, a hard-real-time guarantee, or a complete model benefit. Results correspond to the historical source/build, not a fresh run of this migrated repository snapshot.

The strongest available device-native, graph, same-node CPU and host-to-host baselines have not all been established for this migrated version. No new NPU measurement is claimed in this PR.
