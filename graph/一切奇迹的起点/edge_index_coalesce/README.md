# EdgeIndexCoalesce

Vectorized Ascend C edge-list deduplication, lexicographic sorting, inverse index mapping, and additive attribute coalescing operator for sparse graphs on Ascend 910B (`ascend910b` / `ascend910_93`).

## Mathematical Specification

Given $K$ directed edges $(s_k, t_k) \in \{0, \dots, N-1\}^2$ (`src`, `dst`) and optional edge features $A \in \mathbb{R}^{K \times d}$ (`attr`) with node universe size $N = \text{num\_nodes}$:

1. Construct 64-bit lexicographic keys $u_k = s_k \cdot N + t_k$ (avoiding 32-bit overflow when $N \ge 2^{16}$).
2. Extract the $K'$ sorted unique keys $u'_0 < u'_1 < \dots < u'_{K'-1}$, emitting:
   - `out_src` $[m] = \lfloor u'_m / N \rfloor$
   - `out_dst` $[m] = u'_m \bmod N$
3. Compute the inverse mapping `inverse` $[k] = m$ such that $u_k = u'_m$.
4. When `attr` is provided, accumulate duplicate edge attributes:
   $$\text{out\_attr}[m, :] = \sum_{k:\, \text{inverse}[k] = m} A[k, :]$$

## Operator Interface

| Kind | Name | Shape | DType | Required |
| :--- | :--- | :--- | :--- | :--- |
| Input | `src` | `[K]` | `int32` | Yes |
| Input | `dst` | `[K]` | `int32` | Yes |
| Input | `attr` | `[K, d]` | `float32` | Optional |
| Output | `out_src` | `[K']` | `int32` | Yes |
| Output | `out_dst` | `[K']` | `int32` | Yes |
| Output | `out_attr` | `[K', d]` | `float32` | Yes |
| Output | `inverse` | `[K]` | `int32` | Yes |
| Attr | `num_nodes` | scalar | `int` | Yes |

## Modular Kernel Layout (`op_kernel/kunit_ec_*.h`)

- `kunit_ec_vec_base.h`, `kunit_ec_pairs.h`, `kunit_ec_prefix.h`, `kunit_ec_ties.h`: Shared UB layout builders, `vbitsort`/`vmrgsort4` sort pipelines, pair-structure verification, Hillis-Steele and small-$M$ prefix sums, bucket inverse emission, and large-$N$ float tie-break repair.
- `kunit_ec_tiny.h`, `kunit_ec_kp1.h`: Specialized fast paths for tiny graphs ($K \le 8$) and single-key collapse ($K' = 1$).
- `kunit_ec_unique.h`, `kunit_ec_local5.h`: Multi-core UB-resident routes for all-unique graphs, attribute-free graphs, and local attribute coalescing ($K \le 512$).
- `kunit_ec_chunked20.h`, `kunit_ec_nomir.h`, `kunit_ec_mirrorzg.h`: Multi-core split inverse/attribute pipelines (up to 20 AIV cores) including quartile-partitioned mirror-ZG coalescing for $K \le 2048$.
- `kunit_ec_fallback.h`: In-place heap-sort and cycle-inversion fallback supporting arbitrary $K$ and $d$.

## Running Tests

```bash
python3 -m pytest tests/test_edge_index_coalesce.py -q
python3 tests/test_edge_index_coalesce.py
```
