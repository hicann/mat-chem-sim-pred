# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Layer 2 kernels: stable PC algorithm with device-batched Fisher-Z tests.

At every depth of the PC skeleton search, *all* conditional-independence
tests (x ⊥ y | S) are gathered, their correlation sub-matrices are stacked
into one [T, |S|+2, |S|+2] tensor and inverted in a single batched call on
the device. This replaces the one-test-at-a-time Python loop of
``causal-learn`` and scales to many variables / conditioning sets.

Semantics follow ``causallearn.search.ConstraintBased.PC.pc`` with
``indep_test=fisherz, stable=True, uc_rule=0, uc_priority=2`` followed by
Meek rules R1–R3, so results can be cross-checked against causal-learn.
"""
import math
from itertools import combinations, permutations

import numpy as np
import torch

from .device import compute_dtype, run_with_cpu_fallback


def _inv(mats):
    return torch.linalg.inv(mats)


def _erfc(z):
    return torch.special.erfc(z)


def fisher_z_pvalues(corr, tests, n_samples, depth):
    """p-values for a batch of tests that all have |S| = depth.

    Args:
        corr: [p, p] correlation tensor on the device.
        tests: LongTensor [T, depth+2] rows of (x, y, *S).
    """
    sub = corr[tests[:, :, None], tests[:, None, :]]                  # [T, m, m]
    prec = run_with_cpu_fallback(_inv, sub)
    r = -prec[:, 0, 1] / torch.sqrt(torch.abs(prec[:, 0, 0] * prec[:, 1, 1]))
    eps = torch.finfo(r.dtype).eps
    r = torch.clamp(r, -1 + eps, 1 - eps)
    z = 0.5 * torch.log((1 + r) / (1 - r)) * math.sqrt(n_samples - depth - 3)
    return run_with_cpu_fallback(_erfc, torch.abs(z) / math.sqrt(2.0))


def _enumerate_tests(adj, depth):
    """All (x, y, *S) conditional-independence tests with |S| = depth on the current skeleton."""
    tests = []
    for x in range(adj.shape[0]):
        neigh = np.flatnonzero(adj[x])
        for y in neigh:
            others = [v for v in neigh if v != y]
            tests.extend((x, y) + cond for cond in combinations(others, depth))
    return tests


def _independence_mask(corr, tests, n_samples, depth, alpha, test_chunk):
    """Boolean array: True where the Fisher-z test does not reject independence."""
    t_all = torch.as_tensor(np.array(tests, dtype=np.int64), device=corr.device)
    indep = []
    for start in range(0, len(tests), test_chunk):
        pv = fisher_z_pvalues(corr, t_all[start:start + test_chunk], n_samples, depth)
        indep.append((pv > alpha).cpu().numpy())
    return np.concatenate(indep)


def _remove_independent_edges(adj, sepsets, tests, indep):
    """Delete edges found independent (stable PC: after the whole depth level) and record sepsets."""
    removal = set()
    for row, is_ind in zip(tests, indep):
        if not is_ind:
            continue
        x, y, cond = row[0], row[1], row[2:]
        key = (min(x, y), max(x, y))
        removal.add(key)
        sepsets.setdefault(key, set()).update(cond)
    for x, y in removal:
        sepsets.setdefault((x, y), set())
        adj[x, y] = adj[y, x] = False


def pc_skeleton(data, alpha, device, max_depth=None, test_chunk=200000):
    """Stable-PC skeleton.

    Returns:
        adj (bool [p, p] numpy), sepsets {(i, j): set}, stats dict
    """
    data = np.asarray(data, dtype=np.float64)
    n, p = data.shape
    dtype = compute_dtype(device)
    corr = torch.as_tensor(np.corrcoef(data, rowvar=False), dtype=dtype, device=device)
    adj = ~np.eye(p, dtype=bool)
    sepsets = {}
    depth, n_tests = -1, 0
    while adj.sum(1).max() - 1 > depth:
        depth += 1
        if max_depth is not None and depth > max_depth:
            break
        tests = _enumerate_tests(adj, depth)
        if not tests:
            continue
        indep = _independence_mask(corr, tests, n, depth, alpha, test_chunk)
        n_tests += len(tests)
        _remove_independent_edges(adj, sepsets, tests, indep)
    return adj, sepsets, {"n_tests": n_tests, "max_depth": depth}


class _PDAG:
    """Partially directed graph.

    ``adj`` holds the undirected skeleton; ``arrow`` marks an arrowhead from row node to column node.
    """

    def __init__(self, adj):
        self.adj = adj.copy()
        self.arrow = np.zeros_like(adj)

    def directed(self, i, j):
        return self.arrow[i, j] and not self.arrow[j, i]

    def undirected(self, i, j):
        return self.adj[i, j] and not self.arrow[i, j] and not self.arrow[j, i]

    def orient(self, i, j):
        self.arrow[i, j], self.arrow[j, i] = True, False

    def is_ancestor(self, a, b):
        """True if a directed path a ⇝ b exists."""
        seen, stack = set(), [a]
        while stack:
            node = stack.pop()
            if node == b:
                return True
            if node in seen:
                continue
            seen.add(node)
            stack.extend(np.flatnonzero(self.arrow[node] & ~self.arrow[:, node]).tolist())
        return False


def _adj_pairs(g):
    """Adjacent ordered pairs in causal-learn's enumeration order (tails, then arrow heads).

    Matching the order matters only when collider orientations conflict, but it
    keeps results identical to causal-learn for cross-checking.
    """
    p = g.adj.shape[0]
    endpoint = np.zeros((p, p), dtype=np.int8)          # causal-learn encoding: -1 tail, 1 arrow
    for i, j in zip(*np.nonzero(g.adj)):
        if g.arrow[i, j] and not g.arrow[j, i]:
            endpoint[i, j], endpoint[j, i] = -1, 1
        elif g.arrow[i, j] and g.arrow[j, i]:
            endpoint[i, j] = endpoint[j, i] = 1
        else:
            endpoint[i, j] = endpoint[j, i] = -1
    tails = [(int(c), int(r)) for r, c in zip(*np.nonzero(endpoint == -1))]
    heads = [(int(c), int(r)) for r, c in zip(*np.nonzero(endpoint == 1))]
    return tails + heads


def _unshielded(adj, pairs):
    return [(a, b, d) for (a, b), (c, d) in permutations(pairs, 2) if b == c and a != d and not adj[a, d]]


def _triangles(adj, pairs):
    return [(a, b, d) for (a, b), (c, d) in permutations(pairs, 2) if b == c and a != d and adj[a, d]]


def _orient_colliders(g, adj, sepsets):
    """Orient unshielded colliders x → y ← z when y is not in sepset(x, z), keeping existing arrows."""
    for x, y, z in [t for t in _unshielded(adj, _adj_pairs(g)) if t[0] < t[2]]:
        if y in sepsets.get((min(x, z), max(x, z)), set()):
            continue
        if not g.directed(y, x) and not g.directed(y, z):
            g.orient(x, y)
            g.orient(z, y)


def _find_kites(adj, tri):
    """(i, j, k, l) with i–j, i–k, i–l, j–l, k–l adjacent and j, k non-adjacent (Meek R3 pattern)."""
    kites = []
    for t1, t2 in permutations(tri, 2):
        same_ends = t1[0] == t2[0] and t1[2] == t2[2]
        if same_ends and t1[1] < t2[1] and not adj[t1[1], t2[1]]:
            kites.append((t1[0], t1[1], t2[1], t1[2]))
    return kites


def _meek_r1(g, ut_all):
    changed = False
    for i, j, k in ut_all:
        if g.directed(i, j) and g.undirected(j, k) and not g.is_ancestor(k, j):
            g.orient(j, k)
            changed = True
    return changed


def _meek_r2(g, tri):
    changed = False
    for i, j, k in tri:
        if not (g.directed(i, j) and g.directed(j, k)):
            continue
        if g.undirected(i, k) and not g.is_ancestor(k, i):
            g.orient(i, k)
            changed = True
    return changed


def _r3_applies(g, kite):
    i, j, k, sink = kite
    if not (g.undirected(i, j) and g.undirected(i, k)):
        return False
    if not (g.directed(j, sink) and g.directed(k, sink)):
        return False
    return g.undirected(i, sink) and not g.is_ancestor(sink, i)


def _meek_r3(g, kites):
    changed = False
    for kite in kites:
        if _r3_applies(g, kite):
            g.orient(kite[0], kite[3])
            changed = True
    return changed


def orient_cpdag(adj, sepsets):
    """Collider orientation (sepset rule, priority 'keep existing') then Meek R1–R3.

    Returns:
        arrow (bool [p, p]): arrow[i, j] & ~arrow[j, i] → i → j; adj & neither → undirected.
    """
    g = _PDAG(adj)
    _orient_colliders(g, adj, sepsets)
    pairs = _adj_pairs(g)
    ut_all = _unshielded(adj, pairs)
    tri = _triangles(adj, pairs)
    kites = _find_kites(adj, tri)
    changed = True
    while changed:
        changed = _meek_r1(g, ut_all)
        changed = _meek_r2(g, tri) or changed
        changed = _meek_r3(g, kites) or changed
    return g.arrow


def pc_torch(data, alpha=0.05, device=torch.device("cpu"), max_depth=None):
    """Full stable PC. Returns (adj, arrow, sepsets, stats)."""
    adj, sepsets, stats = pc_skeleton(data, alpha, device, max_depth=max_depth)
    arrow = orient_cpdag(adj, sepsets)
    return adj, arrow, sepsets, stats


def edges_from_cpdag(adj, arrow, names):
    """List of (src, dst, kind) with kind 'directed' or 'undirected' (i < j order)."""
    edges = []
    p = len(names)
    for i in range(p):
        for j in range(p):
            if not adj[i, j]:
                continue
            if arrow[i, j] and not arrow[j, i]:
                edges.append((names[i], names[j], "directed"))
            elif not arrow[i, j] and not arrow[j, i] and i < j:
                edges.append((names[i], names[j], "undirected"))
            elif arrow[i, j] and arrow[j, i] and i < j:
                edges.append((names[i], names[j], "bidirected"))
    return edges
