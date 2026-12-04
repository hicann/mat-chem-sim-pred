# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU oracles for the documented spectral CSR propagation formulas."""

import numpy as np


def _csr_edges(row_ptr, source, weights, nodes):
    offsets, columns = np.asarray(row_ptr), np.asarray(source)
    values = np.asarray(weights, dtype=np.float32)
    if offsets.dtype.kind not in "iu" or columns.dtype.kind not in "iu":
        raise ValueError("CSR offsets and columns must be integers")
    if offsets.shape != (nodes + 1,) or columns.ndim != 1 or values.shape != columns.shape:
        raise ValueError("invalid weighted CSR dimensions")
    if offsets[0] != 0 or offsets[-1] != columns.size or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("invalid CSR row offsets")
    if np.any(columns < 0) or np.any(columns >= nodes):
        raise ValueError("CSR column index out of range")
    if not np.isfinite(values).all():
        raise ValueError("CSR weights must be finite")
    rows = np.repeat(np.arange(nodes), np.diff(offsets).astype(np.intp))
    return rows, columns.astype(np.intp), values


def _propagate(features, edges):
    rows, columns, values = edges
    output = np.zeros_like(features)
    np.add.at(output, rows, features[columns] * values[:, None])
    return output


def csr_arma_stack_propagate(row_ptr, source, weight, projected, root, bias, relu):
    """Apply one weighted propagation, residual and bias per ARMA stack."""
    state = np.asarray(projected, dtype=np.float32)
    residual = np.asarray(root, dtype=np.float32)
    shift = np.asarray(bias, dtype=np.float32)
    if not isinstance(relu, (bool, np.bool_)):
        raise TypeError("relu must be a boolean")
    if state.ndim != 3 or residual.shape != state.shape or shift.shape != state.shape[::2]:
        raise ValueError("inconsistent ARMA stack dimensions")
    edges = _csr_edges(row_ptr, source, weight, state.shape[1])
    output = np.empty_like(state)
    for stack, features in enumerate(state):
        output[stack] = _propagate(features, edges) + residual[stack] + shift[stack]
    return np.maximum(output, 0) if relu else output


def csr_gcn2_residual_propagate(row_ptr, source, weight, current, initial, alpha):
    """Mix the propagated current state with the initial state."""
    state = np.asarray(current, dtype=np.float32)
    initial = np.asarray(initial, dtype=np.float32)
    if state.ndim != 2 or initial.shape != state.shape:
        raise ValueError("inconsistent GCN2 feature dimensions")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and in [0, 1]")
    edges = _csr_edges(row_ptr, source, weight, state.shape[0])
    return (1 - alpha) * _propagate(state, edges) + alpha * initial


def csr_tagcn_basis_k3(row_ptr, source, norm, features):
    """Return the degree-zero through degree-three propagation basis."""
    state = np.asarray(features, dtype=np.float32)
    if state.ndim != 2:
        raise ValueError("TAGCN features must be a matrix")
    edges = _csr_edges(row_ptr, source, norm, state.shape[0])
    basis = [state]
    for _ in range(3):
        basis.append(_propagate(basis[-1], edges))
    return np.stack(basis)


def csr_chebyshev_basis_k3(row_ptr, source, norm, features):
    """Return T0, T1 and T2 for a scaled Laplacian in CSR form."""
    state = np.asarray(features, dtype=np.float32)
    if state.ndim != 2:
        raise ValueError("Chebyshev features must be a matrix")
    edges = _csr_edges(row_ptr, source, norm, state.shape[0])
    first = _propagate(state, edges)
    return np.stack((state, first, 2 * _propagate(first, edges) - state))
