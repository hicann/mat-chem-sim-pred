# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
DAO: Siamese Foundation Models for Crystal Structure Prediction
--- PyPTO NPU kernel implementations of key operators.

Port of https://github.com/GLAD-RUC/DAO to Ascend NPU via PyPTO.
"""

from .lattice_ops import (
    lattice_params_to_matrix as lattice_params_to_matrix,
    frac_to_cart_coords as frac_to_cart_coords,
    cart_to_frac_coords as cart_to_frac_coords,
    compute_volume as compute_volume,
)
from .pbc_ops import (
    get_pbc_distances as get_pbc_distances,
    min_distance_sqr_pbc as min_distance_sqr_pbc,
)
from .graph_ops import (
    radius_graph_pbc as radius_graph_pbc,
    compute_pairwise_pbc_distances as compute_pairwise_pbc_distances,
)
from .basis_ops import (
    SinusoidsEmbedding as SinusoidsEmbedding,
    BesselBasisLayer as BesselBasisLayer,
    SphericalBasisLayer as SphericalBasisLayer,
)
from .attention_ops import (
    CrysFormerAttention as CrysFormerAttention,
    TransformerBlock as TransformerBlock,
)
from .diffusion_ops import (
    SinusoidalTimeEmbeddings as SinusoidalTimeEmbeddings,
    BetaScheduler as BetaScheduler,
    SigmaScheduler as SigmaScheduler,
    d_log_p_wrapped_normal as d_log_p_wrapped_normal,
    add_diffusion_noise as add_diffusion_noise,
)
