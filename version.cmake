# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# Package version and CANN dependency declarations.
# Operators currently build as standalone/aggregated CMake projects; this file
# is reserved for release packaging integration.

set_cann_package(mat_chem_sim_pred VERSION "0.1.0")

# Build-time dependencies (to be pinned once formal release packaging is enabled;
# refer to CI container images in the meantime).
# set_cann_build_dependencies(runtime ">=8.0")
# set_cann_build_dependencies(opbase ">=8.0")
# set_cann_build_dependencies(metadef ">=8.0")

# Runtime dependencies
# set_cann_run_dependencies(runtime ">=8.0")
# set_cann_run_dependencies(opbase ">=8.0")
