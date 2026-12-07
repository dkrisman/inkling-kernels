// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "vfa_kernels.h"

using namespace metal;

instantiate_kernel("ik_vfa_2pass_1_bfloat16_t_128", ik_vfa_2pass_1, bfloat16_t, 128, 128)
instantiate_kernel("ik_vfa_2pass_2_bfloat16_t_128", ik_vfa_2pass_2, bfloat16_t, 128)
// clang-format on
