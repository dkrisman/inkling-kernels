// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mlx/array.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

namespace ik {
mlx::core::array vfa(const mlx::core::array& q, const mlx::core::array& k, const mlx::core::array& v,
                     const mlx::core::array& rel, const mlx::core::array& sinks, float scale,
                     mlx::core::StreamOrDevice s = {});
}
