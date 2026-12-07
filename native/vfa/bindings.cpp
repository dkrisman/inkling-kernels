// SPDX-License-Identifier: Apache-2.0
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>

#include "vfa.h"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_vfa_ext, m) {
  m.doc() = "Inkling 2 full-attention verify kernels (oMLX sdpa_decode with a compact relative bias)";
  m.def("abi_probe", [](const mlx::core::array& a) { return static_cast<int64_t>(a.size()); }, "a"_a);
  m.def("vfa", &ik::vfa, "q"_a, "k"_a, "v"_a, "rel"_a, "sinks"_a, "scale"_a, "stream"_a = nb::none());
}
