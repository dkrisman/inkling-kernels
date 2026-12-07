// SPDX-License-Identifier: Apache-2.0
// Host side of the ik_vfa kernels (vfa_kernels.h): a primitive mirroring oMLX 0.8.3's
// SdpaDecodePrimitive 2-pass path (omlx/custom_kernels/attention/csrc/sdpa_decode.cpp, Apache-2.0)
// for an Inkling 2 full-attention verify visit: q [1, HQ, L, D] (any strides, last contiguous),
// k / v [1, HKV, S, D] cache views, rel [1, L, HQ, R], sinks [1, L, HQ]. Output [1, HQ, L, D].

#include "vfa.h"

#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/primitives.h"

namespace ik {

namespace {

using namespace mlx::core;

std::string binary_dir() {
  static std::string dir = []() {
    Dl_info info;
    if (!dladdr(reinterpret_cast<void*>(&binary_dir), &info)) {
      throw std::runtime_error("ik_vfa: unable to find the extension's directory");
    }
    return std::filesystem::path(info.dli_fname).parent_path().string();
  }();
  return dir;
}

int vfa_blocks(char devc, int N, int n_simds) {   // oMLX's sdpa_decode_2pass block count
  int blocks;
  if (devc == 's') {
    blocks = 64;
    if (N > 1024 && n_simds > 4) {
      blocks = N <= 8192 ? 128 : (N <= 32768 ? 256 : (N <= 65536 ? 512 : 1024));
    }
  } else if (devc == 'd') {
    int b = (((N + 255) / 256 + 31) / 32) * 32;
    blocks = std::min(256, std::max(N >= 4096 ? 64 : 32, b));
  } else {
    blocks = n_simds >= 4 ? 64 : 32;
  }
  return blocks;
}

class VfaPrimitive : public Primitive {
 public:
  VfaPrimitive(Stream stream, float scale) : Primitive(stream), scale_(scale) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("ik_vfa has no CPU path");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    const array& q = inputs[0];
    const array& k = inputs[1];
    const array& v = inputs[2];
    const array& rel = inputs[3];
    const array& sinks = inputs[4];
    array& out = outputs[0];
    if (q.strides(3) != 1 || k.strides(3) != 1 || v.strides(3) != 1) {
      throw std::runtime_error("ik_vfa: the last axis of q, k and v must be contiguous");
    }
    out.set_data(allocator::malloc(out.nbytes()));

    const int HQ = q.shape(1), L = q.shape(2), D = q.shape(3);
    const int HKV = k.shape(1), N = k.shape(2), R = rel.shape(3);
    const int gqa_factor = HQ * L / HKV;              // rows as heads
    char devc = d.get_architecture().back();
    int blocks = vfa_blocks(devc, N, gqa_factor);

    auto lib = d.get_library("ik_vfa_kernels", binary_dir());
    auto& enc = metal::get_command_encoder(s);

    Shape ishape{HQ * L, blocks, D};
    array intermediate(ishape, float32, nullptr, {});
    array sums(Shape{HQ * L, blocks}, float32, nullptr, {});
    array maxs(Shape{HQ * L, blocks}, float32, nullptr, {});
    intermediate.set_data(allocator::malloc(intermediate.nbytes()));
    sums.set_data(allocator::malloc(sums.nbytes()));
    maxs.set_data(allocator::malloc(maxs.nbytes()));
    enc.add_temporary(intermediate);
    enc.add_temporary(sums);
    enc.add_temporary(maxs);

    metal::MTLFCList fc = {{&blocks, MTL::DataType::DataTypeInt, 26}};
    std::string kname = "ik_vfa_2pass_1_bfloat16_t_128";
    auto kernel = d.get_kernel(kname, lib, kname + "_" + std::to_string(blocks), fc);
    enc.set_compute_pipeline_state(kernel);
    size_t k_head_stride = k.strides(1), k_seq_stride = k.strides(2);
    size_t v_head_stride = v.strides(1), v_seq_stride = v.strides(2);
    int32_t prm[9] = {int32_t(q.strides(1)), int32_t(q.strides(2)), int32_t(rel.strides(1)),
                      int32_t(rel.strides(2)), int32_t(rel.strides(3)), int32_t(sinks.strides(1)),
                      int32_t(sinks.strides(2)), L, R};
    enc.set_input_array(q, 0);
    enc.set_input_array(k, 1);
    enc.set_input_array(v, 2);
    enc.set_output_array(intermediate, 3);
    enc.set_output_array(sums, 4);
    enc.set_output_array(maxs, 5);
    enc.set_bytes(N, 7);
    enc.set_bytes(k_head_stride, 8);
    enc.set_bytes(k_seq_stride, 9);
    enc.set_bytes(v_head_stride, 10);
    enc.set_bytes(v_seq_stride, 11);
    enc.set_bytes(scale_, 12);
    enc.set_input_array(rel, 13);
    enc.set_input_array(sinks, 14);
    enc.set_bytes(prm, 9, 15);
    enc.dispatch_threadgroups(MTL::Size(HKV, 1, blocks), MTL::Size(32, gqa_factor, 1));

    kernel = d.get_kernel("ik_vfa_2pass_2_bfloat16_t_128", lib);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(intermediate, 0);
    enc.set_input_array(sums, 1);
    enc.set_input_array(maxs, 2);
    enc.set_output_array(out, 3);
    enc.set_bytes(blocks, 4);
    enc.dispatch_threadgroups(MTL::Size(HQ * L, 1, 1), MTL::Size(1024, 1, 1));
  }

  DEFINE_NAME(IkVfa)

  bool is_equivalent(const Primitive& other) const override {
    return scale_ == static_cast<const VfaPrimitive&>(other).scale_;
  }

 private:
  float scale_;
};

}  // namespace

array vfa(const array& q, const array& k, const array& v, const array& rel, const array& sinks,
          float scale, StreamOrDevice s_) {
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || rel.ndim() != 4 || sinks.ndim() != 3 ||
      q.dtype() != bfloat16 || k.dtype() != bfloat16 || v.dtype() != bfloat16 ||
      rel.dtype() != bfloat16 || sinks.dtype() != bfloat16 || q.shape(3) != 128 ||
      k.shape(3) != 128 || q.shape(1) % k.shape(1) != 0 ||
      q.shape(1) / k.shape(1) * q.shape(2) > 32) {
    throw std::invalid_argument("ik_vfa: unsupported shapes or dtypes");
  }
  auto s = to_stream(s_);
  Shape out_shape{q.shape(0), q.shape(1), q.shape(2), v.shape(3)};
  return array(std::move(out_shape), q.dtype(), std::make_shared<VfaPrimitive>(s, scale),
               {q, k, v, rel, sinks});
}

}  // namespace ik
