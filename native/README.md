# Native MLX extensions

Most kernels in this repo are `mx.fast.metal_kernel` sources compiled at run time. This folder is
for the cases where that is not enough: kernels that need Metal features a `metal_kernel` cannot
express, or code that must be compiled the way oMLX compiles its own kernels. Each subfolder is
one nanobind extension with its own metallib, built against the exact MLX the production server
runs, and loaded into that server's process.

What a native build gives over `mx.fast.metal_kernel`:
- kernel attributes (`[[kernel, max_total_threads_per_threadgroup(1024)]]`), function constants,
  several entry points per library, and MLX's own Metal headers (`utils.h`, `steel/`, ...);
- the build flags MLX and oMLX use for their own metallibs (`mlx_build_metallib`);
- a real `mlx::core::Primitive`: one graph node with any number of encoder dispatches,
  temporaries (`add_temporary`), and a host-side `eval_gpu` that can pick kernels by shape;
- no run-time compile.

What it costs: a build step, a binary tied to one MLX version and one nanobind ABI, and code
that has to be kept in step with MLX's C++ API. Measure before reaching for it: the notes show a
kernel that was bit-identical and well built, and still saved nothing in the real block.

## Layout

| Path | What |
|---|---|
| `native/<name>/CMakeLists.txt` | the extension's build (copy `vfa/CMakeLists.txt` and rename) |
| `native/<name>/*.metal`, `*_kernels.h` | Metal sources; `instantiate_kernel(...)` names the entry points |
| `native/<name>/*.cpp`, `*.h` | the primitive (host dispatch) and its C++ entry function |
| `native/<name>/bindings.cpp` | the nanobind module, with an `abi_probe` |
| `native/lib/` | build output: `_<name>_ext.cpython-312-darwin.so` and `<name>_kernels.metallib` side by side (gitignored) |
| `native/build/` | CMake build trees (gitignored) |
| `tools/build_native.sh [name ...]` | builds every extension, or the ones named |

## Building

```bash
tools/build_native.sh          # all of them; tools/build_native.sh vfa for one
```

The script:
1. Creates (once) a separate venv, `~/.cache/inkling-kernels/vfa-build-venv`
   (`NATIVE_BUILD_VENV` to change), on the same interpreter oMLX's venv runs on
   (`readlink -f $OMLX_PY`; `PROD_PYTHON` to override), and installs
   `nanobind==3.1.0` into it (`NANOBIND_VERSION`). Nothing is installed into the production venv.
2. Checks that the build venv's nanobind and Python versions are the ones expected.
3. Points CMake at the production venv's MLX: `MLX_ROOT` = `.../site-packages/mlx`, whose
   `share/cmake/MLX/` has `MLXConfig.cmake` (headers, `libmlx.dylib`, `MLX_CXX_FLAGS`) and
   `extension.cmake` (`mlx_build_metallib`, the function MLX and oMLX build their metallibs with).
4. Builds each extension into `native/lib/`.

Needs: Xcode command-line tools with the Metal toolchain (`xcrun metal --version`), CMake 3.25+
(`/opt/homebrew/bin/cmake`), uv, and network access the first time (to fetch nanobind from PyPI).

Rebuild after any change to MLX in the production venv (an oMLX upgrade), and after editing the
sources. A build against one MLX must not be loaded into another.

## The three things that must match

1. **nanobind version = MLX's.** MLX 0.32.4 is built with nanobind 3.1.0 (MLX's CMakeLists pins it
   via FetchContent; oMLX's `pyproject.toml` pins the same for the same reason). Any other version
   puts the extension in a different nanobind ABI domain and every `mx.array` argument is rejected
   with "incompatible function arguments". The module must also use `NB_DOMAIN mlx` (the
   CMakeLists does). Every extension exposes `abi_probe(array)`; the Python loader calls it once and
   falls back if it raises. When MLX is upgraded, look up its nanobind pin and set
   `NANOBIND_VERSION`.
2. **The same libmlx.** The extension links `@rpath/libmlx.dylib` and its rpath is the production
   venv's `mlx/lib` (`BUILD_RPATH` / `INSTALL_RPATH` in the CMakeLists), so it binds to the library
   the server has already loaded. Two copies of libmlx in one process would mean two devices, two
   allocators and broken arrays. Check with `otool -L` and `otool -l | grep -A2 LC_RPATH`.
3. **The same Python minor version** (the module's suffix is `cpython-312`); the script checks it.

The deployment target is macOS 15.0, as oMLX builds its own extension; the linker warns that
libmlx was built for a newer macOS, which is harmless.

## Writing an extension (follow `vfa/`)

- **Kernels**: Metal source with `#include "mlx/backend/metal/kernels/utils.h"` for MLX's types
  and macros (`bfloat16_t`, `Limits<T>`, `instantiate_kernel(name, func, template args...)`).
  Function constants work (`constant int blocks [[function_constant(26)]]`); the host passes
  them per pipeline.
- **Primitive** (`vfa.cpp`): subclass `mlx::core::Primitive`; in `eval_gpu`,
  `metal::device(s.device).get_library("<name>_kernels", binary_dir())` loads the metallib that sits
  next to the `.so` (`binary_dir()` finds it with `dladdr`), `d.get_kernel(name, lib, hash, fc_list)`
  gets a pipeline (the hash keys function-constant variants), `metal::get_command_encoder(s)`
  encodes. Allocate outputs with `allocator::malloc`; scratch arrays need
  `enc.add_temporary(a)`. Check layouts in `eval_gpu` (strides are in elements) and throw on
  anything the kernel cannot read: no copy or nested eval is legal there.
- **Entry function**: validate shapes and dtypes, then return
  `array(shape, dtype, std::make_shared<YourPrimitive>(stream, ...), {inputs...})`.
- **Binding**: `NB_MODULE(_<name>_ext, m)` with `abi_probe` and the entry function;
  `"stream"_a = nb::none()` for a stream argument.
- **Python side**: add `native/lib` to `sys.path`, import inside `try`, call `abi_probe`, and keep
  a fallback (`vfa.py` keeps its `mx.fast.metal_kernel` version; `INKLING_VFA_IMPL=metal` forces it).
  Gate the new path behind an `INKLING_*` switch that is off by default, like every kernel here.
- **Test**: bit for bit against the path it replaces (`tests/test_vfa.py` checks both implementations),
  then through the model (`test_env.py "SWITCH=0" "SWITCH=1" [ctx] [blocks]`), then time it in the
  real block at the context that matters (`decode_bench.py --rows N --text [--ctx N]`), not only in
  `chaincost.py` or a microbenchmark (the notes say why).

## Using it in the server

The production hook (`omlx_hook/sitecustomize.py`) imports kernel modules from the repo root, and
`vfa.py` adds `native/lib` to `sys.path` itself, so a built extension is found without changing
`PYTHONPATH`. The server must be restarted to pick up a rebuilt `.so` or metallib. Build before
turning a switch on: a missing build only logs a warning and uses the fallback.

## Extensions

| Name | What | Status |
|---|---|---|
| `vfa` | oMLX 0.8.3's 2-pass decode attention (`omlx_sdpa_decode_2pass_1/_2`, Apache-2.0) with the dense additive mask replaced by the compact relative bias of an Inkling 2 full-attention verify visit | bit-identical (`tests/test_vfa.py`); no gain in the real block; `INKLING_VATTN_FA=1`, off |
