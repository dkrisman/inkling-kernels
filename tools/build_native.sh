#!/bin/bash
# Build the native MLX extensions under native/<name>/ into native/lib/ (see native/README.md).
#   tools/build_native.sh            every extension (each folder with a CMakeLists.txt)
#   tools/build_native.sh vfa        one
# A separate build venv (nanobind pinned to MLX's ABI, on production's own Python) and the
# production venv's MLX headers and libmlx; nothing is installed into the production venv.
# Environment: NATIVE_BUILD_VENV (default ~/.cache/inkling-kernels/vfa-build-venv),
# NANOBIND_VERSION (default 3.1.0: the version MLX 0.32.4 is built with), PROD_PYTHON.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
PROD_PYTHON=${PROD_PYTHON:-${OMLX_PY:?set OMLX_PY to the python of production oMLX}}
PYBASE=$(readlink -f "$PROD_PYTHON")                     # the interpreter the production venv runs on
BV=${NATIVE_BUILD_VENV:-${VFA_BUILD_VENV:-$HOME/.cache/inkling-kernels/vfa-build-venv}}
NB=${NANOBIND_VERSION:-3.1.0}
if [ ! -x "$BV/bin/python" ]; then
  uv venv --python "$PYBASE" "$BV"
  VIRTUAL_ENV="$BV" uv pip install "nanobind==$NB"
fi
have=$("$BV/bin/python" -c "import nanobind; print(nanobind.__version__)")
[ "$have" = "$NB" ] || { echo "build venv has nanobind $have, need $NB (MLX's ABI)" >&2; exit 1; }
pv=$("$PROD_PYTHON" -I -c "import sys; print(sys.version.split()[0])"); bv=$("$BV/bin/python" -c "import sys; print(sys.version.split()[0])")
[ "$pv" = "$bv" ] || { echo "build venv Python $bv differs from production's $pv" >&2; exit 1; }
MLX=$("$PROD_PYTHON" -I -c "import mlx.core, os; print(os.path.dirname(mlx.core.__file__))")
echo "MLX $("$PROD_PYTHON" -I -c "import mlx.core as m; print(m.__version__)") at $MLX; nanobind $have; Python $pv"
names=("$@")
[ ${#names[@]} -gt 0 ] || names=($(cd "$R/native" && for d in */; do [ -f "$d/CMakeLists.txt" ] && echo "${d%/}"; done))
mkdir -p "$R/native/lib"
for n in "${names[@]}"; do
  echo "=== native/$n"
  cmake -S "$R/native/$n" -B "$R/native/build/$n" -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$BV/bin/python" -DMLX_ROOT="$MLX" -DMLX_DIR="$MLX/share/cmake/MLX" \
    -DOUT_DIR="$R/native/lib" -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 >/dev/null
  cmake --build "$R/native/build/$n" -j 8
done
ls -la "$R/native/lib"
