#!/bin/bash
# side oMLX on :8011 with INKLING_KERNELS=$1, the FABLE scratch hook in front of the kernel tree's.
# FABLE_REPO: kernel tree to load (default ~/src/inkling-kernels; a scratch clone for patched arms).
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
H=$(cd "$(dirname "$0")/../hook" && pwd)
export FABLE_REPO="${FABLE_REPO:-$HOME/src/inkling-kernels}"
export PYTHONPATH="$H:$FABLE_REPO/omlx_hook"
export INKLING_KERNELS="$1"
export MLX_MAX_OPS_PER_BUFFER=${MLX_MAX_OPS_PER_BUFFER:-1000}
export MLX_MAX_MB_PER_BUFFER=${MLX_MAX_MB_PER_BUFFER:-4000}
exec omlx serve --host 127.0.0.1 --port 8011 --model-dir "$HOME/models" --memory-guard-gb 470
