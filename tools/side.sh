#!/bin/bash
# side oMLX on :8011 (SIDE_PORT=8012 for a second copy, loopback only) with INKLING_KERNELS=$1
# GPU turn lock for the whole run (tools/gpulock.py; GPULOCK_WHO names you; re-entrant under GPULOCK_HELD)
if [ -z "${GPULOCK_HELD:-}" ]; then exec "$(cd "$(dirname "$0")" && pwd)/gpulock.py" run --who "${GPULOCK_WHO:-unnamed}" --note "$(basename "$0") $*" --eta "${GPULOCK_ETA:-30}" -- "$0" "$@"; fi
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
# SIDE_PYPATH=dir: a measurement hook put in front of the repo's (e.g. the wave-beta shadow head)
export PYTHONPATH="${SIDE_PYPATH:+$SIDE_PYPATH:}${SIDE_REPO:-$(cd "$(dirname "$0")/.." && pwd)}/omlx_hook"
export INKLING_KERNELS="$1"
export MLX_MAX_OPS_PER_BUFFER=${MLX_MAX_OPS_PER_BUFFER:-1000}
export MLX_MAX_MB_PER_BUFFER=${MLX_MAX_MB_PER_BUFFER:-4000}
# OMLX_BASE=dir: a separate oMLX data folder (settings, model settings, cache), so settings changes
# for a test (MTP off, a depth) never reach ~/.omlx, which production reads
# OMLX_BIN: another oMLX install (e.g. ~/.local/share/omlx-0.8.4/bin/omlx)
# Without OMLX_BASE a side server gets a fresh data folder (production's settings, an empty prompt cache).
# Sharing ~/.omlx's SSD prompt cache made a server's first run of a prompt load KV that another stack
# wrote (0.8.3, or another research arm), and side servers wrote experimental KV into production's
# cache. SIDE_SHARED_CACHE=1 restores the old behaviour.
if [ -z "${OMLX_BASE:-}" ] && [ "${SIDE_SHARED_CACHE:-0}" != 1 ]; then
  OMLX_BASE="${SIDE_BASES:-$HOME/.cache/inkling-kernels/side-bases}/$(date +%Y%m%d-%H%M%S)-$$"
  mkdir -p -m 700 "$OMLX_BASE" && cp -p "$HOME/.omlx/settings.json" "$HOME/.omlx/model_settings.json" "$OMLX_BASE/"
fi
exec ${OMLX_BIN:-omlx} serve --host 127.0.0.1 --port ${SIDE_PORT:-8011} --model-dir "${OMLX_MODEL_DIR:-$HOME/models}" --memory-guard-gb 470 ${OMLX_BASE:+--base-path "$OMLX_BASE"}
