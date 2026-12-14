"""Use a different DSpark drafter checkpoint for Inkling 2 (``INKLING_DSPARK_WEIGHTS``).

``INKLING_DSPARK_WEIGHTS="<substring>=<path to mtp.safetensors>"``: when oMLX loads the bundled
DSpark drafter of a model whose path contains <substring>, it reads the weights from <path>
instead of ``<model>/mtp.safetensors``. The model id, its config (block size, tapped layers) and
everything else stay as they are, so the checkpoint must have the bundled drafter's architecture
(checked: same tensor names, shapes and dtypes, else the bundled weights are used).
Several models: a comma list, ``"<substring>=<path>,<substring>=<path>"``; the first entry whose
substring is in the model's path is used, so name the more specific model first (a drafter
fine-tuned to one build, then the general one).

Used for intuit/Inkling-2-Mini-dspark (Apache-2.0): same architecture as the drafter bundled with
mlx-community/Inkling-2-Mini-oQ4e-mtp, higher acceptance (NOTES, "DSpark drafter checkpoints").
Acceptance reads each draft's real distribution, so the output distribution is unchanged.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger("inkling_kernels")
_DONE = False


def _same_layout(a: Path, b: Path) -> bool:
    from safetensors import safe_open
    with safe_open(str(a), "np") as fa, safe_open(str(b), "np") as fb:
        ka, kb = set(fa.keys()), set(fb.keys())
        if ka != kb:
            return False
        return all(fa.get_slice(k).get_shape() == fb.get_slice(k).get_shape()
                   and fa.get_slice(k).get_dtype() == fb.get_slice(k).get_dtype() for k in ka)


def activate(spec: str | None = None) -> None:
    global _DONE
    spec = spec or os.environ.get("INKLING_DSPARK_WEIGHTS", "")
    specs = [(pat, Path(os.path.expanduser(wp))) for pat, _, wp in (x.strip().partition("=") for x in spec.split(","))
             if pat and wp]
    if _DONE or not specs:
        return
    from omlx.patches.inkling2 import dspark as ds

    orig = ds.load_inkling2_dspark_model

    def load(model_path):
        path = Path(model_path)
        bundled = path / ds.DRAFT_FILENAME
        weights = next((w for pat, w in specs if pat in str(path)), None)   # first match: specific models first
        if weights is not None and weights.is_file() and bundled.is_file() and _same_layout(bundled, weights):
            old = ds.DRAFT_FILENAME
            ds.DRAFT_FILENAME = str(weights)   # path / absolute -> absolute
            try:
                model = orig(model_path)
            finally:
                ds.DRAFT_FILENAME = old
            log.warning("inkling-kernels: DSpark drafter weights from %s", weights)
            return model
        return orig(model_path)

    ds.load_inkling2_dspark_model = load
    _DONE = True


_LONG_DONE = False
_DBG = os.environ.get("INKLING_DSPARK_LONG_DEBUG") == "1"
LONG_STATS = {"short": 0, "long": 0}


def activate_long(spec: str | None = None) -> None:
    """Per-request drafter trunk routing: INKLING_DSPARK_LONG_WEIGHTS='<min_prompt_toks>:<path>'.
    Requests whose initial prompt length >= min_prompt_toks draft with the alternate 3-layer trunk
    while sharing target head4, embed, and markov_head (+0.13 GB RAM, zero shortlist rebuilds)."""
    global _LONG_DONE
    spec = spec or os.environ.get("INKLING_DSPARK_LONG_WEIGHTS", "")
    min_s, _, wpath = spec.partition(":")
    if _LONG_DONE or not min_s or not wpath:
        return
    min_toks = int(min_s)
    weights = Path(os.path.expanduser(wpath))
    if not weights.is_file():
        return
    import mlx.core as mx
    import mlx.nn as nn
    from omlx.patches.inkling2 import dspark as ds
    from omlx.speculative.dflash import drafter as DR

    orig_wrap = ds.wrap_inkling2_dspark

    def wrap(model, source_path, depth=None, fixed=False):
        drafter = orig_wrap(model, source_path, depth, fixed)
        alt = ds.Inkling2DSparkModel(model.config)
        alt.load_weights(list(mx.load(str(weights)).items()), strict=True)
        nn.quantize(alt, **ds._DRAFT_QUANT,
                    class_predicate=lambda p, m: isinstance(m, nn.Linear) and p.startswith("layers."))
        alpha = mx.softmax(alt.fuse_weight.astype(mx.float32), axis=-1).astype(mx.bfloat16)
        for idx, layer in enumerate(alt.layers):
            layer.self_attn._alpha = alpha[idx]
            layer.self_attn._mix_weight = layer.dflare_norm.weight
        a_last = alpha[-1]
        mx.eval(alt.parameters(), alpha, [l.self_attn._alpha for l in alt.layers], a_last, alt.mask_embed)
        drafter._ik_trunks = (
            (model.layers, model.norm, drafter.mask_embedding, model.markov_head._alpha),
            (alt.layers, alt.norm, alt.mask_embed, a_last),
        )
        log.warning("inkling-kernels: per-request long-context drafter trunk from %s (prompt >= %d tokens)",
                    weights, min_toks)
        return drafter

    ds.wrap_inkling2_dspark = wrap

    orig_bind_uid = DR.DFlashDrafter.bind_uid

    def bind_uid(self, request_id, uid):
        out = orig_bind_uid(self, request_id, uid)
        row = self._rows.get(uid)
        if row is not None and hasattr(self, "_ik_trunks"):
            # At bind_uid time row.fed + row.pending_len (+ restored) is the prompt token count
            plen = int(row.fed) + int(row.pending_len) + (0 if row.restored is None else int(row.restored.shape[1]))
            if row.end is not None:
                plen = max(plen, int(row.end))
            row._ik_long = plen >= min_toks
            LONG_STATS["long" if row._ik_long else "short"] += 1
            log.info("inkling-kernels: drafter route uid=%s prompt_len=%d -> %s",
                        uid, plen, "long_trunk" if row._ik_long else "base_trunk")
        return out

    DR.DFlashDrafter.bind_uid = bind_uid

    orig_db = DR.DFlashDrafter._draft_batched

    def _draft_batched(self, rows, counts=None, commit=True, **kw):   # kw: head_rows from oMLX 0.8.6rc2
        trunks = getattr(self, "_ik_trunks", None)
        if trunks is None or len(rows) != 1 or not getattr(rows[0][1], "_ik_long", False):
            if _DBG:
                k = "no_trunks" if trunks is None else ("rows%d" % len(rows) if len(rows) != 1 else "short")
                LONG_STATS[k] = LONG_STATS.get(k, 0) + 1
                if sum(LONG_STATS.values()) % 100 == 1:
                    log.warning("inkling-kernels: long-trunk debug %s row type %s", LONG_STATS, type(rows[0][1]).__name__ if rows else None)
            return orig_db(self, rows, counts=counts, commit=commit, **kw)
        if _DBG:
            LONG_STATS["routed"] = LONG_STATS.get("routed", 0) + 1
            if LONG_STATS["routed"] % 100 == 1:
                log.warning("inkling-kernels: long-trunk debug %s", LONG_STATS)
        base_t, long_t = trunks
        m = self.model
        m.layers, m.norm, self.mask_embedding, m.markov_head._alpha = long_t
        try:
            return orig_db(self, rows, counts=counts, commit=commit, **kw)
        finally:
            m.layers, m.norm, self.mask_embedding, m.markov_head._alpha = base_t

    DR.DFlashDrafter._draft_batched = _draft_batched
    _LONG_DONE = True


def log_uids() -> None:
    """INKLING_LOG_UIDS=1 (research, off by default): one log line per request with its batch-generator uid
    and prompt length. oMLX's per-request MTP finish line carries only the uid; with this a tool can tie that line
    to the request it sent (tools/accept_bench.py). Changes nothing else."""
    from omlx.speculative.dflash import drafter as DR

    if getattr(DR.DFlashDrafter.bind_uid, "_ik_log_uids", False):
        return
    orig_bind_uid = DR.DFlashDrafter.bind_uid

    def bind_uid(self, request_id, uid):
        out = orig_bind_uid(self, request_id, uid)
        try:
            row = self._rows.get(uid)
            if row is not None:
                plen = int(row.fed) + int(row.pending_len) + (0 if row.restored is None else int(row.restored.shape[1]))
                if row.end is not None:
                    plen = max(plen, int(row.end))
                log.warning("inkling-kernels: request uid=%s prompt_len=%d", uid, plen)
        except Exception as exc:  # noqa: BLE001  (a log line must never break a request)
            log.warning("inkling-kernels: request uid=%s prompt_len=? (%r)", uid, exc)
        return out

    bind_uid._ik_log_uids = True
    DR.DFlashDrafter.bind_uid = bind_uid
