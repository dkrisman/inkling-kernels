"""Pinned randomness and a per-request digest of what was generated (wave beta, FABLE).

  FABLE_SEED=n     request number i of a server gets seed n + i

Two servers started with the same FABLE_SEED and sent the same requests in the same order then
draw the same random numbers, so their responses can be compared token for token: the same
digest means the same accepted counts and the same emitted tokens in every cycle.

What is pinned:
  - mx.random: oMLX seeds it per request when the request carries a seed; a request without one
    is given n + i here (omlx.request.SamplingParams);
  - the acceptance kernel's counter seed (accept._SEED), restarted from the request's seed;
  - the fused drafter's per-call seed (draftfuse.py reads os.urandom): a counter stream from the
    request's seed.
Each request logs "fable trace: request i seed s cycles c tokens t digest d".
Measurement only: a pinned server repeats itself, so this is not for production.
"""
import hashlib
import logging
import os

import mlx.core as mx

log = logging.getLogger("inkling_kernels")
_ST = {"req": 0, "seed": None, "ctr": 0, "hash": None, "cycles": 0, "gen": None, "n": 0}


def install() -> None:
    import accept as A
    import draftfuse as DF
    from omlx import request as RQ
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    base = int(os.environ["FABLE_SEED"])
    same = bool(os.environ.get("FABLE_SEED_SAME"))        # every request the same seed (a determinism check)
    dump = int(os.environ.get("FABLE_SEED_DUMP", "0") or 0)

    # 1. every request carries a seed
    orig_init = RQ.SamplingParams.__init__

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        if getattr(self, "seed", None) is None:
            self.seed = base if same else base + _ST["n"]
            _ST["n"] += 1

    RQ.SamplingParams.__init__ = __init__

    # 2. when oMLX seeds mx.random for a request, restart the other generators from the same seed
    real_seed = mx.random.seed

    def seed(s):
        real_seed(s)
        _ST.update(seed=int(s), ctr=0, hash=hashlib.sha1(), cycles=0)
        A._SEED.update(base=(int(s) * 0x9E3779B97F4A7C15 + 0x1234567) & 0xFFFFFFFFFFFFFFFF, n=0)

    mx.random.seed = seed

    # 3. the fused drafter's per-call seed
    class _Os:
        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def urandom(n):
            _ST["ctr"] += 1
            return hashlib.blake2b(f"{_ST['seed']}:{_ST['ctr']}".encode(), digest_size=n).digest()

    DF.os = _Os()

    # 4. the digest: every settled packet (accepted count, drafts, residual draws, bonus)
    orig_settle = bg._settled_verify

    def settled(host, *a, **k):
        out = orig_settle(host, *a, **k)
        if _ST["hash"] is not None:
            _ST["hash"].update(repr([int(x) for x in out]).encode())
            _ST["cycles"] += 1
            if _ST["cycles"] <= dump:                      # FABLE_SEED_DUMP=n: the first n packets of every request
                log.warning("fable packet: request %d cycle %d %s", _ST["req"], _ST["cycles"], [int(x) for x in out])
        return out

    bg._settled_verify = settled

    orig_cycle = bg._run_verify_cycle_chain

    def cycle(gen_batch, state, **kw):
        _ST["gen"] = gen_batch
        return orig_cycle(gen_batch, state, **kw)

    bg._run_verify_cycle_chain = cycle
    orig_log = bg._log_mtp_stats

    def log_stats(*a, **k):
        gen, h = _ST["gen"], _ST["hash"]
        toks = []
        try:
            toks = [int(t) for t in gen.tokens[0]] if gen is not None else []
        except Exception:  # noqa: BLE001
            pass
        log.warning("fable trace: request %d seed %s cycles %d tokens %d digest %s tokens-digest %s",
                    _ST["req"], _ST["seed"], _ST["cycles"], len(toks), h.hexdigest()[:16] if h is not None else "-",
                    hashlib.sha1(repr(toks).encode()).hexdigest()[:16])
        _ST["req"] += 1
        _ST.update(hash=None, gen=None)
        return orig_log(*a, **k)

    bg._log_mtp_stats = log_stats
    log.warning("fable seed: pinned randomness, request i gets seed %d + i", base)
