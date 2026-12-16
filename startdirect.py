"""INKLING_START_DIRECT=1 (default off): a request's first block is drafted from its prompt, without the
one-token forward oMLX starts every request with.

oMLX starts a request's speculative decoding in ``_post_init_mtp``: the token sampled from the last prompt
position (``main``) is run through the model alone, the next token is sampled from that forward, both are queued,
and the first block is drafted behind the second. That forward exists for the MTP head, which drafts from the
hidden state of the newest token. The block drafter Inkling 2 uses does not: it drafts from the hidden states of
every position *before* its anchor, and the prompt's positions are already queued as its context, from the
prefill and from the step that samples ``main`` (the model hands that step's captures to the drafter, as it does
for every ordinary decode step). So the first block can be drafted with ``main`` as the anchor right away, and
the request's first verify cycle is ``[main, d1, .., dk]`` like every later one.

What a request computes does not change: the first cycle verifies the drafts against the target as any cycle
does (greedy: the target's own tokens; sampled: speculative sampling with the drafter's distribution), and the
drafter's context after it holds the same positions as with oMLX's start. One forward per request goes: beside
eight running requests it is one forward of one row, 28 ms of the step that admits the request, which every
running request waits through; for a request alone it is one forward of a few ms.

The state this start leaves is the state after a cycle that emitted one token: ``main`` queued and not in the
cache, ``next_main = main``, the block drafted. Everything oMLX does with a request state (the queue handed out
before a cycle runs, the hand back to the ordinary step, the batched and the lanes' steps) holds for it as it is.

Left to oMLX's own start, counted by reason: a forward already made for the row (oMLX's shared start of a whole
batch), a model without a block drafter or with a depth controller, logits processors, a cluster, a first token on
a commit boundary (the boundary's snapshot needs it in the cache), and a request whose prompt left the drafter no
context or one that does not end at the prompt's last position. INKLING_START_DIRECT_LOG=N logs the counters every N starts (default 500).
"""
import logging
import os

log = logging.getLogger("inkling_kernels")

ON = os.environ.get("INKLING_START_DIRECT", "") not in ("", "0")
LOG_EVERY = int(os.environ.get("INKLING_START_DIRECT_LOG", "500"))
STATS = {"direct": 0}
NEEDS = ("_post_init_mtp", "_MtpState", "_drafter_for", "_resolve_mtp_chain_depth", "_mtp_depth_fixed", "_proc_list",
         "_cluster_mtp", "_ensure_uint32")
# what the start leans on in oMLX's _post_init_mtp, as text: the block drafter's branch queues the two tokens and
# drafts behind the second, with the captured rows of the first as the newest context
BRANCH = ("drafter.draft([(gen_batch, state, captured, state.next_main, prev_buf)])",
          "state.mtp_cache = []")


def _count(reason):
    STATS[reason] = STATS.get(reason, 0) + 1
    n = sum(STATS.values())
    if LOG_EVERY and n % LOG_EVERY == 0:
        log.warning("inkling-kernels: start direct: %s", ", ".join(f"{k} {v}" for k, v in sorted(STATS.items())))


def why_not(bg, gen_batch, verify_result):
    """None when this row can start without its forward, else the reason oMLX's start runs."""
    if verify_result is not None:
        return "stock: forward already made"
    uids = getattr(gen_batch, "uids", None)
    if gen_batch._next_tokens is None or not uids or len(uids) != 1:
        return "stock: no first token"
    model = gen_batch.model
    if bg._cluster_mtp(model) is not None:
        return "stock: cluster"
    drafter = bg._drafter_for(model)
    if drafter is None or not hasattr(drafter, "_rows"):
        return "stock: no block drafter"
    chain, depth, _ = bg._resolve_mtp_chain_depth(model)
    if not chain:
        return "stock: no chain"
    if depth > 1 and not bg._mtp_depth_fixed(model):
        return "stock: depth controller"
    if bg._proc_list(gen_batch) is not None:
        return "stock: logits processors"
    # the prompt's length: the tokens so far without those handed out (a request alone has its first token out)
    prompt_len = len(gen_batch.tokens[0]) - int(gen_batch._num_tokens[0])
    align = int(getattr(model, "_omlx_mtp_commit_align", 0) or 0)
    if align > 0 and (prompt_len + 1) % align == 0:
        return "stock: first token on a commit boundary"
    row = drafter._rows.get(uids[0])
    if row is None or not row.pending:
        return "stock: no drafter context"
    if row.end is not None and row.end != prompt_len:
        # the queued context has to end with the last prompt position, the one before the anchor
        return "stock: drafter context ends elsewhere"
    return None


def start(bg, gen_batch):
    """The state after a cycle that emitted `main`: it is queued, it is the next block's first input, and the
    block behind it is drafted from the prompt's context."""
    model = gen_batch.model
    drafter = bg._drafter_for(model)
    _, depth, head_clone = bg._resolve_mtp_chain_depth(model)
    main_tok = bg._ensure_uint32(gen_batch._next_tokens)      # (1,)
    main_lp = gen_batch._next_logprobs[0]
    state = bg._MtpState(uid=gen_batch.uids[0])
    state.chain = True
    state.depth = depth
    state.head_clone = head_clone
    state.mtp_cache = []
    state.next_main = main_tok
    state.queue.append((int(main_tok.tolist()[0]), main_lp, "init"))
    # no captured rows: the context is what the prompt queued; the anchor is the newest token, as in every draft
    drafter.draft([(gen_batch, state, None, main_tok, None)])
    gen_batch._omlx_mtp_state = state


def install(bg, conc=None):
    """Called by conc once oMLX's batch generator is patched."""
    missing = [n for n in NEEDS if not hasattr(bg, n)]
    if missing:
        raise RuntimeError(f"oMLX's batch generator has no {', '.join(missing)}")
    if getattr(bg._post_init_mtp, "_ik_start_direct", False):
        return
    with open(bg.__file__, encoding="utf-8") as f:
        text = f.read()
    if not all(line in text for line in BRANCH):
        raise RuntimeError("oMLX's _post_init_mtp no longer starts a block drafter's row the way this module follows")
    from omlx.speculative.dflash import drafter as DR

    lacking = [n for n in ("draft", "observe", "seed_request", "bind_uid") if not hasattr(DR.DFlashDrafter, n)]
    if lacking or "end" not in getattr(DR._RowContext, "__dataclass_fields__", {}):
        raise RuntimeError(f"oMLX's block drafter has no {', '.join(lacking) or 'row end'}")
    omlx_start = bg._post_init_mtp

    def post_init(gen_batch, *, verify_result=None, priming_offset=None):
        reason = why_not(bg, gen_batch, verify_result)
        if reason is None:
            start(bg, gen_batch)
            _count("direct")
            return None
        _count(reason)
        return omlx_start(gen_batch, verify_result=verify_result, priming_offset=priming_offset)

    post_init._ik_start_direct = True
    bg._post_init_mtp = post_init
    log.warning("inkling-kernels: start direct on: a request's first block is drafted from its prompt, without "
                "the one-token forward")


def activate() -> bool:
    if not ON:
        return False
    import conc

    if install not in conc.POST_PATCH:
        conc.POST_PATCH.append(install)
    return True
