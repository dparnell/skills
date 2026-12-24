# Serving several requests at once

From adding `--parallel` to `neutrino` (Neutrino-2, RTX 5080): eight explanations went from 89 to 139
tok/s in total with four at a time, both with speculative decoding, and every reply stayed identical
to the one the request gets alone.

## When it pays

Time passes of 1, 2, 4 and 8 rows first (`bench --batch`). Here one row took 13 ms and four took 22,
so four requests share a pass at under half the time per token. If four rows cost nearly four
passes (3.2× on an AMD integrated GPU), there is little to gain.

If speculative decoding exists, most of the work is already done: its short multi-row passes and
bit-identical rows are what batching needs. Do it first (see speculative-decoding.md).

## Kernels: a row table and a sequence dimension

- **Give each row its own placement** through a small storage buffer, written before every pass:
  `rows[t] = (position, sequence, first row of that sequence in the pass)`. Kernels that hold state
  read the table instead of computing `pos0 + t`; the others need no change.
- **Add an outer sequence dimension to every state buffer**: KV caches, short-convolution rings, the
  draft head's caches, snapshots. Treating it as extra KV heads (`kvh = seq * n_kv + h / group`) keeps
  the addressing in one line.
- "Is the previous input in this pass or in the ring?" must compare with the sequence's first row, not
  with row 0.
- **Prefill chunks stay single-sequence**, so the long-chunk kernels only need a sequence number.
- Count storage bindings: the table took one kernel to 8, WebGPU's guaranteed limit.

## Scheduler

- Loop: admit requests while a slot is free, run one prefill chunk, then one decode pass for all
  generating requests. Keep each request's state in a struct with a `step(logits) -> next token or
  done` method; a `generate()` function with its own loop can't be interleaved.
- Prefill one prompt at a time, in smaller chunks (128 instead of 512) while others are generating,
  because they wait for it.
- **Admit nothing while a prompt is being processed.** Equal prompts (`n > 1`) then find the finished
  one's snapshot instead of each processing the prompt.
- **Prefix reuse across slots**: if another slot's snapshot matches the new prompt better, copy its
  state, even while that slot is generating: position-addressed keys before the snapshot are
  unchanged. WebGPU can't copy within a buffer, so go through a temporary one.
- Choose the free slot with the most reuse, else the least recently used.
- Share the rows of a pass between drafts, and demand more confidence with more requests: each token
  already costs less, so a drafted row has to be likelier to be worth it.
- A failure in one request (a grammar error, say) ends that request only; a GPU failure ends all.
- Skip queued requests whose client has gone before spending a prefill on them.

## Memory

Each sequence needs its own cache of `--ctx` tokens. Four at 32K took 11.9 GB in f16 and 8.6 GB in
int8. The f16 case did not fail: it overflowed into system memory and prefill halved. Report the
bytes allocated, and recommend the quantised cache with parallel requests.

## 8-bit KV cache

- One f32 scale per (head, position), the largest magnitude of the vector, and `pack4x8snorm`. In the
  shaders `unpack4x8snorm(x) * scale` replaces `unpack2x16float`. Put the scales after the data in the
  same buffer to save a binding.
- Compile both formats from one source with a `const KV8: bool`.
- Result: 0.8 GB saved at 32K, same speed.
- KL on one short prompt rose from 3e-6 to 6e-5, which says nothing about quality. **Measure
  perplexity on real text**, from the start and deep into the context: +0.4% and −0.2% over 1,000
  tokens each.

## Test

Send varied requests one by one, then all at once, and compare the texts for equality: greedy,
sampled with a seed, penalties, a long prompt, reasoning, a JSON schema, `n = 4` with logprobs. Also
close connections mid-reply and check that the next request is answered promptly.
