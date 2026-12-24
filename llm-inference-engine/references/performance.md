# Performance

## Know which bound you are in

- **Decode (one token) is memory-bandwidth-bound.** Every weight byte is read once per token. The
  ceiling is `bandwidth / bytes_of_weights_touched_per_token`, so compare measured tok/s against
  it before optimising arithmetic. What helps: fewer bytes (bf16 → int8/4 quantisation), fusing
  kernels so activations stay on chip, and fewer submissions. Tiling and cache tricks barely help.
- **Prefill and encoders are compute-bound.** What helps: GEMM tiling with more outputs per
  thread (more reuse per load), enough independent FMA chains per thread to hide latency, and
  attention that reuses K/V across several queries.

## What mattered in this project

Measured on an RTX 5080 (Windows 11), with bf16 weights, f32 activations and an f16 KV cache.

| Change | Effect |
| --- | --- |
| Disable naga workgroup zero-init (`zero_initialize_workgroup_memory: false`) | DX12 startup about 60 s → 1.9 s (Gemm 36 s and AttentionTiled 27 s of compile time) |
| GEMM rewrite: 64×64 tile, 4×4 per thread, vec4 accumulators | Vulkan and DX12 equal; prefill about 4,600 tok/s at 512 tokens |
| Tiled multi-query attention (8 queries per workgroup, 32-key tiles) | 16K-token prefill 1,145 → about 2,200 tok/s |
| Split-K decode attention + combine | decode 135 / 125 / 105 tok/s at 512 / 4K / 16K context |
| Bind-group caching + one uniform upload per pass | design choice from the start (not A/B measured); keeps decode CPU overhead to recording dispatches |
| Media encoded only for the uncached suffix, and prefix cache keyed by content | follow-up turns about images skip the vision tower (268 of 285 tokens cached) |

These did **not** help: restructuring loops to fix the slow DX12 compiles (the real cause was the
zero-init), and DX12-first backend selection once GEMM was fixed.

## MoE offload (`inkling`, RTX 5080 16 GB, ~half of all experts resident)

| Change | Effect |
| --- | --- |
| Split-K decode attention (only 24 workgroups for one query without it) | decode 20.7 → 26.4 tok/s at 512 context, 13.8 → 25.0 at 4K |
| LFU-with-aging expert eviction instead of LRU | 4K prefill 295 → 347 tok/s; warm 512 prefill 309 → 416 tok/s |
| Background page-cache warm-up of the expert weights | removes disk reads from the first requests (cold 512-token prefill 18 s vs 1.2 s warm) |

- **Find the bound before optimising.** The decode hit rate was ~99%, so PCIe was not the limit;
  48 per-layer routing round trips (~0.6 ms each) and attention with too few workgroups were.
- Time the host side of expert uploads separately from GPU waits (`ensure_s` vs `route_wait_s`).
- `bench` should run the same prompt length twice: the first run measures a cold expert cache.

## Small active model, many layers: dispatch-bound decode (`neutrino`, RTX 5080)

Neutrino-2 (4.84 GB, 48 layer applications per token) reads few bytes per token, so neither
bandwidth nor arithmetic was the first limit. About 2,400 dispatches per token were: wgpu puts a
barrier between nearly all of them, at roughly 7 µs each.

| Change | Decode |
| --- | --- |
| Baseline, about 48 dispatches per layer | 32 tok/s |
| Fuse per-layer kernels, about 15 per layer | 42 tok/s |
| First round of overlapped storage loads, more threads per row in the quantised kernels | 42 → 47 tok/s |
| Spread small dense products over more workgroups (8 rows each) | 47 → 64 tok/s |
| Overlapped loads in the remaining kernels, expanded lookup table | 64 → 78 tok/s |

- **Count dispatches × 7 µs before optimising kernels.** If that is a large share of the token
  time, fuse first: norm + rotation + small dense products, conv + residual add, several same-shape
  projections concatenated into one matrix.
- **Then stop fusing.** One workgroup per token runs on one shader core. Fused kernels that also did
  dense products became the slowest ones until those products were split over workgroups again,
  each redoing the cheap normalisation.
- **Issue loads together.** Read 4–8 `vec4`s into `let`s and then combine them, instead of one load
  per loop iteration, so that their latencies overlap.
- **Expand small codebooks** when it removes per-element work (permutations applied in the table,
  signs applied by XOR on the packed f16 bits).

## Speculative decoding (`neutrino`)

76 → about 110 tok/s over five chat prompts, but only after 4-token batches went from 53 to 22 ms by
running them on the single-token kernels. See `speculative-decoding.md`.

## Method

Before building an optimisation, look for a cheap measurement that could rule it out: log what it
would have done during normal runs. That took minutes for draft trees and saved the whole feature.
Ignore the first run after a build; it once read 56 tok/s instead of 75.

0. **Add a per-kernel GPU timer early** (`bench --profile`, timestamp queries around each dispatch).
   It slows decode by about half, so use it for proportions and the plain bench for tok/s.

   **If every kernel is slower by a similar factor, suspect memory placement, not the kernels** (see
   the staging-memory entry in pitfalls.md). Run each prompt length twice: a slow first run is a
   finding, not noise to discard.
1. Add a `bench` subcommand (prompt length × generated tokens) and report prefill and decode
   separately, at several context lengths.
2. Time pipeline compiles at startup and warn on slow ones.
3. Change one thing at a time, re-run the validation suite after every kernel change, and keep the
   numbers in the README.
4. Integrated GPUs: expect bandwidth-bound decode (about 4 tok/s here for a 2B model). Make sure
   they are *correct* and don't trip the watchdog rather than fast.

## Ideas not yet exploited (portable WGSL)

- Subgroup operations (an optional wgpu feature) for reductions in gemv, norms and softmax.
- Larger per-thread output tiles in GEMM (e.g. 8×8) for prefill.
- Weight quantisation for decode bandwidth.
- Batching the prefill of several prompts (decode batching is described in batching.md).
