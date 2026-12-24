# GPU design and kernels

The details below are written for wgpu/WGSL, which is the strictest target: no native bf16, a
16 KiB portable workgroup-memory limit, and storage bindings capped at about 2 GiB. The same
structure carries over to Vulkan/GLSL, Metal or CUDA.

## Data types

| Data | Format | Why |
| --- | --- | --- |
| Weights | bf16, two packed per `u32`, unpacked in-shader (`bitcast<f32>(w << 16)` and `w & 0xffff0000`) | half the bandwidth of f32, exact to the checkpoint |
| Activations | f32 | avoids accumulating error across layers; cheap compared with weight traffic |
| KV cache | f16 via `pack2x16float` / `unpack2x16float` | halves cache bandwidth; accuracy was fine. For 8 bits see batching.md |
| Norm and bias vectors | f32 | tiny |

Matrices larger than the max storage binding are **split by rows** into chunks. Keep chunk sizes a
multiple of the GEMM tile (64 rows), so a tile never straddles two chunks. The matmul helper loops
over the chunks with an output offset.

## Dispatch plumbing

- **One binding convention for every kernel**: `@binding(0)` is a small uniform parameter block
  (`array<vec4<u32>, N>`, with floats passed as `bitcast`), and `@binding(1..)` are storage
  buffers.
- **One uniform buffer per forward pass**, with one aligned slot per dispatch
  (`min_uniform_buffer_offset_alignment`), uploaded with a single `write_buffer`. Bind groups then
  never change between passes and can be **cached** by (pipeline, buffer ids, slot). Use auto
  layouts.
- **A recorder** collects dispatches into compute passes and can `flush()`: submit what has been
  recorded so far and keep slot numbering. Flushing every N layers is how the OS watchdog is
  avoided.
- **Readback**: copy into a `MAP_READ` staging buffer at the end of the pass, then map. Read back
  only logits (or one hidden row), never full activations, except in debug dumps.
- Warn at startup when any pipeline takes more than 0.5 s to compile. That is how the 60 s DX12
  zero-init problem was found.

## Kernel set

These kernels were enough for a hybrid conv + attention LLM, a ViT-style vision tower, a
conformer-ish audio encoder, a depth transformer and a codec:

| Kernel | Notes |
| --- | --- |
| `embed` | gather rows of the bf16 embedding (also split by rows) |
| `inject` | overwrite chosen rows of the residual with precomputed media features |
| `rmsnorm`, `rmsnorm_add` | one workgroup per row. `w_stride` gives each row its own weights (e.g. per-codebook output norms in the depth decoder); `rmsnorm_add` fuses post-norm with the residual add |
| `layernorm`, `bias_act` | vision/audio encoders: bias + exact erf-GELU or SiLU |
| `gemv` | decode: 4 output rows per 256-thread workgroup, 64 threads per row, workgroup reduction |
| `gemm` | prefill: 64×64 output tile per workgroup, 4×4 per thread, K step 32, vec4 accumulators, X and W tiles in workgroup memory |
| `qkv_prep` | one workgroup per (token, head): per-head QK RMSNorm + RoPE on q/k in place, k/v stored as f16 into the caches. Row layout `[q | k | v | gate]` from one fused projection |
| `attention` + `attn_combine` | decode: split-K, one workgroup per (token, head, split), online softmax with partial (acc, max, sum) merged by the combine kernel, which also applies the output gate |
| `attention_tiled` | prefill and encoders: 8 queries × 32-key tiles per workgroup, K/V tiles in workgroup memory as packed f16. Supports causal, sliding-window and bidirectional masks |
| `conv` (1-D causal, carried state), `conv2d_gated` (3×3 over the patch grid), `conv2d_s2` (stride-2 downsampler, windowed with halos) | short convolutions |
| `silu_mul`, `add`, `copy`, `depth_in` | glue |

For models with many small layers, replace the glue kernels with fused ones in decode; dispatch
count can be the bottleneck (see performance.md).

## Attention specifics

- **GQA**: the KV head is `h / (n_heads / n_kv_heads)`. Fold the softmax scale into Q.
- **Sliding-window caches are ring buffers**: position `p` lives in slot `p % cap`, with
  `cap = window + prefill_chunk`, so a whole chunk's keys fit alongside the window.
- **Split-K for decode** makes long-context decode use the whole GPU. Pick split length from
  `pos + t`; the earlier `ctx`-based formula overflowed for huge contexts.
- **The tiled multi-query kernel** reads each K/V row once per 8 queries instead of once per query.
  It took 16K-token prefill from 1,145 to about 2,200 tok/s. Keep workgroup memory under 16 KiB
  (QT=8, KB=32, head_dim ≤ 128).
- **Use two `vec4` accumulators instead of an `array<f32, 8>`** in the tiled kernel. The DX12
  compiler otherwise fully unrolls dynamic indexing and compiles for a minute.
- **The RoPE table** is uploaded per chunk (cos/sin per position). Axial 2-D RoPE for vision is
  just a different table; keep the "round to bf16" decision per model.
- **Attention sinks** (one extra logit per (token, head) with zero value): start the online
  softmax at `m = sink, l = 1, acc = 0`. In split-K, partials start at `m = -inf, l = 0` and the
  combine kernel folds the sink in once.
- **Hidden-state-conditioned relative bias** (`bias = rel_state[q, h, :16] · proj[:, distance]`
  for `distance < extent`): keep the small per-query state in workgroup memory and compute the
  bias inside the score loop instead of materialising a `[q, h, k]` tensor.
- **Masks in tiled attention**: a key is valid only if `kpos <= qpos`, it is inside the window,
  and (in split-K) inside this split's range; use an explicit validity flag rather than relying
  on `exp(-inf)` (a fully masked tile with a finite running max would add `exp(0)`).
- Without RoPE, positional information can come entirely from short causal convs on K/V, a
  relative bias and log-length query scaling; check the modeling code before assuming RoPE.

## Quantized weights in-shader

- Unpack while loading the GEMM weight tile: NVFP4 = 8 values per u32 (low nibble first) with an
  FP8 E4M3 scale per 16; MXFP8 = 4 values per u32 with an E8M0 scale per 32. Decode FP8/FP4
  branch-free with `select`, multiply by the scales, then round to bf16 if the reference does.
- Grouped expert GEMM: tiles of ≤ 64 assignments that share one expert slot; the X tile is
  gathered by an index list (token = assignment / top_k). Write outputs in sorted-assignment
  order and combine per token with an inverse map, so no atomics are needed.
- Short convs with carried state: keep the last k inputs in a ring indexed by `position % k`;
  the conv reads earlier positions from the ring and a second dispatch stores the chunk's last
  rows. Recomputing a position is idempotent, and snapshots are a small copy. With a ring longer than
  history + chunk, short chunks can store their inputs in the conv itself, and rows can be dropped.

- **MoE routing without a host round trip**: when all experts fit in VRAM, group assignments by
  expert in a compute shader that also writes the indirect dispatch arguments. `neutrino` has no
  readback until the logits. For a single token, skip grouping and run the experts directly.
- **Vendor weight formats** (`neutrino`: normal-float and trellis codes over Hadamard-rotated
  inputs): decode in-shader, and write a CPU decoder with unit tests first (rotation is
  orthogonal, packed and interleaved layouts agree). Write the format down in `docs/`.

## Convolutions over images and audio

- **Vision**: patchify on the host into the exact vector layout the reference uses
  (`[c][t][py][px]` here), in **merge-block order**, so 2×2 patch merging later is a reshape.
- **Audio downsampling** (three stride-2 2-D convs) is channel-last. Long clips are processed in
  windows with halos, and windows must reproduce whole-clip outputs bit for bit. Permute the
  following linear layer's weights to match the (freq, channel) flatten order.

## Portability notes

- Default to `Backends::from_env().unwrap_or(PRIMARY)`. Don't hard-code a preference: after the
  GEMM rewrite, Vulkan and DX12 performed the same.
- Integrated or software adapters need smaller submissions to dodge the watchdog. How many layers fit
  depends on the model: `neutrino` needed one submission per 8 dispatches and prefill chunks of 64
  instead of 512. Do it inside `dispatch()`, so that no code path can forget.
- Compile every kernel on DX12 regularly, not only at the end: FXC rejects code Vulkan accepts.
- **You may have more test hardware than you think.** Desktop CPUs often include an integrated GPU,
  and WSL with Mesa's lavapipe (`mesa-vulkan-drivers`) runs the engine on Linux in software: 19 tokens
  in 7 s, enough to compare logits. List the adapters before writing "untested".
- **For platforms you don't have, use CI**: a unit test that creates the device and compiles every
  kernel, run on Linux (lavapipe), macOS and Windows runners. It has to say when it skipped for lack
  of an adapter, or a green job means nothing.
- Test on at least one non-NVIDIA GPU. The kernels were correct on an AMD iGPU but about 30×
  slower, because it is bandwidth-bound.
