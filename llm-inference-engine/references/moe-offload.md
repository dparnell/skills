# MoE models larger than VRAM (quantized experts + a GPU expert cache)

From `inkling`: Inkling-2-Mini (26B total / 3.4B active, 128 experts × 24 layers, a 12-layer core
looped 3×) on a 16 GB RTX 5080. The checkpoint is 19.5 GB, 15.7 GB of it experts. Dense weights
(attention, router, embeddings/unembedding, ~2.3 GB) stay resident; experts are cached.

## Keep experts in their checkpoint format

- **Do not dequantize experts at load time.** NVFP4 is ~4.5 bits/weight; dequantizing to bf16
  quadruples the bytes, which is what makes the model not fit. Dequantize inside the matmul
  kernel's weight-tile load instead.
- **Round the dequantized value to bf16 in the shader** when the reference dequantizes to bf16
  (`round_bf16`: `(bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000`). Activations stay f32.
- Formats seen (read the converter in the transformers PR, e.g. `Inkling2LoopDequantizeExperts`):
  - **NVFP4**: two E2M1 codes per byte, **even element in the low nibble**; one FP8 E4M3 scale per
    16 values; a per-expert factor `amax / outer_scale_denominator`. Value =
    `e2m1 * scale * factor`, multiplied in that order, then cast.
  - **MXFP8**: FP8 E4M3 values, one E8M0 byte scale per 32 values: `2^(s - 127)`.
  - Fused gate/up (`w13`) rows may be **interleaved** (row 2j = gate j, 2j+1 = up j); the
    converter's `Interleave` op tells you.
- `hf_quant_config.json` lists per-tensor formats; mixed checkpoints are common (here NVFP4 for
  layers 0–19, MXFP8 for 20–23). Activation-quantization rules in it ("fouroversix_mae") matter
  only if you also quantize activations; the transformers reference does not.

## The slot cache

- Fixed-size **slots** per format (NVFP4 4.48 MB, MXFP8 8.21 MB per expert), laid out
  `[q13 | s13 | q2 | s2 | factors]` in u32 words. Slots live in **pools**, each one storage buffer
  under the max binding size; MoE dispatches run once per pool that has work.
- **Upload on miss** with `queue.write_buffer` straight from the memory-mapped checkpoint (four
  contiguous slices per expert). Safe w.r.t. in-flight work because the write lands at the start of
  the next submission, after earlier submissions in queue order.
- **Never evict an expert the current layer needs**: stamp all of this call's experts first.
- The cache must hold at least one full layer of the largest format (all 128 experts can be hit
  by one prefill chunk).
- **Eviction: LFU with aging, not LRU.** Prefill touches nearly every expert of every layer in a
  fixed cycle, which is LRU's worst case (≈0% hits once the cache is smaller than the cycle).
  Decayed use counts (halve every N calls) keep a stable hot set: 4K-token prefill went from 295
  to 347 tok/s, warm prefill to 416 tok/s.
- **Warm the OS page cache** in a background thread at startup (touch one byte per 4 KiB of the
  expert tensors). The first request otherwise pays disk reads inside the critical path (18 s vs
  1.2 s for a 512-token prefill).

## Routing needs a host round trip

This applies when experts are streamed. If a compressed checkpoint fits in VRAM, group on the GPU
with indirect dispatch instead (see gpu-kernels.md) and none of the syncs below are needed.

- Router logits → top-k on the GPU → read back ids/weights (one small `MAP_READ`) → host groups
  assignments by expert, ensures residency, writes the sorted assignment list and tiles → MoE
  dispatches. That is **one sync per layer application** (48 per token here, ~0.6 ms each).
- Decode (≤ 32 assignments): GEMV per (assignment, 4 rows); prefill: grouped GEMM over tiles of
  ≤ 64 assignments sharing one expert. Store outputs in sorted order and combine per token with an
  inverse map (no atomics).
- With a ~99% decode hit rate the 48 syncs, not PCIe, bound decode (~25 tok/s). The next step
  would be optimistic routing: run the whole token without syncs against a GPU-side
  expert→slot table, read back a miss flag, and recompute from the first missing layer; that needs
  idempotent state updates (position-keyed conv rings, position-addressed KV), which is why those
  were built that way.

## VRAM budgeting

- Size the expert cache from **free** VRAM (NVML `memory_info`, minus what other processes use),
  after accounting for everything else: dense weights, KV caches (global layers × ctx, sliding
  layers × (window + chunk + rewind slack)), activations, the vision tower, and ~1.5 GB headroom.
  An optimistic estimate ended in `Out of Memory` at startup.
- Log the bytes actually allocated (a `Drop`-tracked counter on the buffer type) so the estimate
  can be checked.
- Expose `--expert-cache-gb` and `--no-vision` (frees ~0.9 GB for experts).

## Looped (shared-weight) layers

- Each pass through a looped layer is a separate *layer application* with its **own KV cache and
  conv state** (48 states for 24 weight layers here).
- Later passes restart from the pre-loop state and read "messages" from the previous pass's
  outputs; keep those in their own buffers (a buffer can't be both copy source and destination,
  nor read and written in one dispatch).
