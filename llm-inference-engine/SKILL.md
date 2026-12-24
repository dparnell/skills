---
name: llm-inference-engine
description: Build, port or extend an LLM inference engine or runtime from scratch — loading a Hugging Face checkpoint, writing GPU compute kernels (wgpu/WGSL, Vulkan, Metal, CUDA-style), prefill/decode with KV caches, sampling, chat templates, an OpenAI-compatible server, and multimodal parts (vision encoders, audio encoders, speech/codec output). Use when asked to implement a model runtime, write or optimise transformer kernels, validate a custom implementation against a reference, or add image/audio/TTS support to an inference server, or run a mixture-of-experts model larger than GPU memory (quantized NVFP4/MXFP8 experts, expert caching/offload), or add speculative decoding (draft heads, MTP), concurrent requests, structured output or a quantised KV cache. Distilled from building Rust + wgpu runtimes for LFM3-Omni, Inkling-2-Mini and Neutrino-2.
---

# Building an LLM inference engine

Lessons from three Rust + wgpu (WGSL) runtimes behind OpenAI-compatible servers:

- `lfm3`, for LiquidAI's LFM3-Omni-2B: a hybrid conv + attention LLM with a vision tower, an
  audio encoder, a depth decoder and a neural codec (text, image and audio in; text, speech or
  interleaved out).
- `inkling`, for Thinking Machines' Inkling-2-Mini: a 26B-total / 3.4B-active looped MoE (a
  12-layer core run 3×), block attention residuals, attention sinks and relative-position bias
  instead of RoPE, NVFP4/MXFP8 experts, and a native-resolution vision tower, on a 16 GB GPU that
  cannot hold the 19.5 GB checkpoint.
- `neutrino`, for Fermion Research's Neutrino-2: Inkling-2-Mini compressed to 4.84 GB in a vendor
  format (normal-float and trellis codes over rotated inputs), fully resident on the GPU.

The workflow below transfers to any architecture and any GPU API. When a previous engine exists,
reuse its plumbing (GPU recorder, safetensors mmap, sampler, metrics, dashboards, server
skeleton) and spend the time on the model.

## The one rule: validate every stage against a reference before moving on

Most of the time on a project like this goes on bugs that produce *plausible* output: fluent text
that is subtly wrong, or audio that sounds almost right. Before writing a kernel, have a way to
compare its output to ground truth:

1. **Write an independent CPU reference** in NumPy, transcribed from the model's `modeling_*.py`.
   Dump intermediates (embeddings, each layer's output, logits) to raw `.bin` files. If running
   the official code is impossible (no torch, or `trust_remote_code` is not allowed), the
   transcription *is* the reference. Also ship a script that dumps the same tensors from the
   official implementation, so someone else can close the loop.
2. **Give the engine a `dump`/`logits` subcommand** for every component, writing the same format.
3. **Compare with explicit metrics**: max abs error, cosine similarity, same top-k/argmax, and KL
   for logits. Typical passing numbers are in `references/validation.md`.
4. **Exercise every code path**: single token vs batched prefill, multi-chunk prefill, sliding-
   window ring wrap-around, long inputs that span encoder chunks, streaming vs one-shot decode.
5. **End-to-end round trips** catch what per-tensor checks miss: TTS → ASR should transcribe
   back exactly; an image of known shapes should be described correctly.

Never report a component as working because its output "looks reasonable".

If the official model can't be run (no torch, installs not permitted, not enough RAM), write the
reference **in the engine's own language as a separate CPU path** that shares nothing with the
GPU code but the weight reader (`inkling reference`: Rust + rayon, 20 tokens through 48 MoE layer
applications in ~18 s). Still ship an official-implementation dump script for someone else to run.

**MoE models diverge legitimately at routing near-ties**: two experts' top-k scores can differ by
1e-5, and f32 noise picks the other one. Log the router margin in the reference; a divergence
that starts at one layer, on one token row, where the margin is tiny is not a bug. Validate around
it by comparing other code paths (token-by-token vs batched) and isolated single-step tests (see
`references/validation.md`).

## Build order

Each step is validated (as above) before the next starts:

0. **Find the reference implementation.** New releases often ship weights and config with **no
   modeling code** (the architecture name is all `config.json` gives). Look for day-0 support PRs
   in transformers, vLLM, SGLang, llama.cpp and MLX (`gh search`, PR lists, the model card's
   framework links), and save the files **verbatim** with a `SOURCES.md` of URLs and commit SHAs
   (they are unmerged and will change). Prefer the transformers PR as the readable reference; its
   `conversion_mapping.py` / `core_model_loading.py` map checkpoint names to modules and spell out
   dequantization, row interleaving and tensor merges that nothing else documents. Also read the
   safetensors **header over HTTP** (Range request for 8 bytes, then the header) to get every
   tensor's dtype and shape before downloading 20 GB.
1. **Read the checkpoint**: `config.json`, `generation_config.json`, `tokenizer_config.json`,
   `chat_template.jinja`, the modeling code, and the safetensors header (names, shapes, dtypes).
   Write down every operator, every special token id, and every place the reference rounds
   (e.g. bf16 casts).
2. **Weights**: mmap safetensors (single file or sharded index) and upload once. See
   `references/gpu-kernels.md` for the layout.
3. **Tokenizer and chat template**: use the HF `tokenizers` crate/library and render the
   checkpoint's own Jinja template. Make the output byte-identical to `apply_chat_template`.
4. **One layer, then the stack, then the logits**, on a short prompt, compared to the reference.
5. **Decode loop**: KV cache, single-token kernels, sampler, stop conditions.
6. **Prefill chunking and prefix caching**, validated at long contexts.
7. **Server**: OpenAI-compatible endpoints, streaming, tools. See `references/serving.md`.
8. **Extra modalities**, one at a time, each with its own reference. See `references/multimodal.md`.
9. **Performance**, last, and measured. See `references/performance.md`.
10. **Speculative decoding**, if the model has a draft head: once single-token decode is fast. See
   `references/speculative-decoding.md`.
11. **Concurrent requests and a quantised KV cache**, if wanted. See `references/batching.md`.
12. **Operability**: model download and a portable default model location (never a path from your
   own machine), metrics, dashboard, built-in UI. See `references/serving.md`.

## Architecture that worked

- **A generic layer stack.** Every network (text backbone, audio encoder, vision tower, depth
  decoder, codec) was the same few operators with different settings. A single
  `Stack { spec, record(), advance() }` driven by a `StackSpec`, with per-layer mixer choice,
  attention mask kind, RoPE table, norm placement and window, replaced five hand-written models.
  Look for this reuse before writing per-network code.
- **Engine on its own thread**, which owns the GPU and the model state. Requests arrive over a
  channel; results are sent back as events (`Delta`, `Audio`, `Done`, `Error`). The HTTP server
  never touches the GPU. Start with one request at a time; see
  `references/batching.md` for serving several.
- **Prefix cache by row keys**: keep a `Vec<u64>` key per cached position. Use the token id, or
  for injected rows (image/audio features, speech frames) a tagged content hash. A new prompt
  reuses the longest matching prefix. Snapshot the state at `prompt_len - 1` so the next request
  can rewind and recompute the last token to get its logits. The key must include media
  content, otherwise a different image under the same placeholder tokens reuses stale state.
- **Host-side sampling** from the full logit vector is fine at this scale (temperature, top-p/k,
  min-p, penalties, logit bias, seed).
- **Modality modules are optional at load time** (`--no-vision` etc.) and their availability is
  reported in `/v1/models`, so clients and the UI adapt.
- **MoE larger than VRAM**: dense weights resident; experts kept in their quantized checkpoint
  format, dequantized in-shader, held in a slot cache with LFU-with-aging eviction and streamed
  from the mmapped checkpoint on a miss. See `references/moe-offload.md`.
- **Parse output at the token level.** Chat formats built from special tokens (message headers,
  `content_thinking`, `invoke_tool_json`, end-of-message) are cleaner to parse as a state machine
  over token ids than over decoded text: reasoning, content and complete tool calls come out as
  events, with incomplete UTF-8 held back until the next token.
- **Per-sequence recurrent state** (short-conv histories) is stored as a ring keyed by
  `position % k`, and snapshotted (a few KB per layer) for prefix-cache rewinds. KV caches are
  addressed by position and need no snapshot; size sliding-window rings as
  `window + chunk + rewind slack` so a rewind after a few thousand generated tokens is still valid.

## Hard-won pitfalls (read before writing code)

The full list, with symptoms, is in `references/pitfalls.md`. The most expensive ones:

- **Rounding must match the reference exactly where the reference rounds.** For example,
  transformers casts RoPE cos/sin to bf16 in the text model but not in the vision tower or codec.
  The wrong choice gives errors that look like "normal bf16 noise" and pass casual checks.
- **Audio front ends must match bit for bit**: window type (periodic vs symmetric Hann),
  `center`, mel scale (Slaney vs HTK), log base and clamp, normalisation. A wrong mel still
  "works" with degraded accuracy.
- **Upload staging memory can push activations out of VRAM.** Submit and poll every 256 MB while
  loading weights; without it prefill after loading was up to 5× slower.
- **Speculative decoding hides its own bugs.** A miswired draft head still gives correct text, just
  fewer accepted drafts, so validate it against its own reference. Replies stay identical to plain
  decoding only if a short batch gives bit-identical logits to single steps; test for exactly 0.
- **Dispatch count can bound decode.** With thousands of dispatches per token, fuse kernels before
  tuning them, but keep dense products spread over many workgroups.
- **Shader compilers on DX12 (FXC/DXC via naga)**: wgpu's default zero-initialisation of
  workgroup memory made pipeline compiles take about 60 s. Disable it with
  `zero_initialize_workgroup_memory: false` when every kernel writes before it reads. FXC also
  rejects variables it thinks may be uninitialised and barriers in non-uniform control flow;
  write those parts branch-free with `select()`.
- **OS GPU watchdogs (Windows TDR)** kill long submissions on slow or integrated GPUs. Split each
  forward pass into submissions of a few layers each, and on integrated GPUs of a few dispatches.
  Test there with a prompt of several hundred tokens: a short one passes and proves nothing.
- **Generation state machines** for speech and interleaved models are subtle: which tokens to
  suppress per mode, feeding the end-of-audio frame back, switching modes mid-reply. Port them
  line by line from the reference `generate()`.
- **Completions need BOS; chat templates usually add it themselves.** Check that neither path
  double-adds it or leaves it out (some models, like Inkling, have no BOS at all).
- **WebGPU usage rules are strict**: one buffer can't be bound read-only and read-write in the same
  dispatch, and `copy_buffer_to_buffer` can't copy within one buffer. Use separate buffers and
  record copies inline (end the compute pass, copy, start a new one).
- **`queue.write_buffer` lands at the start of the next submission**, before every command in it.
  Never rewrite a buffer mid-recording for two uses in one submission; give each use its own
  region.

## Reference files

| File | Read when |
| --- | --- |
| `references/gpu-kernels.md` | designing buffers, dispatch, and the matmul, attention, norm and conv kernels |
| `references/validation.md` | writing the NumPy reference, choosing tolerances, debugging mismatches |
| `references/multimodal.md` | vision encoders, audio encoders, speech/codec output, interleaved generation |
| `references/serving.md` | OpenAI API details, streaming, audio endpoints, model download and default location, metrics/TUI, web UI |
| `references/performance.md` | measuring and optimising prefill/decode; what mattered and what didn't |
| `references/moe-offload.md` | MoE checkpoints bigger than VRAM, NVFP4/MXFP8 experts, expert caching, looped layers |
| `references/speculative-decoding.md` | adding a draft head or any other drafting; short batches, rollback, lossless acceptance |
| `references/batching.md` | serving several requests at once; 8-bit KV cache |
| `references/pitfalls.md` | anything behaves strangely, or before starting on a new backend |
