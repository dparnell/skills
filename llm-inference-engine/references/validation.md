# Validation

## The reference

- **Transcribe, don't import.** A NumPy re-implementation written from `modeling_*.py` doubles
  as documentation and runs without torch. Keep it in `scripts/`, with one entry point per
  component (`reference.py` for text, `reference_mm.py vision|audio|audio-mel|depth|codec`).
- **Mirror the reference's dtype casts explicitly**: wherever the PyTorch code runs in bf16 or
  casts (`.to(dtype)`), round in NumPy too. Everything else is f32/f64.
- **Use the same binary format on both sides**: raw little-endian f32, plus a small JSON for
  shapes when needed. The engine's `dump <component> <input> <out_dir>` writes it.
- **Also ship an official dump script** (e.g. `hf_reference.py`) for people who can run
  transformers with `trust_remote_code`. If you are not allowed to run remote code yourself,
  don't work around it; document the script instead.
- **No Python numerics at all?** (no NumPy, installs blocked, or a 26B MoE that is too slow in
  NumPy): write the reference in the engine's language as an independent CPU module
  (`src/reference.rs` in `inkling`: f32, rayon-parallel matmuls, experts dequantized per use).
  It must share nothing with the GPU path except the safetensors reader, and should follow the
  PyTorch code's structure and names so a reviewer can check it line by line.
- **Expose layer dumps from both sides** in execution order (for looped models: every layer
  *application*, pass by pass), so `compare` can run over the whole stack in one loop.

## What "matching" looked like

The text model and vision tower used bf16 weights and f32 activations; the KV cache was f16.

| Component | Metric | Passing value |
| --- | --- | --- |
| Text logits (20 / 300 / 700 tokens, every prefill mode) | max abs; top-5; KL | ≤ 0.005; identical; ~1e-7 |
| Text logits on AMD iGPU | max abs | ≤ 0.006 |
| Vision features | cosine; max abs | ≥ 0.9999; 0.003 |
| Log-mel spectrogram | max abs | 4e-5 |
| Audio encoder features (incl. a 28 s multi-chunk clip) | cosine; max abs | ≥ 0.99999; 1.5e-4 |
| Depth-decoder logits | max abs; argmax | 0.004; same |
| Codec waveform | SNR | 60 dB; streaming identical to one-shot |

A max abs error around 0.05 on logits, or a cosine of 0.999 on features, was **not** fine: each
time it was a real bug, such as a wrong rounding point, a wrong norm placement or a transposed
layout.

## Paths to cover

- One token at a time vs one batched prefill vs multi-chunk prefill: all must agree.
- Sliding-window wrap-around: the prompt must be longer than window + chunk.
- Encoders on inputs longer than their internal chunk, so halos are exercised.
- Prefix-cache reuse: second request extends the first; second request shares only the prompt
  (rewind to the snapshot); a different image of the same size gets 0 cached tokens.
- Every backend you claim to support (Vulkan, DX12, Metal), and one non-NVIDIA GPU.

## Debugging a mismatch

1. Find the first layer that diverges by dumping the hidden state after every layer on both sides.
2. Within that layer, dump after each operator: norm, projection, RoPE, attention, gate, FFN.
3. Diff the shapes and layout first (transposes, interleaved vs split heads, merge order), then
   the dtype casts, then the kernel arithmetic.
4. Re-run the full suite after any kernel change. Performance rewrites (such as the GEMM
   restructure) broke previously passing paths more than once.

## MoE models: routing near-ties

A top-k router turns tiny numeric differences into discrete ones. In `inkling` every layer was
within ~1e-3 of the reference until one token at one layer chose a different 8th expert (margin
1.8e-5); from then on only that token row differed (max abs ~1, cosine 0.99997, KL 3e-12).

- **Log near-ties in the reference** (8th vs 9th score margin < ~2e-4) with layer and token.
- **Check the divergence is local**: per-row max abs at the first diverging layer should be large
  for the tied token only.
- **Compare paths that don't flip**: the token-by-token decode path happened to agree with the
  reference everywhere (max abs 0.003, KL 2.5e-15), which validates every kernel it uses.
- **Long sequences accumulate flips**: 2,000 decode steps vs one prefill differed by KL ~3e-7
  with the same argmax; that alone proves nothing either way.
- **Isolate a single step**: to test a decode-only feature (e.g. split-K attention) at long
  context, prefill N−1 tokens identically (chunked prefill must be bit-identical to single-shot),
  then run only the last token through each path. Let the CLI truncate the prompt (`--truncate`)
  and set the chunk size (`--step`) so the last chunk is exactly one token. `inkling`'s split-K
  check came out at max abs 3e-4 this way, with the sliding window wrapped.
- **Add a control to every A/B check**: a run that changes only something harmless. If the control
  gives exactly 0 and the tested path doesn't, the difference is caused by the path, not by noise.
- **Add env switches** that disable an optimisation (`INKLING_NO_SPLIT=1`) for A/B checks.

## Long contexts the CPU reference can't reach

- **Vary the ring size**: run the same prompt with two `--chunk` values, so that sliding-window
  rings wrap at different places. `neutrino` gave identical logits at 9,100 tokens.
- **Decode only the tail singly** (`--tail 100`): covers the decode kernels at depth without
  running thousands of single steps. Passing value there: KL 1.6e-6, same top 5.
- Choose a length past every threshold in the config (window, log-length scaling floor).
- These checks compare GPU paths with each other. Say so when reporting; they don't replace the
  reference.

## Before claiming anything in the README

- "Should work on X" is a guess until it has run there. The one other GPU at hand crashed on the first
  prompt longer than a chat message.
- Read architecture facts (layer counts, ranges) from the config, and check inclusive or exclusive
  ends. A range `6..18` was documented as 13 layers instead of 12.
- Compare a lossy option (KV cache precision, weight quantisation) by perplexity over 1,000 or more
  tokens of real text, not by the KL of one prompt.

## End-to-end checks

- Ship a standard-library script (`scripts/test_api.py <url>`) that covers chat, reasoning,
  streaming, tool round trip, prefix cache, stop strings and rejected input. About 15 checks run in
  10 s, so it can follow every kernel change.
- Without jinja2, test the chat template against expected strings derived by hand from its source.

- TTS → ASR round trip should give the same words.
- Interleaved replies: the streamed transcript should match what ASR hears in the audio.
- An image with known content (a red square left of a blue circle) should be described correctly.
  Generate it in the test with a dependency-free PNG writer (zlib + struct) when no imaging
  library is installed.
- Long-context recall: a code word at the start of a prompt longer than window + chunk, asked
  for at the end, exercises the global layers, the ring wrap and chunked prefill together.
- Tool calls (call emitted, `finish_reason: tool_calls`), and a follow-up request served mostly
  from the prefix cache (`cached_tokens` close to the prompt length).
- A browser or SDK client streaming end to end, including client disconnects.
