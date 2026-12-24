# Multimodal: vision, audio input, speech output

## General pattern for media input

1. **Preprocess on the host** exactly as the HF processor does: resize rules, normalisation,
   patch layout, mel features.
2. **Run the encoder on the GPU**, then the projector to LLM width.
3. **Expand placeholders** in the token stream: one placeholder token per encoder output row,
   like the processor does. The prompt builder must know `n_tokens(media)` before encoding.
4. **Inject** the features into the residual stream at those rows (`inject` kernel), in place of
   the token embeddings.
5. **Key the cache rows** with `MEDIA_KEY | (content_hash << 20) ^ row`, so identical media
   reuse the prefix cache and different media don't.
6. **Encode only media that overlap the uncached suffix.**

## Vision (ViT-style tower with patch merging)

- Port `smart_resize` exactly: rounding factor (patch × merge, 32 here) and min/max pixel
  budgets. The token count depends on it.
- Use the same resize filter (CatmullRom / bicubic) and normalisation (`(x/255 - 0.5) / 0.5`).
  A different filter costs accuracy quietly.
- Emit patches in merge-block order. Video-style models duplicate the time axis for images; keep
  the reference's vector layout.
- Use the vision RoPE table (axial, 2-D) and do not round cos/sin to bf16 unless the reference
  does.
- Encoder layers here were LayerNorm + GELU (erf) in the projector; check which GELU variant.

### Native-resolution towers (Inkling-2)

- **No resize at all**: the image is padded up to a multiple of the merge block (40 px) with a
  pad value given *on the 0..255 scale* (-1, so it normalises to slightly below -1), after
  compositing transparency onto a gray checkerboard. Tokens = blocks, so a 4096 px image is
  ~10K tokens and a ~40K-patch bidirectional attention: cap the budget (`--max-image-tokens`)
  and downscale beyond it, and document that this departs from the reference.
- A class token leads the patch sequence (RoPE position (0, 0), patches at (row+1, col+1)); the
  learned position grid (32×32) is **bilinearly interpolated** per patch with half-pixel
  centres; compute these weights on the host. Concatenation order of the axial RoPE halves
  matters (width first here).
- Layer scale (`ls_1`, `ls_2`) multiplies each residual branch: fuse `h + gamma * x` into one
  element-wise kernel that writes a different buffer than it reads.
- The merger takes groups of 4 consecutive patch rows (merge-block order) as one 4×D vector:
  bind the hidden-state buffer at a one-row offset to skip the class token.
- Pad GEMM inputs whose K isn't a multiple of the tile depth (patch vectors of 1200 → 1216 with
  zero weight columns).

## Audio input (log-mel + encoder)

- Decode any container on the host (Symphonia: wav/mp3/flac/ogg-vorbis/aac/m4a), mix down to mono,
  and resample with a windowed-sinc resampler to the model rate (16 kHz).
- Mel details that all had to match: periodic Hann, `n_fft` 400, hop 160, `center=False`, Slaney
  filter bank, `log10` clamped at 1e-12 (`-12` in log space), then `(x + 4) / 4`. Token count
  here: `ceil(frames / 8)`.
- The encoder ran in 256-token chunks with halos, so long clips are bounded in memory. Validate
  on a clip longer than one chunk.
- Browsers record WebM/Opus. Either support Opus server-side or have the web client capture raw
  PCM (AudioWorklet) and send WAV.

## Speech output (depth decoder + neural codec)

- The LLM's last hidden state goes through a projection into a small **depth transformer**, which
  samples one frame of N codebook codes (12 × 2017 here). The frame embedding (summed codebook
  embeddings) is fed back into the LLM as the next input row, via injection.
- MaskGIT-style schedules (e.g. unmask [4, 4, 4] codes per step) live in the depth sampler. Copy
  the reference's sampling defaults (here temperature 0.4, repetition penalty 1.2 over the last
  64 frames).
- **Codec decode**:
  - FSQ de-quantise (levels [8, 7, 6, 6]) and the tiny projections run on the host.
  - Upsample frames ×6, then run a transformer stack (sliding window 30, sandwich norms) on the
    GPU.
  - Output log-magnitude and phase, then iSTFT (`n_fft` 1280, hop 320) with the **window stored in
    the checkpoint**, and trim the reference's padding (480 samples here).
- **Stream the codec**: decode every ~8 frames and carry the overlap-add tail (960 samples)
  between calls. Check that streamed output is sample-identical to one-shot decoding.

## Generation modes (port `generate()` line by line)

- **Text**: suppress the speech-start and mixed-start tokens and all media placeholders.
- **Audio** (the prompt ends with `<|audio_start|>`): one frame per step until the end-of-audio
  code. Then feed the EOS frame back and continue in text mode.
- **Interleaved** (the prompt ends with `<|mixed_start|>`): alternate fixed blocks, here 6 text
  tokens then 12 audio frames, until text ends; then audio only.
- Always suppress placeholders in text sampling.
- System prompts select tasks on this model: `Perform TTS in {lang} using a {male|female} voice.`,
  `Perform ASR in {lang}.`, and for chat `Respond with interleaved text and audio.`. Read the
  model card for the exact strings.
- Count `max_tokens` in *slots* (text tokens + frames), and report audio frames separately in
  usage.
- A previous spoken reply can't be re-encoded without the codec's *encoder*. Replay it as its
  transcript, and document the limitation.
