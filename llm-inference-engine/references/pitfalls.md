# Pitfalls (symptom → cause → fix)

## Numerics and model semantics

| Symptom | Cause | Fix |
| --- | --- | --- |
| Logits off by about 0.01–0.05; text still fluent | RoPE cos/sin rounding differs from the reference (bf16 in text, f32 in vision/codec) | per-model `bf16` flag on the RoPE spec |
| First token after a cached prompt is wrong | snapshot taken after the last prompt token, so its logits were never recomputed | snapshot at `len - 1`; on reuse, re-feed the last token |
| Different image, same answer as before | prefix-cache key used the placeholder token ids | key media rows by content hash |
| Completions garbage, chat fine | missing BOS on the raw completions path | add BOS for `/v1/completions` only |
| ASR slightly worse than the reference | mel details (Hann periodic, `center`, Slaney, log clamp) | match the feature extractor line by line |
| Speech fine, then the model rambles after it | EOS frame not fed back, or wrong suppression per mode | port the reference `generate()` state machine exactly |
| Wrong layer output only past a certain context | sliding-window ring buffer too small for a full prefill chunk | `cap = window + chunk` |
| Overflow or NaN with a huge `--ctx` | split-K length computed from max context | derive it from `pos + t` |
| Reading a hidden state for debugging returns junk | read past the rows actually written in that chunk | bound debug reads by the rows written |
| One token row diverges from a certain MoE layer on; everything else matches | top-k routing near-tie (margin ~1e-5) flipped by f32 noise | not a bug: log router margins, compare other paths (see validation.md) |
| Greedy text changes when speculative decoding is on, although logits agree to KL ~1e-6 | batched and single-token kernels add in a different order; a near-tie flips | run short batches on the single-token kernels, with nothing depending on the batch (see speculative-decoding.md) |
| Valid JSON with senseless values under a schema | the model never saw the schema, only the mask | add the schema to the prompt |
| Everything is slower with a larger context or more parallel requests, without an error | buffers exceed free VRAM and spill into system memory | log allocated bytes; smaller `--ctx`, 8-bit KV cache |
| Speculative decoding is correct but hardly faster | the draft head is miswired (acceptance is the only symptom), or short batches use the prefill kernels | compare the head with its own reference; time batches of 1–8 tokens |
| Fused gate/up experts give nonsense | checkpoint interleaves gate and up rows (`Interleave` in the converter) | gate = row 2j, up = row 2j+1 |
| NVFP4 weights slightly off | nibble order or scale order | even element = low nibble; `e2m1 * fp8_scale * (amax / denominator)`, then round to bf16 |
| Attention with sinks wrong only for short contexts | sink logit applied once per tile, or with a value | initialise online softmax with `m = sink, l = 1, acc = 0` (sink has zero value); for split-K, start partials at `m = -inf, l = 0` and add the sink in the combine |
| A prefill is slow every time even with half the experts cached | LRU on a cyclic access pattern evicts each expert just before reuse | LFU with aging |
| Startup `Out of Memory` | automatic cache budget ignored part of the allocations (vision tower, KV, activations) | account every buffer, keep ~1.5 GB headroom, log bytes actually allocated |

## Shader compilers and drivers

| Symptom | Cause | Fix |
| --- | --- | --- |
| Startup takes about 60 s on DX12 only | naga zero-initialises workgroup memory; FXC chokes on the loops | `PipelineCompilationOptions { zero_initialize_workgroup_memory: false, .. }` |
| FXC: "variable may be used uninitialised" | value assigned in branches | compute with `select()` |
| FXC: barrier or early return in varying flow | data-dependent `return` before `workgroupBarrier` | make the function branch-free; mask instead of returning |
| A kernel compiles for a minute | dynamically indexed local `array<f32, N>` gets unrolled | use `vec4` accumulators |
| FXC X3663 "thread sync operation found in varying flow control" in a kernel whose loop bounds come from uniforms | FXC treats the control flow around the barrier as varying; a near-identical kernel with constant bounds compiled | generate the shader with `const` shapes, one pipeline per shape |
| Prefill up to 5× slower right after loading, every kernel affected, sometimes recovering later | staging memory for `mapped_at_creation` uploads is held until the first submission, doubling the weights' footprint; later buffers (activations) apparently land in system memory. Inferred from kernels running at about PCIe bandwidth; the fix restored full speed | during upload, `queue.submit([])` and `device.poll(wait)` every 256 MB |
| Device lost / TDR on an integrated GPU ("buffer map failed", "device instance has been suspended"), often only with prompts of a few hundred tokens | one submission runs longer than the OS watchdog (about 2 s) | submit every few dispatches and use smaller prefill chunks on non-discrete adapters |
| API break after a wgpu upgrade | wgpu changes its API on major versions | pin the version; read the changelog before bumping |
| Validation error "conflicting usages … STORAGE_READ_WRITE is exclusive" | one buffer bound read-only and read-write in the same dispatch (e.g. `y = a * b` in place) | write to another buffer |
| Validation error "Source and destination cannot be the same buffer" | `copy_buffer_to_buffer` between two regions of one buffer | keep those states in separate buffers |
| A buffer has the wrong contents for the first of two dispatches | `queue.write_buffer` was called twice during one recording; both writes land before the submission starts | one region per use (aligned to 256 B for binding offsets), or submit in between |

## Tooling and environment

- **The HF reference may need `trust_remote_code`.** Sandboxed agents may not be allowed to run
  it. Rely on your own transcription and leave the official dump script for the user.
- **Shell heredocs with nested quoting break easily.** Write scripts to files and run them. On
  Windows Git Bash, even a quoted `<<'EOF'` heredoc containing Python with `'` and `'''` failed
  ("unexpected EOF while looking for matching `''"); use the Write tool for patch scripts.
- **Installing torch / pip packages may be refused** by the agent's permission policy. Plan for a
  reference that needs no installs.
- **Rust 2024 reserves `gen`**: a CLI field or variable named `gen` no longer compiles; use
  `n_gen` with `#[arg(long = "gen")]`.
- **minijinja 3** moved APIs: `Value::from(Serde(x))` instead of `Value::from_serialize`,
  `env.set_syntax(SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()?)`, the
  `serde` feature for serialisation; `minijinja-contrib` must match the major version.
- **HF chat templates use `{% generation %}…{% endgeneration %}`** (an HF-only extension that marks
  assistant spans); strip those tags before rendering. Their `tojson` takes `sort_keys` and
  `separators` kwargs (Python `json.dumps` semantics, `ensure_ascii=False`); implement them.
- **Check whether the tokenizer adds BOS** (`post_processor` in `tokenizer.json`); Inkling's
  doesn't and the template doesn't either.
- **Don't trust a stale output file**: delete outputs before re-running a check, or verify their
  timestamps. A shader that failed to compile once "passed" this way: the engine crashed and
  `compare` read the previous run's files.
- **Don't discard stderr in check scripts** (`2>/dev/null`): the only sign of that crash was missing
  output. Filter for errors and panics instead.
- **pip and other tools can drop logs into the repo root**: check `git status` before
  committing.
- **On Windows, the running server locks its executable**: stop it before rebuilding.
- **Send logs to stderr, and default to `warn` in the terminal chat**: info lines otherwise
  interleave with streamed replies.
- **A TUI in raw mode swallows Ctrl-C and corrupts the screen on log writes**: route logs to the
  TUI and handle Ctrl-C as a key.

## Web UI

| Symptom | Cause | Fix |
| --- | --- | --- |
| A scrollable box in a streaming message jumps back to the top on every token | the message element is rebuilt per update | keep the live element in the document and append only new text to one text node |
| The scroll position is still lost after moving the element into the rebuilt message | detaching an element (and replacing `textContent`) resets `scrollTop` | never detach it: swap the message's other children around it |
| A user scroll is undone during streaming | the scroll event is async; a token arrives first and "follow" snaps back | compare `scrollTop` with the last value the code set before applying; a difference is the user's |
| `--api-key` server: the bundled UI fails with 401 | the page never sends the key | one `apiFetch` that adds `Authorization: Bearer`, asks for the key on 401 (stored in `localStorage`), retries |
| A `<dialog>` key prompt never resolves | its `close` event is queued behind a rendering update, which doesn't run while the page is in the background | settle from `submit` (with `preventDefault`), the Cancel click and the `cancel` event |
| Enter in the dialog cancels instead of saving | the first submit button in the form is the default | make Cancel `type="button"` |

## Product and API gaps users will hit

- Browser microphone audio is WebM/Opus. Support it, or capture PCM in the page.
- Many TTS clients request mp3. Support it or say so clearly in the error.
- Third-party chat UIs (e.g. Open WebUI) do TTS on the text reply via `/v1/audio/speech`. They
  rarely play `message.audio` from chat completions, so a built-in UI is the way to demo native
  speech output.
