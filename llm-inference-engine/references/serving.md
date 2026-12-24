# Serving, distribution and operability

## OpenAI-compatible API (axum + tokio)

- **`/v1/chat/completions`**:
  - Messages normalise `developer` → `system`.
  - Content parts: `text`; `image_url` as a data URL, or http(s) only behind an opt-in flag (SSRF);
    `input_audio` as `{data, format}`; `audio_url`.
  - A previous assistant `audio` message is replaced by its `transcript`.
- **Streaming**: SSE `chat.completion.chunk`. The first chunk carries `role`.
  `stream_options.include_usage` adds a final usage chunk. End with `[DONE]`.
- **Tools**: render `tools` into the template, buffer streamed text once the tool-call start
  marker appears (and hold back a partial marker suffix), parse into `tool_calls`, and set
  `finish_reason: tool_calls`. When the model marks tool calls with a dedicated special token
  (Inkling: `<|content_invoke_tool_json|>{"name":…,"args":…}<|end_message|>`), parse at the
  token level instead and emit one complete call per section. Templates may require tool-call
  `arguments` as parsed objects, while OpenAI clients send JSON strings: convert.
- **Reasoning models**: accept `reasoning_effort` (also `reasoning.effort` and
  `chat_template_kwargs.reasoning_effort`) and pass it to the template. Return thinking as
  `reasoning_content` on the message and in stream deltas, and accept it (or `reasoning`) on
  assistant messages that come back. Report `completion_tokens_details.reasoning_tokens`.
  Offer a server default (`--reasoning-effort`): a template default of "high" means long
  thinking for every client that doesn't ask.
- **Stop when the model opens another participant's turn** (user/system/tool header) as well as
  on EOS, and suppress unused and placeholder special tokens in sampling.
- **Speech out**: `modalities: ["text","audio"]` + `audio: {voice, format}`.
  - Non-streamed: `message.audio = {id, expires_at, data (base64 wav), transcript}` with
    `content: null`.
  - Streamed: `delta.audio.transcript` text pieces and `delta.audio.data` as base64 PCM16 at
    24 kHz.
- **`/v1/audio/speech`** (TTS): returns wav, or streams raw PCM with `response_format: "pcm"`.
  Map OpenAI voice names onto the model's voices. Clients often request mp3/opus, so either
  support them or return a clear error listing what is supported.
- **`/v1/audio/transcriptions`** (ASR): multipart with `file`, `model`, `language`;
  `response_format` json or text.
- **`/v1/completions`**: add BOS. **`/v1/models`**: report `max_model_len` and input/output
  modalities.
- **Request plumbing**: raise the body limit for media (64 MiB). Use an optional bearer API key.
  Allow CORS. Validate prompt length against the context before queuing.
- **Client disconnects**: when the event channel's send fails, stop generating and record the
  request as cancelled.

## Structured output, logprobs and `n`

- **Structured output**: the `llguidance` crate turns a JSON schema into token masks. Build its token
  trie from the bytes of each token (undo the byte-level BPE alphabet; mark special tokens) and use
  the token that ends a message as EOS.
  - Apply the mask only in the reply's text section, not to reasoning or message headers. Between
    messages, forbid plain text and ending the reply, or the model can slip past the schema.
  - The matcher stops by itself when the JSON is complete; feeding it the end token is an error.
  - **Also put the schema in the prompt.** With the mask alone the JSON was valid and wrong: asked
    about Oslo, the model gave its own name as the city's.
  - Compile the schema while parsing the request, so that a bad one gives a 400.
  - It combines with speculative decoding unchanged, since the sampler still decides every token.
- **Logprobs**: compute them from the logits before bias, penalties, temperature and masks. Return
  each token's raw `bytes`; one token may be part of a UTF-8 character. Send a token's entry with the
  text it belongs to, which stop strings and incomplete characters can delay.
- **`n > 1`**: queue `n` requests with seeds `seed + i` on one event channel, tagged with the choice
  index. The prefix cache makes all but the first cheap. Count the prompt once in `usage`.
- Reject options you don't support (`echo`, `suffix`, `best_of`) instead of ignoring them.

## Prompt building

- Render the checkpoint's own Jinja template with a Python-compatible engine: minijinja with the
  `pycompat` unknown-method callback, `trim_blocks` + `lstrip_blocks`, a `tojson` filter and
  `raise_exception`. Test byte equality against Jinja2 configured the way transformers configures
  it.
- Expand media placeholders to their token runs after rendering, then append the mode marker
  (audio or mixed start).

## Model download

- List the files with `GET {endpoint}/api/models/{repo}/revision/{rev}?blobs=true`, which gives
  sizes and LFS SHA-256s. Download with `/{repo}/resolve/{sha}/{path}`, pinned to the resolved
  commit sha.
- Fetch only what the runtime reads (`*.json`, `*.jinja`, `*.safetensors`, licence). Skip the
  `.py` files and assets.
- Write to `file.part`, resume with `Range`, verify size and SHA-256, then rename. Skip files that
  already have the right size. Write a marker file after a complete download.
- Honour `HF_TOKEN`, the `huggingface-cli` token file and `HF_ENDPOINT`. Turn 401/403 into a hint
  about gated repos.
- Sanitise repository paths: reject `..` and absolute components.
- Offer both `engine download` and a `--download` flag that downloads on first start.
- Turn off the HTTP client's overall timeout for multi-GB files, and keep a connect timeout.

### Default model location

Never hardcode a path from the development machine (`F:/models/...`), in code or in README
commands. It goes unnoticed because it works for the author; before publishing, grep tracked files
for drive letters, `/home/`, `/Users/` and the username (docs, test lists and experiment logs too).

- Default root is the per-user data folder plus `<engine>/models`, with one folder per model:
  - Windows: `%LOCALAPPDATA%` (else `~/AppData/Local`); not roaming `%APPDATA%`
  - macOS: `~/Library/Application Support`
  - Linux/other: `$XDG_DATA_HOME` (else `~/.local/share`); ignore relative XDG values
  - no home folder at all: `./models`
- Models are huge and the system drive is often not the fast one: let `<ENGINE>_MODELS_DIR` move
  the root (empty counts as unset). Precedence: explicit flag (`--model`, `--dir`), then
  `<ENGINE>_MODEL` (one model, for commands that read one), then `<ENGINE>_MODELS_DIR`, then the
  default. `download` must not use `<ENGINE>_MODEL`, which may name a shard or a quant folder.
- Use one function for every command, so `download` writes where `serve` looks, and give every
  `--model` flag the same env var (easy to miss on `info`, `bench`, `eval`). With clap:
  `default_value_os_t = default_model_dir()`, which also shows the resolved path in `--help`.
- Rust: `std::env::home_dir()` is enough (no longer deprecated); no `dirs` crate needed. Take the
  env lookup and home as parameters so it can be unit tested without changing the process env.
- "Model not found" must print the path tried and how to fix it (`--model`, `engine download`).
- Changing the default orphans existing downloads: tell users to set the env var.

## Metrics and terminal dashboard

- **One global metrics collector**, a mutex-guarded ring buffer.
  - The engine reports queued → started → prefilled → per-slot → finished, failed or closed
    (anything left open becomes "cancelled").
  - The server reports requests rejected before the engine (4xx), carrying the error text through
    a response extension.
- **A 1 Hz sampler** turns counters into per-second rates.
  - GPU utilisation and VRAM come from NVML (`nvml-wrapper`, loaded dynamically) or Linux sysfs
    for AMD.
  - Fall back to "engine busy %" and bytes allocated by the engine. Track these with a `Drop`
    impl on the buffer type.
  - Process RSS comes from `sysinfo`.
- **ratatui dashboard**:
  - Sparklines (tok/s generated, prompt tok/s, TTFT, GPU, VRAM, RSS) and a request table.
  - Route `tracing` output into a log panel while the dashboard is up, otherwise logs corrupt the
    screen.
  - Raw mode turns Ctrl-C into a key event, so handle it as a graceful-shutdown signal.

- **Browser dashboard**: expose the same snapshot as JSON (`/api/stats`) and draw it in a
  self-contained page at `/dashboard` (canvas sparklines, request table, logs), polled at 1 Hz.
  Tee `tracing` output into the metrics log buffer even without the TUI so the page shows logs.
  For MoE offload, chart the expert-cache hit rate and bytes streamed per second; they explain
  most speed changes.

## Built-in web UI

- Self-contained HTML pages (`include_str!`) served at `/` and `/dashboard`, with no external
  scripts, styles or fonts, plus an embedded favicon (`/favicon.svg` and `/favicon.ico`;
  otherwise every page load logs a 404). Prove it by running a copy of the executable alone in an
  empty folder and checking the network log. The pages call the public API like any client.
- **API keys**: the pages themselves are served without auth, but `/v1/*` and `/api/stats` are
  behind it. Route every call through one `apiFetch` that sends the stored key and, on 401,
  asks for it (a `<dialog>`, stored in `localStorage`, shared by both pages), then retries.
  The polling dashboard must ask once and then show an "Enter API key" button instead of
  re-prompting every second.
- **Streaming render**: rebuilding a message's DOM per token is fine for plain text but breaks
  any scrollable or toggled sub-element (a reasoning box). Keep such elements live and update
  them in place; follow the bottom unless the user scrolled away, and resume when they scroll
  back (see pitfalls.md).
- Reasoning: a collapsible "Thinking…" block, an effort selector, and per-message stats
  (tokens, tok/s, time to first token, cached prompt tokens from the usage chunk).
- Play streamed speech with Web Audio: decode each base64 PCM16 chunk into an `AudioBuffer` and
  schedule it at `max(now + 60 ms, next_start)`. Keep the chunks for replay and WAV download.
  Create or resume the `AudioContext` inside the click handler.
- Capture the microphone with an AudioWorklet (module from a Blob URL), encode WAV in the browser,
  and send it as `input_audio`. `getUserMedia` only works on https or localhost.
- Test it in a real browser. Verify the audio by sending the generated WAV back through
  `/audio/transcriptions`, because a headless test can't listen.
