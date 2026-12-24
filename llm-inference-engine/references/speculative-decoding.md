# Speculative decoding

From adding Fermion's draft head to `neutrino` (Neutrino-2, RTX 5080, Vulkan): a three-layer
transformer that reads hidden states of the main model and proposes a chain of tokens. Five chat
prompts went from 76 to about 110 tok/s in total, with identical replies.

## Work out the gain before writing the head

The gain depends on what a short batch costs, so measure 1, 2, 4, 6 and 8 tokens first
(`bench --batch 1,2,4,6,8`).

- In `neutrino` a 4-token batch first took 53 ms against 13 ms for one token: no head could have paid
  for that. Chunks above one token used the prefill kernels, which are laid out for hundreds of rows;
  attention alone was 35 of the 53 ms.
- Running chunks of up to 12 rows on the single-token kernels, one set of workgroups per row, brought
  4 tokens to 22 ms. After that each extra row cost about 3–4 ms.
- Expected tok/s is `(1 + accepted) / (batch time + drafted * draft step time)`. A draft step took
  1.1 ms on Vulkan and 3.2 ms on DX12, including the readback of its logits.

## Keep it lossless: sample from the main model

Run the normal sampler on the main model's logits row by row, and accept a drafted token only if it
equals the token just sampled. The first mismatch ends the batch, and the sampled token is used.

- The output distribution is then the plain one for any temperature, penalty, seed, logit bias or
  forced token, with no acceptance-ratio arithmetic and no special case in the sampler.
- The draft head proposes its argmax. Acceptance falls as the temperature rises; correctness doesn't.

## Make short batches bit-identical to single steps

Lossless sampling is not enough for identical text: if the batched and single-token kernels add in a
different order, the logits differ by rounding, and a near-tie eventually picks another token. In
`neutrino`, two of five greedy replies changed partway through although every logit check passed
(median KL 1e-6, largest 1.5e-2).

- **Use the same kernels for a short batch as for a single token**, not a small case of the prefill
  kernels. Here this cost no speed.
- **Let nothing in a row's arithmetic depend on the batch.** The split-K attention derived its key
  ranges from the whole chunk; it now derives them from each row's own position, and ranges past a
  row's last key are empty.
- **Test for exact equality.** `check-batches` evaluates a text one token at a time, then in batches of
  1 to 5, then in such batches followed by 3 wrong tokens that are dropped, and reports the KL. The
  target is 0.0, not "small". Include a control that changes only the prefill chunking: it was already
  0.0, which showed that the differences came from the batches.
- With that in place, end-to-end tests become string comparisons with `--no-draft`. Cover greedy,
  seeded sampling, penalties, stop strings, a thinking budget, regenerated turns and a long prompt.

## Dropping rejected tokens without copies

Design the state so that a rejected token is simply overwritten:

- KV caches addressed by position need nothing. Sliding-window rings need slack for the batch.
- Recurrent state (short-convolution histories) can't be undone if it is updated in place. Keep it as a
  ring by position that is longer than history + batch (16 slots here for batches of up to 12).
- The draft head's own KV works the same way: context rows by position, the draft's rows after them,
  later overwritten by real context.
- The "wrong tokens, then drop them" pass of the check above is what tests this.

## A wrong head still gives correct output

Because of the lossless scheme, a bug in the head never shows in the text, only as lower acceptance.
So validate the head by itself:

- Write a CPU reference for it, and compare logits and confidence per drafted step on every path that
  feeds it (whole prompt, small chunks, single tokens). Passing values: same top 5 on all steps, KL
  ≤ 2.4e-5 on Vulkan and 7e-5 on DX12.
- Look at the drafts. A correctly wired head continues "The capital of France is Paris. …" fluently
  and with high confidence.
- The wiring is seldom in the config. Pin down: which layers' outputs are tapped and whether they are
  normalised; which row's features go with the first input (the anchor token's own row does not exist
  yet, so it is the row before); positions of the draft's rows; what is carried from step to step;
  which part of the main output head and which vocabulary map it uses.
- Check that the head was made for these weights. Its header may carry a hash of them.
- Log "N of M drafts used" for every reply.

## Tuning

- Stop drafting when the product of the confidences falls below a threshold. Tune the maximum length
  and the threshold on real prompts, not on one: totals here were 105 tok/s (7 tokens, 0.3), 107 (7,
  0.4), 109 (5, 0.4) and 104 (10, 0.4). Repeated runs differ by about 2%, so small gaps mean nothing.
- Longer drafts raise the number of accepted tokens and still lose, because each rejected row costs as
  much as an accepted one.
- Report the speed per kind of text. JSON gained 75%, code 58%, a short story 6%. The gain also shrinks
  with context: 70 tok/s became 74–86 at 14,000 tokens.
- Check that prefill is no slower with the head loaded, since it also has to process every prompt row.

## Product details

- Turn it on when the head's weights are present, and provide `--no-draft` (also needed for testing).
- Download it together with the model, and check its licence separately.
- State in the README whether `bench` includes it.
- Turn it off on integrated GPUs. With 29 of 36 drafts accepted it was still no faster (2.5 against
  2.6 tok/s), because each extra row costs three quarters of a pass.
- Not tried: proposing without a head (n-gram lookup in the prompt).

## Trees of drafts: measure first

A side branch pays only if the head's second choice is right often enough to cover an extra row (0.4
of a token here). Logging the second choice during normal decoding took a few lines: over 1,436
positions it was right 7% of the time, and only 6% of positions came close to break-even. So the tree
was not built. A wider gap between a pass and an extra row would change that.
