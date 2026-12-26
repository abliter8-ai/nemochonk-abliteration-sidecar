# Working on NemoChonk Abliteration Sidecar

Read [the README](./README.md), [the converter](./scripts/convert_to_flare_v2.py) and [the project record](./docs/abliter8/repo.json). The evidence applies to revision 9dd360fe72025c1967e7b1d937413c4e8ef7491c. Check the current revision and the working tree before you edit.

## What this repository holds

Two small weight files that carry one model edit, a converter between their formats, and the checksums. It holds no model and no engine. The edit removes refusal behaviour from `NemoChonk-Nano-95B-A7B-Preview`.

## First step

You need Git and Python 3.10 or later. The script uses the standard library only. The clone is about 4 MB. On macOS, use `shasum -a 256 -c SHA256SUMS` in place of `sha256sum -c SHA256SUMS`.

```sh
git clone https://github.com/abliter8-ai/nemochonk-abliteration-sidecar.git
cd nemochonk-abliteration-sidecar
git checkout --detach 9dd360fe72025c1967e7b1d937413c4e8ef7491c
sha256sum -c SHA256SUMS
python3 scripts/convert_to_flare_v2.py --verify steering/nemochonk-steering-v2.safetensors
```

Two lines end in `OK`, one for each file. The script then prints `OK steering/nemochonk-steering-v2.safetensors (28 layers, sha256=3634cb98…)`. [Check the source](https://github.com/abliter8-ai/nemochonk-abliteration-sidecar/blob/9dd360fe72025c1967e7b1d937413c4e8ef7491c/SHA256SUMS)

Then prove that the two files still agree:

Run this in the same checkout. It writes one 1 MB file to `/tmp`.

```sh
python3 scripts/convert_to_flare_v2.py sidecar/abliteration_edit.safetensors /tmp/rebuilt-v2.safetensors
cmp /tmp/rebuilt-v2.safetensors steering/nemochonk-steering-v2.safetensors && echo "identical"
```

The script prints `Wrote /tmp/rebuilt-v2.safetensors (28 layers, 1037160 B, sha256=3634cb98…)`. Then `identical` shows that the rebuilt file has the same bytes as the committed one. [Check the source](https://github.com/abliter8-ai/nemochonk-abliteration-sidecar/blob/9dd360fe72025c1967e7b1d937413c4e8ef7491c/scripts/convert_to_flare_v2.py#L198-L218)

## Rules for the files

- `sidecar/abliteration_edit.safetensors` is the upstream author's file. Keep it byte-identical to the upstream copy. Do not edit it by hand.
- `steering/nemochonk-steering-v2.safetensors` is generated. Change it only by running the converter on the sidecar, then run the converter's verify mode.
- When either file changes, update `SHA256SUMS` in the same commit and state the new digests.
- The converter uses the Python standard library only. Do not add a dependency.
- Both weight files follow the Mistral 5 Ecosystem Open-Weight License in `LICENSE.md`. The converter is MIT. Keep the two scopes separate.

## Rules for the guide

- The file in this repository serves Hyperflare, Basalt and Crucible. The other six engines use a paired LoRA, a built-in preset or a pre-merged container. Do not say that they load this file.
- Per-request switching exists only where the engine exposes it. State the switch level for each engine: per request, per load, at pack time or pre-merged.
- Copy each engine's command from that engine's own documentation or from this README. Do not write a generic launch command. Use the settings of the model and the engine that the user runs.
- The sidecar fits one model. Do not offer it for `NemoChonk-Flash-422B-A24B` or for another architecture.
- Before you repeat that an upstream pull request is open or merged, check its state.

## Rules for the evidence

- The refusal, MMLU, SQuAD and drift figures come from the upstream model card. They were measured on the v1 edit (rank 2, strength 1) written into the weights. This repository ships the v2 edit (rank 3, strength 1.15). Say so whenever you quote them.
- Run-time steering and the LoRA routes on quantised files were not scored in that test. Do not present the figures as a measurement of them.
- "Tested" in the engine table is the project's status. If you run a route, report the engine version, the model file, the command and what you observed.
- State the cost of the edit with its benefit: more unanswerable questions answered, and drift on harmless prompts.
- Do not add raw model output, host names, addresses or private paths.

## Model and runtime work

A successful load is the baseline. Match the exact device, workload, required features, input length, reply reserve and concurrency to the engine and weight format. Count shared memory once. Check revisions, hashes, tokenizer, draft heads and licence terms before downloading.

- Reproduce benchmark controls for comparisons. For normal use, verify the release card’s sampling, stopping rules, chat template and actual server behaviour. Keep supported tools, reasoning, audio and vision available. Test each through the intended interface.
- Evaluate credible hardware-specific engines alongside general runtimes. Separate engine gains from changes in quantisation. If a kernel is missing, identify the operation, shape, type, dispatch and build target. Check flags, drivers and upstream patches. When in scope, build or tune it, verify dispatch and compare correctness and speed to a reference.
- Inspect cache and recurrent state layout. Reserve working buffers, other requests and headroom. Test Q8 or FP8 cache against a reference where viable. Separate allocated capacity, actual input and tested recall. A short launch test sets no context ceiling.
- For mixtures of experts, measure routing during prompt processing and generation before fixing placement. Check how many fit, transfers, hit rates, stalls and contention. Consider CPU, GPU and NPU splits including their transfer costs.
- Compare plain decoding with supported multi-token prediction (MTP) and compatible draft heads such as DFlash or DSpark. Inspect the checkpoint, conversion and tokenizer first. Record acceptance, output agreement, memory and end-to-end speed.
- Repeat close results. Retest the best combination with required features together. Report time to first token, prompt and generation rates separately, peak memory, useful context and quality. For concurrent users, include queueing and latency per user alongside aggregate throughput.

## Report the result

Give the revision, the files you changed and their digests, the checks you ran with their output, and what you did not run.

**What useful capability or performance did we leave on the table, and what evidence justifies that choice?**
