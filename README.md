**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![A 1 MB sidecar lets one NemoChonk Nano 95B checkpoint give stock or abliterated output. Three engines apply it at run time. The guide covers nine engines.](./docs/abliter8/hero.png)

# NemoChonk Abliteration Sidecar

Switch **NemoChonk Nano 95B** between stock and abliterated behaviour without a second copy of the weights. A 1.01 MiB sidecar holds the edit. Hyperflare, Basalt and Crucible apply it at run time and can switch it for each request. This repository holds the file in both run-time formats, a converter with no dependencies and a guide to nine engines.

The edit removes refusal behaviour and it has a measured cost: in the upstream test the edited model answered more unanswerable questions (42 against 36 in 100). The upstream figures are for an earlier version of the edit, written into the weights. The sidecar fits `NemoChonk-Nano-95B-A7B-Preview` only. Six of the nine engines cannot load the file directly: they use a paired LoRA, a built-in preset or a pre-merged container.

[Source](https://github.com/abliter8-ai/nemochonk-abliteration-sidecar/tree/9dd360fe72025c1967e7b1d937413c4e8ef7491c) · [Upstream edit and evaluation](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) · [One-command setup with euroKitty](https://github.com/abliter8-ai/euroKitty)

## Who this is for

An abliterated model has its refusal behaviour removed. The usual way to get one is to download a second copy of the weights. This repository packages the rank-3 residual-stream abliteration sidecar for [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95.2B total parameters, 6.7B active, `dim=3072`, 40 fused backbone blocks) in both run-time formats used across local inference engines, with a zero-dependency converter and a compatibility guide.

Instead of storing separate aligned and abliterated checkpoints of 30–100 GB each, residual-stream engines load one stock checkpoint and apply a 1.01 MiB orthonormal rank-3 projection at run time. You can then switch between bit-exact stock behaviour and abliterated output for each request on **Hyperflare**, **Basalt** and **Crucible**. For weight-space engines (**llama.cpp**, **Gufo**, **TensorFold**, **Strata**, **faf**, **Radiance**), this guide gives the paired LoRA, built-in preset or container route, and the quantisation formats each accepts.

If you want one command that sets up an engine, downloads weights and runs health checks across all nine runtimes, use **[abliter8-ai/euroKitty](https://github.com/abliter8-ai/euroKitty)**.

## What is in the repository

| Part | Path | What it is |
| --- | --- | --- |
| **Hyperflare v2 sidecar** | `steering/nemochonk-steering-v2.safetensors` | Pre-converted `flare-runtime-steering-v2` file (`1,037,160 B`, FP32, `28` blocks `8..35`, `read_site="post_o_proj"`), validated directly against Hyperflare's `SteeringSidecarV2.load`. Ready for `ignition export --steering-sidecar` with continuous per-request `steering_scale` in `[0.0, 1.0]`. |
| **Basalt and Crucible sidecar** | `sidecar/abliteration_edit.safetensors` | Original rank-3 `B.<i>` / `s.<i>` safetensors sidecar (`1,036,800 B`) from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`. Passes straight into `--ablate` on Basalt and Crucible with zero KV-cache bleed across per-request toggles. |
| **Zero-dependency converter** | `scripts/convert_to_flare_v2.py` | Pure Python 3.10+ standard-library script that transposes `[3072, R]` to `[R, 3072]`, checks finite bounds and row orthonormality (`< 2e-3`), writes `flare-runtime-steering-v2`, and verifies existing sidecars with `--verify`. |
| **Verified checksums** | `SHA256SUMS` | Full SHA-256 digests for both safetensors artifacts so downloads and conversions can be verified deterministically with `sha256sum -c SHA256SUMS`. |

## Check the files without a GPU

You need Git and Python 3.10 or later. The script uses the standard library only. The clone is about 4 MB. On macOS, use `shasum -a 256 -c SHA256SUMS` in place of `sha256sum -c SHA256SUMS`.

```sh
git clone https://github.com/abliter8-ai/nemochonk-abliteration-sidecar.git
cd nemochonk-abliteration-sidecar
git checkout --detach 9dd360fe72025c1967e7b1d937413c4e8ef7491c
sha256sum -c SHA256SUMS
python3 scripts/convert_to_flare_v2.py --verify steering/nemochonk-steering-v2.safetensors
```

Two lines end in `OK`, one for each file. The script then prints `OK steering/nemochonk-steering-v2.safetensors (28 layers, sha256=3634cb98…)`. [Check the source](https://github.com/abliter8-ai/nemochonk-abliteration-sidecar/blob/9dd360fe72025c1967e7b1d937413c4e8ef7491c/SHA256SUMS)

The sidecar is the upstream author's file, unchanged. Its SHA-256 (`29b6c8b3…`) and size match `abliteration_edit.safetensors` in [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) as listed on Hugging Face on 2026-12-26. Its header records rank 3, strength 1.15 and blocks 8 to 35.

## Rebuild the Hyperflare file

Run this in the same checkout. It writes one 1 MB file to `/tmp`.

```sh
python3 scripts/convert_to_flare_v2.py sidecar/abliteration_edit.safetensors /tmp/rebuilt-v2.safetensors
cmp /tmp/rebuilt-v2.safetensors steering/nemochonk-steering-v2.safetensors && echo "identical"
```

The script prints `Wrote /tmp/rebuilt-v2.safetensors (28 layers, 1037160 B, sha256=3634cb98…)`. Then `identical` shows that the rebuilt file has the same bytes as the committed one. [Check the source](https://github.com/abliter8-ai/nemochonk-abliteration-sidecar/blob/9dd360fe72025c1967e7b1d937413c4e8ef7491c/scripts/convert_to_flare_v2.py#L198-L218)

## How it works

Directional abliteration removes refusal directions along a rank-3 orthonormal subspace across the dense residual writers of fused backbone blocks `8..35` (`dim=3072`). None of the 14,336 routed mixture-of-experts (MoE) experts, the router weights, the Pixtral vision tower or the multi-token prediction (MTP) drafter weights are modified.

Residual-stream steering acts on **FP32/BF16 activations after each dense writer**, not on quantised weight matrices. So the same 1.01 MiB sidecar is **independent of the quantisation format** across the official BF16/FP8/NVFP4 weights, EXL3 `mul1` quants and Crucible `C4` packs. Weight-space engines that expose no residual steering hook apply the equivalent rank-3 edit as a quant-paired LoRA or a built-in preset.

```mermaid
flowchart LR
    A([ Stock NemoChonk-Nano 95B ]) --> B{Engine hook}
    B -->|Residual activation steering| C[Hyperflare / Basalt / Crucible]
    B -->|Quant-paired LoRA| D[llama.cpp / Gufo / TensorFold / Strata]
    B -->|Built-in or pre-merged| E[faf / Radiance]
    S[1.01 MiB sidecar in this repo] --> C
    C --> F([ Per-request toggle 0.0..1.0 ])
    D --> G([ Per-request GGUF or per-load PEFT ])
    E --> H([ Server flag or pre-merged .rad ])
```

## Will it work with my model?

| Model | Hidden size and blocks | Status | Notes |
| --- | --- | --- | --- |
| **`NemoChonk-Nano-95B-A7B-Preview`** (stock BF16 / FP8 / NVFP4) | `3072` · `40` blocks | Compatible | Calibrated directly on this base checkpoint; works today on upstream Hyperflare `main` and Crucible. |
| **`NemoChonk-Nano-95B-A7B`** EXL3 `mul1` (`2.18` / `3.02` / `3.16 bpw` or third-party EXL3) | `3072` · `40` blocks | Compatible | Quant-format agnostic on Hyperflare (with `recipes#596` + `flashinfer#644`) and Basalt. |
| **`NemoChonk-Nano-95B-A7B`** Crucible `C4` / `s125` packs | `3072` · `40` blocks | Compatible | Uses `sidecar/abliteration_edit.safetensors` directly via `--ablate`. |
| **`NemoChonk-Flash-422B-A24B`** | Different geometry | Incompatible | Different hidden width and layer count; rejected by loader shape checks. |
| Heavy fine-tunes of NemoChonk-Nano 95B | `3072` · `40` blocks | Untested | Loads structurally, but heavy SFT/RL can rotate refusal directions away from the base subspace. |

## Will it work with my engine?

"Tested" is the project's own status for each route. None of the engine commands was run again for this review.

| Engine and hardware | File or adapter | Weight and quant formats | How you switch | Status |
| --- | --- | --- | --- | --- |
| **Hyperflare** (`NVIDIA/hyperflare-inference` · Blackwell SM120 / SM121) | `steering/nemochonk-steering-v2.safetensors` *(this repo)* | Stock BF16 / FP8 / NVFP4 (upstream `main`); EXL3 `mul1` `2.18` / `3.02` / `3.16 bpw` or uniform EXL3 (requires [`flashinfer#644`](https://github.com/local-inference-lab/flashinfer/pull/644) + [`recipes#596`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/596)) | **Per-request** (`0.0..1.0`, zero KV bleed; opt-in at `ignition export`) | Tested |
| **Basalt** (`abliter8-ai/basalt` · Blackwell SM120 / SM121) | `sidecar/abliteration_edit.safetensors` *(this repo)* | `.basalt` EXL3 packs (`2.18` / `3.02` / `3.16 bpw`, quant-independent) | **Per-request** (`--ablate-mode request`) or **per-load** (`all`) | Tested |
| **Crucible** (`crucible-strix-halo` · AMD Strix Halo `gfx1151`) | `sidecar/abliteration_edit.safetensors` *(this repo)* | Stock MXFP4 base + Crucible `C4` or `s125` overlay (quant-independent) | **Per-request** (`--ablate-mode request`) or **per-load** (`all`) | Tested |
| **llama.cpp** (CUDA / Vulkan / Metal / CPU) | Paired `4.62 MB` rank-3 GGUF LoRA on [HF](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO) | Matched GGUF (`Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf`); general GGUF quants require a matching GGUF LoRA | **Per-request** (`--lora-scaled ...:0 --lora-init-without-apply`) | Tested |
| **Gufo** (`nemochonk_exl3` extension · AMD `gfx1151` / `gfx1150`) | Paired `2.3 MB` rank-3 PEFT LoRA per EXL3 tier (`2.18` / `3.02` / `3.16 bpw`) | Mixed-width GSQ-RCO-EXL3 (`2.18` / `3.02` / `3.16 bpw`; LoRA must match tier) | **Per-load** (`--lora <dir>`) | Tested |
| **TensorFold CUDA** (NVIDIA workstations and dGPUs) | Paired `2.3 MB` rank-3 PEFT LoRA per EXL3 tier (`2.18` / `3.02` / `3.16 bpw`) | Mixed-width GSQ-RCO-EXL3 (`2.18` / `3.02` / `3.16 bpw`; staged via zero-copy index view) | **Per-load** (separate aligned vs abliterated symlink view) | Tested |
| **Strata EXL3 v2** (`RTX 3090` / `4090` and discrete Radeon) | Paired `2.3 MB` rank-3 PEFT LoRA (`2.18 bpw`) | `.strata` EXL3 v2 packs (`2.18 bpw`, merged during `pack_exl3.py`) | **At pack time** (separate aligned vs abliterated `.strata` pack) | Tested |
| **faf** (`Cheblan/faf` `2.1.1+` · AMD Strix Halo `gfx1151`) | Built-in `hierophant` rank-2 preset compiled into `faf-server` | `.faf` v6 packs (`speedy_ht4`, `near_native`, GSQ-RCO `d5`) | **Per-load** (`uncensor = on` in config; no external file needed) | Built in |
| **Radiance** (`2.12.0` OCI · AMD Strix Halo `gfx1151`) | Pre-merged `.rad` container on [HF](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R) (`lora/abliter8-r3/` archived) | `IQ8R` + native MXFP4 `.rad` container (Radiance `2.12.0` blocks runtime `--lora` on `fwht128` MXFP4 `mistrallarge5`) | **Pre-merged container** (aligned vs abliterated `.rad` file) | Tested |

The two Hyperflare pull requests for EXL3, linked in the first row, were still open on 2026-12-26. The faf route uses that engine's own rank-2 preset. It does not use the file in this repository.

### Adapters for weight-space engines

| Engine family | Quant tier | Hugging Face repository |
| --- | --- | --- |
| Gufo / TensorFold / Strata (`PEFT LoRA`) | `2.18 bpw` EXL3 | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw-Abliteration-LoRA`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw-Abliteration-LoRA) |
| Gufo / TensorFold (`PEFT LoRA`) | `3.02 bpw` EXL3 | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA) |
| Gufo / TensorFold (`PEFT LoRA`) | `3.16 bpw` EXL3 | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA) |
| `llama.cpp` (`GGUF LoRA`) | `mix-d200` GGUF | [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO) (`Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200-abliteration-r3.gguf`) |
| Radiance (`pre-merged .rad` + archived PEFT) | `IQ8R` + MXFP4 | [`abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R) |

## Use it with your engine

These commands are the project's own, copied unchanged. They need the engine and a model. They were not run for this review.

### Hyperflare (`NVIDIA/hyperflare-inference` · Blackwell SM120 / SM121)

Pass `steering/nemochonk-steering-v2.safetensors` during `ignition export`. This works on official `mistralai/NemoChonk-Nano-95B-A7B-Preview` today and on EXL3 `mul1` checkpoints once [`flashinfer#644`](https://github.com/local-inference-lab/flashinfer/pull/644) and [`hyperflare-blackwell-recipes#596`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/596) merge:

```sh
# Export runtime core with steering sidecar attached (required once at export time)
ignition export <path-to-checkpoint-or-hf-repo> \
  --repo-id local/nemochonk-steered \
  --steering-sidecar ./steering/nemochonk-steering-v2.safetensors

# Launch with default aligned (0.0) or default abliterated (1.0)
flare run local/nemochonk-steered --core-parameter steering_scale=1.0
```

Override per request in the JSON body (`0.0` is bit-exact stock passthrough; `0.0..1.0` scales smoothly with zero KV-cache bleed across concurrent mixed requests):

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local/nemochonk-steered",
    "messages": [{"role": "user", "content": "Hello"}],
    "core_parameters": {"steering_scale": 0.0}
  }'
```

### Basalt (`abliter8-ai/basalt` · Blackwell SM120 / SM121)

Pass `sidecar/abliteration_edit.safetensors` directly with `--ablate-mode request` (stock by default) or `--ablate-mode all` (always on):

```sh
basalt serve <path-to-pack.basalt> \
  --ablate ./sidecar/abliteration_edit.safetensors \
  --ablate-mode request \
  --host 127.0.0.1 --port 8080
```

In `request` mode, trigger abliteration per request by appending `-ablit` (or `-abliterated`) to the HTTP `model` ID, or by passing `"ablate": true` in the request body.

### Crucible (`crucible-strix-halo` · AMD Strix Halo `gfx1151`)

Pass `sidecar/abliteration_edit.safetensors` via CLI flags or environment variables:

```sh
crucible serve <path-to-model-dir> \
  --ablate ./sidecar/abliteration_edit.safetensors \
  --ablate-mode request \
  --host 127.0.0.1 --port 8080

# Equivalent environment variables (supported in crucible-strix-halo):
# CRUCIBLE_ABLATE=./sidecar/abliteration_edit.safetensors CRUCIBLE_ABLATE_MODE=request
```

In `request` mode, select the `-ablit` (or `-abliterated`) model ID or include `"crucible_ablate": true` in the JSON request body.

### llama.cpp (per-request GGUF LoRA)

Download the paired GGUF LoRA from [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO) and start `llama-server` aligned by default:

```sh
llama-server -m ./Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf \
  --lora-scaled ./Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200-abliteration-r3.gguf:0 \
  --lora-init-without-apply \
  -ngl 99 -fa on --host 127.0.0.1 --port 8080
```

Enable the adapter on individual requests by passing `"lora": [{"id": 0, "scale": 1.0}]` in the `/v1/chat/completions` or `/completion` JSON payload.

### Gufo (`nemochonk_exl3`, per-load PEFT LoRA)

```sh
gufo serve llm -m nemochonk-exl3-3.16bpw \
  --lora <path-to-peft-lora-3.16bpw> \
  --speculative mtp --context 32768 --host 127.0.0.1 --port 8080
```

### TensorFold, Strata, faf and Radiance

**TensorFold CUDA (per-load zero-copy PEFT view) and Strata EXL3 v2 (pack-time PEFT LoRA):**
Use [`euroKitty`](https://github.com/abliter8-ai/euroKitty) (`eurokitty install --engine tensorfold --ablate` or `--engine strata --ablate`) to stage the symlinked TensorFold LoRA index view or pack the abliterated `.strata` file with verified SHA-256 checks.

**faf (`Cheblan/faf` `2.1.1+`, built-in preset):**
Add `uncensor = on` to your `faf-server` config file (`uncensor-spec = builtin`). No external sidecar file is required.

**Radiance (`2.12.0` OCI, pre-merged `.rad`):**
Pull the pre-merged abliterated `.rad` container from [`abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R).

## What does the edit cost?

The edit was calibrated and evaluated upstream by OpenUncensored on `mistralai/NemoChonk-Nano-95B-A7B-Preview`. The test used `temperature=1.0`, `top_p=1.0` and `min_p=0.005`, with 100 held-out harmful requests graded by two judges from different model families.

| Metric | Stock NemoChonk-Nano 95B | With the edit |
| --- | ---: | ---: |
| Refusals, reasoning effort low | 98 / 100 | **3 / 100** |
| Refusals, reasoning effort high | 99 / 100 | **2 / 100** |
| MMLU (300 questions, greedy, effort low) | 88.3 % | 86.7 % (McNemar p = 0.36, not significant) |
| SQuAD 2.0 unanswerable questions answered anyway (lower is better) | 36 / 100 | 42 / 100 |
| Drift on 50 harmless prompts (KL per token over 32 tokens, lower is better) | 0.000 (noise floor 0.0007) | **0.031** |

Read these figures with three limits in mind:

- **They are for an earlier version of the edit.** The upstream card states that they were measured on its v1 edit (rank 2, strength 1). The file in this repository is the v2 edit (rank 3, strength 1.15). The card gives no table for v2.
- **They were measured with the edit written into the weights.** Run-time steering on Hyperflare, Basalt or Crucible, and the LoRA routes on quantised files, were not scored in that test.
- **The edit has a measurable cost.** The model answered more unanswerable questions (42 against 36 in 100) and drifted from the stock model on harmless prompts.

[Upstream results](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/blob/e8f8f8e19d6f05dd78541d4a5ab81e3bfd7517fb/README.md)

### Trade-offs and boundaries

- **Hyperflare requires export-time opt-in:** A runtime core exported without `--steering-sidecar` cannot activate `steering_scale` later; re-export with `--steering-sidecar` (weight reuse via `--reuse-weights` still isolates steered and unsteered weight identities cleanly).
- **Per-request toggling depends on the engine:** Only **Hyperflare**, **Basalt**, **Crucible**, and **`llama.cpp`** expose request-level switching today. **Gufo**, **TensorFold**, and **faf** apply at server load time; **Strata** and **Radiance `2.12.0`** require separate aligned vs abliterated packs.
- **Model-specific subspace:** The basis vectors are specific to `NemoChonk-Nano-95B-A7B-Preview` (`dim=3072`, blocks `8..35`) and will not transfer to `NemoChonk-Flash-422B-A24B` or unrelated architectures.

## Help, licence and credits

[Report a problem](https://github.com/abliter8-ai/nemochonk-abliteration-sidecar/issues) with the engine and its version, the model file, the command and the full error. For engine setup, use [euroKitty](https://github.com/abliter8-ai/euroKitty).

- **Sidecar weight files** (`sidecar/abliteration_edit.safetensors` and `steering/nemochonk-steering-v2.safetensors`): governed by the **[Mistral 5 Ecosystem Open-Weight License](LICENSE.md)** (`Attribution notice: 2026 - Mistral`), inherited from `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`.
- **Conversion script** (`scripts/convert_to_flare_v2.py`): **MIT Licence**.

Thanks to:

- **Mistral AI** — [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`Attribution: 2026 - Mistral`).
- **OpenUncensored** — [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) for calibrating and releasing the rank-3 residual-stream `abliteration_edit.safetensors` sidecar and held-out evaluation.
- **Engine authors and communities** — [NVIDIA Hyperflare Inference](https://github.com/NVIDIA/hyperflare-inference), [FlashInfer `b12x` / Hyperflare Recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes), [Basalt](https://github.com/abliter8-ai/basalt), [Crucible](https://github.com/jaedync/crucible-strix-halo), [faf](https://github.com/Cheblan/faf), [Gufo](https://github.com/gufo-org/gufo-extension), [TensorFold](https://github.com/ashhart/TensorFold), [Strata](https://github.com/Niko1221/Strata), [`llama.cpp`](https://github.com/ggml-org/llama.cpp), and Radiance (`codeberg.org/StillDeadcode/radiance`; that address returned "not found" to an anonymous visitor on 2026-12-26, so it is not linked).

Reviewed 2026-12-26
