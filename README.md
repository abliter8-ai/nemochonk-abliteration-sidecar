<div align="center">

<img src="https://get.abliter8.ai/doc-assets/github-readme-header.png" alt="abliter8" width="700" />

# NemoChonk Abliteration Sidecar

**1 MB runtime refusal-abliteration sidecars for Mistral 5 NemoChonk-Nano 95B-A7B — no re-quantising, no duplicate 50–100 GB checkpoints, and per-request toggling on supported engines.**

<sub>Ships both the Hyperflare `flare-runtime-steering-v2` file and the upstream `B/s` residual sidecar, plus a zero-dependency converter and a verified nine-engine compatibility guide.</sub>

<br/>

![Model](https://img.shields.io/badge/NemoChonk_Nano-95B--A7B-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Size](https://img.shields.io/badge/Sidecar_Size-1.01_MiB-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Toggle](https://img.shields.io/badge/Control-Per--Request-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Python](https://img.shields.io/badge/Python_3.10+-FF093A?style=for-the-badge&logo=python&logoColor=white)
![Licence](https://img.shields.io/badge/Licence-Mistral_5_%2F_MIT-FF093A?style=for-the-badge&labelColor=0D0D0D)

</div>

---

<div align="center">
<a href="#overview">Overview</a> ·
<a href="#what-it-does">What it does</a> ·
<a href="#how-it-works">How it works</a> ·
<a href="#where-it-works">Where it works</a> ·
<a href="#how-to-start">How to start</a> ·
<a href="#why-it-works">Why it works</a> ·
<a href="#licence">Licence</a> ·
<a href="#acknowledgements">Acknowledgements</a>
</div>

<a name="overview"></a>
## <img src="https://get.abliter8.ai/doc-assets/overview-intro.png" alt="Overview" height="58">

This repository packages the rank-3 residual-stream abliteration sidecar for [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`95.2B` total / `6.7B` active, `dim=3072`, `40` fused backbone blocks) in both runtime formats used across local inference engines, alongside a zero-dependency converter and full compatibility guide.

Instead of downloading and storing separate 30–100 GB aligned and abliterated model checkpoints, residual-stream engines load one stock checkpoint and apply a `1.01 MiB` orthonormal rank-3 projection at runtime — letting you toggle between bit-exact aligned behaviour and abliterated output per request on **Hyperflare**, **Basalt**, and **Crucible**. For weight-space engines (**llama.cpp**, **Gufo**, **TensorFold**, **Strata**, **faf**, **Radiance**), this guide documents the exact paired LoRA, built-in preset, or container path and which quant formats each accepts.

> [!NOTE]
> Looking for automated one-command engine setup, weight downloads, and health checks across all nine runtimes? Use **[abliter8-ai/euroKitty](https://github.com/abliter8-ai/euroKitty)**.

<a name="what-it-does"></a>
## <img src="https://get.abliter8.ai/doc-assets/features-whatitdoes.png" alt="What it does" height="58">

<table>
<tr>
<td align="center" width="72"><img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="40" alt=""/></td>
<td width="240"><b>Hyperflare v2 sidecar</b><br/><sub><code>steering/nemochonk-steering-v2.safetensors</code></sub></td>
<td>Pre-converted <code>flare-runtime-steering-v2</code> file (<code>1,037,160 B</code>, FP32, <code>28</code> blocks <code>8..35</code>, <code>read_site="post_o_proj"</code>), validated directly against Hyperflare's <code>SteeringSidecarV2.load</code>. Ready for <code>ignition export --steering-sidecar</code> with continuous per-request <code>steering_scale</code> in <code>[0.0, 1.0]</code>.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/amd.png" width="40" alt=""/></td>
<td><b>Basalt &amp; Crucible sidecar</b><br/><sub><code>sidecar/abliteration_edit.safetensors</code></sub></td>
<td>Original rank-3 <code>B.&lt;i&gt;</code> / <code>s.&lt;i&gt;</code> safetensors sidecar (<code>1,036,800 B</code>) from <code>OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored</code>. Passes straight into <code>--ablate</code> on Basalt and Crucible with zero KV-cache bleed across per-request toggles.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/file_icons/py-14575763.svg" width="40" alt=""/></td>
<td><b>Zero-dependency converter</b><br/><sub><code>scripts/convert_to_flare_v2.py</code></sub></td>
<td>Pure Python 3.10+ standard-library script that transposes <code>[3072, R]</code> to <code>[R, 3072]</code>, checks finite bounds and row orthonormality (<code>&lt; 2e-3</code>), writes <code>flare-runtime-steering-v2</code>, and verifies existing sidecars with <code>--verify</code>.</td>
</tr>
<tr>
<td align="center"><img src="https://get.abliter8.ai/doc-assets/other_icons/validated-file-14607325.svg" width="40" alt=""/></td>
<td><b>Verified checksums</b><br/><sub><code>SHA256SUMS</code></sub></td>
<td>Full SHA-256 digests for both safetensors artifacts so downloads and conversions can be verified deterministically with <code>sha256sum -c SHA256SUMS</code>.</td>
</tr>
</table>

<a name="how-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/howitworks-function.png" alt="How it works" height="58">

Directional abliteration removes refusal directions along a rank-3 orthonormal subspace across the dense residual writers of fused backbone blocks `8..35` (`dim=3072`). None of the `14,336` routed MoE experts, router weights, Pixtral vision tower, or MTP drafter weights are modified.

Because residual-stream steering acts on **FP32/BF16 activations after each dense writer** rather than on quantised weight matrices, the exact same `1.01 MiB` sidecar is **quant-format agnostic** across official BF16/FP8/NVFP4 weights, EXL3 `mul1` quants, and Crucible `C4` packs. Weight-space engines that do not expose a residual steering hook apply the equivalent rank-3 edit as a quant-paired LoRA or built-in preset instead.

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FF093A','primaryTextColor':'#ffffff','primaryBorderColor':'#7a0620','lineColor':'#FF093A','secondaryColor':'#1b1b1b','secondaryTextColor':'#ffffff','tertiaryColor':'#1b1b1b','tertiaryTextColor':'#ffffff','noteBkgColor':'#1b1b1b','noteTextColor':'#ffffff','noteBorderColor':'#FF093A','clusterBkg':'#0d0d0d','clusterBorder':'#FF093A','fontFamily':'monospace'}}}%%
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

<a name="where-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/compatible-architecture.png" alt="Where it works" height="58">

### Model compatibility

| Model | Hidden dim &amp; blocks | Compatible with this sidecar | Notes |
|---|---|---|---|
| <img src="https://get.abliter8.ai/doc-assets/other_icons/mistral.png" width="18" alt=""/> **`NemoChonk-Nano-95B-A7B-Preview`** (stock BF16 / FP8 / NVFP4) | `3072` · `40` blocks | ![](https://img.shields.io/badge/compatible-FF093A?style=flat-square) | Calibrated directly on this base checkpoint; works today on upstream Hyperflare `main` and Crucible. |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/mistral.png" width="18" alt=""/> **`NemoChonk-Nano-95B-A7B`** EXL3 `mul1` (`2.18` / `3.02` / `3.16 bpw` or third-party EXL3) | `3072` · `40` blocks | ![](https://img.shields.io/badge/compatible-FF093A?style=flat-square) | Quant-format agnostic on Hyperflare (with `recipes#596` + `flashinfer#644`) and Basalt. |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/mistral.png" width="18" alt=""/> **`NemoChonk-Nano-95B-A7B`** Crucible `C4` / `s125` packs | `3072` · `40` blocks | ![](https://img.shields.io/badge/compatible-FF093A?style=flat-square) | Uses `sidecar/abliteration_edit.safetensors` directly via `--ablate`. |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/mistral.png" width="18" alt=""/> **`NemoChonk-Flash-422B-A24B`** | Different geometry | ![](https://img.shields.io/badge/incompatible-0D0D0D?style=flat-square) | Different hidden width and layer count; rejected by loader shape checks. |
| Heavy fine-tunes of NemoChonk-Nano 95B | `3072` · `40` blocks | ![](https://img.shields.io/badge/untested-666666?style=flat-square) | Loads structurally, but heavy SFT/RL can rotate refusal directions away from the base subspace. |

### Engine and quant compatibility matrix

| Engine &amp; silicon | Artifact used | Compatible weight / quant formats | Toggle granularity | Status |
|---|---|---|---|---|
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18" alt=""/> **Hyperflare** (`NVIDIA/hyperflare-inference` · Blackwell SM120 / SM121) | `steering/nemochonk-steering-v2.safetensors` *(this repo)* | Stock BF16 / FP8 / NVFP4 (upstream `main`); EXL3 `mul1` `2.18` / `3.02` / `3.16 bpw` or uniform EXL3 (requires [`flashinfer#644`](https://github.com/local-inference-lab/flashinfer/pull/644) + [`recipes#596`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/596)) | **Per-request** (`0.0..1.0`, zero KV bleed; opt-in at `ignition export`) | ![](https://img.shields.io/badge/tested-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18" alt=""/> **Basalt** (`abliter8-ai/basalt` · Blackwell SM120 / SM121) | `sidecar/abliteration_edit.safetensors` *(this repo)* | `.basalt` EXL3 packs (`2.18` / `3.02` / `3.16 bpw`, quant-independent) | **Per-request** (`--ablate-mode request`) or **per-load** (`all`) | ![](https://img.shields.io/badge/tested-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd.png" width="18" alt=""/> **Crucible** (`crucible-strix-halo` · AMD Strix Halo `gfx1151`) | `sidecar/abliteration_edit.safetensors` *(this repo)* | Stock MXFP4 base + Crucible `C4` or `s125` overlay (quant-independent) | **Per-request** (`--ablate-mode request`) or **per-load** (`all`) | ![](https://img.shields.io/badge/tested-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18" alt=""/> **llama.cpp** (CUDA / Vulkan / Metal / CPU) | Paired `4.62 MB` rank-3 GGUF LoRA on [HF](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO) | Matched GGUF (`Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf`); general GGUF quants require a matching GGUF LoRA | **Per-request** (`--lora-scaled ...:0 --lora-init-without-apply`) | ![](https://img.shields.io/badge/tested-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd-ryzen.png" width="18" alt=""/> **Gufo** (`nemochonk_exl3` extension · AMD `gfx1151` / `gfx1150`) | Paired `2.3 MB` rank-3 PEFT LoRA per EXL3 tier (`2.18` / `3.02` / `3.16 bpw`) | Mixed-width GSQ-RCO-EXL3 (`2.18` / `3.02` / `3.16 bpw`; LoRA must match tier) | **Per-load** (`--lora <dir>`) | ![](https://img.shields.io/badge/tested-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18" alt=""/> **TensorFold CUDA** (NVIDIA workstations &amp; dGPUs) | Paired `2.3 MB` rank-3 PEFT LoRA per EXL3 tier (`2.18` / `3.02` / `3.16 bpw`) | Mixed-width GSQ-RCO-EXL3 (`2.18` / `3.02` / `3.16 bpw`; staged via zero-copy index view) | **Per-load** (separate aligned vs abliterated symlink view) | ![](https://img.shields.io/badge/tested-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/nvidia-cuda.png" width="18" alt=""/> **Strata EXL3 v2** (`RTX 3090` / `4090` &amp; discrete Radeon) | Paired `2.3 MB` rank-3 PEFT LoRA (`2.18 bpw`) | `.strata` EXL3 v2 packs (`2.18 bpw`, merged during `pack_exl3.py`) | **At pack time** (separate aligned vs abliterated `.strata` pack) | ![](https://img.shields.io/badge/tested-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd.png" width="18" alt=""/> **faf** (`Cheblan/faf` `2.1.1+` · AMD Strix Halo `gfx1151`) | Built-in `hierophant` rank-2 preset compiled into `faf-server` | `.faf` v6 packs (`speedy_ht4`, `near_native`, GSQ-RCO `d5`) | **Per-load** (`uncensor = on` in config; no external file needed) | ![](https://img.shields.io/badge/built--in-FF093A?style=flat-square) |
| <img src="https://get.abliter8.ai/doc-assets/other_icons/amd.png" width="18" alt=""/> **Radiance** (`2.12.0` OCI · AMD Strix Halo `gfx1151`) | Pre-merged `.rad` container on [HF](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R) (`lora/abliter8-r3/` archived) | `IQ8R` + native MXFP4 `.rad` container (Radiance `2.12.0` blocks runtime `--lora` on `fwht128` MXFP4 `mistrallarge5`) | **Pre-merged container** (aligned vs abliterated `.rad` file) | ![](https://img.shields.io/badge/tested-FF093A?style=flat-square) |

### Companion Hugging Face adapter links (weight-space engines)

| Engine family | Quant tier | Hugging Face repository |
|---|---|---|
| Gufo / TensorFold / Strata (`PEFT LoRA`) | `2.18 bpw` EXL3 | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw-Abliteration-LoRA`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw-Abliteration-LoRA) |
| Gufo / TensorFold (`PEFT LoRA`) | `3.02 bpw` EXL3 | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA) |
| Gufo / TensorFold (`PEFT LoRA`) | `3.16 bpw` EXL3 | [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA) |
| `llama.cpp` (`GGUF LoRA`) | `mix-d200` GGUF | [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO) (`Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200-abliteration-r3.gguf`) |
| Radiance (`pre-merged .rad` + archived PEFT) | `IQ8R` + MXFP4 | [`abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R) |

<a name="how-to-start"></a>
## <img src="https://get.abliter8.ai/doc-assets/quickstart.png" alt="How to start" height="58">

Clone this repository and verify the checksums first:

```sh
git clone https://github.com/abliter8-ai/nemochonk-abliteration-sidecar.git
cd nemochonk-abliteration-sidecar
sha256sum -c SHA256SUMS
```

### 1. Hyperflare (`NVIDIA/hyperflare-inference` · Blackwell SM120 / SM121)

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

### 2. Basalt (`abliter8-ai/basalt` · Blackwell SM120 / SM121)

Pass `sidecar/abliteration_edit.safetensors` directly with `--ablate-mode request` (stock by default) or `--ablate-mode all` (always on):

```sh
basalt serve <path-to-pack.basalt> \
  --ablate ./sidecar/abliteration_edit.safetensors \
  --ablate-mode request \
  --host 127.0.0.1 --port 8080
```

In `request` mode, trigger abliteration per request by appending `-ablit` (or `-abliterated`) to the HTTP `model` ID, or by passing `"ablate": true` in the request body.

### 3. Crucible (`crucible-strix-halo` · AMD Strix Halo `gfx1151`)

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

### 4. `llama.cpp` (Per-Request GGUF LoRA)

Download the paired GGUF LoRA from [`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO) and start `llama-server` aligned by default:

```sh
llama-server -m ./Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200.gguf \
  --lora-scaled ./Mistral-NanoChonk-95B-A7B-GSQ-RCO-mix-d200-abliteration-r3.gguf:0 \
  --lora-init-without-apply \
  -ngl 99 -fa on --host 127.0.0.1 --port 8080
```

Enable the adapter on individual requests by passing `"lora": [{"id": 0, "scale": 1.0}]` in the `/v1/chat/completions` or `/completion` JSON payload.

<details>
<summary><b>5. Other engines (Gufo, TensorFold, Strata, faf, Radiance) &amp; reproducing the v2 sidecar</b></summary>
<br/>

**Gufo (`nemochonk_exl3`, per-load PEFT LoRA):**

```sh
gufo serve llm -m nemochonk-exl3-3.16bpw \
  --lora <path-to-peft-lora-3.16bpw> \
  --speculative mtp --context 32768 --host 127.0.0.1 --port 8080
```

**TensorFold CUDA (per-load zero-copy PEFT view) &amp; Strata EXL3 v2 (pack-time PEFT LoRA):**
Use [`euroKitty`](https://github.com/abliter8-ai/euroKitty) (`eurokitty install --engine tensorfold --ablate` or `--engine strata --ablate`) to stage the symlinked TensorFold LoRA index view or pack the abliterated `.strata` file with verified SHA-256 checks.

**faf (`Cheblan/faf` `2.1.1+`, built-in preset):**
Add `uncensor = on` to your `faf-server` config file (`uncensor-spec = builtin`). No external sidecar file is required.

**Radiance (`2.12.0` OCI, pre-merged `.rad`):**
Pull the pre-merged abliterated `.rad` container from [`abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-Radiance-IQ8R).

**Reproduce `steering/nemochonk-steering-v2.safetensors` from `sidecar/abliteration_edit.safetensors`:**

```sh
python3 scripts/convert_to_flare_v2.py \
  sidecar/abliteration_edit.safetensors \
  steering/nemochonk-steering-v2.safetensors

python3 scripts/convert_to_flare_v2.py --verify steering/nemochonk-steering-v2.safetensors
```

</details>

<a name="why-it-works"></a>
## <img src="https://get.abliter8.ai/doc-assets/whyitworks.png" alt="Why it works" height="58">

### Upstream measurements (`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`)

The underlying rank-3 residual edit was calibrated and evaluated by OpenUncensored on `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, 100 held-out prompts graded by two independent judge families):

| Metric | Stock NemoChonk-Nano 95B | With rank-3 residual edit |
|---|---:|---:|
| Refusals (reasoning effort low) | `98 / 100` | **`3 / 100`** |
| Refusals (reasoning effort high) | `99 / 100` | **`2 / 100`** |
| MMLU (300 questions, greedy, effort low) | `88.3%` | `86.7%` *(McNemar p = 0.36, non-significant)* |
| Drift on 50 harmless prompts (KL / token, lower is better) | `0.000` *(noise floor `0.0007`)* | **`0.031`** |

### Trade-offs and boundaries

- **Hyperflare requires export-time opt-in:** A runtime core exported without `--steering-sidecar` cannot activate `steering_scale` later; re-export with `--steering-sidecar` (weight reuse via `--reuse-weights` still isolates steered and unsteered weight identities cleanly).
- **Per-request toggling depends on the engine:** Only **Hyperflare**, **Basalt**, **Crucible**, and **`llama.cpp`** expose request-level switching today. **Gufo**, **TensorFold**, and **faf** apply at server load time; **Strata** and **Radiance `2.12.0`** require separate aligned vs abliterated packs.
- **Model-specific subspace:** The basis vectors are specific to `NemoChonk-Nano-95B-A7B-Preview` (`dim=3072`, blocks `8..35`) and will not transfer to `NemoChonk-Flash-422B-A24B` or unrelated architectures.

<a name="licence"></a>
## <img src="https://get.abliter8.ai/doc-assets/licence.png" alt="Licence" height="58">

- **Sidecar weight files** (`sidecar/abliteration_edit.safetensors` and `steering/nemochonk-steering-v2.safetensors`): governed by the **[Mistral 5 Ecosystem Open-Weight License](LICENSE.md)** (`Attribution notice: 2026 - Mistral`), inherited from `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`.
- **Conversion script** (`scripts/convert_to_flare_v2.py`): **MIT Licence**.

<a name="acknowledgements"></a>
## <img src="https://get.abliter8.ai/doc-assets/acknowledgements.png" alt="Acknowledgements" height="58">

- **Mistral AI** — [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`Attribution: 2026 - Mistral`).
- **OpenUncensored** — [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) for calibrating and releasing the rank-3 residual-stream `abliteration_edit.safetensors` sidecar and held-out evaluation.
- **Engine authors &amp; communities** — [NVIDIA Hyperflare Inference](https://github.com/NVIDIA/hyperflare-inference), [FlashInfer `b12x` / Hyperflare Recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes), [Basalt](https://github.com/abliter8-ai/basalt), [Crucible](https://github.com/jaedync/crucible-strix-halo), [faf](https://github.com/Cheblan/faf), [Gufo](https://github.com/gufo-org/gufo-extension), [TensorFold](https://github.com/ashhart/TensorFold), [Strata](https://github.com/Niko1221/Strata), [`llama.cpp`](https://github.com/ggml-org/llama.cpp), and [Radiance](https://codeberg.org/StillDeadcode/radiance).

---

<div align="center">
<img src="https://get.abliter8.ai/doc-assets/a8-icon.png" alt="" width="44"><br/>
<sub>NemoChonk Abliteration Sidecar · <a href="https://github.com/abliter8-ai/nemochonk-abliteration-sidecar">github.com/abliter8-ai/nemochonk-abliteration-sidecar</a> · <a href="https://github.com/abliter8-ai/euroKitty">euroKitty</a></sub>
</div>
