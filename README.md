# BlackwellXceed

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="#architecture--model-support-matrix"><img src="https://img.shields.io/badge/Target-NVIDIA%20Blackwell%20sm__120a%20%2B%20sm__121a-76B900.svg" alt="Target: NVIDIA Blackwell sm_120a + sm_121a" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.8%2F12.9%20%7C%2013.x-blue.svg" alt="CUDA 12.8/12.9 | 13.x" /></a>
  <a href="#hub-and-spoke-fork-profiles"><img src="https://img.shields.io/badge/Scope-Blackwell%20MoE%20Only%20(vx%20%2B%20bx)-0D9488.svg" alt="Blackwell MoE Only" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>


<!-- XCEED_V1_CONVERGENCE_START -->
> [!NOTE]
> **v1.0.0 Ecosystem Convergence (`BlackwellXceed` · `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier`)** — Synced from `CUDAXceed v1.0.0` SSOT for NVIDIA Blackwell (`sm_120a` RTX 50xx / PRO 6000 & `sm_121a` DGX Spark GB10).
> - Synced 1:1 from **CUDAXceed v1.0.0 SSOT** with active `fork/profile.cmake` (`blackwell;ampere;portable` arch packs, `sm_120a` / ARM64 `sm_121a`). Local-only branch pending Blackwell MoE Vast.ai physical benchmarks.
> - Unifies **5th-gen `NVFP4`/`MXFP4` (`m16n8k64.kind::mxf4nvf4`)** and **`MXFP8`** MoE kernels for Qwen4Exp, Mistral 5 (incl. Flash-422B ragged `ffn_exp_ff`), and DeepSeek-V4.1 with **Hyper Waves 1A–2**, **PR #58 `logprobs`**, `/v1/embeddings`, and full OpenAI/Ollama/Anthropic + Router serving.
> - Includes the converged **Blackwell Dense/VLM v1.0.0** core (`pp_engine`, `kv_page_pool`, `gguf_writer`, `DGX Spark sm_121a`, `W4A4`/`NVFP4`/`MXFP8`, zero-spill `audit_ptxas_spills.py`).
> - Verified on Linux GCC 13.3 `-Werror` (**27/27 CTest PASS**, 0 warnings).
<!-- XCEED_V1_CONVERGENCE_END -->

**BlackwellXceed** is a dedicated **MoE-only** fork of `CUDAXceed` engineered for peak throughput on **NVIDIA Blackwell (`sm_120a` RTX 5060–5090 & RTX PRO 6000 Blackwell 96 GB; `sm_121a` Grace Blackwell DGX Spark GB10 128 GB ARM64 UMA)** via 5th-generation block-scaled **`NVFP4`/`MXFP4` (`m16n8k64.kind::mxf4nvf4`)** and full-rate **`MXFP8` (`m16n8k32.kind::mxf8f6f4`)** Tensor Core kernels under **`vx` / `bx`** (`vx`, `bx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier`). See [`profiles/blackwell/README.md`](profiles/blackwell/README.md) for SKU recipes and env toggles.

Target MoE families (strict priority order; `sm_100a` B200/GB200 and `gemma4` MoE are non-priority):
1. **P1 — Qwen4-35B-A3B (`qwen4exp`)**: 5th-gen `GGML_NVFP4`/`MXFP4`/`VX_NVFP4` & full-rate `MXFP8` `VTQ 1.0` prefill, 1-cycle `cvt.rn.f16x2.e2m1x2` `hc3` decode/SpecTree, `DFlash2-B16`/`DMTP-B16`/`@embedded MTP`, low-RAM HF converter (`tools/blackwell/convert_hf_qwen4exp_blackwell.py`).
2. **P2 — Qwen3.8-Flash-Next 125.7B (`qwen4exp`)**: 512E/10A+1S 3-tier VRAM/RAM/SSD PCIe Gen5 (`pull_ctas=16`) & DGX Spark `128 GB` UMA (`227 GB/s`) specialization.
3. **P3 — Mistral 5 Nano (95B) & Mistral 5 Flash (422B) (`mistral5`)**: Native `NVFP4`/`MXFP4`/`MXFP8` linear & grouped Latent MoE (`m16n8k64` TC prefill + 1-cycle `e2m1x2` decode), **Flash-422B per-expert ragged `ffn_exp_ff`** support, plus full `.fitq` FITQ 1.0 / 7 KvModes / `mistral5_mtp` compatibility.
4. **P4 — DeepSeek-V4.1-Flash-1214 (552B) (`ds41`)**: Direct zero-conversion raw HF `FP8 E4M3 + UE8M0 32×32` (`m16n8k32.mxf8f6f4` + 1-cycle `e4m3x2`) and `MXFP4_BLK32` 384E + 128E DSpark (`m16n8k64.scale_vec::2X.ue8m0` + 1-cycle `e2m1x2`).

**Jump to:** [Support Matrix](#architecture--model-support-matrix) · [Fork Profiles](#hub-and-spoke-fork-profiles) · [Quick Start](#quick-start) · [What's New](#whats-new-in-v070) · [Benchmarks](#verified-hardware-benchmarks) · [Optimal Multi-GPU Setup](#optimal-setup-guide-multi-gpu-tpep--dflash2--dmtp) · [Docs](#documentation-map)

---

## Architecture × Model Support Matrix

Inspect the live compiled support matrix at any time with **`vx arch-matrix`** (or `vx arch-matrix --json -`):

| Model Family (Representative Models) | Volta (`sm_70`: V100 / Titan V) | Ampere (`sm_80/86`: A100 / CMP 170HX / RTX 30) | Blackwell (`sm_100a/120a/121a`: RTX 50 / DGX Spark) | Turing · Ada · Hopper (`sm_75/89/90a`) |
| :--- | :--- | :--- | :--- | :--- |
| **Universal Dense & VLM**<br>*(Llama-3.3, Qwen3-Dense, Gemma 4 12B/31B, Muse-30B, Phi, EXAONE)* | ⭐ **Native Specialized**<br>`VTQ 1.0` `HMMA.884`, `TP=2`, 50L Vision | ⭐ **Native Specialized**<br>`FITQ 1.0` & `FITQ-128` `IMMA`, Batched `DFlash-2` | ⭐ **Native Specialized**<br>5th-gen `NVFP4` (`mxf4nvf4`), `W4A4`/`MXFP8`, ARM64 UMA | ✅ **Portable Compat**<br>Universal GGUF & dequant TC/SIMT |
| **`qwen4exp` MoE**<br>*(Qwen4-35B-A3B, Qwen3.8-Flash-Next 125.7B)* | ⭐ **Native Specialized**<br>`VTQ 1.0` `HMMA.884`, 3-Tier, `DFlash2`/`MTP` | ⭐ **Native Specialized**<br>`FITQ-128` `IMMA`, PCIe/NVLink `TP+EP`, `1×RAM mmap` | ⭐ **Native Specialized**<br>`sm_120a/121a` 5th-gen `NVFP4`/`MXFP4` + `MXFP8` `VTQ` | ✅ **Portable Compat**<br>Universal TC / `__dp4a` fallback |
| **`mistral5` Latent MoE**<br>*(Mistral 5 Nano 95B & Flash 422B)* | ⭐ **Native Specialized**<br>`VTQ 1.0` `HMMA.884`, Asymmetric `TP+EP` | ⭐ **Native Specialized**<br>`FITQ 1.0` `128×128 IMMA`, `LL128-F16` Host-Ring | ⭐ **Native Specialized**<br>`sm_120a/121a` `NVFP4`/`MXFP4`/`MXFP8` + Flash-422B ragged `ffn_exp_ff` | ✅ **Portable Compat**<br>Universal FP16/dequant fallback |
| **`gemma4` MoE**<br>*(Gemma 4 26B-A4B-it + DFlash B=16)* | ✅ **Portable Compat**<br>🔜 *Sequential `VoltaXceed` `VTQ` rollout* | ⭐ **Native Specialized**<br>Native `sm_80/86` SWA+Global `K==V` + `DFlash B=16` | ✅ **Portable Compat**<br>*Non-priority on BlackwellXceed* | ✅ **Portable Compat**<br>Universal FP16/dequant fallback |
| **`ds41` CED MoE + Engram**<br>*(DeepSeek-V4.1-Flash-1214 + DSpark)* | ⭐ **Native Specialized**<br>`HMMA.884` Reg-FP8/MXFP4, Zero-Serial Multi-GPU | ✅ **Portable Compat**<br>🔜 *Sequential `AmpereXceed` `IMMA`/FP4 rollout* | ⭐ **Native Specialized**<br>`sm_120a/121a` `MXFP8` 32×32 FP8 + `MXFP4` `scale_vec::2X` | ✅ **Portable Compat**<br>Universal CUDA fallback |

- **⭐ `Native Specialized` (`native_specialized`)**: Microarchitecture-dedicated Tensor Core PTX/SASS kernels (`HMMA.884` on Volta, `m16n8k16`/`m16n8k32` `IMMA` + `cp.async` on Ampere, 5th-gen `kind::mxf4nvf4` `NVFP4` on Blackwell) and dedicated weight layouts (`VTQ` / `FITQ` / `NVFP4`).
- **✅ `Portable Compat` (`portable_compat`)**: Runs out-of-the-box (`vx inspect`, `vx plan`, `vx chat`, `vx serve`, `vx bench`) via `src/arch/portable` universal CUDA kernels while dedicated SM specialization is developed in the corresponding fork and merged back upstream. Startup logs and `vx plan --notice` report the active execution tier transparently.

---

## Hub-and-Spoke Fork Profiles

A single `CUDAXceed` source tree builds both the all-architecture upstream hub and all **6 specialized derivative fork profiles** via `CX_ARCH_PACKS` (hardware axis) × `CX_MODEL_SCOPE` (`all` vs lightweight `dense` excluding all MoE TUs):

| Profile (`-DCX_FORK_PROFILE=...`) | Target Architecture | `CX_ARCH_PACKS` | `CX_MODEL_SCOPE` | Emitted Binaries |
| :--- | :--- | :--- | :--- | :--- |
| *(default — Upstream `CUDAXceed`)* | All nvcc-supported SMs (`sm_61..sm_121a`) | `all` *(auto-filtered by nvcc)* | `all` *(MoE + Dense)* | `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` |
| `voltaxceed` | Volta `sm_70` *(CUDA 12.8–12.9)* | `volta;portable` | `all` | `vx` (+ suite) |
| `amperexceed` | Ampere `sm_80;sm_86` | `ampere;portable` | `all` | `vx` (+ suite) |
| `blackwellxceed` | Blackwell `sm_100a;sm_120a;sm_121a` | `blackwell;ampere;portable` | `all` | `vx` (+ suite) |
| `voltaxceed-dense` | Volta `sm_70` *(Dense/VLM only)* | `volta;portable` | `dense` *(excludes MoE)* | `vx` + `vxd` compatibility alias |
| `amperexceed-dense` | Ampere `sm_80;sm_86` *(Dense/VLM only)* | `ampere;portable` | `dense` *(excludes MoE)* | `vx` + `axd` compatibility alias |
| `blackwellxceed-dense` | Blackwell `sm_120a;sm_121a` *(Dense/VLM only)* | `blackwell;ampere;portable` | `dense` *(excludes MoE)* | `vx` + `bxd` compatibility alias |

Derivative repositories commit a 5-line `fork/profile.cmake` (see [`fork/profiles/`](fork/profiles/) and [`docs/ARCH_FORK_GUIDE.md`](docs/ARCH_FORK_GUIDE.md)) so kernel specializations merge back into `CUDAXceed` with zero build or header conflicts.

---

## Quick Start

### 1. Build

#### Linux (`x86_64`, CUDA 12.9 / 13.x, GCC 13+ or Clang 17+)

```bash
# Unified upstream CUDAXceed build (auto-enables all arch packs supported by installed nvcc;
# CUDA 12.8/12.9 covers sm_61..sm_121a including Volta sm_70; CUDA 13.x covers sm_75..sm_121a)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda -j

# Optional: Build a specialized fork profile (or lightweight Dense-only profile emitting vx + axd/bxd/vxd)
cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=amperexceed -DVX_WERROR=ON
cmake --build build-ampere -j

cmake -S . -B build-dense -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=amperexceed-dense -DVX_WERROR=ON
cmake --build build-dense -j

# Optional: Host-only unit tests (17/17 CTest, no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

#### Windows (`x86_64`, Visual Studio 2022 Build Tools + Ninja + CUDA 12.8/12.9 or 13.x)

```powershell
# Run from "x64 Native Tools Command Prompt for VS 2022" (with nvcc on PATH)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DVX_CUDA_ARCH="75-real;86-real;120a-real" -DVX_WERROR=ON
cmake --build build-cuda --parallel 8

# Host-only unit test suite (17/17 CTest)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

### 2. Pull Curated Models & `B=16` Drafters

```bash
# List curated Hugging Face presets (FITQ-128 models + B=16 DFlash2 & DMTP drafters)
./build-ampere/vx pull --list

# Pull Qwen4-35B-A3B FITQ 4.2bpw + distilled B=16 DFlash2 (or qwen4-dmtp-b16 for best T=0.7)
./build-ampere/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-ampere/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16
```

### 3. Verify Kernels & Prompt Integrity

```bash
# Display Architecture x Model support matrix
./build-cuda/vx arch-matrix

# Synthetic GPU kernel self-checks (MoE/Core + Universal Dense/VLM; 0 failures expected)
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# Prompt checksum verification (72/72 files)
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 4. Inspect, Chat, Serve, or Benchmark

```bash
# Probe GPUs & inspect VRAM/offload plan
./build-ampere/vx probe
./build-ampere/vx plan /path/to/model-00001.gguf --notice

# Interactive chat (strict lossless greedy)
./build-ampere/vx chat /path/to/model-00001.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Ollama HTTP server (Pure-PCIe / NVLink Auto-TP + Zero-Copy DFlash2)
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-ampere/vx serve ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# Pure prefill benchmark (f16 KV, TTFT-separated)
./build-ampere/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4
```

```powershell
# Windows serving example (PowerShell)
$env:VX_DFLASH2_MODEL = ".\models\qwen4-dflash2-b16"
.\build-cuda\vx.exe serve .\models\qwen4-4.2bpw\VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf `
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

---

## What's New in `v0.7.0`

- **Native Ampere `Gemma 4 26B-A4B` MoE Engine + `DFlash B=16` (Track D)**:
  - Full `sm_80`/`sm_86` native CUDA engine for `general.architecture == "gemma4"` (`30` layers: `25` SWA `hd=256, win=1024` + `5` Global `hd=512, K==V, 25% p-RoPE + rope_freqs`, `128E/8A` fused/split experts, parallel shared GeGLU FFN, `layer_output_scale`, `30.0` softcap, all 30+ standard GGUF quant formats, all 7 KV modes, 3-tier Static VRAM / LRU / zero-copy `mmap` CPU-hybrid offload, and multi-GPU PCIe `TP+EP`).
  - Native **`z-lab/gemma-4-26B-A4B-it-DFlash` (`B=16`)** GPU block-diffusion drafter (`vx pull gemma4-26b-dflash`, sharing target `token_embd` & `lm_head`, 100% lossless `T=0.0` and `T>0`), SentencePiece-BPE tokenizer (`▁` metaspace + `<0xNN>` byte fallback + HF `tokenizer.json`), `<|channel>thought\n...<channel|>` reasoning with `--max-think-tokens` / `reasoning_budget_tokens`, and `<|tool_call>call:NAME{...}<tool_call|>` tool calling.
- **Portable Linux Releases (`glibc <= 2.35`), Official `Dockerfile` & Windows Release Packager (Track A)**:
  - Linux release tarballs now build on **Ubuntu 22.04** with static `libstdc++` and an automated `ldd`/`readelf` portability gate (works on Ubuntu 22.04+, Debian 12+, Rocky/Alma 9+, WSL2, and containers), alongside a multi-stage [`Dockerfile`](Dockerfile) and [`scripts/package_windows_release.ps1`](scripts/package_windows_release.ps1).
- **8–12 GB Consumer Desktop OOB Defaults & `vx pull --list` GPU Advisor (Track B)**:
  - Consumer `< 13 GB` cards now default OOB to **`slots=1`** with **`ctx=8192` (8 GB)** / **`ctx=16384` (10–12 GB)** so single-user long prompts work immediately while maximizing MoE VRAM residency (`>= 16 GB` stays `8×8192`); pinned `KvTier::Ram` rescue reaches down to `fit.ctx >= 1024`; `vx pull --list` auto-recommends presets for your detected GPU VRAM.
- **Fast Startup Load (`VX_RQ_CACHE=1`) & 1× RAM Zero-Copy `mmap` Offload (`VX_MMAP_OFFLOAD=auto`) (Track C)**:
  - Persistent disk cache (`~/.cache/.../rq_cache`) eliminates repeated load-time `Q8_0 → Q4_K/Q5_K/Q6_K` CPU requantization, while zero-copy split-slab `mmap` offload (`VX_MMAP_OFFLOAD=auto|1|0`) avoids 2× host-RAM duplication on low-RAM PCs (`40s → <10s` warm restarts).

<details>
<summary><b>Previous Release Highlights (<code>v0.6.1</code> · <code>v0.6.0</code> · <code>v0.5.0</code> · <code>v0.4.2</code> · <code>v0.4.1</code> · <code>v0.4.0</code>)</b></summary>

### `v0.6.1` — Real-World Cross-Audit Hardening (4 P0 + 23 P1 Fixes)
- Fixed `qwen4exp` `hc_mix` `R>16` swapped args, `mistral5` FITQ 1.0 LRU slab sync, `mistral5` `mtp_draft_batch_impl` bounds/clamps, and `vx serve` shutdown UAF + `ApiLease` non-blocking `/v1/models/swap`.
- Added FITQ/Mistral 5 lossless `[THINK]`/`Json` guards, lazy `[TOOL_CALLS]` GBNF, XML tool-call streaming & `shared_prefix` reuse, `--swap-dir` containment, `O(W)` penalties, Windows WDDM VRAM deduplication, UTF-8 CLI manifest across all 5 binaries, `--mmproj` VRAM budgeting, and CUDA 13.3+ `fitq.h` fix.

### `v0.6.0` — Native Ampere `Mistral 5` (`NemoChonk-Nano-95B`) + FITQ 1.0 + PCIe `TP+EP`
- Full `sm_80`/`sm_86` engine for `general.architecture == "mistral5"` (`40` blocks: `32 GDP + 8 Sparse MQA+DSA`, `4 Dense ReLU² + 28 Latent Shortcut MoE [512E/10A] + 8 Mixer-only`).
- Native **FITQ 1.0 (`.fitq`)** + GGUF **FITQ-128 (`58..63`)** + standard GGUF (`Q8_0`/`BF16`/`F16`/`F32`) with zero load-time swizzling, Layer-First super-chunk prefill, `128×128` IMMA, warp-register FWHT-256/512/1024, and GPU+CPU AVX2 hybrid offload.
- **Zero-Sync Mapped-Host FP16 Prefill AllReduce** (`2× RTX 3090` PCIe `4K` **`4,247.5 tok/s`**, `3.46×`) and **Coalesced `LL128-F16` Host-Ring AllReduce** (lossless MTP peak **`222.8 tok/s`**, 10-prompt avg **`162.5 tok/s`**).
- `Q4` draft LM shortlist, CUDA Graphs, Suffix 2.0, and **Tekken v15** rank-BPE + `[THINK]` / `[TOOL_CALLS]` / `strict:true` serving.

### `v0.5.0` — Suffix 2.0, Asymmetric KV + TurboQuant QJL, HiCache L2/L3 & Hot-Swap
- **Suffix Decoding 2.0** (`SharedSuffixPool` 256K ring): `--no-drafter` code edits **`+43.5%` (`T=0.0`) / `+41.2%` (`T=0.7`)**, `0 MB` drafter VRAM.
- **Asymmetric KV & TurboQuant**: `--kv k16v8` (`-23%`), `--kv k8v4` (`-57%`), and 1-bit QJL on `Q4` (3.4K needle-in-a-haystack **100% F16 match**).
- **Radix `HiCache` L2 RAM + L3 NVMe (`--prefix-cache-dir`)**: **`5.4×`** faster cold-restart TTFT on 3.4K ctx (bit-exact).
- **Runtime Ecosystem**: `VX_ASYNC_OVERLAP`, `S3-FIFO`/`LRFU` L1 VRAM, HOBBIT mixed-precision (`--opt-in hobbit`), runtime GGUF LoRA (`--lora`, `/v1/lora`), and live Hot-Swap (`POST /v1/models/swap`, `vx ctl swap`).

### `v0.4.2` / `v0.4.1` / `v0.4.0` — Grammar Jump, Anthropic API, Quality Fixes & OOB Prefill
- **`v0.4.2`**: Lossless Grammar/Tool Jump-Forward (`+22–24%` Guided JSON), native Anthropic Messages API (`POST /v1/messages`, `/count_tokens`), `Top-N-Sigma`, and exact-marginal `XTC`.
- **`v0.4.1`**: Opt-in Korean-conversation soft English penalty (`--ko-en-penalty on`, default `off`, preserves `AI`/`GPU`/`VRAM`/`cm` and auto-disarms on EN/code/JSON/tools; [Quality Guide](docs/QUALITY_GUIDE.md)).
- **`v0.4.0`**: Safe OOB sampling (`foreign leaks 292 → 0`), strict lossless `--mode default`, unified `sm_80+` `pf_hi` OOB prefill (`2.64×` on RTX 3090 `7,715 tok/s`, `+87%` on RTX 3060 `2,843 tok/s`), Grouped-MoE FITQ & S3 Route Fusion (`+39–49%` `T=0.7` Prose), OOB lightweight `DMTP` (`-426 MB`), dynamic `slot_lend`, and `5.5×` faster 9-TU CUDA builds.

</details>

---

## Verified Hardware Benchmarks

All decode numbers follow the standardized **`sparkDash` (EN) + `sparkDash-KO`** suite ([`benchmarks/prompts/qwen4_35b/`](benchmarks/prompts/README.md)), reported as **Best-of-3 excluding warmup (`--reps 4`)** with `invariance_mismatches = 0`. Pure prefill is measured TTFT-separated via `vx-prefill` (`f16 KV`).

### 1. NVIDIA A100-SXM4-80GB (`1×` & `2× NVLink 3.0`, `sm_80`, All-HBM)

#### Qwen4-35B-A3B (`VX-Qwen4-35B-A3B-KO-FITQ`, `4.2bpw` / `5.1bpw`, `B=16` DFlash2 & DMTP)

| Workload (`sparkDash EN / KO`) | `2× NVLink` (`4.2` / `5.1bpw`) | `1× A100 80GB` (`4.2` / `5.1bpw`) | Notes |
| :--- | ---: | ---: | :--- |
| **EN Struct (`T=0.0`, `--no-relax`)** | **799.8** / 765.4 tok/s | **697.1** / 653.6 tok/s | Strict lossless (`E[τ]=9.85`) |
| **KO Struct (`T=0.0`)** | 770.7 / **796.0 tok/s** | 667.1 / 650.3 tok/s | `5.1bpw` strict `795.1 tok/s` |
| **EN / KO Code (`T=0.0`)** | **736.9–788.2** / **764.9–755.0 tok/s** | **710.2–641.2** / 641.1–609.7 tok/s | `E[τ]=9.1–10.7` |
| **EN Code (`T=0.7` Lossless)** | **673.9–698.3 tok/s** | **590.9–558.5 tok/s** | Distilled `DMTP B=16` (`+16–27%`) |
| **EN / KO Prose (`T=0.0`)** | **375.3–364.2** / **333.7–337.2 tok/s** | 312.2–309.6 / 282.4–265.7 tok/s | `E[τ]=2.7–3.5` |
| **EN / KO Prose (`T=0.7` Lossless)** | **370.8–304.3** / **260.8–254.5 tok/s** | 305.6–286.4 / 210.5–223.6 tok/s | `DMTP` `+35%` vs DFlash2 (`E[τ]=4.02`) |
| **EN / KO JSON Free (`T=0.0`)** | **520.0–434.0** / **576.0–553.7 tok/s** | 451.9–377.7 / 478.0–429.5 tok/s | Unconstrained JSON |
| **EN / KO JSON Guided (`T=0.0`)** | **379.2–328.9** / **356.1–347.0 tok/s** | 347.7–294.8 / 335.3–320.1 tok/s | Strict JSON Schema GBNF |
| **Multi-Request `C8` Struct (8 users)** | **1,314 / 1,275 tok/s** *(steady 1,194/1,156)* | **946.9 / 913.2 tok/s** | Batched `DFlash2`, `149 tok/s/user` |
| **Pure Prefill `4K` (`pf_hi`)** | **18,237 / 17,667 tok/s** *(0.23 s)* | **13,247 / 12,776 tok/s** *(0.31 s)* | `vx-prefill`, `f16 KV`, `0 fail` |
| **Pure Prefill `16K` (`pf_hi,pf_far` / std)** | **18,952** *(16,470)* / **18,512** *(15,833)* | **14,028** *(11,894)* / **13,897** *(11,534)* | `0.86 s` (`2×`) / `1.17 s` (`1×`) |
| **Pure Prefill `32K` (`pf_hi,pf_far` / std)** | **18,809** *(15,893)* / **18,429** *(14,981)* | **14,176** *(11,424)* / **13,999** *(11,155)* | `1.74 s` (`2×`) / `2.31 s` (`1×`) |

#### Qwen3.8-Flash-Next 125.7B (`VX-P6-Uncensored-FITQ`, `4.2bpw` KL `0.0074` & `5.1bpw` KL `0.0029`, `100%` Lossless)

| Workload (`sparkDash EN / KO`) | `2× NVLink` (`4.2` / `5.1bpw`) | `1× A100 80GB` (`4.2` / `5.1bpw`) | Notes |
| :--- | ---: | ---: | :--- |
| **EN / KO Struct (`T=0.0`)** | 522.1–530.1 / **552.5–547.0 tok/s** | 429.1–352.7 / **453.7–378.2 tok/s** | `E[τ]=12.8–13.5` (`R=12`, `B=16`) |
| **EN / KO Code (`T=0.0`)** | 504.2–**522.1** / 474.9–**521.5 tok/s** | 417.7–362.8 / 383.6–373.3 tok/s | `T=0.7` EN Code `475.6 / 458.8 tok/s` |
| **EN / KO Prose (`T=0.0`)** | **297.5**–266.5 / **232.0**–223.5 tok/s | 233.4–207.7 / 186.0–140.5 tok/s | `T=0.7` `213.9 / 220.8` (`DMTP` KO +18.5%) |
| **EN Free / KO Guided JSON** | **449.4–437.2** / **368.4–330.0 tok/s** | 357.0–295.8 / 272.9–245.3 tok/s | `DMTP` Free JSON `+33%` |
| **Multi-Request `C8` Struct (8 users)** | **819.6 / 782.8 tok/s** *(steady 740.5/705.4)* | **531.0 tok/s** *(4.2bpw)* | Batched `DFlash2`, `92.6 tok/s/user` |
| **Pure Prefill `4K` (`pf_hi`)** | **10,421 / 10,015 tok/s** *(0.39 s)* | **7,106** / 3,280* tok/s | *5.1bpw on `1×` 80GB uses RAM offload |
| **Pure Prefill `16K` / `32K` (`pf_hi,pf_far`)** | **11,888 / 11,811 tok/s** *(4.2bpw)* | **8,261 / 8,361 tok/s** *(4.2bpw)* | `5.1bpw` `2×`: `11,510 / 11,432 tok/s` |

### 2. Consumer Flagship — `1×` & `2× NVIDIA RTX 3090 24GB` (`sm_86`, PCIe 4.0 x16, Linux)

#### Qwen4-35B-A3B (`v0.4.0`, `1× RTX 3090`, OOB Strict Lossless Default, `0` Foreign Leaks)

`4.2bpw` runs **100.0% All-VRAM** (`0` misses); `5.1bpw` holds **93.6–93.8% (`slots=8`, OOB Lightweight DMTP `q4=2`) / 99.6% (prefill)** in VRAM.

| Workload (`sparkDash EN / KO`, OOB Lossless) | `4.2bpw` (`100%` VRAM) | `5.1bpw` (`93.6–99.6%` VRAM) | Notes |
| :--- | ---: | ---: | :--- |
| **EN Struct (`T=0.0`, OOB lossless)** | **636.6 tok/s** *(TTFT 52 ms)* | **544.0 tok/s** *(TTFT 62 ms)* | `relax=0` default (`DMTP` 5.1bpw `483.0`) |
| **KO Struct (`T=0.0`, OOB lossless)** | **639.3 tok/s** *(TTFT 67 ms)* | **541.6 tok/s** *(TTFT 81 ms)* | Strict lossless (`invariance = 0`) |
| **EN / KO Code (`T=0.0`, OOB lossless)** | 493.6 / **605.0 tok/s** | 487.3 / **514.1 tok/s** | KO Code **`+6.0% / +4.2%`** vs `v0.3.2` |
| **EN / KO Prose (`T=0.0`, OOB lossless)** | 222.9 / **230.8 tok/s** | 243.7 / 214.2 tok/s | KO Prose `4.2bpw` **`+5.6%`** |
| **EN Free JSON (`T=0.0`)** | **393.2 tok/s** *(TTFT 80 ms)* | **333.4 tok/s** *(TTFT 96 ms)* | **`+12.5% / +10.9%`** vs `v0.3.2` |
| **EN / KO Guided JSON (`T=0.0`)** | **370.2 / 356.5 tok/s** | **308.1 / 326.8 tok/s** | Bit-exact GBNF (**`+9.6% / +11.8%` EN**) |
| **EN / KO Code (`T=0.7` Lossless `DMTP`)** | **462.3 / 526.3 tok/s** | **347.8 / 437.1 tok/s** | **`+9.1% / +11.9%`** (`4.2`), **`+24.1%`** KO (`5.1`) |
| **EN / KO Prose (`T=0.7` Lossless)** | **263.1 / 202.4** *(D2)* · **239.0 / 221.1** *(DMTP)* | **227.5 / 190.6 tok/s** *(DMTP)* | **`+39.5% ~ +48.8%`** vs `v0.3.2` |
| **Multi-Request `C2 / C4 / C8` Struct** | **907.2 / 895.5 / 832.6 tok/s** | **716.4 / 741.6** *(C2/C4)* | `4.2bpw` `C2` steady **`863.0`** (`+6.8%`) |
| **Pure Prefill `4K` OOB (`Q8→FP16` / `MODE=2`)** | **7,715** *(9,163)* tok/s *(0.53 s)* | **6,904** *(8,005)* tok/s *(0.59 s)* | **`2.64× / 2.54×`** OOB vs `v0.3.2` |
| **Pure Prefill `16K` / `32K` OOB** | **6,992 / 6,819 tok/s** *(8,160 / 7,909)* | **6,377 / 6,248 tok/s** *(7,302)* | `vx-prefill`, `f16 KV`, `0 fail` |

#### Mistral 5 — `NemoChonk-Nano-95B-A7B-Preview` (`FITQ-4.0bpw` `.fitq`, `43.5 GB`, Strict Lossless, `v0.6.0`)

| Workload (`sparkDash EN / KO`, Best-of-3) | `2× RTX 3090` PCIe `TP+EP` *(91% VRAM)* | `1× RTX 3090` *(40% VRAM + AVX2)* | Notes |
| :--- | ---: | ---: | :--- |
| **Pure Prefill `4K` / `16K` / `32K`** | **4,247.5 / 4,111.9 / 3,649.3 tok/s** | **3,143.0 / 3,092.9 / 2,979.7 tok/s** | `vx-prefill --chunk 2048` (`3.46×` `2×`) |
| **MTP Lossless `T=0.0` (10-prompt avg)** | **162.5 tok/s** *(EN 180.7 / KO 144.2)* | **111.3 tok/s** *(EN 127.9)* | `host-ll128-f16` default (`+28.5%` `2×`) |
| **EN / KO Struct (`T=0.0`, `--no-relax`)** | **222.8 / 211.0 tok/s** | **176.4 / 133.0 tok/s** | `E[τ] = 5.08` (EN) / `4.38` (KO) |
| **EN / KO Code (`T=0.0`, `--no-relax`)** | **188.0 / 184.7 tok/s** | **135.9 / 124.1 tok/s** | `E[τ] = 3.85` (EN) / `3.74` (KO) |
| **EN Free / EN·KO Guided JSON (`T=0.0`)** | **206.9** / **159.7 · 117.7 tok/s** | **137.3** / **116.2 · 73.2 tok/s** | Strict JSON Schema GBNF lossless |
| **MTP Lossless `T=0.7` (10-prompt avg)** | **140.7 tok/s** *(EN 151.1 / KO 130.3)* | **101.3 tok/s** *(EN 107.6 / KO 95.0)* | Peak EN Struct `199.9` (`2×`) / `153.5` (`1×`) |
| **AR-only (`T=0.0`, no speculative)** | **94.7 tok/s** *(EN 95.6 / KO 93.9)* | **69.2 tok/s** *(EN 69.9 / KO 68.5)* | `8/8` real-model `gpu-kcheck` `bit_diffs=0` |

### 3. Consumer Offload — `RTX 3060 12GB` (`sm_86`, Windows WDDM, PCIe 3.0 x16 + 64 GB RAM)

Zero tuning flags (`v0.4.0` OOB strict lossless, `f16 KV`, `0` foreign leaks) with WDDM non-paging guards, Rung 2 `DFlash2 Q4=2`, and **8-wide AVX2 rotated-activation CPU expert lane** (`210.9 us/row` on `FITQ_T4`, `11.9×` vs scalar).

#### Qwen4-35B-A3B `FITQ-4.2bpw` (`32.03 GB` model on `12 GB` VRAM)

| Workload (`sparkDash EN / KO`, OOB Lossless) | `DFlash2` OOB (`T=0.0`) | OOB Lightweight `DMTP` | Gain vs `v0.3.2` Lossless |
| :--- | ---: | ---: | :--- |
| **EN / KO Struct (`1→200`)** | **255.0 / 256.3 tok/s** *(TTFT 155 ms)* | **231.6 tok/s** *(EN Struct)* | **`+3.8% / +6.3%`** (`DMTP` `-426 MB`) |
| **EN / KO Code (`binary_search`)** | **157.8 / 218.7 tok/s** | — | **`+20.1% / +32.7%`** |
| **EN / KO Prose (`hash map`)** | **99.8 / 83.5 tok/s** | — | **`+19.0% / +8.7%`** |
| **EN Free / EN·KO Guided JSON** | **159.4** / **151.6 · 167.0 tok/s** | — | **`+26.1%`** Free / **`+15.6% · +44.3%`** Guided |
| **EN / KO Prose (`T=0.7` Lossless)** | **90.0 tok/s** *(EN)* | **90.8 / 78.8 tok/s** | **`+34.0% / +35.0%`** EN, **`+14.1%`** KO |
| **Pure Prefill `4K` / `16K` OOB** | **`4K` `2,843.1 tok/s`** *(1.44 s)* | **`16K` `2,658.4 tok/s`** *(6.16 s)* | **`+87.0% / +80.9%`** (`H2D 13.0 GB/s`) |

- **Transparent Single-User Korean Chat Expectation (`RTX 3060 12GB`, `FITQ-4.2bpw`)**: Peak `255+ tok/s` (`Struct`) and `158–219 tok/s` (`Code`) reflect high speculative acceptance (`E[τ]=7.5–9.8`), while open-ended **single-user Korean Prose (`T=0.7`)** runs at **`70–84 tok/s` lossless** (`E[τ]≈2.0–2.3`) — still `2–3×` faster than standard llama.cpp offload on the same 12 GB card. Pair with `--lang-guard auto` in Open WebUI / chat UIs to eliminate stray CJK characters, and pass `--max-think-tokens <N>` (or per-request `reasoning_budget_tokens`) to cap long `<think>` / `<|channel>thought` chains.
- **`C8` Multi-User (`FITQ-2.2bpw`, 8 users)**: **`1,032.3 tok/s` steady** (`129.0 tok/s/user`, `1,126.7 tok/s` overlap-dec) on a single 12 GB RTX 3060!
- **Additional Verified Tiers (`@embedded MTP`, `EXIT=0`)**:
  - `FITQ-2.2bpw` (`73.5%` VRAM): EN/KO Struct **`188.1 / 187.1`**, Code **`159.1 / 167.3`**, Prose **`100.8 / 106.1 tok/s`** (`TTFT 170 ms`, `152.3 us/row`).
  - `FITQ-5.1bpw`: EN/KO Struct **`138.4 / 137.1`**, Code **`98.0 / 102.3`**, Prose **`85.5 / 74.4 tok/s`** (`235.9 us/row`).

---

## Optimal Setup Guide (Multi-GPU `TP+EP` + `DFlash2` / `DMTP`)

Choosing the right **quant tier × parallel mode × drafter** changes real-world decode speed by **`2×–3×`**, especially on **2+ GPU PCIe rigs without NVLink**.

### 1. Golden Rules for Multi-GPU Rigs

- **Prefer All-VRAM `TP+EP` + `DFlash2`/`DMTP` over `PP`**:
  - `DFlash2`/`DMTP` need all 5 target tap layers (`L20/24/28/32/36` on Qwen4-35B; `L5/15/25/35/45` on Flash-Next) on one rank, so `PP` falls back to 1-layer Native MTP.
  - **`TP+EP`** (including **Pure-PCIe Auto-TP without NVLink**) keeps all layers on every GPU, unlocking **`B=16` `DFlash2`/`DMTP`** (**`+47–80%`** over `PP` + MTP, up to **`2×+`** on code/structured).
- **Automatic Pure-PCIe `TP+EP` (`--stages auto`)**:
  - Pass `--stages auto` with `VX_DFLASH2_MODEL=<dir>`. When `K ∈ {2, 4}`, `min_link >= 6.0 GB/s`, `min_spd >= 0.70 × max_spd`, and `100%` routed experts fit per rank, the planner applies a `0.70×` latency preference to `TP+EP`.
  - To require `TP+EP` strictly (no single-GPU fallback), pass `--stages 0,1 --parallel tp_ep`.
- **Sizing Trick for `2× 12 GB` / `2× 16 GB`**:
  - Stepping down one FITQ tier so all ranks fit `100%` VRAM under `TP-2` + `DFlash2` beats a larger quant in `PP`/offload.
  - Standalone `DFlash2` skips loading unused `@embedded` MTP (**`~0.8 GB`** saved); add `VX_DFLASH2_Q4=2` when VRAM is tight.

### 2. Recommended Starting Combinations

| Hardware Setup | Recommended Model (`vx pull`) | Parallel Mode | Recommended Drafter | Key Tip |
| :--- | :--- | :--- | :--- | :--- |
| **1× 8 GB** (`RTX 3060 Ti / 3070`) | `qwen4-2.2bpw` *(or Gemma 4 `Q4_K_M`)* | Single `VR` Offload | `@embedded` *(or `gemma4-26b-dflash`)* | OOB `1×8192` + `KvTier::Ram` rescue (`>=1024`); `VX_MMAP_OFFLOAD=1` keeps RAM 1× |
| **1× 10–12 GB** (`RTX 3060 / 3080`) | `qwen4-4.2bpw` *(or Gemma 4 `Q4_K_M`)* | Single `VR` Offload | `qwen4-dflash2-b16` *(Code)* / `@embedded` *(Prose)* | OOB `1×16384`; auto `HOST_EMB`, `VX_RQ_CACHE=1` fast restart, AVX2 CPU lane OOB |
| **1× 24 GB** (`RTX 3090/A5000`) | `qwen4-4.2bpw` / `3.4bpw` / Gemma 4 `Q4_K_M` | Single All-VRAM | `qwen4-dflash2-b16` / `dmtp-b16` / `gemma4-26b-dflash` | Zero-Copy same-GPU; use `3.4bpw` for long ctx / `mmproj` |
| **2× 12 GB PCIe** (`2× RTX 3060 / 3080 Ti`) | **`qwen4-3.4bpw`** / **Gemma 4 `Q4_K_M`** | **Pure-PCIe `TP-2`** | **`qwen4-dflash2-b16`** / **`gemma4-26b-dflash`** | Add `VX_DFLASH2_Q4=2` when tight on Windows WDDM |
| **2× 16–24 GB PCIe** (`3090/A4000/A5000`) | **`qwen4-5.1bpw`** / **Mistral 5 `FITQ-4.0`** | **Pure-PCIe `TP-2`** | **`qwen4-dflash2-b16`** / **`dmtp-b16`** / `MTP` | High-precision All-VRAM `TP-2` + `B=16` drafter |
| **4× 16–24 GB / 2× 40–48 GB** | `flash-3.4bpw` / `4.2bpw` *(125.7B)* | **Auto-TP (`TP-4`/`2`)** | `flash-dflash2` / `flash-dmtp-b16` | On `N+1` rigs, pass `VX_DFLASH2_DEVICE=<aux>` for dedicated async drafting |
| **1× 64–80 GB** (`CMP 170HX / A100-80G`) | `flash-3.4bpw` *(64G)* / `4.2bpw` *(80G)* | Single All-HBM | `flash-dflash2` / `flash-dmtp-b16` | Or `qwen4-4.2bpw` (`697.1 tok/s`) on `1× A100` |
| **2× 80 GB NVLink** (`2× A100-SXM4`) | `qwen4` / `flash` (`4.2` or `5.1bpw`) | **NVLink `TP-2`** | `dflash2` *(T=0/C8)* / `dmtp-b16` *(T=0.7)* | Up to `799.8` (Qwen4) / `552.5 tok/s` (Flash-Next); `1,314 tok/s` `C8` |

> Confirm `(TP-EP-2)` / `(TP-EP-4)` (without `falling back to single card`) and `dflash2: LIVE engine loaded` in `vx serve` startup logs.

```bash
# 1× RTX 3070 8 GB (OOB 1×8192 + fast 1× RAM mmap + Open WebUI lang-guard)
VX_MMAP_OFFLOAD=1 ./build-ampere/vx serve ./models/qwen4-2.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw-00001-of-00002.gguf \
  --lang-guard auto --max-think-tokens 2048 --host 127.0.0.1 --port 8080

# 2× RTX 3060 12 GB PCIe — All-VRAM TP-2 + DFlash2 B=16 (or swap in Gemma 4 26B-A4B + gemma4-26b-dflash)
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 VX_DFLASH2_Q4=2 \
  ./build-ampere/vx serve ./models/qwen4-3.4bpw/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw-00001-of-00002.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

### 3. Which Drafter Should I Pick?

- **`DFlash2 B=16`** (`qwen4-dflash2-b16` / `flash-dflash2`): **Default recommendation.** Fastest for `T=0.0`, coding, structured output, Grammar JSON, and batched `C8`; skips unused `@embedded` MTP (`~0.8 GB` saved).
- **`DMTP B=16`** (`qwen4-dmtp-b16` / `flash-dmtp-b16`): **Best for `T=0.7` sampling & creative prose / free JSON** (`+16–35%` over DFlash2 at `T=0.7`). Requires `@embedded` or `mtp.vxd` to condition `T1`.
- **Native MTP Only** *(unset `VX_DFLASH2_MODEL`; auto-discovered or `--drafter @embedded` / `mtp.vxd`)*: Minimal extra VRAM; solid fallback for `PP` or tight 8–12 GB prose workloads.

---

## Scope & Hardware Targets

- **GA100 (`sm_80`)**: **NVIDIA A100 40/80 GB** (PCIe 4.0 & SXM4 NVLink 3.0 `600 GB/s`, 108 SMs, 164 KB SMEM/SM) and **Fully-Unlocked CMP 170HX 64/80 GB** (70 SM SW-unlock or 108–128 SM VFI full-unlock, `~1,493–1,900 GB/s` HBM2e).
- **Consumer / Workstation Ampere (`sm_86`)**: **RTX 3050–3090 Ti / RTX A2000–A6000 / A40** (`100 KB` SMEM/SM, full-rate `m16n8k32` INT8 TC) — compiled by default alongside `sm_80` (`CX_CUDA_ARCH="80-real;86-real"`).
- **Platforms**: **Linux `x86_64`** (`AVX2`/`AVX-VNNI`/`AVX-512`, CUDA 12.9 / 13.x, GCC 13+ or Clang 17+) and **Windows `x86_64`** (MSVC 2022 + Ninja + CUDA 12.9 / 13.x, WDDM-safe VRAM guards).
- **Models**: `qwen4exp` (`Qwen3.8-Flash-Next 48L/512E`, `Qwen4-35B-A3B 40L/256E`, 38 formats), `mistral5` (`NemoChonk-Nano-95B-A7B-Preview`, native `.fitq` + GGUF FITQ-128 + `Q8_0`/`BF16`/`F16`/`F32` + `mistral5_mtp`), and `gemma4` (`Gemma 4 26B-A4B-it` MoE, 30+ standard GGUF formats + `z-lab/gemma-4-26B-A4B-it-DFlash` `B=16`).

---

## Documentation Map

| Document | Contents |
| :--- | :--- |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** | Foreign-leak prevention, `--lang-guard`, `--ko-en-penalty`, and recommended sampling recipes |
| **[profiles/ampere/README.md](profiles/ampere/README.md)** | Per-card VRAM budgets, Pure-PCIe Auto-TP rules (`--parallel tp_ep`, `VX_DFLASH2_Q4`), and card benchmarks |
| **[docs/MODELS.md](docs/MODELS.md)** | Full Qwen3.8-Flash-Next, Qwen4-35B, Mistral 5, and DFlash2/DMTP catalog |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`, strict vs relax, and `--opt-in` controls |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | Complete CLI flags and public `VX_*` environment variable reference |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** · **[docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md)** | Internal engine architecture and Ampere pack guide |

---

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
