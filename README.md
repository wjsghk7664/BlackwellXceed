# BlackwellXceed

<!-- XCEED-HUB-BANNER-V1 -->
> 🚀 **Unified Hub `v1.2.3` is Live:** Built from **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)** (all 6 NVIDIA architectures `sm_70..sm_121a` + `sm_61`, MoE + Dense + Mixed-GPU). Star & Watch **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)** · [Interactive Setup Hub](https://wjsghk7664.github.io/CUDAXceed/) · [XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · [Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · [Sponsor](https://github.com/sponsors/wjsghk7664)


<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.1.0-10B981.svg" alt="Version: v1.1.0" />
  <img src="https://img.shields.io/badge/Arch-Blackwell%20(sm_100a%20%2F%20sm_120a%20%2F%20sm_121a)-76B900.svg" alt="Blackwell sm_100a / sm_120a / sm_121a" />
  <img src="https://img.shields.io/badge/Scope-MoE%20%2B%20Dense-0D9488.svg" alt="Scope" />
  <img src="https://img.shields.io/badge/Upstream-CUDAXceed%20v1.1.0-2563EB.svg" alt="Upstream CUDAXceed v1.1.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

Specialized derivative repository deterministically exported from upstream **[CUDAXceed v1.1.0](https://github.com/wjsghk7664/CUDAXceed)** (`CX_ARCH_PACKS=blackwell;ampere;portable`, `CX_MODEL_SCOPE=all`).

> [!NOTE]
> **`v1.1.0` + `XQ v2.2` Now Shipped**: Native **`FITQ 2.0`** (`Container v2`, 15 trellis codes, Plain8, Block-128 A8, 8-way AVX2 CPU offload) and **`XQ v2.2`** (`VXQ v2.1`/`ATXQ v2`/`TXQ v1`), **40-GPU Silicon Atlas Waves 1–4**, **Hopper `sm_90a`** 12-fork ecosystem, and community PRs (`#16`, `#17`, `#18`, `#19`, `VoltaXceed#76`) are now live across `CUDAXceed` and all 12 architecture forks.

---

## Key Architecture Highlights

- **Blackwell 5th-Gen Tensor Core (`mxf4nvf4` `NVFP4` / `MXFP4` / `MXFP8`)**: Native `sm_100a` / `sm_120a` / `sm_121a` block-scaled FP4/FP8 MMA, 96 MiB L2 persistence, and ARM64 DGX Spark Unified Memory support.
- **Flagship MoE & Dense Speeds**: 1× RTX 5090 32GB hits `25,670.0 tok/s` 32K prefill & `590.16 / 818.73 tok/s` DMTP (`552.28 / 866.72 tok/s` DFlash2, `C=16` `3,449.58 / 3,984.34 tok/s`) on `Qwen4-35B`, plus `496.00 / 870.27 tok/s` (`C=16` `3,849.86 / 4,133.64 tok/s`) on `Gemma-4-31B`.
- **422B PCIe 5.0 Multi-GPU Convergence**: 2× RTX 5090 64GB runs `NemoChonk-Flash-422B` (`MXFP4 184.2 GiB`, `swap=0`) at `3,010.0 tok/s` 32K prefill and `36.46 tok/s` lossless MTP (`8.10×` vs C1, `CUPTI dropped=0`).

---

## Repository Profile

| Property | Value |
| :--- | :--- |
| **Release Version** | **`v1.1.0`** (synced from `CUDAXceed` main incl. `FITQ 2.0`, `XQ v2.2` & PR #18/#19) |
| **Target Architecture** | **Blackwell (`sm_100a / sm_120a / sm_121a`)** — RTX 5090 / 5080 / 5070 / 5060 Ti, RTX PRO 6000 Blackwell, B200, DGX Spark GB10 (ARM64) |
| **Model Scope** | **Full MoE/Hybrid + Universal Dense/VLM** (`Hy4.1-flash`, `Qwen4`, `Mistral 5`, `Gemma 4`, `DeepSeek-V4.1`, `Muse-Glimmer`, `Llama 3.3`, `Qwen 3`) |
| **CMake Axes** | `CX_ARCH_PACKS=blackwell;ampere;portable` · `CX_MODEL_SCOPE=all` |
| **Emitted Binaries** | `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` |
| **CUDA Toolkit** | CUDA 12.8 / 12.9 / 13.x (12.9+ for DGX Spark sm_121a) |
| **Companion Sibling Fork** | **BlackwellXceed-Dense** |
| **Quantization Codecs (`v1.1.0`)** | 5th-Gen `NVFP4` / `MXFP4` (`mxf4nvf4`), Full-Rate `MXFP8`, FITQ 1.0 / FITQ-128, VTQ 1.0 + **`FITQ 2.0`**, **`XQ v2.2`** |

---

## Quick Start

### 1. Build & Test

```bash
# CUDA build (sm_100a / sm_120a / sm_121a profile pre-activated via fork/profile.cmake, -Werror)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda -j

# Host-only unit tests (30/30 CTests, no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

### 2. Run & Serve

```bash
# Verify compiled Architecture x Model matrix & GPU kernel self-checks (0 failures expected)
./build-cuda/vx arch-matrix --live
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# Probe GPUs & inspect VRAM/offload plan
./build-cuda/vx probe
./build-cuda/vx plan /path/to/model-00001.gguf --notice

# OpenAI / Anthropic / Responses / Ollama HTTP server (lossless default + DFlash2)
VX_DFLASH2_MODEL=./models/drafter_dflash2 \
  ./build-cuda/vx serve /path/to/model-00001.gguf --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# TTFT-separated pure prefill benchmark (opt-in hi-throughput prefill kernels)
./build-cuda/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4

# Optional: explicit kernel opt-in/disable examples
./build-cuda/vx serve /path/to/model-00001.gguf --opt-in hobbit --disable */dense2 --port 8080
```

---

## Verified Physical Benchmarks (`v1.0.0`)

All figures below are verified verbatim on full-TDP physical **Blackwell (`sm_100a / sm_120a / sm_121a`)** hardware from the frozen `CUDAXceed v1.0.0` campaign using TensorFold `sparkDash` (EN) + `sparkDash-KO` (KO), TTFT-separated `vx-prefill`, Best-of-3 excluding warmup (`--reps 4`), and strict lossless verification (`--no-relax`).

### Blackwell (`sm_120a`) — 1x RTX 5060 Ti 16GB (180W, 386.6 GB/s GDDR7, PCIe 5.0 x8)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-12B-IT`** | NVFP4 4.50 bpw (6.24 GiB Full-VRAM) | 4K: `4,967.3` / 16K: `3,746.6` / 32K: `2,527.3` | mean `56.18` / max `56.56` (10p) | DFlash2 (Lossless): mean `302.08` / max `441.16`, E[τ] mean 7.45 / max 11.09 | C=16 agg `2,217.32` / pure `2,347.56` (E[τ]=9.09) | 4K PF `4,773.2→4,967.3` (1.04×) |
| **`Muse-Glimmer-1.5-30B`** | Win16G NVFP4/VTQ 3.85 bpw (12.48 GiB Full-VRAM) | 4K: `1,688.2` / 16K: `1,609.1` / 32K: `1,531.8` | mean `30.62` / max `30.65` (10p) | DFlash2 (Lossless): mean `204.66` / max `320.96`, E[τ] mean 10.32 / max 15.94 | C=16 agg `641.88` / pure `930.44` (E[τ]=15.94) | 4K PF `1,089.9→1,688.2` (1.55×); RAW `25.98→30.62` (1.18×); Spec `195.28→204.66` (1.05×) |
| **`Gemma-4-31B-IT`** | Win16G VTQ 3.34 bpw (11.95 GiB Full-VRAM) | 4K: `1,141.6` / 16K: `936.4` / 32K: `704.2` | mean `28.07` / max `28.24` (10p) | DFlash2 (Lossless): mean `159.91` / max `285.22`, E[τ] mean 8.32 / max 14.17 | — | 4K PF `851.1→1,141.6` (1.34×); RAW `20.87→28.07` (1.34×); Spec `153.52→159.91` (1.04×) |
| **`Qwen4-35B-A3B-KO`** | FITQ 2.2 bpw (8.56 GB Full-VRAM) | 4K: `5,890.7` / 16K: `6,542.6` / 32K: `6,606.4` | mean `128.58` / max `175.95` (10p) | DFlash2-B16 (Lossless): mean `253.45` / max `372.90`, E[τ] mean 5.33 / max 8.79 | C=16 steady `1,482.06` / overlap `1,649.53` | — |

### Blackwell (`sm_120a`) — 1x RTX 5090 32GB (600W, 1,525.6 GB/s GDDR7, 96 MiB L2)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-KO`** | FITQ 4.5 bpw (100% Full-VRAM) | 4K: `20,603.3` / 16K: `23,962.8` / 32K: `25,670.0` | mean `282.96` / max `369.35` (10p) | DFlash2 / DMTP (Lossless): mean `552.28` / max `866.72`, E[τ] mean 5.70 / max 9.44; DMTP mean `590.16` / max `818.73` (E[τ] 6.14/9.44) | C=16 agg `3,449.58` / overlap `3,984.34` | — |
| **`Gemma-4-31B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `8,084.9` / 16K: `5,920.4` / 32K: `4,248.4` | mean `76.23` / max `76.79` (10p) | DFlash2 (Lossless): mean `496.00` / max `870.27`, E[τ] mean 8.47 / max 14.17 | C=16 agg `3,849.86` / pure `4,133.64` (E[τ]=12.79) | — |
| **`Muse-Glimmer-1.5-30B`** | Ada-NVFP4 (100% Full-VRAM) | 4K: `11,879.7` / 16K: `10,921.7` / 32K: `10,047.4` | mean `93.20` / max `93.45` (10p) | — | C=16 agg `1,143.33` / pure `1,212.86` (E[τ]=1.00) | — |
| **`Llama-3.3-70B-Instruct`** | Win32G NVFP4/VTQ (100% Full-VRAM) | 4K: `1,741.5` / 16K: `1,492.3` | mean `47.01` / max `47.10` (10p) | — | — | RAW `30.82→47.01` (1.53×) |
| **`Gemma-4-26B-A4B (MoE)`** | UD-Q4_K_M (100% Full-VRAM) | 4K: `961.7` / 16K: `622.6` / 32K: `345.0` *(C1)* | mean `107.89` / max `121.00` (10p) | DFlash2 (Lossless): mean `176.89` / max `333.79`, E[τ] mean 6.94 / max 13.19 | C=16 agg `1,348.97` / overlap `1,402.35` | — |

### Blackwell (`sm_120a`) — 2x RTX 5090 64GB (575W/GPU, PCIe 5.0 x8, Core Ultra 9 285K, 187 GiB RAM)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`NemoChonk-Flash-422B-Pruned`** | MXFP4 184.2 GiB + MTP-MXFP4 5.85 GiB (100% Pinned RAM+VRAM, swap=0) | 4K: `1,427.9` / 4K(ctx4k): `1,487.8` / 16K: `2,626.1` / 32K: `3,010.0` | C4B-LRU EN Struct `30.52` / Code `29.25` (C5 whole `22.45` / `22.63`) | Native MTP (Lossless): EN Struct `36.46` (E[τ]=2.54) / EN Code `34.24` (E[τ]=2.06) / JSON-Guided `30.87` (E[τ]=3.17) | C=16 RAW steady `76.11` / overlap `96.39` | 4K PF `594.1→1,427.9` (2.40×); 4K PF `2.50x (+150.4%)`, MTP Struct `8.10x (+710.2%)`, RAW C4B `6.02x (+502.0%)`; `CUPTI dropped=0` |

---

## Verification & Release Gate Summary

| Verification Gate | Verified Result |
| :--- | :--- |
| **Upstream 6-Arch Linux CUDA 12.9 (`-DVX_WERROR=ON`)** | **247/247 targets**, 0 errors, 0 warnings, **30/30 CTest**, `119,938` kernels (`0` >64 KiB static SMEM) |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9** | **236/236 targets**, 0 errors, 0 warnings, **30/30 CTest** |
| **3-Lane Real-World E2E QA (`0 failed`)** | **178/178 passed**: Lane A Mock (`39/39`), Lane B Live V100 (`48/48` + `44/44`), Lane C Live Win11 RTX 3060 WDDM (`47/47`) |
| **Codex PR Review Gate v2.1 (`gpt-6.3-astra`)** | 3 bounded rounds + final 5 P1 closures & Self-Audit → **`P0=0 / P1=0`** |
| **License & Attribution** | **MIT License** ([LICENSE](LICENSE)) + [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) + banned-license scan **0 hits** |

---

<!-- XCEED_HF_MODELS_START -->
## Pre-Quantized Hugging Face Models (`karwin7664`)

**BlackwellXceed** supports **160** compatible Hugging Face checkpoints under [**`karwin7664`**](https://huggingface.co/karwin7664) (**160** live + **0** uploading; **25** primary targets for this architecture, derived from `src/arch/execution_tier.h`). In-progress uploads are listed in backticks without links until publication completes.

| Model Family | Checkpoints | Execution Tier | Primary / Recommended & Compatible Checkpoints (`karwin7664`) |
| :--- | :--- | :--- | :--- |
| [**NemoChonk-Flash-422B**](docs/MODELS.md#1-nemochonk-flash-422b) | **6** (`6` live) | ⭐ Native (`sm_120a/121a`) · ✅ Portable (`sm_100a/103a`) | **Standard**: ⭐ **[BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ) · [VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g)<br>**Uncensored**: ⭐ **[BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ) · [VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g) |
| [**Hy4.1-flash (220B)**](docs/MODELS.md#2-hy41-flash-220b) | **8** (`8` live) | ⭐ Native Specialized | **Shared / Engram**: [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-Shared) · [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared)<br>**Standard**: [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw)<br>**Uncensored**: [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw) |
| [**DeepSeek-V4.1-Flash-1214**](docs/MODELS.md#3-deepseek-v41-flash-1214) | **8** (`8` live) | ⭐ Native (`sm_120a/121a`) · ✅ Portable (`sm_100a/103a`) | **Shared / Engram**: [Engram-FITQ 4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw) · [VX-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared)<br>**Standard**: [FITQ 2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4) · [FITQ 2.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4) · [FITQ 3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4) · [FITQ 3.25bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4) · [FITQ 3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4)<br>**Uncensored**: [VX-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3) |
| [**NemoChonk-Nano-95B**](docs/MODELS.md#4-nemochonk-nano-95b) | **18** (`18` live) | ⭐ Native (`sm_120a/121a`) · ✅ Portable (`sm_100a/103a`) | **Standard**: [FITQ 2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw) · [FITQ 3.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw) · [FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw) · [VTQ 2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-2.2bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw) · *(+5 more in full catalog)*<br>**Uncensored**: ⭐ **[BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Nano-95B-Uncensored-MXFP4)** · [FITQ 2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-2.0bpw) · [FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw) · [FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-4.0bpw) · [VTQ 2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-2.2bpw) · *(+3 more in full catalog)* |
| [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](docs/MODELS.md#5-qwen38-flash-next-1257b--vx-p6) | **29** (`29` live) | ⭐ Native (`sm_120a/121a`) · ✅ Portable (`sm_100a/103a`) | **Standard**: ⭐ **[NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256)** · ⭐ **[NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS)** · [FITQ 3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2)<br>**Uncensored**: ⭐ **[T4-IQ4XS-IQ4NL](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL)** · ⭐ **[T5-Q5K-Q51](https://huggingface.co/karwin7664/VX-P6-Uncensored-T5-Q5K-Q51)** · ⭐ **[T6-Q6K-Q80](https://huggingface.co/karwin7664/VX-P6-Uncensored-T6-Q6K-Q80)** · ⭐ **[NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256)** · ⭐ **[NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS)** · *(+18 more in full catalog)*<br>**Drafters**: ⭐ **[DFlash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)** · ⭐ **[DMTP-B8](https://huggingface.co/karwin7664/vx-p6-ko-dmtp)** · ⭐ **[DMTP-B16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)** |
| [**Qwen4-35B-A3B**](docs/MODELS.md#6-qwen4-35b-a3b) | **30** (`30` live) | ⭐ Native (`sm_120a/121a`) · ✅ Portable (`sm_100a/103a`) | **Standard**: ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-FITQ2-5.0bpw)** · ⭐ **[Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0)** · [FITQ-128 2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) · [FITQ-128 3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw) · *(+12 more in full catalog)*<br>**Uncensored**: ⭐ **[FITQ2 2.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw)** · ⭐ **[FITQ2 3.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw)** · [FITQ 3.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw) · *(+4 more in full catalog)*<br>**Drafters**: ⭐ **[DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16)** · ⭐ **[DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)** · ⭐ **[DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3)** · ⭐ **[DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4)** |
| [**Gemma-4-26B-A4B (MoE)**](docs/MODELS.md#7-gemma-4-26b-a4b-moe) | **5** (`5` live) | ⭐ Native (`sm_120a/121a`) · ✅ Portable (`sm_100a/103a`) | **Standard**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw)<br>**Uncensored**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw) · [Heretic FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw) |
| [**Universal Dense & VLM**](docs/MODELS.md#8-universal-dense--vlm) | **56** (`56` live) | ⭐ Native Specialized | **Standard**: [Muse-30B (BX-Win12G NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) · [Gemma-4-31B (BX-NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) · [MeroMero-31B (v2 FITQ 4.5bpw-tp2)](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2) · [Gemma-4-12B (BX-NVFP4)](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [Llama-3.3-70B (BX-NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) · [Qwen3-32B (BX-NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ)<br>**Uncensored**: [Muse-30B (BX-Win12G NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) · [Gemma-4-31B (BX-NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) · [Gemma-4-12B (BX-NVFP4)](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) · [Llama-3.3-70B (BX-NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) · [Qwen3-32B (BX-NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) |

- **Full 160-Checkpoint 4-Language Catalog (Local)**: **[docs/MODELS.md](docs/MODELS.md)** · **[한국어](docs/MODELS.ko.md)** · **[简体中文](docs/MODELS.zh-CN.md)** · **[日本語](docs/MODELS.ja.md)**
- **Upstream Catalog & Quantizers**: [**CUDAXceed `docs/MODELS.md`**](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.md) · [**fitq (FITQ 2.0)**](https://github.com/Morrowmake/fitq) · [**VTQ**](https://github.com/wjsghk7664/VTQ) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · [**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) · `vx pull --list`
<!-- XCEED_HF_MODELS_END -->

---

## License

**MIT License** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
