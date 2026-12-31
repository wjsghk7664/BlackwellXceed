# BlackwellXceed

<!-- XCEED-HUB-BANNER-V1 -->
> 🚀 **통합 본진 `CUDAXceed v1.2.1` 출시:** 이 세대 특화 포크는 6개 네이티브 아키텍처(`sm_70..sm_121a` + `sm_61`) 통합 엔진 **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)**에서 빌드됩니다. **[본진 Star & Watch](https://github.com/wjsghk7664/CUDAXceed)** · [인터랙티브 셋업 허브](https://wjsghk7664.github.io/CUDAXceed/) · [XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · [Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · [후원하기](https://github.com/sponsors/wjsghk7664)


<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.1.0-10B981.svg" alt="Version: v1.1.0" />
  <img src="https://img.shields.io/badge/Arch-Blackwell%20(sm_100a%20%2F%20sm_120a%20%2F%20sm_121a)-76B900.svg" alt="Blackwell sm_100a / sm_120a / sm_121a" />
  <img src="https://img.shields.io/badge/Scope-MoE%20%2B%20Dense-0D9488.svg" alt="Scope" />
  <img src="https://img.shields.io/badge/Upstream-CUDAXceed%20v1.1.0-2563EB.svg" alt="Upstream CUDAXceed v1.1.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

업스트림 **[CUDAXceed v1.1.0](https://github.com/wjsghk7664/CUDAXceed)**에서 결정론적으로 추출된 아키텍처 특화 파생 저장소입니다(`CX_ARCH_PACKS=blackwell;ampere;portable`, `CX_MODEL_SCOPE=all`).

> [!NOTE]
> **`v1.1.0` + `XQ v2.2` 정식 반영**: 네이티브 **`FITQ 2.0`**(`Container v2`, 15-code trellis, Plain8, Block-128 A8, 8-way AVX2 CPU 오프로드) 및 **`XQ v2.2`**(`VXQ v2.1`/`ATXQ v2`/`TXQ v1`), **40-GPU Silicon Atlas Wave 1–4**, **Hopper `sm_90a`** 12-포크 생태계, 커뮤니티 PR(`#16`, `#17`, `#18`, `#19`, `VoltaXceed#76`)이 `CUDAXceed` 및 12개 아키텍처 포크 전체에 반영되었습니다.

---

## 아키텍처 핵심 특징

- **Blackwell 5세대 텐서 코어(`mxf4nvf4` `NVFP4` / `MXFP4` / `MXFP8`)**: 네이티브 `sm_100a` / `sm_120a` / `sm_121a` 블록 스케일 FP4/FP8 MMA, 96 MiB L2 상주, ARM64 DGX Spark 통합 메모리 지원.
- **플래그십 MoE & Dense 성능**: 1× RTX 5090 32GB에서 `Qwen4-35B` 32K 프리필 `25,670.0 tok/s`, DMTP `590.16 / 818.73 tok/s`(`DFlash2` `552.28 / 866.72 tok/s`, `C=16` `3,449.58 / 3,984.34 tok/s`), `Gemma-4-31B` `496.00 / 870.27 tok/s`(`C=16` `3,849.86 / 4,133.64 tok/s`) 달성.
- **422B PCIe 5.0 멀티-GPU 수렴**: 2× RTX 5090 64GB에서 `NemoChonk-Flash-422B`(`MXFP4 184.2 GiB`, `swap=0`) 32K 프리필 `3,010.0 tok/s`, 무손실 MTP `36.46 tok/s`(C1 대비 `8.10×`, `CUPTI dropped=0`).

---

## 저장소 프로필

| 항목 | 사양 |
| :--- | :--- |
| **릴리즈 버전** | **`v1.1.0`** (`CUDAXceed` main `FITQ 2.0` · `XQ v2.2` · PR #18/#19 동기화) |
| **타깃 아키텍처** | **Blackwell (`sm_100a / sm_120a / sm_121a`)** — RTX 5090 / 5080 / 5070 / 5060 Ti, RTX PRO 6000 Blackwell, B200, DGX Spark GB10 (ARM64) |
| **모델 범위** | **풀 MoE/하이브리드 + 범용 Dense/VLM** (`Hy4.1-flash`, `Qwen4`, `Mistral 5`, `Gemma 4`, `DeepSeek-V4.1`, `Muse-Glimmer`, `Llama 3.3`, `Qwen 3`) |
| **CMake 축** | `CX_ARCH_PACKS=blackwell;ampere;portable` · `CX_MODEL_SCOPE=all` |
| **출력 바이너리** | `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` |
| **CUDA 툴킷** | CUDA 12.8 / 12.9 / 13.x (12.9+ for DGX Spark sm_121a) |
| **자매 포크 저장소** | **BlackwellXceed-Dense** |
| **양자화 코덱 (`v1.1.0`)** | 5th-Gen `NVFP4` / `MXFP4` (`mxf4nvf4`), Full-Rate `MXFP8`, FITQ 1.0 / FITQ-128, VTQ 1.0 + **`FITQ 2.0`**, **`XQ v2.2`** |

---

## 빠른 시작

### 1. 빌드 및 테스트

```bash
# CUDA build (sm_100a / sm_120a / sm_121a profile pre-activated via fork/profile.cmake, -Werror)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda -j

# Host-only unit tests (30/30 CTests, no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

### 2. 실행 및 서빙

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

## 실측 물리 벤치마크 (`v1.0.0`)

아래 모든 수치는 동결된 `CUDAXceed v1.0.0` 캠페인에서 정격 TDP 물리 **Blackwell (`sm_100a / sm_120a / sm_121a`)** 하드웨어로 직접 실측한 원문 그대로이며, TensorFold `sparkDash`(EN) + `sparkDash-KO`(KO), TTFT 분리 `vx-prefill`, 워밍업 제외 Best-of-3(`--reps 4`), 엄격 무손실 검증(`--no-relax`)을 준수합니다.

### Blackwell (`sm_120a`) — 1x RTX 5060 Ti 16GB (180W, 386.6 GB/s GDDR7, PCIe 5.0 x8)

| 모델 | 양자화 및 배치 | 순수 프리필 (`tok/s`) | 무손실 RAW 디코드 (`T=0.0`, `tok/s`) | 무손실 추측 디코드 (`T=0.0`, `tok/s` & `E[τ]`) | 멀티유저 서빙 (`tok/s`) | C1 → 최종 / 수렴 실증 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-12B-IT`** | NVFP4 4.50 bpw (6.24 GiB Full-VRAM) | 4K: `4,967.3` / 16K: `3,746.6` / 32K: `2,527.3` | mean `56.18` / max `56.56` (10p) | DFlash2 (Lossless): mean `302.08` / max `441.16`, E[τ] mean 7.45 / max 11.09 | C=16 agg `2,217.32` / pure `2,347.56` (E[τ]=9.09) | 4K PF `4,773.2→4,967.3` (1.04×) |
| **`Muse-Glimmer-1.5-30B`** | Win16G NVFP4/VTQ 3.85 bpw (12.48 GiB Full-VRAM) | 4K: `1,688.2` / 16K: `1,609.1` / 32K: `1,531.8` | mean `30.62` / max `30.65` (10p) | DFlash2 (Lossless): mean `204.66` / max `320.96`, E[τ] mean 10.32 / max 15.94 | C=16 agg `641.88` / pure `930.44` (E[τ]=15.94) | 4K PF `1,089.9→1,688.2` (1.55×); RAW `25.98→30.62` (1.18×); Spec `195.28→204.66` (1.05×) |
| **`Gemma-4-31B-IT`** | Win16G VTQ 3.34 bpw (11.95 GiB Full-VRAM) | 4K: `1,141.6` / 16K: `936.4` / 32K: `704.2` | mean `28.07` / max `28.24` (10p) | DFlash2 (Lossless): mean `159.91` / max `285.22`, E[τ] mean 8.32 / max 14.17 | — | 4K PF `851.1→1,141.6` (1.34×); RAW `20.87→28.07` (1.34×); Spec `153.52→159.91` (1.04×) |
| **`Qwen4-35B-A3B-KO`** | FITQ 2.2 bpw (8.56 GB Full-VRAM) | 4K: `5,890.7` / 16K: `6,542.6` / 32K: `6,606.4` | mean `128.58` / max `175.95` (10p) | DFlash2-B16 (Lossless): mean `253.45` / max `372.90`, E[τ] mean 5.33 / max 8.79 | C=16 steady `1,482.06` / overlap `1,649.53` | — |

### Blackwell (`sm_120a`) — 1x RTX 5090 32GB (600W, 1,525.6 GB/s GDDR7, 96 MiB L2)

| 모델 | 양자화 및 배치 | 순수 프리필 (`tok/s`) | 무손실 RAW 디코드 (`T=0.0`, `tok/s`) | 무손실 추측 디코드 (`T=0.0`, `tok/s` & `E[τ]`) | 멀티유저 서빙 (`tok/s`) | C1 → 최종 / 수렴 실증 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-KO`** | FITQ 4.5 bpw (100% Full-VRAM) | 4K: `20,603.3` / 16K: `23,962.8` / 32K: `25,670.0` | mean `282.96` / max `369.35` (10p) | DFlash2 / DMTP (Lossless): mean `552.28` / max `866.72`, E[τ] mean 5.70 / max 9.44; DMTP mean `590.16` / max `818.73` (E[τ] 6.14/9.44) | C=16 agg `3,449.58` / overlap `3,984.34` | — |
| **`Gemma-4-31B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `8,084.9` / 16K: `5,920.4` / 32K: `4,248.4` | mean `76.23` / max `76.79` (10p) | DFlash2 (Lossless): mean `496.00` / max `870.27`, E[τ] mean 8.47 / max 14.17 | C=16 agg `3,849.86` / pure `4,133.64` (E[τ]=12.79) | — |
| **`Muse-Glimmer-1.5-30B`** | Ada-NVFP4 (100% Full-VRAM) | 4K: `11,879.7` / 16K: `10,921.7` / 32K: `10,047.4` | mean `93.20` / max `93.45` (10p) | — | C=16 agg `1,143.33` / pure `1,212.86` (E[τ]=1.00) | — |
| **`Llama-3.3-70B-Instruct`** | Win32G NVFP4/VTQ (100% Full-VRAM) | 4K: `1,741.5` / 16K: `1,492.3` | mean `47.01` / max `47.10` (10p) | — | — | RAW `30.82→47.01` (1.53×) |
| **`Gemma-4-26B-A4B (MoE)`** | UD-Q4_K_M (100% Full-VRAM) | 4K: `961.7` / 16K: `622.6` / 32K: `345.0` *(C1)* | mean `107.89` / max `121.00` (10p) | DFlash2 (Lossless): mean `176.89` / max `333.79`, E[τ] mean 6.94 / max 13.19 | C=16 agg `1,348.97` / overlap `1,402.35` | — |

### Blackwell (`sm_120a`) — 2x RTX 5090 64GB (575W/GPU, PCIe 5.0 x8, Core Ultra 9 285K, 187 GiB RAM)

| 모델 | 양자화 및 배치 | 순수 프리필 (`tok/s`) | 무손실 RAW 디코드 (`T=0.0`, `tok/s`) | 무손실 추측 디코드 (`T=0.0`, `tok/s` & `E[τ]`) | 멀티유저 서빙 (`tok/s`) | C1 → 최종 / 수렴 실증 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`NemoChonk-Flash-422B-Pruned`** | MXFP4 184.2 GiB + MTP-MXFP4 5.85 GiB (100% Pinned RAM+VRAM, swap=0) | 4K: `1,427.9` / 4K(ctx4k): `1,487.8` / 16K: `2,626.1` / 32K: `3,010.0` | C4B-LRU EN Struct `30.52` / Code `29.25` (C5 whole `22.45` / `22.63`) | Native MTP (Lossless): EN Struct `36.46` (E[τ]=2.54) / EN Code `34.24` (E[τ]=2.06) / JSON-Guided `30.87` (E[τ]=3.17) | C=16 RAW steady `76.11` / overlap `96.39` | 4K PF `594.1→1,427.9` (2.40×); 4K PF `2.50x (+150.4%)`, MTP Struct `8.10x (+710.2%)`, RAW C4B `6.02x (+502.0%)`; `CUPTI dropped=0` |

---

## 검증 및 릴리즈 게이트 요약

| 검증 게이트 | 검증 결과 |
| :--- | :--- |
| **업스트림 Linux 6-아키텍처 CUDA 12.9 (`-DVX_WERROR=ON`)** | **247/247 타깃**, 0 오류, 0 경고, **30/30 CTest**, `119,938` 커널 (`>64 KiB` 정적 SMEM `0`건) |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9** | **236/236 타깃**, 0 오류, 0 경고, **30/30 CTest** |
| **3-Lane 실사용 E2E QA (`0 failed`)** | **178/178 통과**: Lane A Mock (`39/39`), Lane B 실장비 V100 (`48/48` + `44/44`), Lane C 실장비 Win11 RTX 3060 WDDM (`47/47`) |
| **Codex PR 리뷰 게이트 v2.1 (`gpt-6.3-astra`)** | 3라운드 상한 리뷰 + 최종 P1 5건 종결 및 자가감사 → **`P0=0 / P1=0`** |
| **라이선스 및 저작권 표기** | **MIT 라이선스** ([LICENSE](LICENSE)) + [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) + 금지 라이선스 스캔 **0건** |

---

<!-- XCEED_HF_MODELS_START -->
## 사전 양자화 Hugging Face 모델 (`karwin7664`)

**BlackwellXceed**는 Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664)의 호환 체크포인트 **160**종(**160**종 라이브 + **0**종 업로드 중, 이 아키텍처 주력 타깃 **25**종, `src/arch/execution_tier.h` 기준)을 지원합니다. 업로드 중인 저장소는 게시 완료 전까지 404 방지를 위해 백틱으로 표기합니다.

| 모델 패밀리 | 체크포인트 | 실행 계층 | 주력 / 권장 및 호환 체크포인트 (`karwin7664`) |
| :--- | :--- | :--- | :--- |
| [**NemoChonk-Flash-422B**](docs/MODELS.ko.md#1-nemochonk-flash-422b) | **6** (`6` 라이브) | ⭐ 네이티브 (`sm_120a/121a`) · ✅ 포터블 (`sm_100a/103a`) | **표준**: ⭐ **[BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ) · [VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g)<br>**Uncensored**: ⭐ **[BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4)** · [AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ) · [VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g) |
| [**Hy4.1-flash (220B)**](docs/MODELS.ko.md#2-hy41-flash-220b) | **8** (`8` 라이브) | ⭐ 네이티브 특화 | **공유 / Engram**: [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-Shared) · [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared)<br>**표준**: [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw)<br>**Uncensored**: [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw) |
| [**DeepSeek-V4.1-Flash-1214**](docs/MODELS.ko.md#3-deepseek-v41-flash-1214) | **8** (`8` 라이브) | ⭐ 네이티브 (`sm_120a/121a`) · ✅ 포터블 (`sm_100a/103a`) | **공유 / Engram**: [Engram-FITQ 4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw) · [VX-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared)<br>**표준**: [FITQ 2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4) · [FITQ 2.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4) · [FITQ 3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4) · [FITQ 3.25bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4) · [FITQ 3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4)<br>**Uncensored**: [VX-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3) |
| [**NemoChonk-Nano-95B**](docs/MODELS.ko.md#4-nemochonk-nano-95b) | **18** (`18` 라이브) | ⭐ 네이티브 (`sm_120a/121a`) · ✅ 포터블 (`sm_100a/103a`) | **표준**: [FITQ 2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw) · [FITQ 3.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw) · [FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw) · [VTQ 2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-2.2bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw) · *(외 5종 (전체 카탈로그))*<br>**Uncensored**: ⭐ **[BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Nano-95B-Uncensored-MXFP4)** · [FITQ 2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-2.0bpw) · [FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw) · [FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-4.0bpw) · [VTQ 2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-2.2bpw) · *(외 3종 (전체 카탈로그))* |
| [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](docs/MODELS.ko.md#5-qwen38-flash-next-1257b--vx-p6) | **29** (`29` 라이브) | ⭐ 네이티브 (`sm_120a/121a`) · ✅ 포터블 (`sm_100a/103a`) | **표준**: ⭐ **[NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256)** · ⭐ **[NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS)** · [FITQ 3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2)<br>**Uncensored**: ⭐ **[T4-IQ4XS-IQ4NL](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL)** · ⭐ **[T5-Q5K-Q51](https://huggingface.co/karwin7664/VX-P6-Uncensored-T5-Q5K-Q51)** · ⭐ **[T6-Q6K-Q80](https://huggingface.co/karwin7664/VX-P6-Uncensored-T6-Q6K-Q80)** · ⭐ **[NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256)** · ⭐ **[NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS)** · *(외 18종 (전체 카탈로그))*<br>**드래프터**: ⭐ **[DFlash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)** · ⭐ **[DMTP-B8](https://huggingface.co/karwin7664/vx-p6-ko-dmtp)** · ⭐ **[DMTP-B16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)** |
| [**Qwen4-35B-A3B**](docs/MODELS.ko.md#6-qwen4-35b-a3b) | **30** (`30` 라이브) | ⭐ 네이티브 (`sm_120a/121a`) · ✅ 포터블 (`sm_100a/103a`) | **표준**: ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-FITQ2-5.0bpw)** · ⭐ **[Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0)** · [FITQ-128 2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) · [FITQ-128 3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw) · *(외 12종 (전체 카탈로그))*<br>**Uncensored**: ⭐ **[FITQ2 2.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw)** · ⭐ **[FITQ2 3.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw)** · [FITQ 3.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw) · *(외 4종 (전체 카탈로그))*<br>**드래프터**: ⭐ **[DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16)** · ⭐ **[DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)** · ⭐ **[DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3)** · ⭐ **[DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4)** |
| [**Gemma-4-26B-A4B (MoE)**](docs/MODELS.ko.md#7-gemma-4-26b-a4b-moe) | **5** (`5` 라이브) | ⭐ 네이티브 (`sm_120a/121a`) · ✅ 포터블 (`sm_100a/103a`) | **표준**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw)<br>**Uncensored**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw) · [Heretic FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw) |
| [**범용 Dense & VLM**](docs/MODELS.ko.md#8-universal-dense--vlm) | **56** (`56` 라이브) | ⭐ 네이티브 특화 | **표준**: [Muse-30B (BX-Win12G NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) · [Gemma-4-31B (BX-NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) · [MeroMero-31B (v2 FITQ 4.5bpw-tp2)](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2) · [Gemma-4-12B (BX-NVFP4)](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [Llama-3.3-70B (BX-NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) · [Qwen3-32B (BX-NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ)<br>**Uncensored**: [Muse-30B (BX-Win12G NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) · [Gemma-4-31B (BX-NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) · [Gemma-4-12B (BX-NVFP4)](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) · [Llama-3.3-70B (BX-NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) · [Qwen3-32B (BX-NVFP4+VTQ)](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) |

- **전체 160종 4개국어 카탈로그 (로컬)**: **[docs/MODELS.ko.md](docs/MODELS.ko.md)** · **[English](docs/MODELS.md)** · **[简体中文](docs/MODELS.zh-CN.md)** · **[日本語](docs/MODELS.ja.md)**
- **업스트림 카탈로그 및 양자화 도구**: [**CUDAXceed `docs/MODELS.ko.md`**](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.ko.md) · [**fitq (FITQ 2.0)**](https://github.com/Morrowmake/fitq) · [**VTQ**](https://github.com/wjsghk7664/VTQ) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · [**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) · `vx pull --list`
<!-- XCEED_HF_MODELS_END -->

---

## 라이선스

**MIT License** — [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요.
