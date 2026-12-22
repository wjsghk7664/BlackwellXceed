# BlackwellXceed fork profile (NVIDIA Blackwell sm_120a / sm_121a · Dedicated MoE Engine)
# Targets:
#   - sm_120a: RTX 5060 / 5070 / 5060 Ti / 5070 Ti / 5080 / 5090 / RTX PRO 6000 Blackwell
#   - sm_121a: NVIDIA DGX Spark (GB10 ARM64 128 GB Unified Memory)
# Priority MoE models: Qwen4-35B-A3B -> Qwen3.8-Flash-Next 125.7B -> Mistral 5 Nano/Flash -> DeepSeek-V4.1-Flash-1214.
# Dense/VLM models are served by sibling repository BlackwellXceed-Dense (bxd).
set(CX_BRAND_NAME "BlackwellXceed")
set(CX_BRAND_SLUG "blackwellxceed")
set(CX_ARCH_PACKS "blackwell;ampere;portable" CACHE STRING "Active architecture packs")
set(CX_MODEL_SCOPE "moe" CACHE STRING "Model scope (dedicated MoE engine; Dense lives in BlackwellXceed-Dense)")
set(CX_COMPAT_BIN_ALIAS "bx" CACHE STRING "Compatibility binary alias for BlackwellXceed")
if(NOT DEFINED CX_CUDA_ARCH AND NOT DEFINED VX_CUDA_ARCH AND NOT DEFINED VX_CUDA_ARCHS AND NOT CX_NATIVE_ARCH AND NOT VX_NATIVE_ARCH)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(CX_CUDA_ARCH "121a-real")
  else()
    set(CX_CUDA_ARCH "120a-real")
  endif()
endif()
