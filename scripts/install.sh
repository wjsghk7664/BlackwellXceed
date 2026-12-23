#!/usr/bin/env bash
# BlackwellXceed (`vx`) Linux Installer (x86_64 RTX 50-series sm_120a & ARM64 DGX Spark sm_121a)
# Strictly selects Blackwell CUDA release tarballs (or explicit host-only tarballs),
# verifies SHA-256 against `SHA256SUMS.txt` / `.sha256`, and preserves the full CMake install
# layout (`bin/` + `share/blackwellxceed/{scripts,assets}` + `share/licenses/blackwellxceed`)
# so `vx pull --list` works immediately out-of-tree.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/BlackwellXceed/main/scripts/install.sh | bash
# Optional env vars:
#   VX_VERSION=v0.7.0                   Install a specific release tag (default: latest)
#   VX_INSTALL_DIR=/usr/local/bin       Binary destination directory (default: $HOME/.local/bin)
#   VX_REPO=wjsghk7664/BlackwellXceed   Override GitHub repository
#   VX_ASSET=<asset-name>               Override exact release asset filename (.tar.gz or raw binary)
#   VX_VARIANT=cuda|host                Select Blackwell CUDA or host-only archive (default: cuda)
set -euo pipefail

REPO="${VX_REPO:-wjsghk7664/BlackwellXceed}"
VERSION="${VX_VERSION:-latest}"
INSTALL_DIR="${VX_INSTALL_DIR:-$HOME/.local/bin}"
VARIANT="${VX_VARIANT:-cuda}"

OS="$(uname -s)"
if [[ "$OS" != "Linux" ]]; then
  echo "Error: install.sh supports Linux only (detected: $OS). On Windows, use scripts/install.ps1." >&2
  exit 1
fi

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64)
    ARCH_KEY="x86_64"
    ARCH_RE='(x86_64|amd64)'
    SM_ARCH_RE='(sm120|sm_120|120a)'
    OTHER_SM_RE='(sm121|sm_121|121a)'
    DEFAULT_CUDA_ARCH="120a-real"
    ;;
  aarch64|arm64)
    ARCH_KEY="aarch64"
    ARCH_RE='(aarch64|arm64)'
    SM_ARCH_RE='(sm121|sm_121|121a)'
    OTHER_SM_RE='(sm120|sm_120|120a)'
    DEFAULT_CUDA_ARCH="121a-real"
    ;;
  *)
    echo "Error: unsupported CPU architecture '$ARCH' (expected x86_64 or aarch64)." >&2
    exit 1
    ;;
esac

if [[ "$VARIANT" != "cuda" && "$VARIANT" != "host" ]]; then
  echo "Error: invalid VX_VARIANT='${VARIANT}' (expected 'cuda' or 'host')." >&2
  exit 1
fi

if [[ "$(basename "$INSTALL_DIR")" == "bin" ]]; then
  PREFIX_DIR="$(dirname "$INSTALL_DIR")"
else
  PREFIX_DIR="$INSTALL_DIR"
fi

print_source_build_guidance() {
  echo "" >&2
  if [[ "$VARIANT" == "host" ]]; then
    echo "Build BlackwellXceed from source for Linux ${ARCH_KEY} (CPU/host-only, no CUDA required):" >&2
    echo "  git clone https://github.com/${REPO}.git" >&2
    echo "  cd BlackwellXceed" >&2
    echo "  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF" >&2
  else
    echo "Build BlackwellXceed from source for Linux ${ARCH_KEY} (CUDA arch ${DEFAULT_CUDA_ARCH}, matching fork/profile.cmake):" >&2
    echo "  git clone https://github.com/${REPO}.git" >&2
    echo "  cd BlackwellXceed" >&2
    echo "  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=ON -DVX_CUDA_ARCH=${DEFAULT_CUDA_ARCH}" >&2
  fi
  echo "  cmake --build build -j" >&2
  echo "  cmake --install build --prefix \"${PREFIX_DIR}\"" >&2
}

if [[ "$VERSION" == "latest" ]]; then
  API_URL="https://api.github.com/repos/${REPO}/releases/latest"
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  API_URL="https://api.github.com/repos/${REPO}/releases/tags/${VERSION}"
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

RELEASE_JSON="${TMP_DIR}/release.json"
ASSET_LIST="${TMP_DIR}/assets.txt"
HAS_RELEASE_META=0
if curl -fsSL -H "Accept: application/vnd.github+json" -H "User-Agent: BlackwellXceed-Installer" "$API_URL" -o "$RELEASE_JSON" 2>/dev/null; then
  HAS_RELEASE_META=1
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$RELEASE_JSON" > "$ASSET_LIST" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
for a in data.get("assets", []):
    name = a.get("name", "")
    url = a.get("browser_download_url", "")
    if name and url:
        print(f"{name}\t{url}")
PY
  else
    # Pure POSIX fallback: extract asset download URLs and derive filenames.
    grep -oE '"browser_download_url"[[:space:]]*:[[:space:]]*"[^"]+"' "$RELEASE_JSON" \
      | sed -E 's/^"browser_download_url"[[:space:]]*:[[:space:]]*"([^"]+)"$/\1/' \
      | awk -F/ '{ print $NF "\t" $0 }' > "$ASSET_LIST" || true
  fi
fi

resolve_asset_url() {
  local want="$1"
  if [[ "$HAS_RELEASE_META" -eq 1 && -s "$ASSET_LIST" ]]; then
    awk -F'\t' -v w="$want" '$1 == w { print $2; exit }' "$ASSET_LIST"
  fi
}

INCOMPAT_ARCH_RE='(ampere|sm_?80|sm_?86|volta|sm_?70|turing|sm_?75|ada|sm_?89|hopper|sm_?90)'

ASSET=""
ASSET_URL=""
if [[ -n "${VX_ASSET:-}" ]]; then
  ASSET="$VX_ASSET"
  ASSET_URL="$(resolve_asset_url "$ASSET" || true)"
  if [[ -z "$ASSET_URL" ]]; then
    ASSET_URL="${BASE_URL}/${ASSET}"
  fi
elif [[ "$HAS_RELEASE_META" -eq 1 && -s "$ASSET_LIST" ]]; then
  # Auto-install ONLY complete release archives (.tar.gz/.tgz) that include `share/blackwellxceed/{scripts,assets}`
  # so `vx pull --list` works immediately out-of-tree (never auto-select bare standalone binaries).
  if [[ "$VARIANT" == "host" ]]; then
    ASSET="$(awk -F'\t' -v ar="$ARCH_RE" 'tolower($1) ~ ("linux.*" ar ".*host.*\\.(tar\\.gz|tgz)$") { print $1; exit }' "$ASSET_LIST")"
  else
    # Pass 1: prefer explicit SM architecture tag (`sm120` on x86_64, `sm121` on aarch64), excluding other SM/non-Blackwell/host.
    ASSET="$(awk -F'\t' -v ar="$ARCH_RE" -v sm="$SM_ARCH_RE" -v osm="$OTHER_SM_RE" -v bad="$INCOMPAT_ARCH_RE" \
      'tolower($1) ~ ("linux.*" ar ".*" sm ".*\\.(tar\\.gz|tgz)$") && tolower($1) !~ bad && tolower($1) !~ osm && tolower($1) !~ /host/ { print $1; exit }' "$ASSET_LIST")"
    # Pass 2: fallback to Blackwell-labelled archive for this CPU arch (still excluding other SM & non-Blackwell arches).
    if [[ -z "$ASSET" ]]; then
      ASSET="$(awk -F'\t' -v ar="$ARCH_RE" -v osm="$OTHER_SM_RE" -v bad="$INCOMPAT_ARCH_RE" \
        'tolower($1) ~ ("linux.*" ar ".*\\.(tar\\.gz|tgz)$") && tolower($1) ~ /blackwell/ && tolower($1) !~ bad && tolower($1) !~ osm && tolower($1) !~ /host/ { print $1; exit }' "$ASSET_LIST")"
    fi
  fi

  if [[ -n "$ASSET" ]]; then
    ASSET_URL="$(resolve_asset_url "$ASSET")"
  else
    if [[ "$VARIANT" == "host" ]]; then
      echo "Error: no compatible Linux ${ARCH_KEY} (host-only) release archive (.tar.gz) found for ${REPO} (${VERSION})." >&2
    else
      echo "Error: no compatible Linux ${ARCH_KEY} (${VARIANT}, target ${DEFAULT_CUDA_ARCH}) release archive (.tar.gz) found for ${REPO} (${VERSION})." >&2
      echo "Note: non-Blackwell CUDA archives (e.g. Ampere sm80/sm86) and bare standalone binaries without bundled scripts are intentionally excluded." >&2
    fi
    echo "Available release assets:" >&2
    awk -F'\t' '{ print "  - " $1 }' "$ASSET_LIST" >&2
    if [[ "$VARIANT" == "cuda" ]]; then
      echo "" >&2
      echo "For a CPU/host-only install (no CUDA), re-run with VX_VARIANT=host." >&2
    fi
    print_source_build_guidance
    exit 1
  fi
else
  echo "Error: failed to query GitHub Release metadata at ${API_URL}." >&2
  echo "Set VX_ASSET=<filename> explicitly or build from source:" >&2
  print_source_build_guidance
  exit 1
fi

echo "[vx] Downloading ${ASSET} (${VERSION}) from ${REPO}..."
curl -fL --retry 3 --retry-delay 2 "$ASSET_URL" -o "${TMP_DIR}/${ASSET}"

# Verify SHA-256 checksum against SHA256SUMS.txt or per-archive .sha256 sidecar.
EXPECTED_SHA=""
SUMS_URL="$(resolve_asset_url "SHA256SUMS.txt" || true)"
if [[ -z "$SUMS_URL" ]]; then
  SUMS_URL="${BASE_URL}/SHA256SUMS.txt"
fi
if curl -fsSL --retry 3 --retry-delay 2 "$SUMS_URL" -o "${TMP_DIR}/SHA256SUMS.txt" 2>/dev/null; then
  EXPECTED_SHA="$(awk -v f="$ASSET" '$2 == f || $2 == ("*" f) { print tolower($1); exit }' "${TMP_DIR}/SHA256SUMS.txt")"
fi

if [[ -z "$EXPECTED_SHA" ]]; then
  BASE_NO_TGZ="${ASSET%.tar.gz}"
  for cand_sha in "${BASE_NO_TGZ}.sha256" "${ASSET}.sha256"; do
    CAND_URL="$(resolve_asset_url "$cand_sha" || true)"
    if [[ -z "$CAND_URL" ]]; then
      CAND_URL="${BASE_URL}/${cand_sha}"
    fi
    if curl -fsSL --retry 2 --retry-delay 1 "$CAND_URL" -o "${TMP_DIR}/${cand_sha}" 2>/dev/null; then
      EXPECTED_SHA="$(awk -v f="$ASSET" '$2 == f || $2 == ("*" f) || NF == 1 { print tolower($1); exit }' "${TMP_DIR}/${cand_sha}")"
      [[ -n "$EXPECTED_SHA" ]] && break
    fi
  done
fi

if [[ -z "$EXPECTED_SHA" ]]; then
  echo "Error: could not find SHA-256 checksum for ${ASSET} in SHA256SUMS.txt or .sha256 sidecar." >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA="$(sha256sum "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA="$(shasum -a 256 "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
else
  echo "Error: neither sha256sum nor shasum is installed; cannot verify checksum." >&2
  exit 1
fi

if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "Error: SHA-256 mismatch for ${ASSET}!" >&2
  echo "  expected: ${EXPECTED_SHA}" >&2
  echo "  actual  : ${ACTUAL_SHA}" >&2
  exit 1
fi
echo "[vx] SHA-256 verified (${ACTUAL_SHA:0:16}...)"

HAS_PULL_SCRIPT=0
mkdir -p "$INSTALL_DIR"
if [[ "$ASSET" == *.tar.gz || "$ASSET" == *.tgz ]]; then
  EXTRACT_DIR="${TMP_DIR}/extract"
  mkdir -p "$EXTRACT_DIR"
  tar -xzf "${TMP_DIR}/${ASSET}" -C "$EXTRACT_DIR"
  VX_BIN="$(find "$EXTRACT_DIR" -type f -name 'vx' | head -n 1)"
  if [[ -z "$VX_BIN" ]]; then
    echo "Error: extracted archive ${ASSET} did not contain a 'vx' binary." >&2
    exit 1
  fi
  BIN_DIR="$(dirname "$VX_BIN")"
  if [[ "$(basename "$BIN_DIR")" == "bin" ]]; then
    PKG_ROOT="$(dirname "$BIN_DIR")"
  else
    PKG_ROOT="$BIN_DIR"
  fi

  # Verify bundled Python helper scripts exist before installing an auto-selected archive.
  SCRIPTS_SRC=""
  for cand in \
    "${PKG_ROOT}/share/blackwellxceed/scripts" \
    "${PKG_ROOT}/scripts" \
    "${PKG_ROOT}/share/cudaxceed/scripts"; do
    if [[ -f "${cand}/vx_pull.py" ]]; then
      SCRIPTS_SRC="$cand"
      break
    fi
  done
  if [[ -z "$SCRIPTS_SRC" && -z "${VX_ASSET:-}" ]]; then
    echo "Error: release archive ${ASSET} is missing bundled scripts/vx_pull.py (incomplete package)." >&2
    print_source_build_guidance
    exit 1
  fi

  install -m 0755 "$VX_BIN" "${INSTALL_DIR}/vx"
  for extra in vx-serve vx-spec vx-prefill bx; do
    if [[ -f "${BIN_DIR}/${extra}" ]]; then
      install -m 0755 "${BIN_DIR}/${extra}" "${INSTALL_DIR}/${extra}"
    fi
  done

  # Preserve full CMake install layout (`share/blackwellxceed/{scripts,assets}`, `share/licenses/blackwellxceed`)
  # so bundled Python tools (`vx pull --list`, `vx fetch-mtp`) work immediately out-of-tree.
  if [[ "$(basename "$INSTALL_DIR")" == "bin" ]]; then
    SHARE_DST="$(dirname "$INSTALL_DIR")/share"
  else
    SHARE_DST="${INSTALL_DIR}/share"
  fi
  if [[ -d "${PKG_ROOT}/share" ]]; then
    mkdir -p "$SHARE_DST"
    cp -R "${PKG_ROOT}/share/." "$SHARE_DST/"
  fi

  if [[ -n "$SCRIPTS_SRC" ]]; then
    if [[ "$(basename "$INSTALL_DIR")" == "bin" ]]; then
      mkdir -p "${SHARE_DST}/blackwellxceed/scripts"
      cp -R "${SCRIPTS_SRC}/." "${SHARE_DST}/blackwellxceed/scripts/"
    else
      mkdir -p "${INSTALL_DIR}/scripts"
      cp -R "${SCRIPTS_SRC}/." "${INSTALL_DIR}/scripts/"
    fi
    HAS_PULL_SCRIPT=1
  fi

  ASSETS_SRC=""
  for cand in \
    "${PKG_ROOT}/share/blackwellxceed/assets" \
    "${PKG_ROOT}/assets" \
    "${PKG_ROOT}/share/cudaxceed/assets"; do
    if [[ -d "$cand" ]]; then
      ASSETS_SRC="$cand"
      break
    fi
  done
  if [[ -n "$ASSETS_SRC" ]]; then
    if [[ "$(basename "$INSTALL_DIR")" == "bin" ]]; then
      mkdir -p "${SHARE_DST}/blackwellxceed/assets"
      cp -R "${ASSETS_SRC}/." "${SHARE_DST}/blackwellxceed/assets/"
    else
      mkdir -p "${INSTALL_DIR}/assets"
      cp -R "${ASSETS_SRC}/." "${INSTALL_DIR}/assets/"
    fi
  fi
else
  install -m 0755 "${TMP_DIR}/${ASSET}" "${INSTALL_DIR}/vx"
  echo "[vx] Warning: installed standalone binary '${ASSET}' without bundled share/blackwellxceed/scripts (vx pull requires a full .tar.gz release archive or source install)." >&2
fi

echo "[vx] Installed to ${INSTALL_DIR}/vx"
"${INSTALL_DIR}/vx" --version || true

case ":$PATH:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

echo ""
echo "Quick Start:"
echo "  vx probe"
if [[ "$HAS_PULL_SCRIPT" -eq 1 ]]; then
  echo "  vx pull --list"
fi
echo "  vx list"
echo "  vx serve <model.gguf|model.fitq|dir>"
