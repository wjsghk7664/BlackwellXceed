#!/usr/bin/env bash
# BlackwellXceed (`vx`) Linux Installer (x86_64 & ARM64 / DGX Spark)
# Matches `.github/workflows/release.yml` release tarballs (`.tar.gz` + `SHA256SUMS.txt` / `.sha256`).
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/BlackwellXceed/main/scripts/install.sh | bash
# Optional env vars:
#   VX_VERSION=v0.7.0                   Install a specific release tag (default: latest)
#   VX_INSTALL_DIR=/usr/local/bin       Destination directory (default: $HOME/.local/bin)
#   VX_REPO=wjsghk7664/BlackwellXceed   Override GitHub repository
#   VX_ASSET=<asset-name>               Override exact release asset filename (.tar.gz or raw binary)
#   VX_VARIANT=cuda|host                Prefer CUDA or host-only tarball when resolving release assets (default: cuda)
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
    ;;
  aarch64|arm64)
    ARCH_KEY="aarch64"
    ARCH_RE='(aarch64|arm64)'
    ;;
  *)
    echo "Error: unsupported CPU architecture '$ARCH' (expected x86_64 or aarch64)." >&2
    exit 1
    ;;
esac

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

ASSET=""
ASSET_URL=""
if [[ -n "${VX_ASSET:-}" ]]; then
  ASSET="$VX_ASSET"
  ASSET_URL="$(resolve_asset_url "$ASSET" || true)"
  if [[ -z "$ASSET_URL" ]]; then
    ASSET_URL="${BASE_URL}/${ASSET}"
  fi
elif [[ "$HAS_RELEASE_META" -eq 1 && -s "$ASSET_LIST" ]]; then
  # Prefer matching `.tar.gz` release archive produced by `.github/workflows/release.yml`,
  # falling back to host tarball or standalone binary if present.
  if [[ "$VARIANT" == "host" ]]; then
    ASSET="$(awk -F'\t' -v ar="$ARCH_RE" 'tolower($1) ~ ("linux.*" ar ".*host.*\\.tar\\.gz$") { print $1; exit }' "$ASSET_LIST")"
  else
    ASSET="$(awk -F'\t' -v ar="$ARCH_RE" 'tolower($1) ~ ("linux.*" ar ".*(cuda|blackwell|sm120|ampere).*\\.tar\\.gz$") { print $1; exit }' "$ASSET_LIST")"
  fi
  if [[ -z "$ASSET" ]]; then
    ASSET="$(awk -F'\t' -v ar="$ARCH_RE" 'tolower($1) ~ ("linux.*" ar ".*\\.tar\\.gz$") { print $1; exit }' "$ASSET_LIST")"
  fi
  if [[ -z "$ASSET" ]]; then
    ASSET="$(awk -F'\t' -v ar="$ARCH_RE" 'tolower($1) ~ ("^vx-linux-" ar) && tolower($1) !~ /\\.sha256$/ { print $1; exit }' "$ASSET_LIST")"
  fi
  if [[ -n "$ASSET" ]]; then
    ASSET_URL="$(resolve_asset_url "$ASSET")"
  else
    echo "Error: no prebuilt Linux ${ARCH_KEY} release asset found for ${REPO} (${VERSION})." >&2
    echo "Available release assets:" >&2
    awk -F'\t' '{ print "  - " $1 }' "$ASSET_LIST" >&2
    echo "" >&2
    echo "Build from source instead:" >&2
    echo "  git clone https://github.com/${REPO}.git" >&2
    echo "  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=ON -DVX_CUDA_ARCH=120a-real" >&2
    echo "  cmake --build build --target vx -j" >&2
    exit 1
  fi
else
  echo "Error: failed to query GitHub Release metadata at ${API_URL}." >&2
  echo "Set VX_ASSET=<filename> explicitly or build from source:" >&2
  echo "  git clone https://github.com/${REPO}.git" >&2
  echo "  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=ON -DVX_CUDA_ARCH=120a-real" >&2
  echo "  cmake --build build --target vx -j" >&2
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
  install -m 0755 "$VX_BIN" "${INSTALL_DIR}/vx"
  for extra in vx-serve vx-spec vx-prefill bx; do
    if [[ -f "${BIN_DIR}/${extra}" ]]; then
      install -m 0755 "${BIN_DIR}/${extra}" "${INSTALL_DIR}/${extra}"
    fi
  done
else
  install -m 0755 "${TMP_DIR}/${ASSET}" "${INSTALL_DIR}/vx"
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
echo "  vx pull --list"
echo "  vx list"
echo "  vx serve <model.gguf|model.fitq|dir>"
