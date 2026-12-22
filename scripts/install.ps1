<#
.SYNOPSIS
  BlackwellXceed (`vx`) Windows x64 Installer
.DESCRIPTION
  Queries GitHub Releases dynamically for a Windows x64 `.zip` release archive or `.exe` binary,
  verifies SHA-256 against `SHA256SUMS.txt` or `<asset>.sha256`, extracts & installs `vx.exe`
  (plus companion binaries when bundled), and adds `$InstallDir` to User PATH.
  If a release has no prebuilt Windows asset attached, prints build-from-source guidance.
.EXAMPLE
  irm https://raw.githubusercontent.com/wjsghk7664/BlackwellXceed/main/scripts/install.ps1 | iex
#>
param(
  [string]$Version = "latest",
  [string]$InstallDir = "$env:LOCALAPPDATA\BlackwellXceed",
  [string]$Repo = "wjsghk7664/BlackwellXceed",
  [string]$Asset = "",
  [switch]$NoPath
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if (-not [Environment]::Is64BitOperatingSystem) {
  throw "BlackwellXceed requires 64-bit Windows (x64)."
}

function Show-BuildFromSourceGuidance([string]$RepoSlug, [string]$RelTag) {
  Write-Host ""
  Write-Host "[vx] No prebuilt Windows x64 release asset was found on $RepoSlug ($RelTag)." -ForegroundColor Yellow
  Write-Host "Build BlackwellXceed from source on Windows x64 (VS 2022 Build Tools + CUDA 12.9+):"
  Write-Host "  git clone https://github.com/$RepoSlug.git"
  Write-Host "  cd BlackwellXceed"
  Write-Host "  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=ON -DVX_CUDA_ARCH=120a-real"
  Write-Host "  cmake --build build --target vx -j"
  Write-Host ""
}

$ApiUrl = if ($Version -eq "latest") {
  "https://api.github.com/repos/$Repo/releases/latest"
} else {
  "https://api.github.com/repos/$Repo/releases/tags/$Version"
}
$BaseUrl = if ($Version -eq "latest") {
  "https://github.com/$Repo/releases/latest/download"
} else {
  "https://github.com/$Repo/releases/download/$Version"
}

$Headers = @{
  "Accept"     = "application/vnd.github+json"
  "User-Agent" = "BlackwellXceed-Installer"
}

$Release = $null
$Assets = @()
try {
  $Release = Invoke-RestMethod -Uri $ApiUrl -Headers $Headers -UseBasicParsing
  if ($Release -and $Release.assets) {
    $Assets = @($Release.assets)
  }
} catch {
  if ([string]::IsNullOrWhiteSpace($Asset)) {
    Show-BuildFromSourceGuidance -RepoSlug $Repo -RelTag $Version
    throw "Failed to query GitHub Release metadata at $ApiUrl : $($_.Exception.Message)"
  }
}

$RelTag = if ($Release -and $Release.tag_name) { [string]$Release.tag_name } else { $Version }

function Find-AssetByName([string]$Name) {
  foreach ($a in $Assets) {
    if ($a.name -eq $Name) { return $a }
  }
  return $null
}

$ChosenName = $Asset
$ChosenUrl = $null

if (-not [string]::IsNullOrWhiteSpace($ChosenName)) {
  $hit = Find-AssetByName $ChosenName
  $ChosenUrl = if ($hit) { [string]$hit.browser_download_url } else { "$BaseUrl/$ChosenName" }
} else {
  # Prefer Windows x64 `.zip` release archives (matching scripts/package_windows_release.ps1),
  # then standalone `.exe` binaries.
  $winZips = @($Assets | Where-Object { $_.name -match '(?i)(windows.*x64|win64).*\.zip$' })
  $preferredZip = $winZips | Where-Object { $_.name -match '(?i)(blackwell|cuda|sm120|ampere)' } | Select-Object -First 1
  if (-not $preferredZip) { $preferredZip = $winZips | Select-Object -First 1 }

  if ($preferredZip) {
    $ChosenName = [string]$preferredZip.name
    $ChosenUrl = [string]$preferredZip.browser_download_url
  } else {
    $winExe = $Assets | Where-Object { $_.name -match '(?i)^vx.*(win64|windows).*\.exe$' } | Select-Object -First 1
    if ($winExe) {
      $ChosenName = [string]$winExe.name
      $ChosenUrl = [string]$winExe.browser_download_url
    }
  }

  if ([string]::IsNullOrWhiteSpace($ChosenName)) {
    Show-BuildFromSourceGuidance -RepoSlug $Repo -RelTag $RelTag
    exit 1
  }
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vx-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
  $DownloadPath = Join-Path $TmpDir $ChosenName
  Write-Host "[vx] Downloading $ChosenName ($RelTag) from $Repo..."
  Invoke-WebRequest -Uri $ChosenUrl -OutFile $DownloadPath -Headers @{ "User-Agent" = "BlackwellXceed-Installer" } -UseBasicParsing

  # Verify SHA-256 against SHA256SUMS.txt or per-asset .sha256 sidecar.
  $Expected = $null
  $ParseShaFile = {
    param([string]$Path, [string]$TargetName)
    foreach ($line in Get-Content -Path $Path) {
      $trim = $line.Trim()
      if ($trim -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
        if ($Matches[2].Trim() -eq $TargetName) {
          return $Matches[1].ToLowerInvariant()
        }
      } elseif ($trim -match '^([0-9a-fA-F]{64})$') {
        return $Matches[1].ToLowerInvariant()
      }
    }
    return $null
  }

  $SumsAsset = Find-AssetByName "SHA256SUMS.txt"
  $SumsUrl = if ($SumsAsset) { [string]$SumsAsset.browser_download_url } else { "$BaseUrl/SHA256SUMS.txt" }
  $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"
  try {
    Invoke-WebRequest -Uri $SumsUrl -OutFile $SumsPath -Headers @{ "User-Agent" = "BlackwellXceed-Installer" } -UseBasicParsing
    $Expected = & $ParseShaFile $SumsPath $ChosenName
  } catch {
    $Expected = $null
  }

  if (-not $Expected) {
    $BaseNoZip = $ChosenName -replace '\.zip$', ''
    foreach ($candName in @("$BaseNoZip.sha256", "$ChosenName.sha256")) {
      $candObj = Find-AssetByName $candName
      $candUrl = if ($candObj) { [string]$candObj.browser_download_url } else { "$BaseUrl/$candName" }
      $candPath = Join-Path $TmpDir $candName
      try {
        Invoke-WebRequest -Uri $candUrl -OutFile $candPath -Headers @{ "User-Agent" = "BlackwellXceed-Installer" } -UseBasicParsing
        $Expected = & $ParseShaFile $candPath $ChosenName
        if ($Expected) { break }
      } catch {
        continue
      }
    }
  }

  if (-not $Expected) {
    throw "Could not find SHA-256 checksum for $ChosenName in SHA256SUMS.txt or .sha256 sidecar."
  }

  $Actual = (Get-FileHash -Path $DownloadPath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($Actual -ne $Expected) {
    throw "SHA-256 mismatch for $ChosenName! Expected=$Expected Actual=$Actual"
  }
  Write-Host "[vx] SHA-256 verified ($($Actual.Substring(0, 16))...)"

  New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
  $DestExe = Join-Path $InstallDir "vx.exe"

  if ($ChosenName -match '(?i)\.zip$') {
    $ExtractDir = Join-Path $TmpDir "extract"
    Expand-Archive -Path $DownloadPath -DestinationPath $ExtractDir -Force
    $FoundVx = Get-ChildItem -Path $ExtractDir -Recurse -Filter "vx.exe" -File | Select-Object -First 1
    if (-not $FoundVx) {
      throw "Extracted archive $ChosenName did not contain vx.exe."
    }
    $BinSrcDir = $FoundVx.DirectoryName
    Copy-Item -Path $FoundVx.FullName -Destination $DestExe -Force
    foreach ($extra in @("vx-serve.exe", "vx-spec.exe", "vx-prefill.exe", "bx.exe")) {
      $extraSrc = Join-Path $BinSrcDir $extra
      if (Test-Path $extraSrc) {
        Copy-Item -Path $extraSrc -Destination (Join-Path $InstallDir $extra) -Force
      }
    }
  } else {
    Copy-Item -Path $DownloadPath -Destination $DestExe -Force
  }
  Write-Host "[vx] Installed to $DestExe"

  if (-not $NoPath) {
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Entries = @()
    if ($UserPath) { $Entries = $UserPath -split ";" | Where-Object { $_ -ne "" } }
    if ($Entries -notcontains $InstallDir) {
      $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
      [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
      $env:Path = "$env:Path;$InstallDir"
      Write-Host "[vx] Added $InstallDir to User PATH (restart terminal if needed)."
    }
  }

  & $DestExe --version
  Write-Host ""
  Write-Host "Quick Start:"
  Write-Host "  vx probe"
  Write-Host "  vx pull --list"
  Write-Host "  vx list"
  Write-Host "  vx serve <model.gguf|model.fitq|dir>"
} finally {
  Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
