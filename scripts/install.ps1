<#
.SYNOPSIS
  BlackwellXceed (`vx`) Windows x64 Installer (RTX 50-series sm_120a)
.DESCRIPTION
  Queries GitHub Releases dynamically for a compatible Windows x64 Blackwell CUDA `.zip`
  release archive (or explicit `-Variant host`), verifies SHA-256 against `SHA256SUMS.txt`
  or `<asset>.sha256`, extracts & installs `vx.exe` (plus companion binaries and bundled
  `share/blackwellxceed/{scripts,assets}` + `share/licenses/blackwellxceed` layout so
  `vx pull --list` works immediately out-of-tree), and adds the binary directory to User PATH.
  If a release has no compatible Blackwell Windows asset attached, prints exact source-build
  commands matching `fork/profile.cmake`.
.EXAMPLE
  irm https://raw.githubusercontent.com/wjsghk7664/BlackwellXceed/main/scripts/install.ps1 | iex
#>
param(
  [string]$Version = "latest",
  [string]$InstallDir = "$env:LOCALAPPDATA\BlackwellXceed\bin",
  [string]$Repo = "wjsghk7664/BlackwellXceed",
  [string]$Asset = "",
  [ValidateSet("cuda", "host")]
  [string]$Variant = "cuda",
  [switch]$NoPath
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if (-not [Environment]::Is64BitOperatingSystem) {
  throw "BlackwellXceed requires 64-bit Windows (x64)."
}

$NormInstallDir = $InstallDir.TrimEnd('\', '/')
$IsBinLayout = ((Split-Path -Leaf $NormInstallDir) -ieq "bin")
$PrefixDir = if ($IsBinLayout) { Split-Path -Parent $NormInstallDir } else { $NormInstallDir }

function Show-BuildFromSourceGuidance([string]$RepoSlug, [string]$RelTag, [string]$Prefix) {
  Write-Host ""
  if ($Variant -eq "host") {
    Write-Host "[vx] No compatible prebuilt Windows x64 (host-only) release archive (.zip) was found on $RepoSlug ($RelTag)." -ForegroundColor Yellow
    Write-Host "Build BlackwellXceed from source on Windows x64 (VS 2022 Build Tools, no CUDA required):"
    Write-Host "  git clone https://github.com/$RepoSlug.git"
    Write-Host "  cd BlackwellXceed"
    Write-Host "  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF"
  } else {
    Write-Host "[vx] No compatible prebuilt Windows x64 ($Variant, Blackwell sm_120a) release archive (.zip) was found on $RepoSlug ($RelTag)." -ForegroundColor Yellow
    Write-Host "Note: non-Blackwell CUDA archives (e.g. Ampere sm80/sm86), ARM64/SM121 archives, and bare standalone binaries without bundled scripts are intentionally excluded."
    Write-Host "Build BlackwellXceed from source on Windows x64 (VS 2022 Build Tools + CUDA 12.9+):"
    Write-Host "  git clone https://github.com/$RepoSlug.git"
    Write-Host "  cd BlackwellXceed"
    Write-Host "  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=ON -DVX_CUDA_ARCH=120a-real"
  }
  Write-Host "  cmake --build build -j"
  Write-Host "  cmake --install build --prefix `"$Prefix`""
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
    Show-BuildFromSourceGuidance -RepoSlug $Repo -RelTag $Version -Prefix $PrefixDir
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

$IncompatArchRe = '(?i)(ampere|sm_?80|sm_?86|volta|sm_?70|turing|sm_?75|ada|sm_?89|hopper|sm_?90|sm_?121|121a)'

$ChosenName = $Asset
$ChosenUrl = $null

if (-not [string]::IsNullOrWhiteSpace($ChosenName)) {
  $hit = Find-AssetByName $ChosenName
  $ChosenUrl = if ($hit) { [string]$hit.browser_download_url } else { "$BaseUrl/$ChosenName" }
} else {
  # Auto-install ONLY complete `.zip` release archives that bundle `share/blackwellxceed/{scripts,assets}`
  # so `vx pull --list` works immediately out-of-tree (never auto-select bare standalone `.exe` files).
  $winZips = @($Assets | Where-Object { $_.name -match '(?i)(windows.*x64|win64).*\.zip$' })
  $preferredZip = $null
  if ($Variant -eq "host") {
    $preferredZip = $winZips | Where-Object { $_.name -match '(?i)host' } | Select-Object -First 1
  } else {
    # Pass 1: explicitly prefer SM120-tagged Windows x64 archives (avoiding product name matching SM121/other arches).
    $preferredZip = $winZips | Where-Object {
      ($_.name -match '(?i)(sm120|sm_120|120a)') -and ($_.name -notmatch $IncompatArchRe) -and ($_.name -notmatch '(?i)host')
    } | Select-Object -First 1
    # Pass 2: fallback to Blackwell-labelled Windows x64 CUDA archive (still excluding SM121 & non-Blackwell arches).
    if (-not $preferredZip) {
      $preferredZip = $winZips | Where-Object {
        ($_.name -match '(?i)blackwell') -and ($_.name -notmatch $IncompatArchRe) -and ($_.name -notmatch '(?i)host')
      } | Select-Object -First 1
    }
  }

  if ($preferredZip) {
    $ChosenName = [string]$preferredZip.name
    $ChosenUrl = [string]$preferredZip.browser_download_url
  }

  if ([string]::IsNullOrWhiteSpace($ChosenName)) {
    Show-BuildFromSourceGuidance -RepoSlug $Repo -RelTag $RelTag -Prefix $PrefixDir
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

  New-Item -ItemType Directory -Path $NormInstallDir -Force | Out-Null
  $DestExe = Join-Path $NormInstallDir "vx.exe"
  $HasPullScript = $false

  if ($ChosenName -match '(?i)\.zip$') {
    $ExtractDir = Join-Path $TmpDir "extract"
    Expand-Archive -Path $DownloadPath -DestinationPath $ExtractDir -Force
    $FoundVx = Get-ChildItem -Path $ExtractDir -Recurse -Filter "vx.exe" -File | Select-Object -First 1
    if (-not $FoundVx) {
      throw "Extracted archive $ChosenName did not contain vx.exe."
    }
    $BinSrcDir = $FoundVx.DirectoryName
    $PkgRoot = if ((Split-Path -Leaf $BinSrcDir) -ieq "bin") { Split-Path -Parent $BinSrcDir } else { $BinSrcDir }

    $ScriptsSrc = @(
      (Join-Path $PkgRoot "share\blackwellxceed\scripts"),
      (Join-Path $PkgRoot "scripts"),
      (Join-Path $PkgRoot "share\cudaxceed\scripts")
    ) | Where-Object { Test-Path (Join-Path $_ "vx_pull.py") } | Select-Object -First 1
    if (-not $ScriptsSrc -and [string]::IsNullOrWhiteSpace($Asset)) {
      Show-BuildFromSourceGuidance -RepoSlug $Repo -RelTag $RelTag -Prefix $PrefixDir
      throw "Release archive $ChosenName is missing bundled scripts/vx_pull.py (incomplete package)."
    }

    Copy-Item -Path $FoundVx.FullName -Destination $DestExe -Force
    foreach ($extra in @("vx-serve.exe", "vx-spec.exe", "vx-prefill.exe", "bx.exe")) {
      $extraSrc = Join-Path $BinSrcDir $extra
      if (Test-Path $extraSrc) {
        Copy-Item -Path $extraSrc -Destination (Join-Path $NormInstallDir $extra) -Force
      }
    }
    Get-ChildItem -Path $BinSrcDir -Filter "*.dll" -File -ErrorAction SilentlyContinue | ForEach-Object {
      Copy-Item -Path $_.FullName -Destination (Join-Path $NormInstallDir $_.Name) -Force
    }

    # Preserve full CMake install layout (`share/blackwellxceed/{scripts,assets}`, `share/licenses/blackwellxceed`)
    # so `vx pull --list` and `vx fetch-mtp` work immediately out-of-tree.
    $ShareDst = Join-Path $PrefixDir "share"
    $ShareSrc = Join-Path $PkgRoot "share"
    if (Test-Path $ShareSrc) {
      New-Item -ItemType Directory -Path $ShareDst -Force | Out-Null
      Copy-Item -Path (Join-Path $ShareSrc "*") -Destination $ShareDst -Recurse -Force
    }

    if ($ScriptsSrc) {
      $ScriptsDst = if ($IsBinLayout) { Join-Path $ShareDst "blackwellxceed\scripts" } else { Join-Path $NormInstallDir "scripts" }
      New-Item -ItemType Directory -Path $ScriptsDst -Force | Out-Null
      Copy-Item -Path (Join-Path $ScriptsSrc "*") -Destination $ScriptsDst -Recurse -Force
      $HasPullScript = $true
    }

    $AssetsSrc = @(
      (Join-Path $PkgRoot "share\blackwellxceed\assets"),
      (Join-Path $PkgRoot "assets"),
      (Join-Path $PkgRoot "share\cudaxceed\assets")
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($AssetsSrc) {
      $AssetsDst = if ($IsBinLayout) { Join-Path $ShareDst "blackwellxceed\assets" } else { Join-Path $NormInstallDir "assets" }
      New-Item -ItemType Directory -Path $AssetsDst -Force | Out-Null
      Copy-Item -Path (Join-Path $AssetsSrc "*") -Destination $AssetsDst -Recurse -Force
    }
  } else {
    Copy-Item -Path $DownloadPath -Destination $DestExe -Force
    Write-Warning "Installed standalone binary '$ChosenName' without bundled share\blackwellxceed\scripts (vx pull requires a full .zip release archive or source install)."
  }
  Write-Host "[vx] Installed to $DestExe"

  if (-not $NoPath) {
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Entries = @()
    if ($UserPath) { $Entries = $UserPath -split ";" | Where-Object { $_ -ne "" } }
    if ($Entries -notcontains $NormInstallDir) {
      $NewPath = if ($UserPath) { "$UserPath;$NormInstallDir" } else { $NormInstallDir }
      [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
      $env:Path = "$env:Path;$NormInstallDir"
      Write-Host "[vx] Added $NormInstallDir to User PATH (restart terminal if needed)."
    }
  }

  & $DestExe --version
  Write-Host ""
  Write-Host "Quick Start:"
  Write-Host "  vx probe"
  if ($HasPullScript) {
    Write-Host "  vx pull --list"
  }
  Write-Host "  vx list"
  Write-Host "  vx serve <model.gguf|model.fitq|dir>"
} finally {
  Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
