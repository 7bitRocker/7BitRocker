<#
.SYNOPSIS
    Repeatable Windows build, GitHub Release ZIP, and Inno Setup installer packager for 7-Bit Rocker Desktop App.
.EXAMPLE
    .\build_release.ps1
    .\build_release.ps1 -InstallerOnly
#>
param(
    [switch]$SkipTests,
    [ValidateSet("onedir", "onefile")]
    [string]$Mode = "onedir",
    [string]$PythonExe = "",
    [switch]$SkipInstaller,
    [switch]$InstallerOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $Root

function Find-InnoSetupCompiler {
    $cmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -and (Test-Path $cmd.Source)) {
        return $cmd.Source
    }
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    )
    foreach ($cand in $candidates) {
        if ($cand -and (Test-Path $cand)) {
            return $cand
        }
    }
    return $null
}

function Build-WindowsInstaller {
    param(
        [string]$SourceFolder,
        [string]$Version,
        [string]$LicenseSrc,
        [string]$ReleaseDir,
        [string]$Root,
        [switch]$Required
    )

    $Iscc = Find-InnoSetupCompiler
    if (-not $Iscc) {
        $msg = "Inno Setup 6 compiler (ISCC.exe) not found. Install it with: winget install --id JRSoftware.InnoSetup -e --scope user"
        if ($Required) {
            throw $msg
        }
        Write-Warning "[7BR] $msg — skipping Windows installer build."
        return $null
    }

    $AppId = "{{B7D2F4A1-8E3C-4F92-A7C1-7B1700000001}"
    $IconFile = Join-Path $Root "assets\icons\7br_icon.ico"
    $IssPath = Join-Path $Root "installer.iss"
    $InstallerName = "7-Bit-Rocker-Setup-v$Version-win64.exe"
    $InstallerPath = Join-Path $ReleaseDir $InstallerName
    if (Test-Path $InstallerPath) { Remove-Item $InstallerPath -Force }

    Write-Host "[7BR] Building Windows one-click installer ($InstallerName)..." -ForegroundColor Cyan
    & $Iscc `
        "/DMyAppVersion=$Version" `
        "/DMyAppId=$AppId" `
        "/DMySourceDir=$SourceFolder" `
        "/DMyOutputDir=$ReleaseDir" `
        "/DMyLicenseFile=$LicenseSrc" `
        "/DMyIconFile=$IconFile" `
        $IssPath
    if ($LASTEXITCODE -ne 0) {
        throw "Inno Setup compilation failed with exit code $LASTEXITCODE."
    }
    if (-not (Test-Path $InstallerPath)) {
        throw "Expected installer was not produced: $InstallerPath"
    }
    $SetupSizeMb = [math]::Round((Get-Item $InstallerPath).Length / 1MB, 2)
    Write-Host "[7BR] Installer ready: $InstallerPath ($SetupSizeMb MB)" -ForegroundColor Green
    return $InstallerPath
}

$VersionJson = Get-Content (Join-Path $RepoRoot "version.json") -Raw | ConvertFrom-Json
$Version = $VersionJson.version
$ReleaseDir = Join-Path $Root "release"
New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null
$ZipName = "7-Bit-Rocker-v$Version-win64.zip"
$ZipPath = Join-Path $ReleaseDir $ZipName
$LicenseSrc = Join-Path $RepoRoot "LICENSE"
$NoticeSrc = Join-Path $RepoRoot "NOTICE"

if ($InstallerOnly) {
    if (-not (Test-Path $ZipPath)) {
        throw "Cannot run -InstallerOnly because release ZIP does not exist: $ZipPath"
    }
    $StageDir = Join-Path $Root "build\installer_stage"
    if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
    try {
        Write-Host "[7BR] Extracting $ZipName for installer build..." -ForegroundColor Cyan
        Expand-Archive -Path $ZipPath -DestinationPath $StageDir -Force
        $NestedDir = Join-Path $StageDir "7-Bit-Rocker"
        $SourceFolder = if (Test-Path (Join-Path $NestedDir "7-Bit-Rocker.exe")) {
            $NestedDir
        } elseif (Test-Path (Join-Path $StageDir "7-Bit-Rocker.exe")) {
            $StageDir
        } else {
            throw "7-Bit-Rocker.exe not found inside extracted archive: $ZipPath"
        }
        $ExpectedLicName = Split-Path $LicenseSrc -Leaf
        $ExtractedLic = Join-Path $SourceFolder $ExpectedLicName
        if (-not (Test-Path $ExtractedLic)) {
            throw "Expected license file '$ExpectedLicName' not found inside extracted archive: $SourceFolder"
        }
        Build-WindowsInstaller -SourceFolder $SourceFolder -Version $Version -LicenseSrc $ExtractedLic -ReleaseDir $ReleaseDir -Root $Root -Required | Out-Null
    } finally {
        if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force -ErrorAction SilentlyContinue }
    }
    exit 0
}

if ($PythonExe -and (Test-Path $PythonExe)) {
    $Python = $PythonExe
} elseif (Test-Path "$env:USERPROFILE\miniconda3\envs\autocharter\python.exe") {
    $Python = "$env:USERPROFILE\miniconda3\envs\autocharter\python.exe"
} elseif (Test-Path (Join-Path $Root ".venv\Scripts\python.exe")) {
    $Python = Join-Path $Root ".venv\Scripts\python.exe"
} else {
    throw "No Python environment with PySide6 + PyInstaller found."
}

if (-not $SkipTests) {
    Write-Host "[7BR] Running desktop automated test suite ($Python)..." -ForegroundColor Cyan
    $env:QT_QPA_PLATFORM = "offscreen"
    & $Python -m pytest -v (Join-Path $Root "tests")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
}

Write-Host "[7BR] Building 7-Bit-Rocker v$Version (GNU AGPLv3, $Mode mode)..." -ForegroundColor Yellow
$env:SEVENBR_BUNDLE_MODE = $Mode
Push-Location $Root
try {
    & $Python -m PyInstaller --clean --noconfirm "7-Bit-Rocker.spec"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $BuiltExe = if ($Mode -eq "onefile") {
        Join-Path $Root "dist\7-Bit-Rocker.exe"
    } else {
        Join-Path $Root "dist\7-Bit-Rocker\7-Bit-Rocker.exe"
    }
    Write-Host "[7BR] Verifying frozen executable boot ($BuiltExe)..." -ForegroundColor Cyan
    $env:QT_QPA_PLATFORM = "offscreen"
    $SmokeProc = Start-Process -FilePath $BuiltExe -ArgumentList "--smoke-test","--skip-intro","--no-update-check","--mute" -PassThru
    $ExitedOk = $SmokeProc.WaitForExit(30000)
    Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
    if (-not $ExitedOk) {
        Stop-Process -Id $SmokeProc.Id -Force -ErrorAction SilentlyContinue
        throw "Frozen executable timed out during --smoke-test boot verification."
    }
    if ($SmokeProc.ExitCode -ne 0) {
        throw "Frozen executable failed --smoke-test with exit code $($SmokeProc.ExitCode)."
    }

    if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
    $ThirdPartyText = @"
7-Bit Rocker v$Version (GNU AGPLv3) — Third-Party Open-Source Notices
=========================================================================
1. Qt for Python / PySide6: Dynamically linked under GNU LGPLv3 (https://www.qt.io/licensing/).
2. Bundled Fonts: Press Start 2P & VT323 licensed under the SIL Open Font License 1.1.
3. Scientific & MIDI Python Libraries: NumPy, SciPy, soundfile, librosa, pytakt, mido, pyphen, requests (BSD / MIT / ISC / Apache-2.0).
4. Optional Unbundled Third-Party Models (zero weights bundled):
   - Meta DeFormer 12-Stem by Or Tal & Yossi Adi / Meta FAIR (CC-BY-NC 4.0, personal/non-commercial use; https://github.com/facebookresearch/DeFormer | https://huggingface.co/facebook/DeFormer | https://creativecommons.org/licenses/by-nc/4.0/).
   - Demucs (MIT code; personal/research MUSDB weights), torchaudio MMS_FA (CC-BY-NC 4.0 weights), ADTOF-PyTorch (CC-BY-NC-SA 4.0 weights), BS-Roformer-SW, faster-whisper (MIT).
   See LICENSE and NOTICE for complete license, Section 7(b) attribution, and trademark terms.
"@

    if ($Mode -eq "onefile") {
        $StageDir = Join-Path $Root "build\release_stage"
        if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
        Copy-Item (Join-Path $Root "dist\7-Bit-Rocker.exe") -Destination $StageDir -Force
        if (Test-Path $LicenseSrc) { Copy-Item $LicenseSrc -Destination $StageDir -Force }
        if (Test-Path $NoticeSrc) { Copy-Item $NoticeSrc -Destination $StageDir -Force }
        Set-Content -Path (Join-Path $StageDir "THIRD_PARTY_NOTICES.txt") -Value $ThirdPartyText -Encoding UTF8
        Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $ZipPath -CompressionLevel Optimal
    } else {
        $FolderPath = Join-Path $Root "dist\7-Bit-Rocker"
        if (Test-Path $LicenseSrc) { Copy-Item $LicenseSrc -Destination $FolderPath -Force }
        if (Test-Path $NoticeSrc) { Copy-Item $NoticeSrc -Destination $FolderPath -Force }
        Set-Content -Path (Join-Path $FolderPath "THIRD_PARTY_NOTICES.txt") -Value $ThirdPartyText -Encoding UTF8
        Compress-Archive -Path $FolderPath -DestinationPath $ZipPath -CompressionLevel Optimal
    }

    $ZipSizeMb = [math]::Round((Get-Item $ZipPath).Length / 1MB, 2)
    Write-Host "[7BR] STAGE CLEAR! Release archive ready:" -ForegroundColor Green
    Write-Host "      $ZipPath ($ZipSizeMb MB)" -ForegroundColor Green

    if ($Mode -eq "onedir" -and -not $SkipInstaller) {
        Build-WindowsInstaller -SourceFolder $FolderPath -Version $Version -LicenseSrc $LicenseSrc -ReleaseDir $ReleaseDir -Root $Root | Out-Null
    }
} finally {
    Pop-Location
}
