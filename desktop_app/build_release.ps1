<#
.SYNOPSIS
    Repeatable Windows build and GitHub Release ZIP packager for 7-Bit Rocker Desktop App.
.EXAMPLE
    .\build_release.ps1
    .\build_release.ps1 -Edition commercial
#>
param(
    [switch]$SkipTests,
    [ValidateSet("onedir", "onefile")]
    [string]$Mode = "onedir",
    [ValidateSet("full", "commercial")]
    [string]$Edition = "full",
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $Root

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

$VersionJson = Get-Content (Join-Path $RepoRoot "version.json") -Raw | ConvertFrom-Json
$Version = $VersionJson.version

Write-Host "[7BR] Building 7-Bit-Rocker v$Version ($Edition edition, $Mode mode)..." -ForegroundColor Yellow
$env:SEVENBR_BUNDLE_MODE = $Mode
$env:SEVENBR_EDITION = $Edition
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

    $ReleaseDir = Join-Path $Root "release"
    New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null

    $Suffix = if ($Edition -eq "commercial") { "-commercial" } else { "" }
    $ZipName = "7-Bit-Rocker-v$Version$Suffix-win64.zip"
    $ZipPath = Join-Path $ReleaseDir $ZipName
    if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }

    $LicenseSrc = if ($Edition -eq "commercial") {
        Join-Path $RepoRoot "COMMERCIAL_LICENSE.md"
    } else {
        Join-Path $RepoRoot "LICENSE"
    }
    $ThirdPartyText = @"
7-Bit Rocker v$Version ($Edition edition) — Third-Party Open-Source Notices
=========================================================================
1. Qt for Python / PySide6: Dynamically linked under GNU LGPLv3 (https://www.qt.io/licensing/).
2. Bundled Fonts: Press Start 2P & VT323 licensed under the SIL Open Font License 1.1.
3. Scientific & MIDI Python Libraries: NumPy, SciPy, soundfile, librosa, pytakt, mido, pyphen, requests (BSD / MIT / ISC / Apache-2.0).
"@

    if ($Mode -eq "onefile") {
        $StageDir = Join-Path $Root "build\release_stage"
        if (Test-Path $StageDir) { Remove-Item $StageDir -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
        Copy-Item (Join-Path $Root "dist\7-Bit-Rocker.exe") -Destination $StageDir -Force
        if (Test-Path $LicenseSrc) { Copy-Item $LicenseSrc -Destination $StageDir -Force }
        Set-Content -Path (Join-Path $StageDir "THIRD_PARTY_NOTICES.txt") -Value $ThirdPartyText -Encoding UTF8
        Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $ZipPath -CompressionLevel Optimal
    } else {
        $FolderPath = Join-Path $Root "dist\7-Bit-Rocker"
        if (Test-Path $LicenseSrc) { Copy-Item $LicenseSrc -Destination $FolderPath -Force }
        Set-Content -Path (Join-Path $FolderPath "THIRD_PARTY_NOTICES.txt") -Value $ThirdPartyText -Encoding UTF8
        Compress-Archive -Path $FolderPath -DestinationPath $ZipPath -CompressionLevel Optimal
    }

    $ZipSizeMb = [math]::Round((Get-Item $ZipPath).Length / 1MB, 2)
    Write-Host "[7BR] STAGE CLEAR! Release archive ready:" -ForegroundColor Green
    Write-Host "      $ZipPath ($ZipSizeMb MB)" -ForegroundColor Green
} finally {
    Pop-Location
}
