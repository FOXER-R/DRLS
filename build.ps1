# Builds the tools into .\build (or .\<OutDir>) with g++ (MinGW-w64) without needing CMake.
# Usage: powershell -ExecutionPolicy Bypass -File build.ps1 [-OutDir build_dev]
# Use another OutDir while experiments are running: Windows locks an .exe that is in use.
param([string]$OutDir = 'build')
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$out = Join-Path $root $OutDir
New-Item -ItemType Directory -Force $out | Out-Null
$gxx = (Get-Command g++ -ErrorAction SilentlyContinue).Source
if (-not $gxx) {
    # Portable WinLibs unpacked under %LOCALAPPDATA%\Programs\winlibs (not on PATH).
    $cand = Join-Path $env:LOCALAPPDATA 'Programs\winlibs\mingw64\bin\g++.exe'
    if (Test-Path $cand) { $gxx = $cand }
}
if (-not $gxx) { throw 'g++ not found. Install MinGW-w64 (WinLibs) or use CMake with MSVC.' }
# Static linking: the .exe files then run without the MinGW DLLs on PATH.
# Paths are relative to $root: MinGW's ld mangles non-ASCII characters (e.g. the
# Chinese folder name above this project) in absolute paths given on the command line.
$flags = @('-std=c++17', '-O2', '-Wall', '-Wextra', '-Wpedantic', '-static', '-Isrc')
$core = @('src/graph.cpp', 'src/drdf.cpp', 'src/greedy.cpp', 'src/reduce.cpp', 'src/ls.cpp')
& $gxx --version | Select-Object -First 1
$windres = Join-Path (Split-Path $gxx) 'windres.exe'
Push-Location $root
try {
    # UTF-8 application manifest, so absolute paths with Chinese characters work at run time.
    # MinGW always links its own default-manifest.o as well, so ld prints
    # ".rsrc merge failure: multiple non-default manifests"; ours still takes effect
    # (tools/validate.py runs the programs on absolute paths under the Chinese folder).
    Write-Host "note: an ld line '.rsrc merge failure: multiple non-default manifests' is expected"
    & $windres --input-format=rc -O coff -I src src/utf8.rc -o "$OutDir/utf8.res"
    if ($LASTEXITCODE -ne 0) { throw 'windres failed' }
    foreach ($app in 'drdp_check', 'drdp_greedy', 'drdp_ls', 'drdp_convert') {
        & $gxx @flags "apps/$app.cpp" @core "$OutDir/utf8.res" -o "$OutDir/$app.exe"
        if ($LASTEXITCODE -ne 0) { throw "build of $app failed" }
        Write-Host "built $OutDir\$app.exe"
    }
} finally {
    Pop-Location
}
