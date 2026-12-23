# Builds whisper.cpp with the AMD VitisAI (NPU) backend on Windows.
#
#   .\tools\npu_whisper\setup.ps1
#   .\tools\npu_whisper\setup.ps1 -Root D:\npu-whisper -Models base
#
# Needs: Visual Studio Build Tools with the C++ workload, CMake 4.x, git,
# the AMD NPU driver (any 32.0.20xxx release), and ~5 GB of disk.
# No AMD SDK or Hugging Face account: it uses the open ggml models and the
# ungated .rai encoder caches.

param(
    [string]$Root = "$env:LOCALAPPDATA\lrc-sync\npu-whisper",
    [string[]]$Models = @("base", "large-v3-turbo"),
    [string]$WhisperCppCommit = "45acbbae461c975622bdb6093176b6ddabd1b9ff",
    [switch]$SkipModels,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
New-Item -ItemType Directory -Force -Path $Root | Out-Null

$sfx = @{
    "base"             = "ggml-base.bin"
    "large-v3-turbo"   = "ggml-large-v3-turbo.bin"
}
$rai = @{
    "base"             = "https://huggingface.co/amd/whisper-base-onnx-npu/resolve/main/ggml-base-encoder-vitisai.rai"
    "large-v3-turbo"   = "https://huggingface.co/amd/whisper-large-turbo-onnx-npu/resolve/main/ggml-large-v3-turbo-encoder-vitisai.rai"
}

function Get-File($Url, $Out) {
    if (Test-Path $Out) { Write-Host "have $(Split-Path -Leaf $Out)"; return }
    Write-Host "download $(Split-Path -Leaf $Out)"
    Invoke-WebRequest -Uri $Url -OutFile $Out
}

# 1. flexmlrt runtime: ships the NPU telemetry/xclbin plumbing whisper.cpp links to.
$flexZip = Join-Path $Root "flexmlrt-1.7.0-win.zip"
Get-File "https://github.com/lemonade-sdk/whisper.cpp-rocm/releases/download/deps/flexmlrt-1.7.0-win.zip" $flexZip
if (-not (Test-Path (Join-Path $Root "runtime\flexmlrt\setup.bat"))) {
    Expand-Archive $flexZip -DestinationPath (Join-Path $Root "runtime") -Force
}

# 2. source at the commit the measured build used.
$src = Join-Path $Root "whisper.cpp"
if (-not (Test-Path (Join-Path $src "CMakeLists.txt"))) {
    git init -q $src
    git -C $src remote add origin https://github.com/ggml-org/whisper.cpp
    git -C $src fetch -q --depth 1 origin $WhisperCppCommit
    git -C $src checkout -q FETCH_HEAD
} else {
    Write-Host "have whisper.cpp"
}
if (-not (Select-String -Path (Join-Path $src "CMakeLists.txt") -Pattern "WHISPER_VITISAI" -Quiet)) {
    throw "whisper.cpp at $WhisperCppCommit has no WHISPER_VITISAI option; check the commit pin"
}

# 3. models: ggml weights for the CPU decoder + the precompiled NPU encoder cache.
$modelDir = Join-Path $Root "models"
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
if (-not $SkipModels) {
    foreach ($m in $Models) {
        if (-not $sfx.ContainsKey($m)) { throw "unknown model '$m' (base, large-v3-turbo)" }
        Get-File "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$($sfx[$m])" (Join-Path $modelDir $sfx[$m])
        Get-File $rai[$m] (Join-Path $modelDir ($sfx[$m] -replace "\.bin$", "-encoder-vitisai.rai"))
    }
}

# 4. CPU-only prebuilt, so the benchmark has a same-code baseline.
$cpuZip = Join-Path $Root "whisper-bin-x64.zip"
Get-File "https://github.com/ggml-org/whisper.cpp/releases/download/b5907/whisper-bin-x64.zip" $cpuZip
if (-not (Test-Path (Join-Path $Root "cpu-dist\Release\whisper-cli.exe"))) {
    Expand-Archive $cpuZip -DestinationPath (Join-Path $Root "cpu-dist") -Force
}

if ($SkipBuild) { Write-Host "skip build"; exit 0 }

# 5. configure and build against flexmlrt.
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw "vswhere not found; install Visual Studio Build Tools with Desktop C++" }
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found under $vsPath" }

$setupBat = Join-Path $Root "runtime\flexmlrt\setup.bat"
$build = Join-Path $Root "build"
$cmakeArgs = "-S `"$src`" -B `"$build`" -A x64 -DWHISPER_VITISAI=ON -DCMAKE_BUILD_TYPE=Release"
cmd /c "call `"$vcvars`" && call `"$setupBat`" && cmake $cmakeArgs && cmake --build `"$build`" --config Release -j 16"
if ($LASTEXITCODE -ne 0) { throw "build failed (exit $LASTEXITCODE)" }

$exe = Join-Path $build "bin\Release\whisper-cli.exe"
if (-not (Test-Path $exe)) { throw "build finished without $exe" }
Write-Host "`nready: $exe"
Write-Host "benchmark: python tools\npu_whisper\bench.py --audio track.mp3 --root `"$Root`""
