# Vispec Workstation v1.0 — Windows 商业交付一键打包与安装包编译脚本
# 用法: 在工程根目录 E:\检测仪 下执行:
#   powershell -ExecutionPolicy Bypass -File scripts\build_package.ps1
# 可选参数: -IncludeYolo (默认不打入 PyTorch / YOLOv8，保持安装包精简)

param(
    [switch]$IncludeYolo = $false,
    [switch]$SkipInstaller = $false
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$PyExe = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $PyExe)) {
    Write-Error "未找到虚拟环境 Python: $PyExe"
    exit 1
}

Write-Host "[1/4] 检查 PyInstaller..."
& $PyExe -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Error "请先安装 PyInstaller: $PyExe -m pip install pyinstaller"
    exit 1
}

$DistDir = Join-Path $Root "dist\VispecWorkstation"
$WorkDir = Join-Path $Root "build\pyinstaller"
$IconPath = Join-Path $Root "assets\vispec.ico"
$InstallerOut = Join-Path $Root "dist\installer"

# Create a temporary ASCII junction to avoid PyQt5 QLibraryInfo / PyInstaller hook issues on non-ASCII paths
$AsciiRoot = Join-Path $env:TEMP "vispec_build_ascii"
if (Test-Path $AsciiRoot) {
    cmd /c rmdir "$AsciiRoot" 2>$null
}
cmd /c mklink /J "$AsciiRoot" "$Root" | Out-Null
$UseAscii = Test-Path (Join-Path $AsciiRoot "app.py")
$BuildRoot = if ($UseAscii) { $AsciiRoot } else { $Root }
$BuildPy = Join-Path $BuildRoot ".venv\Scripts\python.exe"
$BuildWork = Join-Path $BuildRoot "build\pyinstaller"
$BuildDist = Join-Path $BuildRoot "dist"
$BuildIcon = Join-Path $BuildRoot "assets\vispec.ico"

$PyArgs = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--clean",
    "--windowed",
    "--name", "VispecWorkstation",
    "--distpath", $BuildDist,
    "--workpath", $BuildWork,
    "--specpath", $BuildWork,
    "--add-data", "$BuildRoot\config\machine_config.yaml;config",
    "--hidden-import", "PyQt5.sip",
    "--hidden-import", "yaml",
    "--exclude-module", "pytest",
    "--exclude-module", "tkinter",
    "--exclude-module", "IPython",
    "--exclude-module", "matplotlib"
)

if (Test-Path $BuildIcon) {
    $PyArgs += @("--icon", $BuildIcon, "--add-data", "$BuildIcon;assets")
}

if (-not $IncludeYolo) {
    Write-Host "      模式: 精密闪测精简版 (不含 PyTorch / YOLOv8)"
    $PyArgs += @(
        "--exclude-module", "torch",
        "--exclude-module", "torchvision",
        "--exclude-module", "torchaudio",
        "--exclude-module", "ultralytics",
        "--exclude-module", "scipy",
        "--exclude-module", "pandas"
    )
} else {
    Write-Host "      模式: 完整版 (含 PyTorch / YOLOv8)"
}

$PyArgs += (Join-Path $BuildRoot "app.py")

Write-Host "[2/4] 开始 PyInstaller 打包 Vispec Workstation v1.0..."
try {
    Push-Location $BuildRoot
    & $BuildPy @PyArgs
    $pyExit = $LASTEXITCODE
} finally {
    Pop-Location
    if ($UseAscii -and (Test-Path $AsciiRoot)) {
        cmd /c rmdir "$AsciiRoot" 2>$null
    }
}
if ($pyExit -ne 0) {
    Write-Error "PyInstaller 打包失败!"
    exit $pyExit
}

Write-Host "[3/4] 绿色版可执行目录生成完成: $DistDir"

if ($SkipInstaller) {
    Write-Host "[4/4] 已跳过安装包编译 (-SkipInstaller)。"
    exit 0
}

$IsccCandidates = @(
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
)
$Iscc = $IsccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $Iscc) {
    Write-Warning "未找到 Inno Setup 6 (ISCC.exe)，仅保留绿色版目录: $DistDir"
    exit 0
}

New-Item -ItemType Directory -Force -Path $InstallerOut | Out-Null
$IssPath = Join-Path $Root "installer\vispec_setup.iss"
Write-Host "[4/4] 正在使用 Inno Setup 编译安装向导: $IssPath ..."
& $Iscc "/DSourceDir=$DistDir" "/DOutputDir=$InstallerOut" $IssPath
if ($LASTEXITCODE -ne 0) {
    Write-Error "Inno Setup 安装包编译失败!"
    exit $LASTEXITCODE
}

Write-Host "全部完成! 安装包输出目录: $InstallerOut"
Write-Host "提示: 生产安装至只读目录 (如 C:\Program Files\Vispec Workstation) 时，用户标定、配方与历史库将自动写入 %ProgramData%\Vispec"
