<#
Builds the Windows package dist\qjet-<version>-windows-x64.zip: q27.dll and qwen4.dll, the embeddable Python (python.org) with the
server's packages, the server, the tray app (windows\tray), start.cmd and update.cmd (scripts\windows). Like the serving image, it holds no compiler,
CUDA toolkit or PyTorch: the GPU driver is the only requirement. The version in the zip's name is that of
`git describe --tags --match v*` (v0.3.0 on a tag, v0.3.0-3-g6767c0c after it) unless -Version gives one; the folder
in the zip has none, so a new zip unzips over the folder of the previous one.

Run on Windows in a shell with MSVC and the CUDA toolkit (vcvars64.bat, then CUDA_PATH and CUDACXX), CMake and Ninja
(those of Visual Studio do), and a CPython with pip, whose pip downloads the wheels for the package's Python:
    powershell -ExecutionPolicy Bypass -File scripts\windows\package.ps1 [-Python python] [-PythonVersion 3.14.10] [-Version v0.3.0]
#>
param(
  [string]$Python = "python",
  [string]$PythonVersion = "3.14.10",
  [string]$Version = "",
  [string]$Out = "dist"
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root
$name = "qjet-windows-x64"
if (-not $Version) {
  $Version = git describe --tags --match "v*" --always
  if ($LASTEXITCODE -or -not $Version) { throw "git describe failed (give -Version)" }
}
$dst = Join-Path $Out $name
$ver = $PythonVersion.Split(".")
$tag = $ver[0] + $ver[1]

# The engines, where q27lib looks for them (engine\build\q27.dll: Qwen3.8-27B, qwen4.dll: Qwen4-35B-A3B)
cmake -S engine -B engine\build -G Ninja -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE) { throw "cmake configure failed" }
cmake --build engine\build --target q27 qwen4
if ($LASTEXITCODE) { throw "cmake build failed" }

# The tray app
cmake -S windows\tray -B windows\tray\build -G Ninja -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE) { throw "cmake configure failed (tray)" }
cmake --build windows\tray\build
if ($LASTEXITCODE) { throw "cmake build failed (tray)" }

if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
New-Item -ItemType Directory -Force $dst | Out-Null

# Python: the embeddable package (signed by the PSF; unsigned interpreters meet SmartScreen), the server's packages in
# Lib\site-packages. Its ._pth file replaces sys.path: the standard library zip, its directory and the packages (the
# server adds its own directories).
$embed = Join-Path $Out "python-$PythonVersion-embed-amd64.zip"
if (-not (Test-Path $embed)) {
  Invoke-WebRequest "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip" -OutFile $embed
}
Expand-Archive $embed (Join-Path $dst "python")
Set-Content -Encoding ascii (Join-Path $dst "python\python$tag._pth") "python$tag.zip`r`n.`r`nLib\site-packages"
$site = Join-Path $dst "python\Lib\site-packages"
& $Python -m pip install --disable-pip-version-check --no-deps --only-binary=:all: --platform win_amd64 `
  --implementation cp --python-version "$($ver[0]).$($ver[1])" --target $site -r frontend\requirements.txt
if ($LASTEXITCODE) { throw "pip install failed" }

# The server: what the serving image copies (Dockerfile), the weight download and the engine libraries
$app = Join-Path $dst "app"
foreach ($d in "bench\draft-vocab", "engine\python", "frontend") {
  New-Item -ItemType Directory -Force (Split-Path (Join-Path $app $d)) | Out-Null
  Copy-Item -Recurse $d (Join-Path $app $d)
}
Remove-Item -Recurse -Force (Join-Path $app "frontend\tests")
New-Item -ItemType Directory -Force "$app\reference\qwen27b", "$app\scripts", "$app\engine\build" | Out-Null
foreach ($f in "__init__.py", "paths.py", "ggufmeta.py", "image_tokens.py") { Copy-Item "reference\qwen27b\$f" "$app\reference\qwen27b\" }
Copy-Item scripts\download_weights.py, scripts\windows\start_package.py, scripts\windows\update.ps1 "$app\scripts\"
Copy-Item engine\build\q27.dll, engine\build\qwen4.dll "$app\engine\build\"
Copy-Item scripts\windows\package.toml $app  # (the package's defaults, under qjet.toml: frontend/config.py)
Set-Content -Encoding ascii -NoNewline -Path (Join-Path $app "VERSION") -Value $Version  # (update.ps1 compares it with the release)
Get-ChildItem -Recurse -Directory -Filter __pycache__ $app | Remove-Item -Recurse -Force
Copy-Item LICENSE $dst
# (the notices of the code compiled into the engine libraries: libwebm's mkvparser, BSD; NVIDIA's NVDEC headers, MIT)
New-Item -ItemType Directory -Force "$dst\licenses" | Out-Null
Copy-Item engine\src\third_party\libwebm\LICENSE.TXT "$dst\licenses\libwebm-LICENSE.txt"
Copy-Item engine\src\third_party\libwebm\PATENTS.TXT "$dst\licenses\libwebm-PATENTS.txt"
Copy-Item engine\src\third_party\nvcodec\LICENSE.txt "$dst\licenses\nv-codec-headers-LICENSE.txt"
Copy-Item scripts\windows\start.cmd, scripts\windows\update.cmd, config\qjet.example.toml $dst
Copy-Item windows\tray\build\qjet-tray.exe $dst

$zip = Join-Path $Out "qjet-$Version-windows-x64.zip"
if (Test-Path $zip) { Remove-Item $zip }
# (Windows' bsdtar, by its path: Git's GNU tar may come first in PATH and makes no zip. A zip with forward
# slashes, unlike Compress-Archive in PowerShell 5.1.)
& "$env:SystemRoot\System32\tar.exe" -a -c -f $zip -C $Out $name
if ($LASTEXITCODE) { throw "zip failed" }
Write-Host ("{0}: {1:N1} MB" -f $zip, ((Get-Item $zip).Length / 1MB))
