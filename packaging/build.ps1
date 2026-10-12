# Build StereoTrack: tests -> PyInstaller folder -> Inno Setup installer.
# Usage (from the project root):  powershell -ExecutionPolicy Bypass -File packaging\build.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    py -3.13 -m venv .venv
    & $py -m pip install --upgrade pip
    & $py -m pip install -e ".[build]"
}
$version = (& $py -c "import stereotrack; print(stereotrack.__version__)").Trim()
Write-Host "== StereoTrack $version"
$env:PYTHONPATH = $root
& $py -m pytest tests\test_core.py -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
& $py packaging\make_icon.py
& $py -m PyInstaller packaging\stereotrack.spec --noconfirm --distpath dist --workpath build
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
$iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
          "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($iscc) {
    & $iscc "/DAppVersion=$version" packaging\installer.iss
    Write-Host "Installer: dist\StereoTrack-Setup-$version.exe"
} else {
    Write-Host "Inno Setup not found: the app is in dist\StereoTrack (run StereoTrack.exe)."
    Write-Host "For an installer: winget install JRSoftware.InnoSetup, then rerun this script."
}
