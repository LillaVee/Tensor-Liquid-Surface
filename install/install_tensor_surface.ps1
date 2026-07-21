#Requires -Version 5.1
param(
  [string]$SourceRoot = "",
  [switch]$SkipSmoke,
  # Path law: relative/local SourceRoot is refused unless this opt-in is set.
  [switch]$AllowRelativePaths
)

$ErrorActionPreference = "Stop"
$Attrib = ([string][char]0xA9) + " 2026 Jeremy Harford & Lilian Harford"
Write-Host $Attrib
Write-Host "Livewire Tensor Liquid Surface - production installer"
Write-Host ""

function Fail([string]$msg, [string]$fix) {
  Write-Host ""
  Write-Host ("ERROR: " + $msg) -ForegroundColor Red
  if ($fix) {
    Write-Host "HOW TO FIX:" -ForegroundColor Yellow
    Write-Host $fix
  }
  exit 1
}

function Test-IsAbsolutePath([string]$Path) {
  if ([string]::IsNullOrWhiteSpace($Path)) { return $false }
  return [System.IO.Path]::IsPathRooted($Path)
}

# Default source = this tree (absolute). Explicit -SourceRoot must be absolute unless -AllowRelativePaths.
if (-not $SourceRoot) {
  $SourceRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
} else {
  if (-not (Test-IsAbsolutePath $SourceRoot)) {
    if (-not $AllowRelativePaths) {
      Fail ("Relative/local path refused: " + $SourceRoot) `
        "Re-run with an absolute -SourceRoot, or explicitly opt in with -AllowRelativePaths"
    }
  }
  try {
    $SourceRoot = (Resolve-Path -LiteralPath $SourceRoot).Path
  } catch {
    Fail ("Source root not found: " + $SourceRoot) "Pass an existing Tensor Surface tree path."
  }
}
if (-not (Test-Path (Join-Path $SourceRoot ".tensor_surface_root"))) {
  Fail ("Source root missing .tensor_surface_root marker: " + $SourceRoot) "Run from install/ or pass -SourceRoot to the Tensor Surface tree."
}

$dest = Join-Path $env:LOCALAPPDATA "Wet\TensorSurface"
$bin  = Join-Path $env:LOCALAPPDATA "Wet\bin"
Write-Host ("Source: " + $SourceRoot)
Write-Host ("Dest:   " + $dest)

$py = $null
foreach ($c in @("py -3.12", "py -3.11", "py -3", "python")) {
  try {
    $v = & cmd /c "$c -c `"import sys; print(sys.version)`"" 2>$null
    if ($LASTEXITCODE -eq 0 -and $v) { $py = $c; break }
  } catch {}
}
if (-not $py) {
  Fail "Python 3.9+ not found on PATH." "Install Python 3.9+ from python.org and enable Add python.exe to PATH, then re-run."
}
Write-Host ("Python launcher: " + $py)

New-Item -ItemType Directory -Force -Path $dest | Out-Null
robocopy $SourceRoot $dest /E /COPY:DAT /R:2 /W:2 /NFL /NDL /NJH /NJS /XD .git __pycache__ .venv venv target | Out-Null
if ($LASTEXITCODE -ge 8) { Fail ("robocopy failed with exit " + $LASTEXITCODE) ("Check disk space and permissions under " + $dest) }

$venv = Join-Path $dest ".venv"
if (-not (Test-Path $venv)) {
  & cmd /c "$py -m venv `"$venv`""
  if ($LASTEXITCODE -ne 0) { Fail "venv creation failed" "Ensure the venv module is available." }
}
$venvPy = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $venvPy)) { Fail ("venv python missing: " + $venvPy) ("Delete " + $venv + " and re-run.") }

& $venvPy -m pip install --upgrade pip wheel setuptools
if ($LASTEXITCODE -ne 0) { Fail "pip upgrade failed" "Check network / proxy settings." }
& $venvPy -m pip install "numpy>=1.23"
if ($LASTEXITCODE -ne 0) { Fail "numpy install failed" "Retry network or: python -m pip install numpy" }

function Select-WinWheel([string]$Dir, [string]$Filter, [string[]]$NameGlobs) {
  if (-not (Test-Path -LiteralPath $Dir)) { return $null }
  $all = @(Get-ChildItem -LiteralPath $Dir -Filter $Filter -ErrorAction SilentlyContinue)
  foreach ($g in $NameGlobs) {
    $hit = @($all | Where-Object { $_.Name -like $g } | Sort-Object Name)
    if ($hit.Count -gt 0) { return $hit[0] }
  }
  return $null
}

$native = Join-Path $dest "livewire\exclusive_tu\compiled_gemm\native"
$wheelDir = Join-Path $native "dist"
$installedTu = $false
if (Test-Path $wheelDir) {
  # Prefer win_amd64; never install manylinux First-1 on Windows.
  $tuWheel = Select-WinWheel $wheelDir "tu_gemm*.whl" @("*win_amd64*.whl", "*win32*.whl")
  if ($tuWheel) {
    Write-Host ("Installing Windows tu_gemm wheel: " + $tuWheel.Name)
    & $venvPy -m pip install --force-reinstall $tuWheel.FullName
    if ($LASTEXITCODE -eq 0) { $installedTu = $true }
  }
}
if (-not $installedTu) {
  & $venvPy -m pip install "maturin>=1.4,<2"
  if ($LASTEXITCODE -ne 0) { Fail "maturin install failed" "Check network; need maturin to build tu_gemm from source." }
  Push-Location $native
  try {
    & $venvPy -m maturin develop --release
    if ($LASTEXITCODE -ne 0) {
      Fail "tu_gemm build failed (maturin)." "Install Rust (rustup.rs) and Visual Studio C++ Build Tools, then re-run. Or place tu_gemm*.whl under compiled_gemm/native/dist/"
    }
    $installedTu = $true
  } finally { Pop-Location }
}

# Owned ternary_alu wheel (Tensor ships this; not Wet-wide).
$wheelsDir = Join-Path $dest "wheels"
if (Test-Path $wheelsDir) {
  $taWheel = Select-WinWheel $wheelsDir "ternary_alu*.whl" @("*win_amd64*.whl", "*win32*.whl", "*py3-none-any*.whl")
  if ($taWheel) {
    Write-Host ("Installing Windows-compatible ternary_alu wheel: " + $taWheel.Name)
    & $venvPy -m pip install --force-reinstall $taWheel.FullName
  }
}
# Prefer copying from host Python if already installed (newcomer-friendly).
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$hostTa = & cmd /c "$py -c `"import ternary_alu,pathlib; print(pathlib.Path(ternary_alu.__file__).resolve().parent)`" 2>nul"
$ErrorActionPreference = $prevEap
if ($LASTEXITCODE -eq 0 -and $hostTa) {
  $hostPkg = $hostTa.Trim()
  $venvSite = & $venvPy -c "import site; print([p for p in site.getsitepackages() if p.endswith('site-packages')][-1])"
  if (Test-Path $hostPkg) {
    Copy-Item -Recurse -Force $hostPkg (Join-Path $venvSite "ternary_alu")
    $hostDist = Get-ChildItem (Split-Path $hostPkg -Parent) -Directory -Filter "ternary_alu-*.dist-info" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($hostDist) { Copy-Item -Recurse -Force $hostDist.FullName (Join-Path $venvSite $hostDist.Name) }
    Write-Host ("Copied ternary_alu from host: " + $hostPkg)
  }
}
$ErrorActionPreference = "Continue"
& cmd /c "`"$venvPy`" -c `"import ternary_alu`"" | Out-Null
$taOk = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = "Stop"
if (-not $taOk) {
  $fix = "ternary_alu (Harford verdict calculator) is not importable in the install venv.`r`n`r`nFix options:`r`n  A) Copy ternary_alu*.whl into $dest\wheels\ and re-run this installer.`r`n  B) Install into this venv:`r`n       $venvPy -m pip install PATH_OR_INDEX_TO_ternary_alu`r`n  C) Ask the Wet maintainer for the ternary_alu package used with Tensor Surface.`r`n`r`nNote: many API matmul paths still work via tu_gemm; full-H2H Harford grading expects ternary_alu."
  Fail "ternary_alu is not importable in the install venv." $fix
}

& $venvPy -m pip install -e (Join-Path $dest "API")
if ($LASTEXITCODE -ne 0) { Fail "API editable install failed" "Check API/pyproject.toml and setuptools in the venv." }
$site = & $venvPy -c "import site; print([p for p in site.getsitepackages() if p.endswith('site-packages')][-1])"
$pth = Join-Path $site "wet_tensor_surface.pth"
Set-Content -Encoding ascii -Path $pth -Value $dest

New-Item -ItemType Directory -Force -Path $bin | Out-Null
$shim = Join-Path $bin "full-h2h.cmd"
$shimBody = @"
@echo off
set WET_TENSOR_ROOT=$dest
"$venvPy" -u "%WET_TENSOR_ROOT%\livewire\exclusive_tu\full_h2h.py" %*
"@
Set-Content -Encoding ascii -Path $shim -Value $shimBody

$tensorShim = Join-Path $bin "tensor.cmd"
$tlsShim = Join-Path $bin "tls.cmd"
$tensorBody = @"
@echo off
set WET_TENSOR_ROOT=$dest
"$venvPy" -m tensor_surface %*
"@
Set-Content -Encoding ascii -Path $tensorShim -Value $tensorBody
Set-Content -Encoding ascii -Path $tlsShim -Value $tensorBody

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (($userPath -as [string]) -notlike ("*" + $bin + "*")) {
  $newPath = if ([string]::IsNullOrWhiteSpace($userPath)) { $bin } else { $userPath.TrimEnd(';') + ";" + $bin }
  [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
  Write-Host ("Added to user PATH: " + $bin + " (open a new terminal for tensor / full-h2h)")
}

Write-Host "GPU: used automatically when CUDA is available; otherwise CPU-only. NVIDIA driver is not installed by this script."

if (-not $SkipSmoke) {
  Write-Host "Running API smoke (tiny matmul)..."
  $env:WET_TENSOR_ROOT = $dest
  $env:PYTHONPATH = $dest
  & $venvPy (Join-Path $dest "API\tests\test_smoke_matmul.py")
  if ($LASTEXITCODE -ne 0) { Fail "API smoke failed" ("Check numpy/tu_gemm imports in " + $venv) }
}

Write-Host ""
Write-Host "INSTALL_OK"
Write-Host $Attrib
Write-Host ("tensor:   " + $tensorShim + "  (beginner CLI; also: tls)")
Write-Host ("full-h2h: " + $shim)
Write-Host ("Project:  " + $dest)
Write-Host "Try:  tensor          (menu)   or   tensor smoke   or   tensor calc --size 64"
