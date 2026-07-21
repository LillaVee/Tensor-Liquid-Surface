# Stage dual executables: keep atomizer.exe and copy Charge Windows Raybeam.exe
# Run after: cargo build --release --bin atomizer
param(
  [string]$TargetDir = "",
  [ValidateSet("debug", "release")]
  [string]$Profile = "release"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Crate = Join-Path $Root "atomizer"
if (-not $TargetDir) {
  $TargetDir = Join-Path $Crate "target\$Profile"
}
$Src = Join-Path $TargetDir "atomizer.exe"
if (-not (Test-Path $Src)) {
  throw "Missing $Src - build with: cargo build --$Profile --bin atomizer"
}
$Dist = Join-Path $Root "dist"
New-Item -ItemType Directory -Force -Path $Dist | Out-Null
Copy-Item -Force $Src (Join-Path $Dist "atomizer.exe")
Copy-Item -Force $Src (Join-Path $Dist "Charge Windows Raybeam.exe")
Write-Host "STAGED $(Join-Path $Dist 'atomizer.exe')"
Write-Host "STAGED $(Join-Path $Dist 'Charge Windows Raybeam.exe')"
