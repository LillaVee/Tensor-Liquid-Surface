# Compile OUR CUDA kernel to PTX and pin the ISA .version so the installed driver JITs it.
# Toolkit nvcc emits a newer PTX .version than an older driver's JIT accepts; our kernel uses
# only long-standing features (shared mem, FMA, sync), so pinning down to 8.0 is safe and
# maximally compatible. Re-run this whenever sgemm.cu changes.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin"
$cl   = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64"
$env:Path = "$cl;$cuda;$env:Path"
Push-Location $here
& "$cuda\nvcc.exe" -ptx -arch=compute_90 -ccbin "$cl" sgemm.cu -o sgemm.ptx
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "nvcc failed" }
# pin PTX ISA version for older-driver JIT compatibility
(Get-Content sgemm.ptx -Raw) -replace '\.version \d+\.\d+', '.version 8.0' | Set-Content sgemm.ptx -NoNewline
Write-Host "sgemm.ptx built and pinned:" (Select-String -Path sgemm.ptx -Pattern '^\.version').Line
Pop-Location
