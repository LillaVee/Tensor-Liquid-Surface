# Production installer

## Windows

Run `install_tensor_surface.cmd` (or the `.ps1`) from a Tensor Surface tree that contains `.tensor_surface_root`.

One-click: project-root `INSTALL.cmd` (passes an absolute `-SourceRoot`).

Production files are copied to `%LOCALAPPDATA%\Wet\TensorSurface\`. The development clone is left unchanged.

### Path law (Windows)

- **Default:** `-SourceRoot` must be a **full (absolute)** path when you pass it.
- **Opt-in:** relative / local paths only with `-AllowRelativePaths`.
- Without the flag, relative `-SourceRoot` is refused with a how-to-fix message.
- The default (omit `-SourceRoot`) resolves this tree to an absolute path automatically.

```powershell
.\install_tensor_surface.ps1 -SourceRoot "C:\Users\you\path\to\TensorSurface" -SkipSmoke
.\install_tensor_surface.ps1 -SourceRoot ..\my-tree -AllowRelativePaths -SkipSmoke
```

After install, user PATH under `%LOCALAPPDATA%\Wet\bin\`:

- `tensor` / `tls` — beginner CLI
- `full-h2h` — performance harness

Default smoke: API tiny matmul (not full-H2H).

## Linux

```bash
./install/install_tensor_surface.sh --root /absolute/path/to/TensorSurface
```

### Checked-in manylinux wheels (default install path)

When present, the installer **prefers** these over a source build:

- `livewire/exclusive_tu/compiled_gemm/native/dist/tu_gemm-*-manylinux*.whl`
- `wheels/ternary_alu-*-manylinux*.whl`

Override with `--wheels-dir /absolute/path` (both packages required there). If neither in-tree nor `--wheels-dir` wheels exist, it builds from source (`maturin`).

Path-law self-check: `bash install/test_path_law.sh`

### Path law (Linux)

- **Default:** `--root` (and `--wheels-dir` if used) must be **absolute**.
- **Opt-in:** relative / local paths only with `--allow-relative-paths`.

```bash
# absolute (default law) — uses checked-in manylinux wheels when present
./install/install_tensor_surface.sh --root /home/you/TensorSurface

# optional external manylinux wheels dir
./install/install_tensor_surface.sh \
  --root /home/you/TensorSurface \
  --wheels-dir /home/you/wheels

# relative — only if you mean it
./install/install_tensor_surface.sh --root ./TensorSurface --allow-relative-paths
```

Installs the API, runs smoke. WSL + GPU: ensure `/usr/lib/wsl/lib` is on `PATH` before relying on CUDA.

See project-root `BUILD.md` for evidence / full-H2H commands.
