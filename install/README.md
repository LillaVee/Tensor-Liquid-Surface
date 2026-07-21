# Production installer

Run `install_tensor_surface.cmd` (or the `.ps1`) from a Tensor Surface tree that contains `.tensor_surface_root`.

Production files are copied to `%LOCALAPPDATA%\Wet\TensorSurface\`. The development clone is left unchanged.

After install, `full-h2h` is registered on the user PATH via `%LOCALAPPDATA%\Wet\bin\full-h2h.cmd`.

Default smoke test: API tiny matmul (not full-H2H).
