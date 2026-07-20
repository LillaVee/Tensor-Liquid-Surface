"""CPU parity check for tu_gemm's single-shot GEMM vs NumPy.

Runs anywhere the native module builds (added for the Linux CPU build; the
kernel is runtime feature-detected, so this also passes on Windows/macOS).
Exercises sgemm_host_f32 across shapes that hit the register-blocked main
path and every remainder edge, then confirms the CUDA lane reports
unavailable when not booted.
"""
import numpy as np
import tu_gemm


SHAPES = [(1, 1, 1), (7, 5, 3), (64, 64, 64), (128, 96, 160), (200, 200, 200)]


def main():
    probe = tu_gemm.probe_native()
    print(f"probe_native: {probe}")
    rng = np.random.default_rng(0)
    worst = 0.0
    for (m, k, n) in SHAPES:
        a = rng.standard_normal((m, k)).astype(np.float32)
        b = rng.standard_normal((k, n)).astype(np.float32)
        got = np.asarray(tu_gemm.sgemm_host_f32(a, b))
        ref = a @ b
        assert got.shape == ref.shape, f"shape {got.shape} != {ref.shape}"
        err = float(np.max(np.abs(got - ref)))
        worst = max(worst, err)
        assert err < 1e-3, f"mismatch at {(m, k, n)}: max abs err {err}"
    assert not tu_gemm.cuda_available(), "cuda_available() must be False before cuda_boot"
    print(f"PARITY OK (max abs err {worst:.2e}, cuda_available={tu_gemm.cuda_available()})")


if __name__ == "__main__":
    main()
