"""Resident tape/replay verification for OUR CUDA backend (no cupy/torch/cuBLAS).

Simulates a stack of transformer FFN layers (x @ W_up @ W_down, repeated) as a resident
matmul chain. Records the chain once, then replays the WHOLE chain in a single FFI call
(one device sync at the end) vs driving it op-by-op from Python (a sync per matmul = the
control tax we are killing). Also exercises `cuda_store` (update the input activation in
place, no realloc — the decode loop) and checks parity against a plain NumPy chain.

Kept modest (T=128, H=1024, F=4096, L=6) so it is safe on any GPU.
"""
import os
import time
import numpy as np
import tu_gemm

PTX = os.path.join(os.path.dirname(__file__), "sgemm.ptx")

H, F, L = 1024, 4096, 6           # hidden, ffn, layers
ITERS = 50


def numpy_chain(x, ups, downs):
    cur = x
    for wu, wd in zip(ups, downs):
        cur = (cur @ wu) @ wd
    return cur


def run_for_tokens(T, ups, downs, rng):
    """Re-stage the resident weights + input for a given token count, then verify + time."""
    tu_gemm.cuda_reset_all()
    x = (rng.standard_normal((T, H), dtype=np.float32) * 0.05).astype(np.float32)

    up_ids = [tu_gemm.cuda_upload(np.ascontiguousarray(wu)) for wu in ups]
    dn_ids = [tu_gemm.cuda_upload(np.ascontiguousarray(wd)) for wd in downs]
    x_id = tu_gemm.cuda_upload(np.ascontiguousarray(x))   # input activation (updated via store)
    tu_gemm.cuda_mark_weights()                            # weights + input resident below mark

    tu_gemm.cuda_tape_begin()
    cur = x_id
    for li in range(L):
        h = tu_gemm.cuda_tape_matmul(cur, up_ids[li])     # [T,H] @ [H,F] -> [T,F]
        cur = tu_gemm.cuda_tape_matmul(h, dn_ids[li])     # [T,F] @ [F,H] -> [T,H]
    out_id = cur

    n_ops = tu_gemm.cuda_tape_replay()
    got = tu_gemm.cuda_download(out_id)
    ref = numpy_chain(x, ups, downs)
    err = float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-30))

    # store test (only need to prove once, do it at every T anyway — cheap)
    x2 = (rng.standard_normal((T, H), dtype=np.float32) * 0.05).astype(np.float32)
    tu_gemm.cuda_store(x_id, np.ascontiguousarray(x2))
    tu_gemm.cuda_tape_replay()
    got2 = tu_gemm.cuda_download(out_id)
    err2 = float(np.max(np.abs(got2 - numpy_chain(x2, ups, downs))) / (np.max(np.abs(numpy_chain(x2, ups, downs))) + 1e-30))

    for _ in range(5):
        tu_gemm.cuda_tape_replay()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        tu_gemm.cuda_tape_replay()
    replay_ms = (time.perf_counter() - t0) / ITERS * 1e3

    def per_op_once():
        tu_gemm.cuda_reset_scratch()
        c = x_id
        for li in range(L):
            h, _, _ = tu_gemm.cuda_matmul(c, up_ids[li])
            c, _, _ = tu_gemm.cuda_matmul(h, dn_ids[li])
        return c
    for _ in range(5):
        per_op_once()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        per_op_once()
    perop_ms = (time.perf_counter() - t0) / ITERS * 1e3

    parity = "OK" if (err < 1e-4 and err2 < 1e-4) else "FAIL"
    print(f"  T={T:<5d} ops={n_ops:<3d} parity={parity} (err {err:.1e}/{err2:.1e})   "
          f"replay={replay_ms:7.3f}ms  op-by-op={perop_ms:7.3f}ms  tax-cut={perop_ms/replay_ms:5.2f}x")


def main():
    rng = np.random.default_rng(0)
    ups = [(rng.standard_normal((H, F), dtype=np.float32) * 0.02).astype(np.float32) for _ in range(L)]
    downs = [(rng.standard_normal((F, H), dtype=np.float32) * 0.02).astype(np.float32) for _ in range(L)]

    assert tu_gemm.cuda_boot(PTX, 2048), "cuda_boot failed"
    print(f"resident FFN stack: L={L} layers ({2*L} matmuls), H={H} F={F}  (weights resident, input via store)")
    print("decode -> prefill sweep (T = tokens in flight):")
    for T in (1, 4, 16, 64, 256):
        run_for_tokens(T, ups, downs, rng)


if __name__ == "__main__":
    main()
