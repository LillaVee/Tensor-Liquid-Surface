"""Standalone JIT+kernel smoke test: load OUR sgemm.ptx via nvcuda.dll (Driver API) and run one
padded GEMM, comparing to numpy. Proves (a) the 13.1 driver JITs 13.3 PTX, (b) the kernel is
correct. No cupy/torch/cuBLAS."""
import ctypes as C
import os
import numpy as np

PAD = 64  # kernel block = 64x64 (multiple of BM/BN=64 and BK=16)
def up(x, m=PAD): return ((x + m - 1)//m)*m

cu = C.WinDLL("nvcuda.dll")
def ck(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} -> CUresult {rc}")

cu.cuInit(0)
dev = C.c_int(0); ck(cu.cuDeviceGet(C.byref(dev), 0), "cuDeviceGet")
ctx = C.c_void_p(); ck(cu.cuDevicePrimaryCtxRetain(C.byref(ctx), dev), "PrimaryCtxRetain")
ck(cu.cuCtxSetCurrent(ctx), "SetCurrent")

ptx = open(os.path.join(os.path.dirname(__file__), "sgemm.ptx"), "rb").read() + b"\x00"
mod = C.c_void_p(); ck(cu.cuModuleLoadData(C.byref(mod), ptx), "cuModuleLoadData (JIT)")
func = C.c_void_p(); ck(cu.cuModuleGetFunction(C.byref(func), mod, b"sgemm_rb"), "GetFunction")
print("JIT + module load OK — 13.1 driver accepts 13.3 PTX")

def dev_padded(host, rows, cols):
    rp, cp = up(rows), up(cols)
    dptr = C.c_ulonglong()
    ck(cu.cuMemAlloc_v2(C.byref(dptr), rp*cp*4), "cuMemAlloc")
    ck(cu.cuMemsetD8_v2(dptr, 0, rp*cp*4), "cuMemset")
    for r in range(rows):
        src = host[r*cols:(r+1)*cols].ctypes.data
        ck(cu.cuMemcpyHtoD_v2(C.c_ulonglong(dptr.value + r*cp*4), C.c_void_p(src), cols*4), "HtoD")
    return dptr, rp, cp

M, K, N = 100, 200, 150
A = np.random.rand(M, K).astype(np.float32)
B = np.random.rand(K, N).astype(np.float32)
dA, Mp, Kp = dev_padded(A.ravel(), M, K)
dB, Kp2, Np = dev_padded(B.ravel(), K, N)
assert Kp == Kp2
dC = C.c_ulonglong(); ck(cu.cuMemAlloc_v2(C.byref(dC), Mp*Np*4), "allocC")
ck(cu.cuMemsetD8_v2(dC, 0, Mp*Np*4), "memsetC")

args = [C.c_ulonglong(dA.value), C.c_ulonglong(dB.value), C.c_ulonglong(dC.value),
        C.c_int(Mp), C.c_int(Np), C.c_int(Kp), C.c_int(Kp), C.c_int(Np), C.c_int(Np)]
params = (C.c_void_p * len(args))(*[C.cast(C.byref(a), C.c_void_p) for a in args])
gx, gy = Np//PAD, Mp//PAD
ck(cu.cuLaunchKernel(func, gx, gy, 1, 16, 8, 1, 0, None, params, None), "cuLaunchKernel")  # 8x4 tile => (16,8)=128 threads
ck(cu.cuCtxSynchronize(), "sync")

Cout = np.empty((M, N), dtype=np.float32)
for r in range(M):
    dst = Cout[r].ctypes.data
    ck(cu.cuMemcpyDtoH_v2(C.c_void_p(dst), C.c_ulonglong(dC.value + r*Np*4), N*4), "DtoH")

ref = A @ B
err = float(np.max(np.abs(Cout - ref)) / (np.max(np.abs(ref)) + 1e-9))
print(f"shape {M}x{K}x{N} padded {Mp}x{Kp}x{Np}  max_rel_err={err:.2e}  {'PASS' if err < 1e-4 else 'FAIL'}")
