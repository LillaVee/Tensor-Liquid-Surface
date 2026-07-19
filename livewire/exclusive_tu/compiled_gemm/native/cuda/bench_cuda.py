"""Resident-throughput bench for OUR CUDA sgemm kernel vs CPU numpy. Data uploaded once
(resident-weight model); we time kernel launch+sync only. GFLOPS uses logical 2*M*N*K."""
import ctypes as C
import os, time
import numpy as np

PAD = 64  # kernel block = 64x64 (multiple of BM/BN=64 and BK=16)
def up(x, m=PAD): return ((x + m - 1)//m)*m

cu = C.WinDLL("nvcuda.dll")
def ck(rc, what):
    if rc != 0: raise RuntimeError(f"{what} -> CUresult {rc}")
cu.cuInit(0)
dev = C.c_int(0); ck(cu.cuDeviceGet(C.byref(dev), 0), "DeviceGet")
ctx = C.c_void_p(); ck(cu.cuDevicePrimaryCtxRetain(C.byref(ctx), dev), "Retain")
ck(cu.cuCtxSetCurrent(ctx), "SetCurrent")
ptx = open(os.path.join(os.path.dirname(__file__), "sgemm.ptx"), "rb").read() + b"\x00"
mod = C.c_void_p(); ck(cu.cuModuleLoadData(C.byref(mod), ptx), "LoadData")
func = C.c_void_p(); ck(cu.cuModuleGetFunction(C.byref(func), mod, b"sgemm_rb"), "GetFunction")

def alloc(nbytes):
    p = C.c_ulonglong(); ck(cu.cuMemAlloc_v2(C.byref(p), nbytes), "alloc"); ck(cu.cuMemsetD8_v2(p, 0, nbytes), "memset"); return p
def htod_padded(p, host, rows, cols, cp):
    for r in range(rows):
        src = host[r*cols:(r+1)*cols].ctypes.data
        ck(cu.cuMemcpyHtoD_v2(C.c_ulonglong(p.value + r*cp*4), C.c_void_p(src), cols*4), "HtoD")

def run(M, K, N, iters=30):
    Mp, Kp, Np = up(M), up(K), up(N)
    A = np.random.rand(M, K).astype(np.float32); B = np.random.rand(K, N).astype(np.float32)
    dA = alloc(Mp*Kp*4); dB = alloc(Kp*Np*4); dC = alloc(Mp*Np*4)
    htod_padded(dA, A.ravel(), M, K, Kp); htod_padded(dB, B.ravel(), K, N, Np)
    args = [C.c_ulonglong(dA.value), C.c_ulonglong(dB.value), C.c_ulonglong(dC.value),
            C.c_int(Mp), C.c_int(Np), C.c_int(Kp), C.c_int(Kp), C.c_int(Np), C.c_int(Np)]
    params = (C.c_void_p*len(args))(*[C.cast(C.byref(a), C.c_void_p) for a in args])
    gx, gy = Np//PAD, Mp//PAD
    def fire():
        ck(cu.cuLaunchKernel(func, gx, gy, 1, 16, 8, 1, 0, None, params, None), "launch")  # 8x4 tile => (16,8)=128 threads
        ck(cu.cuCtxSynchronize(), "sync")
    for _ in range(5): fire()
    best = 1e18
    for _ in range(iters):
        s = time.perf_counter(); fire(); best = min(best, time.perf_counter()-s)
    g = 2.0*M*N*K/1e9
    gpu_gf = g/best
    # cpu
    cb = 1e18
    for _ in range(5):
        s = time.perf_counter(); A@B; cb = min(cb, time.perf_counter()-s)
    cpu_gf = g/cb
    for p in (dA, dB, dC): cu.cuMemFree_v2(p)
    return gpu_gf, cpu_gf

print(f"{'shape':>16}  {'ourCUDA_GF':>10}  {'cpu_np_GF':>10}  {'x':>5}")
for (M,K,N) in [(512,512,512),(1024,1024,1024),(2048,2048,2048),(3072,256,3072),
                (2048,512,2048),(4096,256,256),(256,4096,256)]:
    gpu, cpu = run(M, K, N)
    print(f"{M}x{K}x{N:<8} {gpu:>10.0f}  {cpu:>10.0f}  {gpu/cpu:>5.1f}")
