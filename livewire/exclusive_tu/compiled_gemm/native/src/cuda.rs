//! TU CUDA lane — OUR OWN GPU math processor. No cupy, no torch, no cuBLAS.
//!
//! We bind the CUDA **Driver API** at runtime from the installed driver —
//! Windows `nvcuda.dll` (LoadLibraryA/GetProcAddress) or Linux `libcuda.so` (dlopen/dlsym) —
//! zero build-time SDK link deps — and launch OUR OWN kernel (`cuda/sgemm.cu` -> `sgemm.ptx`,
//! compiled once by nvcc). Device memory is a single slab allocated ONCE AT BOOT (`cuMemAlloc`);
//! weights and scratch are handed out by a bump allocator over that slab — no per-call device
//! allocation, matching the TU boot-allocation law.
//!
//! Row-major C[m,n] = A[m,k] @ B[k,n]. Every 2D buffer is padded to a 64-multiple in both dims
//! and zero-filled once, so the register-blocked kernel needs no bounds branches (padded rows/
//! cols carry zeros). Downloads strip the padding.

use std::ffi::c_void;
use std::os::raw::{c_char, c_int, c_uint};
use std::sync::{Mutex, OnceLock};

type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUdeviceptr = u64;

type FnCuInit = unsafe extern "C" fn(c_uint) -> CUresult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type FnCuModuleGetFunction = unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnCuMemsetD8 = unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult;
type FnCuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    c_uint, c_uint, c_uint,
    c_uint, c_uint, c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CUresult;

#[cfg(windows)]
extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}

#[cfg(unix)]
const RTLD_NOW: c_int = 2;

const PAD: usize = 64; // pad every 2D dim to a 64-multiple (multiple of BM/BN=64 and BK=16)

#[inline]
fn up(x: usize, m: usize) -> usize { ((x + m - 1) / m) * m }

#[derive(Clone, Copy)]
struct DevBuf {
    ptr: CUdeviceptr,
    rows: usize,
    cols: usize,
    rows_pad: usize,
    cols_pad: usize,
}

struct Cuda {
    ctx: CUcontext,
    func: CUfunction,
    base: CUdeviceptr,
    size: usize,
    bump: usize,
    weight_mark: usize,
    set_current: FnCuCtxSetCurrent,
    memcpy_htod: FnCuMemcpyHtoD,
    memcpy_dtoh: FnCuMemcpyDtoH,
    launch: FnCuLaunchKernel,
    sync: FnCuCtxSynchronize,
    bufs: Vec<DevBuf>,
    tape: Vec<(usize, usize, usize)>, // recorded (a_id, b_id, c_id) matmul chain
}

// The context/module/fn are process-global CUDA handles; we serialise every use behind the
// Mutex and set the context current on each op, so sharing across threads is sound.
unsafe impl Send for Cuda {}

static CUDA: OnceLock<Mutex<Option<Cuda>>> = OnceLock::new();

fn slot() -> &'static Mutex<Option<Cuda>> {
    CUDA.get_or_init(|| Mutex::new(None))
}

unsafe fn open_driver() -> Result<*mut c_void, String> {
    #[cfg(windows)]
    {
        let lib = LoadLibraryA(b"nvcuda.dll\0".as_ptr() as *const c_char);
        if lib.is_null() {
            return Err("nvcuda.dll not found (no NVIDIA driver?)".into());
        }
        return Ok(lib);
    }
    #[cfg(unix)]
    {
        // Clear prior dlerror; try sonames then WSL absolute paths.
        dlerror();
        const CANDIDATES: &[&[u8]] = &[
            b"libcuda.so.1\0",
            b"libcuda.so\0",
            b"/usr/lib/wsl/lib/libcuda.so.1\0",
            b"/usr/lib/wsl/lib/libcuda.so\0",
        ];
        for name in CANDIDATES {
            let lib = dlopen(name.as_ptr() as *const c_char, RTLD_NOW);
            if !lib.is_null() {
                return Ok(lib);
            }
            dlerror();
        }
        return Err("libcuda.so not found (no NVIDIA driver / WSL CUDA?)".into());
    }
    #[cfg(not(any(windows, unix)))]
    {
        Err("cuda driver bind: unsupported OS".into())
    }
}

unsafe fn sym(lib: *mut c_void, name: &str) -> Result<*mut c_void, String> {
    let cname = std::ffi::CString::new(name).unwrap();
    #[cfg(windows)]
    let p = GetProcAddress(lib, cname.as_ptr());
    #[cfg(unix)]
    let p = {
        dlerror();
        let q = dlsym(lib, cname.as_ptr());
        let _ = dlerror();
        q
    };
    #[cfg(not(any(windows, unix)))]
    let p = std::ptr::null_mut();
    if p.is_null() {
        Err(format!("driver symbol missing: {name}"))
    } else {
        Ok(p)
    }
}

/// Boot the CUDA lane ONCE: init driver, retain the primary context, load OUR PTX kernel, and
/// allocate + zero the boot device arena. `ptx_path` = compiled `sgemm.ptx`; `arena_mb` caps VRAM.
pub fn boot(ptx_path: &str, arena_mb: usize) -> Result<String, String> {
    let mut guard = slot().lock().map_err(|_| "cuda lock poisoned".to_string())?;
    if guard.is_some() {
        return Ok("already".into());
    }
    unsafe {
        let lib = open_driver()?;
        let cu_init: FnCuInit = std::mem::transmute(sym(lib, "cuInit")?);
        let cu_device_get: FnCuDeviceGet = std::mem::transmute(sym(lib, "cuDeviceGet")?);
        let cu_primary_retain: FnCuDevicePrimaryCtxRetain =
            std::mem::transmute(sym(lib, "cuDevicePrimaryCtxRetain")?);
        let cu_set_current: FnCuCtxSetCurrent = std::mem::transmute(sym(lib, "cuCtxSetCurrent")?);
        let cu_module_load: FnCuModuleLoadData = std::mem::transmute(sym(lib, "cuModuleLoadData")?);
        let cu_get_func: FnCuModuleGetFunction =
            std::mem::transmute(sym(lib, "cuModuleGetFunction")?);
        let cu_mem_alloc: FnCuMemAlloc = std::mem::transmute(sym(lib, "cuMemAlloc_v2")?);
        let cu_memset: FnCuMemsetD8 = std::mem::transmute(sym(lib, "cuMemsetD8_v2")?);
        let cu_htod: FnCuMemcpyHtoD = std::mem::transmute(sym(lib, "cuMemcpyHtoD_v2")?);
        let cu_dtoh: FnCuMemcpyDtoH = std::mem::transmute(sym(lib, "cuMemcpyDtoH_v2")?);
        let cu_launch: FnCuLaunchKernel = std::mem::transmute(sym(lib, "cuLaunchKernel")?);
        let cu_sync: FnCuCtxSynchronize = std::mem::transmute(sym(lib, "cuCtxSynchronize")?);

        let chk = |r: CUresult, what: &str| -> Result<(), String> {
            if r == 0 { Ok(()) } else { Err(format!("{what} failed: CUresult={r}")) }
        };

        chk(cu_init(0), "cuInit")?;
        let mut dev: CUdevice = 0;
        chk(cu_device_get(&mut dev, 0), "cuDeviceGet")?;
        let mut ctx: CUcontext = std::ptr::null_mut();
        chk(cu_primary_retain(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
        chk(cu_set_current(ctx), "cuCtxSetCurrent")?;

        // load OUR kernel PTX (read from disk; null-terminated image for cuModuleLoadData)
        let mut ptx = std::fs::read(ptx_path).map_err(|e| format!("read ptx {ptx_path}: {e}"))?;
        ptx.push(0);
        let mut module: CUmodule = std::ptr::null_mut();
        chk(cu_module_load(&mut module, ptx.as_ptr() as *const c_void), "cuModuleLoadData")?;
        let mut func: CUfunction = std::ptr::null_mut();
        chk(cu_get_func(&mut func, module, b"sgemm_rb\0".as_ptr() as *const c_char),
            "cuModuleGetFunction")?;

        // boot arena: one slab, zeroed once
        let size = arena_mb.max(64) * 1024 * 1024;
        let mut base: CUdeviceptr = 0;
        chk(cu_mem_alloc(&mut base, size), "cuMemAlloc")?;
        chk(cu_memset(base, 0, size), "cuMemsetD8")?;

        *guard = Some(Cuda {
            ctx,
            func,
            base,
            size,
            bump: 0,
            weight_mark: 0,
            set_current: cu_set_current,
            memcpy_htod: cu_htod,
            memcpy_dtoh: cu_dtoh,
            launch: cu_launch,
            sync: cu_sync,
            bufs: Vec::new(),
            tape: Vec::new(),
        });
        Ok(format!("cuda booted: arena={arena_mb}MB dev={dev}"))
    }
}

impl Cuda {
    fn alloc(&mut self, rows: usize, cols: usize) -> Result<usize, String> {
        let rows_pad = up(rows, PAD);
        let cols_pad = up(cols, PAD);
        let bytes = rows_pad * cols_pad * 4;
        let off = up(self.bump, 512); // 512B align device sub-buffers
        if off + bytes > self.size {
            return Err(format!(
                "cuda arena OOM: need {}MB at off {}MB / {}MB",
                bytes / (1 << 20), off / (1 << 20), self.size / (1 << 20)
            ));
        }
        self.bump = off + bytes;
        let ptr = self.base + off as u64;
        self.bufs.push(DevBuf { ptr, rows, cols, rows_pad, cols_pad });
        Ok(self.bufs.len() - 1)
    }

    /// Upload a row-major [rows,cols] host slice into a fresh padded device buffer. Returns handle.
    unsafe fn upload(&mut self, host: *const f32, rows: usize, cols: usize) -> Result<usize, String> {
        (self.set_current)(self.ctx);
        let id = self.alloc(rows, cols)?;
        let b = self.bufs[id];
        // padded buffer already zeroed at boot. Fast path: when cols are already 64-aligned the
        // valid region is contiguous (row stride == cols), so one bulk HtoD covers it. Otherwise
        // copy each valid row into its padded stride.
        if b.cols_pad == cols {
            let rc = (self.memcpy_htod)(b.ptr, host as *const c_void, rows * cols * 4);
            if rc != 0 {
                return Err(format!("cuMemcpyHtoD failed CUresult={rc}"));
            }
        } else {
            let row_bytes = cols * 4;
            for r in 0..rows {
                let dst = b.ptr + (r * b.cols_pad * 4) as u64;
                let src = host.add(r * cols) as *const c_void;
                let rc = (self.memcpy_htod)(dst, src, row_bytes);
                if rc != 0 {
                    return Err(format!("cuMemcpyHtoD failed CUresult={rc}"));
                }
            }
        }
        Ok(id)
    }

    /// Launch OUR sgemm kernel for C = A @ B on already-allocated buffers. Does NOT synchronise
    /// (the caller syncs — once per matmul, or once at the end of a tape replay).
    unsafe fn launch_one(&self, a: DevBuf, b: DevBuf, c: DevBuf) -> Result<(), String> {
        let mut da = a.ptr;
        let mut db = b.ptr;
        let mut dc = c.ptr;
        let (mut mm, mut nn, mut kk) = (a.rows_pad as c_int, b.cols_pad as c_int, a.cols_pad as c_int);
        let (mut la, mut lb, mut lc) = (a.cols_pad as c_int, b.cols_pad as c_int, c.cols_pad as c_int);
        let mut params: [*mut c_void; 9] = [
            &mut da as *mut _ as *mut c_void,
            &mut db as *mut _ as *mut c_void,
            &mut dc as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void,
            &mut la as *mut _ as *mut c_void,
            &mut lb as *mut _ as *mut c_void,
            &mut lc as *mut _ as *mut c_void,
        ];
        // grid = (Npad/64, Mpad/64), block = (BN/TN, BM/TM) = (16,8,1) = 128 threads for the 8x4
        // register-tile kernel; shared is static in kernel (=0 here)
        let gx = (b.cols_pad / 64) as c_uint;
        let gy = (a.rows_pad / 64) as c_uint;
        let rc = (self.launch)(
            self.func, gx, gy, 1, 16, 8, 1, 0,
            std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut(),
        );
        if rc != 0 {
            return Err(format!("cuLaunchKernel failed CUresult={rc}"));
        }
        Ok(())
    }

    unsafe fn matmul(&mut self, a_id: usize, b_id: usize) -> Result<usize, String> {
        let a = *self.bufs.get(a_id).ok_or("bad A handle")?;
        let b = *self.bufs.get(b_id).ok_or("bad B handle")?;
        if a.cols_pad != b.rows_pad {
            return Err(format!("cuda matmul K mismatch: A.k_pad={} B.k_pad={}", a.cols_pad, b.rows_pad));
        }
        (self.set_current)(self.ctx);
        let c_id = self.alloc(a.rows, b.cols)?;
        let c = self.bufs[c_id];
        self.launch_one(a, b, c)?;
        let rc = (self.sync)();
        if rc != 0 {
            return Err(format!("cuCtxSynchronize failed CUresult={rc}"));
        }
        Ok(c_id)
    }

    /// Record a matmul into the tape WITHOUT launching: allocates the output buffer so later ops
    /// can chain on its handle, and returns that handle. Replay executes the whole chain.
    unsafe fn tape_matmul(&mut self, a_id: usize, b_id: usize) -> Result<usize, String> {
        let a = *self.bufs.get(a_id).ok_or("bad A handle")?;
        let b = *self.bufs.get(b_id).ok_or("bad B handle")?;
        if a.cols_pad != b.rows_pad {
            return Err(format!("cuda tape K mismatch: A.k_pad={} B.k_pad={}", a.cols_pad, b.rows_pad));
        }
        let c_id = self.alloc(a.rows, b.cols)?;
        self.tape.push((a_id, b_id, c_id));
        Ok(c_id)
    }

    /// Replay the recorded matmul chain in ONE call: every kernel launches back-to-back with a
    /// single device sync at the end. No Python between layers = zero control tax.
    unsafe fn tape_replay(&self) -> Result<(), String> {
        (self.set_current)(self.ctx);
        for &(a_id, b_id, c_id) in &self.tape {
            let a = self.bufs[a_id];
            let b = self.bufs[b_id];
            let c = self.bufs[c_id];
            self.launch_one(a, b, c)?;
        }
        let rc = (self.sync)();
        if rc != 0 {
            return Err(format!("cuCtxSynchronize failed CUresult={rc}"));
        }
        Ok(())
    }

    /// Overwrite an existing resident buffer's contents with new host data of the SAME shape
    /// (e.g. update the input activation each decode step, then replay). Boot-only slab; no alloc.
    unsafe fn store(&mut self, id: usize, host: *const f32, rows: usize, cols: usize) -> Result<(), String> {
        let b = *self.bufs.get(id).ok_or("bad handle")?;
        if b.rows != rows || b.cols != cols {
            return Err(format!("cuda store shape mismatch: buf {}x{} vs {}x{}", b.rows, b.cols, rows, cols));
        }
        (self.set_current)(self.ctx);
        if b.cols_pad == cols {
            let rc = (self.memcpy_htod)(b.ptr, host as *const c_void, rows * cols * 4);
            if rc != 0 {
                return Err(format!("cuMemcpyHtoD failed CUresult={rc}"));
            }
        } else {
            let row_bytes = cols * 4;
            for r in 0..rows {
                let dst = b.ptr + (r * b.cols_pad * 4) as u64;
                let src = host.add(r * cols) as *const c_void;
                let rc = (self.memcpy_htod)(dst, src, row_bytes);
                if rc != 0 {
                    return Err(format!("cuMemcpyHtoD failed CUresult={rc}"));
                }
            }
        }
        Ok(())
    }

    unsafe fn download(&mut self, id: usize, out: *mut f32) -> Result<(usize, usize), String> {
        let b = *self.bufs.get(id).ok_or("bad handle")?;
        (self.set_current)(self.ctx);
        if b.cols_pad == b.cols {
            let rc = (self.memcpy_dtoh)(out as *mut c_void, b.ptr, b.rows * b.cols * 4);
            if rc != 0 {
                return Err(format!("cuMemcpyDtoH failed CUresult={rc}"));
            }
        } else {
            let row_bytes = b.cols * 4;
            for r in 0..b.rows {
                let src = b.ptr + (r * b.cols_pad * 4) as u64;
                let dst = out.add(r * b.cols) as *mut c_void;
                let rc = (self.memcpy_dtoh)(dst, src, row_bytes);
                if rc != 0 {
                    return Err(format!("cuMemcpyDtoH failed CUresult={rc}"));
                }
            }
        }
        Ok((b.rows, b.cols))
    }
}

pub fn available() -> bool {
    slot().lock().map(|g| g.is_some()).unwrap_or(false)
}

/// Query device-0 attributes for a PURE FP32-peak reference (no cupy/torch/cuBLAS): returns
/// (multiprocessor_count, clock_khz) via the CUDA Driver API we already bind. Standalone — does
/// not touch the boot slab, so the H2H can derive a "reliable benchmark to check against"
/// (peak = 2 * SM * lanes_per_SM * clock) entirely from our own math processor's device.
pub fn device_props() -> Result<(i32, i32), String> {
    unsafe {
        let lib = open_driver()?;
        let cu_init: FnCuInit = std::mem::transmute(sym(lib, "cuInit")?);
        let cu_device_get: FnCuDeviceGet = std::mem::transmute(sym(lib, "cuDeviceGet")?);
        let cu_attr: FnCuDeviceGetAttribute =
            std::mem::transmute(sym(lib, "cuDeviceGetAttribute")?);
        let chk = |r: CUresult, what: &str| -> Result<(), String> {
            if r == 0 { Ok(()) } else { Err(format!("{what} failed: CUresult={r}")) }
        };
        chk(cu_init(0), "cuInit")?; // idempotent if boot already ran
        let mut dev: CUdevice = 0;
        chk(cu_device_get(&mut dev, 0), "cuDeviceGet")?;
        // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16, CU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13 (kHz)
        let mut sm: c_int = 0;
        let mut clk: c_int = 0;
        chk(cu_attr(&mut sm, 16, dev), "cuDeviceGetAttribute(SM_COUNT)")?;
        chk(cu_attr(&mut clk, 13, dev), "cuDeviceGetAttribute(CLOCK_RATE)")?;
        Ok((sm, clk))
    }
}

/// Mark the current bump offset as the resident-weight high-water; `reset_scratch` rewinds here.
pub fn mark_weights() {
    if let Ok(mut g) = slot().lock() {
        if let Some(c) = g.as_mut() {
            c.weight_mark = c.bump;
        }
    }
}

/// Rewind scratch allocations back to the weight mark (per-inference-step reuse; boot-only slab).
pub fn reset_scratch() {
    if let Ok(mut g) = slot().lock() {
        if let Some(c) = g.as_mut() {
            c.bump = c.weight_mark;
            c.bufs.truncate(c.bufs.iter().take_while(|b| (b.ptr - c.base) < c.weight_mark as u64).count());
            c.tape.clear(); // scratch handles dropped -> tape invalid
        }
    }
}

/// Rewind the whole boot slab (drop all buffers incl. weights). The device slab itself is NOT
/// freed — only the bump pointer resets, so no per-frame cuMemAlloc. For re-staging a new frame.
pub fn reset_all() {
    if let Ok(mut g) = slot().lock() {
        if let Some(c) = g.as_mut() {
            c.bump = 0;
            c.weight_mark = 0;
            c.bufs.clear();
            c.tape.clear();
        }
    }
}

/// Clear the recorded tape (keep buffers). Call before recording a fresh chain.
pub fn tape_begin() {
    if let Ok(mut g) = slot().lock() {
        if let Some(c) = g.as_mut() {
            c.tape.clear();
        }
    }
}

/// Record C = A @ B into the tape (no launch); returns the output handle for chaining.
pub fn tape_matmul(a_id: usize, b_id: usize) -> Result<usize, String> {
    let mut g = slot().lock().map_err(|_| "cuda lock".to_string())?;
    let c = g.as_mut().ok_or("cuda not booted")?;
    unsafe { c.tape_matmul(a_id, b_id) }
}

/// Execute the whole recorded chain in one call (single device sync at the end).
pub fn tape_replay() -> Result<usize, String> {
    let g = slot().lock().map_err(|_| "cuda lock".to_string())?;
    let c = g.as_ref().ok_or("cuda not booted")?;
    unsafe { c.tape_replay() }?;
    Ok(c.tape.len())
}

/// Overwrite a resident buffer with new host data of the same shape (update input each step).
pub fn store(id: usize, host: *const f32, rows: usize, cols: usize) -> Result<(), String> {
    let mut g = slot().lock().map_err(|_| "cuda lock".to_string())?;
    let c = g.as_mut().ok_or("cuda not booted")?;
    unsafe { c.store(id, host, rows, cols) }
}

pub fn upload(host: *const f32, rows: usize, cols: usize) -> Result<usize, String> {
    let mut g = slot().lock().map_err(|_| "cuda lock".to_string())?;
    let c = g.as_mut().ok_or("cuda not booted")?;
    unsafe { c.upload(host, rows, cols) }
}

pub fn matmul(a_id: usize, b_id: usize) -> Result<(usize, usize, usize), String> {
    let mut g = slot().lock().map_err(|_| "cuda lock".to_string())?;
    let c = g.as_mut().ok_or("cuda not booted")?;
    let cid = unsafe { c.matmul(a_id, b_id) }?;
    let b = c.bufs[cid];
    Ok((cid, b.rows, b.cols))
}

pub fn download(id: usize, out: *mut f32) -> Result<(usize, usize), String> {
    let mut g = slot().lock().map_err(|_| "cuda lock".to_string())?;
    let c = g.as_mut().ok_or("cuda not booted")?;
    unsafe { c.download(id, out) }
}

pub fn buf_shape(id: usize) -> Option<(usize, usize)> {
    let g = slot().lock().ok()?;
    let c = g.as_ref()?;
    c.bufs.get(id).map(|b| (b.rows, b.cols))
}

pub fn status() -> (bool, usize, usize, usize) {
    if let Ok(g) = slot().lock() {
        if let Some(c) = g.as_ref() {
            return (true, c.size, c.bump, c.weight_mark);
        }
    }
    (false, 0, 0, 0)
}
