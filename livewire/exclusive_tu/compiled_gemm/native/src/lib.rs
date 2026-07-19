//! TU compiled host GEMM — OUR OWN kernel (no matrixmultiply crate).
//! `reg8`: 8x8 register-blocked AVX2+FMA microkernel (Phase K, reg8 realization),
//! with a scalar-blocked fallback + full remainder handling for arbitrary shapes.
//! C = A*B, row-major C-contiguous f32. Runtime feature-detected (portable).
//!
//! Promoted (2026-07-17): dispatch core lives pyo3-free in `core.rs` (one core, two callers —
//! PyO3 shim here + native Rust caller). `tu_matmul`/`tu_matmul_into` = native route+dispatch,
//! `v_*` = native elementwise, `pool_gemm_nrpack_f32` = Track B packed large-shape kernel.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

mod core;
mod cuda;
mod pool;
mod reg8;
mod vector;

use core::{sgemm_ours, tu_matmul_core};

#[pyfunction]
fn probe_native(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let info = pyo3::types::PyDict::new(py);
    let simd = cfg!(target_arch = "x86_64")
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma");
    info.set_item("ok", true)?;
    info.set_item("backend", "tu_reg8_avx2_fma")?;
    info.set_item("device", false)?;
    info.set_item("simd", simd)?;
    info.set_item("note", "our_own_reg8_kernel_no_crate")?;
    Ok(info.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (a, b, out=None))]
fn sgemm_host_f32<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f32>,
    b: PyReadonlyArray2<'py, f32>,
    out: Option<Bound<'py, PyArray2<f32>>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if !a.is_c_contiguous() || !b.is_c_contiguous() {
        return Err(PyTypeError::new_err("a and b must be C-contiguous float32 arrays"));
    }
    let a_dims = a.dims();
    let b_dims = b.dims();
    let (m, k) = (a_dims[0], a_dims[1]);
    let (kb, n) = (b_dims[0], b_dims[1]);
    if k != kb {
        return Err(PyValueError::new_err("sgemm shape mismatch"));
    }
    let c = match out {
        Some(c) => {
            if !c.is_c_contiguous() || c.shape() != [m, n] {
                return Err(PyValueError::new_err("out must be C-contiguous float32 with shape (m, n)"));
            }
            c
        }
        None => PyArray2::<f32>::zeros(py, [m, n], false),
    };
    unsafe {
        sgemm_ours(a.as_array().as_ptr(), b.as_array().as_ptr(), c.data(), m, n, k);
    }
    Ok(c)
}

/// P1/R0 — single in-process native tiled walk. Zeroes `out`, then walks the (i0,j0,p0)
/// tile schedule accumulating each panel entirely in Rust (no Python per-panel loop).
#[pyfunction]
#[pyo3(signature = (a, b, out=None, tm=0, tn=0, tk=0))]
fn gemm_walk_f32<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f32>,
    b: PyReadonlyArray2<'py, f32>,
    out: Option<Bound<'py, PyArray2<f32>>>,
    tm: usize,
    tn: usize,
    tk: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if !a.is_c_contiguous() || !b.is_c_contiguous() {
        return Err(PyTypeError::new_err("a and b must be C-contiguous float32 arrays"));
    }
    let a_dims = a.dims();
    let b_dims = b.dims();
    let (m, k) = (a_dims[0], a_dims[1]);
    let (kb, n) = (b_dims[0], b_dims[1]);
    if k != kb {
        return Err(PyValueError::new_err("gemm_walk shape mismatch"));
    }
    let c = match out {
        Some(c) => {
            if !c.is_c_contiguous() || c.shape() != [m, n] {
                return Err(PyValueError::new_err("out must be C-contiguous float32 with shape (m, n)"));
            }
            c
        }
        None => PyArray2::<f32>::zeros(py, [m, n], false),
    };
    let a_addr = a.as_array().as_ptr() as usize;
    let b_addr = b.as_array().as_ptr() as usize;
    let c_addr = c.data() as usize;
    py.allow_threads(|| unsafe {
        reg8::walk_tiled(a_addr as *const f32, b_addr as *const f32, c_addr as *mut f32, m, n, k, tm, tn, tk);
    });
    Ok(c)
}

/// P3+P4 — arm the persistent boot thread pool ONCE (spawn N workers, park on Condvar).
#[pyfunction]
fn pool_init(threads: usize) {
    pool::init(threads);
}

/// Current pool worker count (0 if unarmed) — for boot verification, not a hot-path call.
#[pyfunction]
fn pool_workers() -> usize {
    pool::pool_size()
}

/// P3+P4 — one GEMM epoch on the persistent pool. `active` workers share the 8-aligned row-band.
#[pyfunction]
#[pyo3(signature = (a, b, out=None, active=1, tn=0, tk=0, packb=false, spin=true))]
fn pool_gemm_f32<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f32>,
    b: PyReadonlyArray2<'py, f32>,
    out: Option<Bound<'py, PyArray2<f32>>>,
    active: usize,
    tn: usize,
    tk: usize,
    packb: bool,
    spin: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if !a.is_c_contiguous() || !b.is_c_contiguous() {
        return Err(PyTypeError::new_err("a and b must be C-contiguous float32 arrays"));
    }
    let a_dims = a.dims();
    let b_dims = b.dims();
    let (m, k) = (a_dims[0], a_dims[1]);
    let (kb, n) = (b_dims[0], b_dims[1]);
    if k != kb {
        return Err(PyValueError::new_err("pool_gemm shape mismatch"));
    }
    if pool::pool_size() == 0 {
        return Err(PyValueError::new_err("pool not armed; call pool_init at boot first"));
    }
    let c = match out {
        Some(c) => {
            if !c.is_c_contiguous() || c.shape() != [m, n] {
                return Err(PyValueError::new_err("out must be C-contiguous float32 with shape (m, n)"));
            }
            c
        }
        None => PyArray2::<f32>::zeros(py, [m, n], false),
    };
    let a_addr = a.as_array().as_ptr() as usize;
    let b_addr = b.as_array().as_ptr() as usize;
    let c_addr = c.data() as usize;
    py.allow_threads(|| {
        pool::gemm(a_addr, b_addr, c_addr, m, n, k, 0, tn, tk, active, packb, spin);
    });
    Ok(c)
}

/// Track B (greenlit) — NR=8-panel shared-B + pack-A packed kernel for the large short-K/tall/
/// non-square seat. `tm`=MC (0→128), `tn`=NC (0→n), `tk`=KC (0→k). parity ≤3e-6.
#[pyfunction]
#[pyo3(signature = (a, b, out=None, active=1, tm=0, tn=0, tk=0, spin=true))]
fn pool_gemm_nrpack_f32<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f32>,
    b: PyReadonlyArray2<'py, f32>,
    out: Option<Bound<'py, PyArray2<f32>>>,
    active: usize,
    tm: usize,
    tn: usize,
    tk: usize,
    spin: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if !a.is_c_contiguous() || !b.is_c_contiguous() {
        return Err(PyTypeError::new_err("a and b must be C-contiguous float32 arrays"));
    }
    let (m, k) = (a.dims()[0], a.dims()[1]);
    let (kb, n) = (b.dims()[0], b.dims()[1]);
    if k != kb {
        return Err(PyValueError::new_err("pool_gemm_nrpack shape mismatch"));
    }
    if pool::pool_size() == 0 {
        return Err(PyValueError::new_err("pool not armed; call pool_init at boot first"));
    }
    let c = match out {
        Some(c) => {
            if !c.is_c_contiguous() || c.shape() != [m, n] {
                return Err(PyValueError::new_err("out must be C-contiguous float32 with shape (m, n)"));
            }
            c
        }
        None => PyArray2::<f32>::zeros(py, [m, n], false),
    };
    let (a_addr, b_addr, c_addr) = (a.as_array().as_ptr() as usize, b.as_array().as_ptr() as usize, c.data() as usize);
    py.allow_threads(|| {
        pool::gemm_shared_packab_nr(a_addr, b_addr, c_addr, m, n, k, tm, tn, tk, active, spin);
    });
    Ok(c)
}

// ---- Track A entries (E1/E2/E3) — dispatch core (in core.rs) + arena + vector bypass ----
#[pyfunction]
#[pyo3(signature = (a, b, active_256=16, active_big=16))]
fn tu_matmul<'py>(py: Python<'py>, a: PyReadonlyArray2<'py, f32>, b: PyReadonlyArray2<'py, f32>, active_256: usize, active_big: usize) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
    if !a.is_c_contiguous() || !b.is_c_contiguous() { return Err(PyTypeError::new_err("a,b must be C-contiguous f32")); }
    let (m, k) = (a.dims()[0], a.dims()[1]);
    let (kb, n) = (b.dims()[0], b.dims()[1]);
    if k != kb { return Err(PyValueError::new_err("tu_matmul shape mismatch")); }
    let c = PyArray2::<f32>::zeros(py, [m, n], false);
    let (aa, bb, cc) = (a.as_array().as_ptr() as usize, b.as_array().as_ptr() as usize, c.data() as usize);
    let handled = py.allow_threads(|| tu_matmul_core(aa as *const f32, bb as *const f32, cc as *mut f32, m, n, k, active_256, active_big));
    if handled { Ok(Some(c)) } else { Ok(None) }
}

#[pyfunction]
#[pyo3(signature = (a, b, out, active_256=16, active_big=16))]
fn tu_matmul_into<'py>(py: Python<'py>, a: PyReadonlyArray2<'py, f32>, b: PyReadonlyArray2<'py, f32>, out: Bound<'py, PyArray2<f32>>, active_256: usize, active_big: usize) -> PyResult<bool> {
    if !a.is_c_contiguous() || !b.is_c_contiguous() || !out.is_c_contiguous() { return Err(PyTypeError::new_err("a,b,out must be C-contiguous f32")); }
    let (m, k) = (a.dims()[0], a.dims()[1]);
    let (kb, n) = (b.dims()[0], b.dims()[1]);
    if k != kb || out.shape() != [m, n] { return Err(PyValueError::new_err("tu_matmul_into shape mismatch")); }
    let (aa, bb, cc) = (a.as_array().as_ptr() as usize, b.as_array().as_ptr() as usize, out.data() as usize);
    Ok(py.allow_threads(|| tu_matmul_core(aa as *const f32, bb as *const f32, cc as *mut f32, m, n, k, active_256, active_big)))
}

fn check1(a: &PyReadonlyArray1<f32>, b: &PyReadonlyArray1<f32>) -> PyResult<usize> {
    if !a.is_c_contiguous() || !b.is_c_contiguous() { return Err(PyTypeError::new_err("vectors must be C-contiguous f32")); }
    let n = a.dims()[0];
    if b.dims()[0] != n { return Err(PyValueError::new_err("length mismatch")); }
    Ok(n)
}

#[pyfunction]
fn v_mul<'py>(a: PyReadonlyArray1<'py, f32>, b: PyReadonlyArray1<'py, f32>, out: Bound<'py, PyArray1<f32>>) -> PyResult<()> {
    let n = check1(&a, &b)?;
    if !out.is_c_contiguous() || out.dims()[0] != n { return Err(PyValueError::new_err("out len n")); }
    unsafe { vector::v_mul(a.as_array().as_ptr(), b.as_array().as_ptr(), out.data(), n); }
    Ok(())
}

#[pyfunction]
fn v_add<'py>(a: PyReadonlyArray1<'py, f32>, b: PyReadonlyArray1<'py, f32>, out: Bound<'py, PyArray1<f32>>) -> PyResult<()> {
    let n = check1(&a, &b)?;
    if !out.is_c_contiguous() || out.dims()[0] != n { return Err(PyValueError::new_err("out len n")); }
    unsafe { vector::v_add(a.as_array().as_ptr(), b.as_array().as_ptr(), out.data(), n); }
    Ok(())
}

#[pyfunction]
fn v_fma<'py>(a: PyReadonlyArray1<'py, f32>, b: PyReadonlyArray1<'py, f32>, c: PyReadonlyArray1<'py, f32>, out: Bound<'py, PyArray1<f32>>) -> PyResult<()> {
    let n = check1(&a, &b)?;
    if !c.is_c_contiguous() || c.dims()[0] != n || !out.is_c_contiguous() || out.dims()[0] != n { return Err(PyValueError::new_err("c/out len n")); }
    unsafe { vector::v_fma(a.as_array().as_ptr(), b.as_array().as_ptr(), c.as_array().as_ptr(), out.data(), n); }
    Ok(())
}

#[pyfunction]
fn v_dot<'py>(a: PyReadonlyArray1<'py, f32>, b: PyReadonlyArray1<'py, f32>) -> PyResult<f32> {
    let n = check1(&a, &b)?;
    Ok(unsafe { vector::v_dot(a.as_array().as_ptr(), b.as_array().as_ptr(), n) })
}

/// B7-reclaim — AVX-512 14x16 laned seat for the tall short-K sub-band. `active` workers each own
/// an 14-aligned row-band computed against shared NR=16-packed B. `tk`=KC (0→k). parity ≤3e-6.
/// CONTRACT: caller must host-gate on `has_avx512()`; calling on a non-AVX512 host is UB.
#[pyfunction]
#[pyo3(signature = (a, b, out=None, active=1, tk=0, spin=true))]
fn pool_gemm_laned512_f32<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f32>,
    b: PyReadonlyArray2<'py, f32>,
    out: Option<Bound<'py, PyArray2<f32>>>,
    active: usize,
    tk: usize,
    spin: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if !a.is_c_contiguous() || !b.is_c_contiguous() {
        return Err(PyTypeError::new_err("a and b must be C-contiguous float32 arrays"));
    }
    let (m, k) = (a.dims()[0], a.dims()[1]);
    let (kb, n) = (b.dims()[0], b.dims()[1]);
    if k != kb {
        return Err(PyValueError::new_err("pool_gemm_laned512 shape mismatch"));
    }
    if pool::pool_size() == 0 {
        return Err(PyValueError::new_err("pool not armed; call pool_init at boot first"));
    }
    let c = match out {
        Some(c) => {
            if !c.is_c_contiguous() || c.shape() != [m, n] {
                return Err(PyValueError::new_err("out must be C-contiguous float32 with shape (m, n)"));
            }
            c
        }
        None => PyArray2::<f32>::zeros(py, [m, n], false),
    };
    let (a_addr, b_addr, c_addr) = (a.as_array().as_ptr() as usize, b.as_array().as_ptr() as usize, c.data() as usize);
    py.allow_threads(|| {
        pool::gemm_laned512(a_addr, b_addr, c_addr, m, n, k, tk, active, spin);
    });
    Ok(c)
}

/// L6 gate helper — does this host support AVX-512F? Python uses this at boot to enable the
/// laned512 seat; on a non-AVX512 host the seat stays off and the sub-band falls to the BLAS bridge.
#[pyfunction]
fn has_avx512() -> bool {
    cfg!(target_arch = "x86_64") && std::is_x86_feature_detected!("avx512f")
}

/// Tear down the pool (join workers). Boot/teardown only.
#[pyfunction]
fn pool_shutdown() {
    pool::shutdown();
}

// ---- CUDA lane (OUR OWN GPU kernel; driver API; boot-only device arena) ----
/// Boot the CUDA lane once: init driver, primary ctx, load OUR sgemm.ptx, alloc+zero the
/// boot device arena (`arena_mb`). `ptx_path` = path to the compiled kernel PTX.
#[pyfunction]
fn cuda_boot(ptx_path: &str, arena_mb: usize) -> PyResult<String> {
    cuda::boot(ptx_path, arena_mb).map_err(PyValueError::new_err)
}

#[pyfunction]
fn cuda_available() -> bool {
    cuda::available()
}

/// Device-0 attributes for a PURE FP32-peak reference (no cupy/torch): (sm_count, clock_khz).
#[pyfunction]
fn cuda_device_props() -> PyResult<(i32, i32)> {
    cuda::device_props().map_err(PyValueError::new_err)
}

/// Upload a C-contiguous f32 [rows,cols] into a fresh padded resident device buffer. Returns handle.
#[pyfunction]
fn cuda_upload<'py>(a: PyReadonlyArray2<'py, f32>) -> PyResult<usize> {
    if !a.is_c_contiguous() {
        return Err(PyTypeError::new_err("cuda_upload: array must be C-contiguous f32"));
    }
    let (rows, cols) = (a.dims()[0], a.dims()[1]);
    let ptr = a.as_array().as_ptr();
    cuda::upload(ptr, rows, cols).map_err(PyValueError::new_err)
}

/// C = A @ B on resident handles (OUR kernel). Returns (c_handle, rows, cols).
#[pyfunction]
fn cuda_matmul(py: Python<'_>, a_id: usize, b_id: usize) -> PyResult<(usize, usize, usize)> {
    py.allow_threads(|| cuda::matmul(a_id, b_id)).map_err(PyValueError::new_err)
}

/// Pull a resident handle back to a fresh host f32 array (strips device padding).
#[pyfunction]
fn cuda_download<'py>(py: Python<'py>, id: usize) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (rows, cols) = cuda::buf_shape(id)
        .ok_or_else(|| PyValueError::new_err("cuda_download: bad handle"))?;
    let out = PyArray2::<f32>::zeros(py, [rows, cols], false);
    let data = out.data();
    cuda::download(id, data).map_err(PyValueError::new_err)?;
    Ok(out)
}

/// Mark the current arena offset as the resident-weight high-water (reset_scratch rewinds here).
#[pyfunction]
fn cuda_mark_weights() {
    cuda::mark_weights();
}

/// Rewind scratch (activations/results) back to the weight mark for reuse. Boot-only slab; no free.
#[pyfunction]
fn cuda_reset_scratch() {
    cuda::reset_scratch();
}

/// Rewind the whole boot slab (drop weights+scratch; device slab not freed) to re-stage a frame.
#[pyfunction]
fn cuda_reset_all() {
    cuda::reset_all();
}

#[pyfunction]
fn cuda_status() -> (bool, usize, usize, usize) {
    cuda::status()
}

/// Begin recording a resident matmul tape (clears any prior tape). Buffers are kept.
#[pyfunction]
fn cuda_tape_begin() {
    cuda::tape_begin();
}

/// Record C = A @ B into the tape (no launch); returns the resident output handle for chaining.
#[pyfunction]
fn cuda_tape_matmul(a_id: usize, b_id: usize) -> PyResult<usize> {
    cuda::tape_matmul(a_id, b_id).map_err(PyValueError::new_err)
}

/// Replay the whole recorded chain in ONE FFI call (single device sync). Returns op count.
#[pyfunction]
fn cuda_tape_replay(py: Python<'_>) -> PyResult<usize> {
    py.allow_threads(cuda::tape_replay).map_err(PyValueError::new_err)
}

/// Overwrite a resident buffer with new same-shape host data (update the input activation).
#[pyfunction]
fn cuda_store<'py>(id: usize, a: PyReadonlyArray2<'py, f32>) -> PyResult<()> {
    if !a.is_c_contiguous() {
        return Err(PyTypeError::new_err("cuda_store: array must be C-contiguous f32"));
    }
    let (rows, cols) = (a.dims()[0], a.dims()[1]);
    cuda::store(id, a.as_array().as_ptr(), rows, cols).map_err(PyValueError::new_err)
}

#[pymodule]
fn tu_gemm(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(probe_native, m)?)?;
    m.add_function(wrap_pyfunction!(sgemm_host_f32, m)?)?;
    m.add_function(wrap_pyfunction!(gemm_walk_f32, m)?)?;
    m.add_function(wrap_pyfunction!(pool_init, m)?)?;
    m.add_function(wrap_pyfunction!(pool_workers, m)?)?;
    m.add_function(wrap_pyfunction!(pool_gemm_f32, m)?)?;
    m.add_function(wrap_pyfunction!(pool_gemm_nrpack_f32, m)?)?;
    m.add_function(wrap_pyfunction!(pool_gemm_laned512_f32, m)?)?;
    m.add_function(wrap_pyfunction!(has_avx512, m)?)?;
    m.add_function(wrap_pyfunction!(tu_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(tu_matmul_into, m)?)?;
    m.add_function(wrap_pyfunction!(v_mul, m)?)?;
    m.add_function(wrap_pyfunction!(v_add, m)?)?;
    m.add_function(wrap_pyfunction!(v_fma, m)?)?;
    m.add_function(wrap_pyfunction!(v_dot, m)?)?;
    m.add_function(wrap_pyfunction!(pool_shutdown, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_boot, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_available, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_device_props, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_upload, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_download, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_mark_weights, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_reset_scratch, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_reset_all, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_status, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_tape_begin, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_tape_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_tape_replay, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_store, m)?)?;
    Ok(())
}
