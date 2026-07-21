//! Exact re-port of CONTRACT.md / reference/collapse.py — no behavior changes.
use pyo3::prelude::*;

const MAX_IT: i64 = 64;

fn collapse_scalar(t: i64, m: i64, f: i64, max_it: i64) -> (f64, f64, f64, i64) {
    // Y=True, N=False, U=Maybe (same as Python reference)
    let mut y = t as f64;
    let mut n = f as f64;
    let mut u = m as f64;
    let mut it: i64 = 0;
    while u >= 1.0 && it < max_it {
        let yn = y + n;
        if yn <= 0.0 {
            break;
        }
        let s = y + n + u;
        let pyy = y / yn;
        let pnn = n / yn;
        let puu = u / s;
        let tot = pyy + pnn + puu;
        let py = pyy / tot;
        let pn = pnn / tot;
        let pu = puu / tot;
        let b = u;
        let ay = (b * py).floor();
        let an = (b * pn).floor();
        let au = (b * pu).floor();
        let dist = ay + an + au;
        if dist == 0.0 {
            break;
        }
        y += ay;
        n += an;
        u += au;
        it += 1;
        if (b - dist) < 1.0 {
            break;
        }
    }
    (y, u, n, it)
}

fn verdict_scalar(t: i64, m: i64, f: i64, pm_max: f64, dom: f64, min_dec: i64) -> i64 {
    if (t + f) < min_dec {
        return 0;
    }
    let (tp, mp, fp, _it) = collapse_scalar(t, m, f, MAX_IT);
    let s = tp + mp + fp;
    if s <= 0.0 {
        return 0;
    }
    if (mp / s) > pm_max {
        return 0;
    }
    let dec = tp + fp;
    if dec <= 0.0 {
        return 0;
    }
    if tp / dec >= dom {
        return 1;
    }
    if fp / dec >= dom {
        return -1;
    }
    0
}

/// Project one (True, Maybe, False) cell forward.
#[pyfunction]
fn collapse(t: i64, m: i64, f: i64) -> (f64, f64, f64, i64) {
    collapse_scalar(t, m, f, MAX_IT)
}

/// Project a whole grid of cells in one call (grid-scale; no per-cell Python trip).
#[pyfunction]
fn collapse_batch(
    t: Vec<i64>,
    m: Vec<i64>,
    f: Vec<i64>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // zip semantics (same as reference.collapse_batch)
    let n = t.len().min(m.len()).min(f.len());
    let mut tp = Vec::with_capacity(n);
    let mut mp = Vec::with_capacity(n);
    let mut fp = Vec::with_capacity(n);
    for i in 0..n {
        let (a, b, c, _it) = collapse_scalar(t[i], m[i], f[i], MAX_IT);
        tp.push(a);
        mp.push(b);
        fp.push(c);
    }
    (tp, mp, fp)
}

/// Full native decision: 1 = WIN (True dominates), -1 = LOSS (False dominates), 0 = undecided.
/// Requires at least `min_dec` decisive (T+F) samples and the projected Maybe fraction <= `pm_max`.
#[pyfunction]
#[pyo3(signature = (t, m, f, pm_max=0.12, dom=0.75, min_dec=6))]
fn verdict(t: i64, m: i64, f: i64, pm_max: f64, dom: f64, min_dec: i64) -> i64 {
    verdict_scalar(t, m, f, pm_max, dom, min_dec)
}

#[pymodule]
fn ternary_alu(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(collapse, m)?)?;
    m.add_function(wrap_pyfunction!(collapse_batch, m)?)?;
    m.add_function(wrap_pyfunction!(verdict, m)?)?;
    Ok(())
}
