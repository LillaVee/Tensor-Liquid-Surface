# Full H2H — production TU consolidated run

```
© 2026 Jeremy Harford & Lilian Harford

Press escape to exit

# lab mode: fullscreen UI + HIGH/ABOVE_NORMAL priority + full affinity (quieter heat/H2H)
# lab mode: close browsers / search indexers / other heavy apps if you can — OS is not sandboxed
# lab mode: process priority HIGH
# lab mode: ui thread priority HIGHEST
# lab mode: affinity ok proc=0xFFFFFFFF sys=0xFFFFFFFF
# lab mode: 1ms timer resolution
# lab mode: worker thread priority HIGHEST
################################################################################
# FULL H2H — PRODUCTION TU vs NumPy/BLAS  —  2026-07-19 17:35:36  (full)
# speedup/ratio > 1.0 => the TU beats the NumPy/BLAS baseline. NumPy/BLAS = OPPONENT only.
# Cooldown is an INTERVENTION applied ONLY to bands this host's empirical scan proved are
# throttle-penalized (Harford WIN: cold materially beats hot). ternary_alu=yes.
################################################################################
proxy ref GF=879 (coolest-seen clock ref; clk<0.9 => throttled row); laned512 capable=True

# thermal shape: loaded cached profile for host (COOL=0 of 23); use --rescan to relearn

# gpu-relief hypothesis: loaded cached (armed=True, min_intensity=341.3, hot_scale=0.753); --rescan-gpu to relearn

################################  H2H TESTS  ################################

[vector]  op        N          numpy_ns    tu_ns   speedup  clk
          v_mul        1000          402      250    1.61x  0.96
          v_mul       10000         1156     1037    1.11x  1.00
          v_mul      100000        10416    10014    1.04x  1.00
          v_mul     1000000        91855    91919    1.00x  0.87
          v_add      100000        10247     9906    1.03x  0.66
          v_fma      100000        20786    10460    1.99x  0.99
          v_dot      100000         6161     5393    1.14x  0.86
          v_dot     1000000        61855    61308    1.01x  0.93

[matmul]  shape           seat      numpy_GF(pk/md)  tu_GF(pk/md)  spd(md)  clk   parity
          128^3          oneshot        91/76          90/90        1.18  0.92  0.0e+00
          256^3          pool          239/207        302/256       1.24  0.63  0.0e+00
          384^3          pool          495/430        667/493       1.15  0.69  0.0e+00
          1024x1024x256  nrpack        996/906        726/566       0.62  0.87  0.0e+00
          2048x2048x512  gpu          1175/1086      1010/962       0.89  0.75  1.6e-06
          3072x3072x256  gpu          1189/1126       639/611       0.54  0.67  0.0e+00
          768^3          blas         1084/931       1013/939       1.01  0.83  0.0e+00
          1024^3         gpu          1246/1184      1146/1133      0.96  0.99  2.0e-06
          2048^3         gpu          1142/1073      2213/2150      2.00  0.87  3.0e-06

################  GPU LANE — OUR OWN CUDA kernel (resident) vs a cuBLAS-class reference  ################
  device: 26 SM @ 2.21GHz -> FP32 peak 14723 GF (OURS, no cupy); cuBLAS-class ref = 85%*peak = 12515 GF
  backend=tu_cuda_own  free_vram=7199MB  (resident: A/B/C live on-device, timed matmul only — no per-call host<->device xfer)

  shape             our_GF   %peak  %cuBLAS-ref   note
  1024x1024x1024      6749     46%         54%   our CUDA kernel, resident
  2048x2048x2048      7746     53%         62%   our CUDA kernel, resident
  4096x4096x4096      6251     42%         50%   our CUDA kernel, resident

  NOTE: reference is the GPU's OWN FP32 peak x cuBLAS's ~85% efficiency (the real GPU opponent),
  read via OUR Driver-API device query — NOT NumPy (CPU) and NOT cupy. The [matmul] section above
  shows what a caller actually gets end-to-end (router picks GPU vs CPU per shape, transfer included).

################  AFFECTED BAND — 1024x1024x256 (hold GPU memory / pipeline rescue)  ################
  band: 1024x1024x256  intensity=85 flop/byte  needs_pipeline=True
  (transient one-shot pays C download; held-resident chain does not for interiors)

  [one-shot]          seat            GF     ms   vs_cpu_hot
  1024x1024x256     cpu_hot          570   0.94     1.00x
  1024x1024x256     gpu_xfer         417   1.29     0.73x   LOSS (transfer tax)
  1024x1024x256     nrpack           724   0.74     1.27x   WIN  (epoch/hot-seat)

  [held-resident FFN] T=1024 H=256 F=1024  (each UP = 1024x1024x256 = affected band class)
  L   ops   e2e_ms  res_ms  cpu_ms  e2e_x  res_x  parity   reestab
  2  4        2.39    0.64    3.82   1.60   5.99  1.6e-06  1
  4  8        2.83    1.33    8.27   2.92   6.22  1.7e-06  1
  6  12       8.89    1.91   13.56   1.53   7.10  1.6e-06  1

  NOTE: memory held on boot GPU slab; reestab = count of re-stage after map loss.
  Toggle: configure_routing(enable_relief_pipeline=False).

################  RESIDENT BUCKETS — LLM / 2D graphics / generic chains  ################
  bucket      classed      ops    parity  reestab   e2e_ms   cpu_ms   e2e_x  helps
  llm_ffn     llm_ffn        6   1.3e-06        1     1.89     6.35    3.36  True 
  llm_stack   llm_stack      3   1.1e-06        1     3.43     3.16    0.92  True 
  gfx_patch   gfx_patch      3   0.0e+00        1     1.88     1.73    0.92  True 

  NOTE: each bucket holds weights on the boot GPU slab; reestab forced via cuda_reset_all before run.

################  CARVED-OUT SUB-BAND — laned512 (AVX-512 tall short-K)  ################
  seat measured DIRECTLY (pool_gemm_laned512_f32); the GPU seat would otherwise shadow it. We grade the SEAT.

  shape           seat       blas_GF(pk/md)  tu_GF(pk/md)  pk x  md x  clk  verdict(T/M/F)
  4096x512x512   laned512      946/821       1152/1093   1.22  1.33 0.62  MAYBE (8/0/6)
  4096x768x768   laned512      937/888       1386/806    1.48  0.91 0.67  LOSS (3/2/9)
  6144x768x768   laned512      958/923       1318/882    1.37  0.96 0.83  LOSS (5/2/7)
  6144x512x512   laned512      953/920       1200/1153   1.26  1.25 0.88  MAYBE (9/0/5)
  4096x384x384   laned512      817/780       1064/675    1.30  0.87 0.74  MAYBE (6/0/8)
  5120x512x512   laned512      920/868       1242/935    1.35  1.08 0.88  MAYBE (7/0/7)


  NOTE: peak (pk) is the stable signal. Median (md) is regime-dependent (cold wins, erodes hot),
  which is why the seat ships DORMANT; cooldown here is applied only if this host's scan flagged it.

################################  CORRECTNESS  ################################
# Dual-rail: TU vs NumPy/BLAS on RNG payloads (seed=15503526928424061320). Not a perf row.
# PASS = max_rel < 1e-04 (fp32). Any FAIL => non-zero process exit.
# Reference = NumPy fp32 on the same buffers. GPU path = resident arena only.

[correctness:vector]    op             N  dtype      max_abs   max_rel   thresh  verdict
                        v_fma      69366  float32    1.9e-06   6.2e-08    1e-04  PASS   
                        v_mul      69304  float32    0.0e+00   0.0e+00    1e-04  PASS   
                        v_dot      50439  float32    0.0e+00   0.0e+00    1e-04  PASS   
                        v_fma      32696  float32    1.9e-06   5.2e-08    1e-04  PASS   

[correctness:matmul]    shape          seat     dtype      max_abs   max_rel   thresh  verdict
                        512x512x384    blas     float32    0.0e+00   0.0e+00    1e-04  PASS   
                        768x64x320     pool     float32    0.0e+00   0.0e+00    1e-04  PASS   
                        512x320x192    pool     float32    0.0e+00   0.0e+00    1e-04  PASS   
                        64x384x320     oneshot  float32    0.0e+00   0.0e+00    1e-04  PASS   

[correctness:laned512]  shape          seat     dtype      max_abs   max_rel   thresh  verdict
                        3072x256x512   laned512 float32    6.9e-05   1.0e-06    1e-04  PASS   
                        5120x256x256   laned512 float32    0.0e+00   0.0e+00    1e-04  PASS   
                        6144x768x384   laned512 float32    0.0e+00   0.0e+00    1e-04  PASS   

[correctness:gpu]       shape          path     dtype      max_abs   max_rel   thresh  verdict
                        512x512x512    resident float32    9.9e-05   8.9e-07    1e-04  PASS   
                        512x512x512    resident float32    9.1e-06   8.7e-07    1e-04  PASS   
                        512x512x512    resident float32    6.9e-05   8.1e-07    1e-04  PASS   

  rollup: PASS 14/14   FAIL 0   SKIP 0

  NOTE: payloads drawn from np.random.default_rng(seed); reference is NumPy fp32 on the
        same buffers. Perf sections above are unchanged.

#########################  THERMALS & DIAGNOSTICS  #########################
proxy end clock fraction: 0.95  (rows with clk<0.9 ran throttled => lower bounds).
cooldown applied to 0 band(s) this host flagged: none
```
