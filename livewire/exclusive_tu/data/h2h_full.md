# Full H2H — production TU consolidated run

```
© 2026 Jeremy Harford & Lilian Harford

Press escape to exit

# EVIDENCE NOTE: gathered in a Linux VM (WSL) on 2026-07-20 to prove Linux
# functionality (install, correctness, end-to-end H2H path). Not a performance
# claim vs bare metal or the Windows host evidence.
# lab mode: fullscreen UI + HIGH/ABOVE_NORMAL priority + full affinity (quieter heat/H2H)
# lab mode: close browsers / search indexers / other heavy apps if you can — OS is not sandboxed
# lab mode: priority/affinity skipped (not Windows)
################################################################################
# FULL H2H — PRODUCTION TU vs NumPy/BLAS  —  2026-07-20 18:25:21  (full)
# speedup/ratio > 1.0 => the TU beats the NumPy/BLAS baseline. NumPy/BLAS = OPPONENT only.
# Cooldown is an INTERVENTION applied ONLY to bands this host's empirical scan proved are
# throttle-penalized (Harford WIN: cold materially beats hot). ternary_alu=yes.
################################################################################
proxy ref GF=357 (coolest-seen clock ref; clk<0.9 => throttled row); laned512 capable=True
# rescan mode: --rescan-cpu/--rescan => first-boot FULL CPU thermal-band scan + GPU-relief scan, then H2H

################  THERMAL-SHAPE SCAN (empirical; first run / new bands / this host)  ################
  host: x86_64 | cores=32
  harden: strong between-band cool; NO heat-slam; early vs late samples;
          retest if COOL; 3/3 within scan;
          arm COOL only after 2 independent rescans agree.
  labels: COOL / DO NOT COOL only.

  band                       cold_spd  hot_spd   label
  v_mul 1000                   1.66     1.65   DO NOT COOL
  v_mul 10000                  1.11     1.11   DO NOT COOL
  v_mul 100000                 1.04     1.04   DO NOT COOL
  v_mul 1000000                1.01     1.00   DO NOT COOL
  v_add 100000                 1.02     1.03   DO NOT COOL
  v_fma 100000                 1.89     1.89   DO NOT COOL
  v_dot 100000                 1.13     1.13   DO NOT COOL
  v_dot 1000000                0.98     0.97   DO NOT COOL
  128^3                        0.24     0.29   DO NOT COOL
  256^3                        0.07     0.08   DO NOT COOL
  384^3                        0.33     0.35   DO NOT COOL
  1024x1024x256                0.26     0.31   DO NOT COOL
  2048x2048x512                0.22     0.19   DO NOT COOL
  3072x3072x256                0.44     0.51   DO NOT COOL
  768^3                        1.04     1.04   DO NOT COOL
  1024^3                       0.17     0.16   DO NOT COOL
  2048^3                       1.40     2.04   DO NOT COOL
  4096x512x512                 0.70     0.76   DO NOT COOL
  4096x768x768                 0.59     1.20   DO NOT COOL
  6144x768x768                 0.79     0.95   DO NOT COOL
  6144x512x512                 0.61     1.05   DO NOT COOL
  4096x384x384                 0.44     0.44   DO NOT COOL
  5120x512x512                 0.83     0.56   DO NOT COOL
  cached 23 bands -> /mnt/c/Users/lilla/Documents/GitHub/Wet/Experimental/h2h_linux_data/thermal_profile.json  (COOL=0)

  note: COOL arms only after 2 agreeing rescans (re-run --rescan once more when idle to confirm).

################  GPU-RELIEF SCAN (empirical: where should the GPU take over when CPU is hot?)  ################
  host: x86_64 | cores=32
  test: heat CPU, then GPU-transient (cool) vs CPU seat (hot); Harford WIN => GPU should take over.
  (runs ONCE per host, cached; the runtime router FOLLOWS this hypothesis so takeover can't thrash)

  probe            intensity  cpu_hot_GF  gpu_GF  hot_frac  verdict(T/M/F)
  256x256x4096           62        1359      89      0.69   LOSS (0/0/16)
  3072x256x3072         110        1097     997      0.79   MAYBE (8/1/7)
  1024x1024x1024        171        1172     464      0.80   LOSS (4/0/12)
  2048x2048x512         171         566     488      0.76   MAYBE (5/7/4)
  2048x2048x2048        341        1027    1055      0.81   LOSS (2/5/9)
  => NOT ARMED (GPU did not beat the hot CPU on any probe here); relief stays off. cached.

################################  H2H TESTS  ################################

[vector]  op        N          numpy_ns    tu_ns   speedup  clk
          v_mul        1000          330      203    1.62x  0.76
          v_mul       10000         1113     1004    1.11x  0.88
          v_mul      100000        10507    10211    1.03x  0.77
          v_mul     1000000       113919   116080    0.98x  0.83
          v_add      100000        10236     9890    1.03x  0.90
          v_fma      100000        20446    10482    1.95x  0.90
          v_dot      100000         6157     5394    1.14x  0.90
          v_dot     1000000        63057    68115    0.93x  0.84

[matmul]  shape           seat      numpy_GF(pk/md)  tu_GF(pk/md)  spd(md)  clk   parity
          128^3          oneshot       455/440         81/80        0.18  0.84  0.0e+00
          256^3          pool          476/468         28/27        0.06  0.57  0.0e+00
          384^3          pool          890/858        261/229       0.27  0.27  0.0e+00
          1024x1024x256  nrpack       1564/1446       273/243       0.17  0.27  0.0e+00
          2048x2048x512  gpu          1444/832        431/422       0.51  0.42  1.4e-06
          3072x3072x256  gpu          1044/556        550/483       0.87  0.69  0.0e+00
          768^3          blas         1049/1030      1141/1089      1.06  0.51  0.0e+00
          1024^3         gpu          1187/1052      1105/1059      1.01  0.22  1.9e-06
          2048^3         gpu           973/741       1909/1849      2.49  0.41  3.0e-06

################  GPU LANE — OUR OWN CUDA kernel (resident) vs a cuBLAS-class reference  ################
  device: 26 SM @ 2.21GHz -> FP32 peak 14723 GF (OURS, no cupy); cuBLAS-class ref = 85%*peak = 12515 GF
  backend=tu_cuda_own  free_vram=7039MB  (resident: A/B/C live on-device, timed matmul only — no per-call host<->device xfer)

  shape             our_GF   %peak  %cuBLAS-ref   note
  1024x1024x1024      4356     30%         35%   our CUDA kernel, resident
  2048x2048x2048      4989     34%         40%   our CUDA kernel, resident
  4096x4096x4096      5755     39%         46%   our CUDA kernel, resident

  NOTE: reference is the GPU's OWN FP32 peak x cuBLAS's ~85% efficiency (the real GPU opponent),
  read via OUR Driver-API device query — NOT NumPy (CPU) and NOT cupy. The [matmul] section above
  shows what a caller actually gets end-to-end (router picks GPU vs CPU per shape, transfer included).

################  AFFECTED BAND — 1024x1024x256 (hold GPU memory / pipeline rescue)  ################
  band: 1024x1024x256  intensity=85 flop/byte  needs_pipeline=False
  (transient one-shot pays C download; held-resident chain does not for interiors)

  [one-shot]          seat            GF     ms   vs_cpu_hot
  1024x1024x256     cpu_hot          174   3.09     1.00x
  1024x1024x256     gpu_xfer         213   2.52     1.23x   WIN
  1024x1024x256     nrpack           190   2.83     1.09x   WIN  (epoch/hot-seat)

  [held-resident FFN] T=1024 H=256 F=1024  (each UP = 1024x1024x256 = affected band class)
  L   ops   e2e_ms  res_ms  cpu_ms  e2e_x  res_x  parity   reestab
  2  4        2.33    0.66    2.39   1.03   3.63  1.6e-06  1
  4  8        2.80    1.31    4.68   1.67   3.58  1.7e-06  1
  6  12       8.95    1.93    8.33   0.93   4.32  1.6e-06  1

  NOTE: memory held on boot GPU slab; reestab = count of re-stage after map loss.
  Toggle: configure_routing(enable_relief_pipeline=False).

################  RESIDENT BUCKETS — LLM / 2D graphics / generic chains  ################
  bucket      classed      ops    parity  reestab   e2e_ms   cpu_ms   e2e_x  helps
  llm_ffn     llm_ffn        6   1.3e-06        1     1.98     4.39    2.22  True 
  llm_stack   llm_stack      3   1.1e-06        1     3.32     1.63    0.49  True 
  gfx_patch   gfx_patch      3   0.0e+00        1     1.68     0.42    0.25  True 

  NOTE: each bucket holds weights on the boot GPU slab; reestab forced via cuda_reset_all before run.

################  CARVED-OUT SUB-BAND — laned512 (AVX-512 tall short-K)  ################
  seat measured DIRECTLY (pool_gemm_laned512_f32); the GPU seat would otherwise shadow it. We grade the SEAT.

  shape           seat       blas_GF(pk/md)  tu_GF(pk/md)  pk x  md x  clk  verdict(T/M/F)
  4096x512x512   laned512     1139/630        653/531    0.57  0.84 0.27  LOSS (1/2/11)
  4096x768x768   laned512     1111/743        907/631    0.82  0.85 0.63  MAYBE (5/0/9)
  6144x768x768   laned512     1083/778       1062/717    0.98  0.92 0.83  LOSS (2/0/12)
  6144x512x512   laned512     1081/668        754/625    0.70  0.94 0.64  LOSS (1/3/10)
  4096x384x384   laned512     1256/471        513/485    0.41  1.03 0.28  WIN (7/5/2)
  5120x512x512   laned512     1246/653        850/625    0.68  0.96 0.30  MAYBE (6/0/8)


  NOTE: peak (pk) is the stable signal. Median (md) is regime-dependent (cold wins, erodes hot),
  which is why the seat ships DORMANT; cooldown here is applied only if this host's scan flagged it.

################################  CORRECTNESS  ################################
# Dual-rail: TU vs NumPy/BLAS on RNG payloads (seed=1295280457915308828). Not a perf row.
# PASS = max_rel < 1e-04 (fp32). Any FAIL => non-zero process exit.
# Reference = NumPy fp32 on the same buffers. GPU path = resident arena only.

[correctness:vector]    op             N  dtype      max_abs   max_rel   thresh  verdict
                        v_mul     175369  float32    0.0e+00   0.0e+00    1e-04  PASS   
                        v_dot     137329  float32    0.0e+00   0.0e+00    1e-04  PASS   
                        v_mul      12904  float32    0.0e+00   0.0e+00    1e-04  PASS   
                        v_dot     157739  float32    1.5e-05   8.2e-08    1e-04  PASS   

[correctness:matmul]    shape          seat     dtype      max_abs   max_rel   thresh  verdict
                        64x128x64      oneshot  float32    0.0e+00   0.0e+00    1e-04  PASS   
                        768x128x160    pool     float32    0.0e+00   0.0e+00    1e-04  PASS   
                        192x512x320    pool     float32    0.0e+00   0.0e+00    1e-04  PASS   
                        256x256x160    pool     float32    0.0e+00   0.0e+00    1e-04  PASS   

[correctness:laned512]  shape          seat     dtype      max_abs   max_rel   thresh  verdict
                        3072x384x768   laned512 float32    4.0e-05   1.1e-06    1e-04  PASS   
                        4096x512x384   laned512 float32    0.0e+00   0.0e+00    1e-04  PASS   
                        3072x768x512   laned512 float32    4.6e-05   1.0e-06    1e-04  PASS   

[correctness:gpu]       shape          path     dtype      max_abs   max_rel   thresh  verdict
                        384x384x384    resident float32    0.0e+00   0.0e+00    1e-04  PASS   
                        512x512x512    resident float32    1.1e-04   9.5e-07    1e-04  PASS   
                        256x256x256    resident float32    0.0e+00   0.0e+00    1e-04  PASS   

  rollup: PASS 14/14   FAIL 0   SKIP 0

  NOTE: payloads drawn from np.random.default_rng(seed); reference is NumPy fp32 on the
        same buffers. Perf sections above are unchanged.

#########################  THERMALS & DIAGNOSTICS  #########################
proxy end clock fraction: 0.68  (rows with clk<0.9 ran throttled => lower bounds).
cooldown applied to 0 band(s) this host flagged: none
```
