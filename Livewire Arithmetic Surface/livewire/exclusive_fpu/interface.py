"""INTERFACE LOCK ? Arith exclusive FPU ? ALU.

Change only with operator unlock. Sync from Floating Surface MUST NOT alter:
  - DualPipes.bind / fire signatures
  - OneWayPipe.put / get
  - exported op names: fp_mul, fp_add, fp_mul_vec, fp_add_vec
  - OWNER_ONLY = "bin_arith"
"""
OWNER_ONLY = "bin_arith"
OPS = ("fp_mul", "fp_add", "fp_mul_vec", "fp_add_vec")
INTERFACE_VERSION = 1

# Winner reorg: package now lives under Livefire Floating Surface (float home).
HOMED_ON_FLOAT_SURFACE = False  # clone on Arithmetic
